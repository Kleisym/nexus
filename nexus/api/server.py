"""NEXUS v62.0 SOVEREIGNTY — Production Universal FastAPI Server.

OpenAI- and Anthropic-compatible inference server with true token-by-token async
streaming, JSON idle heartbeats, client-disconnect cancellation, tool calling,
PEG `<tool_call>` sanitization, Responses API, Prefix-Stable Compactor,
Video Keyframe Analysis, Prometheus `/metrics`, Smart Auth (`Bearer`/`x-api-key`),
and live Nexter/Mesh/Slot telemetry.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import importlib.util
import inspect
import json
import math
import os
import struct
import threading
import time
import uuid
import zlib
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, AsyncIterator, Mapping, Sequence

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .._version import CODENAME, VERSION_LABEL, __version__
from ..native_ffi import (
    _stream_gpu_stats_v5_to_dict,
    _stream_gpu_stats_v6_to_dict,
    _stream_gpu_stats_v7_to_dict,
    _stream_gpu_stats_v8_to_dict,
    _stream_gpu_stats_v9_to_dict,
    _stream_gpu_stats_v10_to_dict,
    isa_name,
    native_available,
)

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _torch = None  # type: ignore[assignment]

_THRASH_STATE_MAP = {
    "NORMAL": 0,
    "SUSPECT": 1,
    "BYPASS_RAW": 2,
}

_FIDELITY_MODE_MAP = {
    "QUANTIZED_FAST": 0,
    "BOUNDED_CERTIFIED": 1,
    "LOSSLESS_BIT_EXACT": 2,
}

_NATIVE_STREAM_TELEMETRY_SPEC: tuple[tuple[str, str, str, str], ...] = (
    ("fused_gpu_calls", "nexus_fused_gpu_calls_total", "counter", "Total fused GPU hook calls in native streaming runtime."),
    ("fused_projections_saved", "nexus_fused_projections_saved_total", "counter", "Total linear projections fused into single GPU syncs."),
    ("ram_reclaimed_bytes", "nexus_ram_reclaimed_bytes", "gauge", "Host RAM bytes reclaimed after GPU promotion."),
    ("ple_cached_bytes", "nexus_ple_cached_bytes", "gauge", "Per-layer embedding cache bytes in native streaming runtime."),
    ("promoted_layers", "nexus_promoted_layers", "gauge", "Number of layers promoted to VRAM."),
    ("gpu_argmax_calls", "nexus_gpu_argmax_calls_total", "counter", "Total GPU argmax LM-head calls."),
    ("zero_copy_bytes", "nexus_zero_copy_bytes", "gauge", "Zero-copy host-pointer bytes registered with UMA GPU."),
    ("uma_cpu_routed_calls", "nexus_uma_cpu_routed_calls_total", "counter", "Total UMA decode calls routed directly to CPU."),
    ("moe_hot_cache_hits", "nexus_moe_hot_cache_hits_total", "counter", "Total MoE hot-expert LRU cache hits."),
    ("moe_prefetch_calls", "nexus_moe_prefetch_calls_total", "counter", "Total MoE expert prefetch calls."),
    ("live_hits", "nexus_kv_live_hits_total", "counter", "Total live in-memory KV/SSM prefix cache hits."),
    ("disk_hits", "nexus_kv_disk_hits_total", "counter", "Total disk snapshot (NXSS0001) prefix cache hits."),
    ("tier0_live_hits", "nexus_prefix_tier0_live_hits_total", "counter", "Total Tier-0 live KV/SSM prefix cache hits."),
    ("tier0_rewind_hits", "nexus_prefix_tier0_rewind_hits_total", "counter", "Total Tier-0 O(1) KV prefix rewind hits."),
    ("tier1_ram_hits", "nexus_prefix_tier1_ram_hits_total", "counter", "Total Tier-1 L1 RAM NXSS0001 snapshot prefix hits."),
    ("tier2_disk_hits", "nexus_prefix_tier2_disk_hits_total", "counter", "Total Tier-2 L2 disk NXSS0001 snapshot prefix hits."),
    ("tokens_skipped_total", "nexus_prefix_tokens_skipped_total", "counter", "Total prompt tokens skipped via Instant Pre-Thinking Recall."),
    ("multi_bus_cpu_stream_calls", "nexus_multi_bus_cpu_stream_calls_total", "counter", "Total multi-bus decode calls routed to CPU stream."),
    ("pcie_bytes_avoided", "nexus_pcie_bytes_avoided_total", "counter", "Total PCIe transfer bytes avoided by multi-bus routing."),
    ("mtp_draft_proposed", "nexus_mtp_draft_proposed_total", "counter", "Total native NextN/MTP speculative draft tokens proposed."),
    ("mtp_draft_accepted", "nexus_mtp_draft_accepted_total", "counter", "Total native NextN/MTP speculative draft tokens accepted."),
    ("dual_bus_split_calls", "nexus_dual_bus_split_calls_total", "counter", "Total dual-bus GPU+CPU layer split calls in native streaming runtime."),
    ("dual_bus_cpu_bytes", "nexus_dual_bus_cpu_bytes_total", "counter", "Total weight bytes streamed on host CPU RAM bus during dual-bus splits."),
    ("batched_gpu_argmax_waves", "nexus_batched_gpu_argmax_waves_total", "counter", "Total batched GPU argmax speculative verification waves."),
    ("pcie_logits_bytes_saved", "nexus_pcie_logits_bytes_saved_total", "counter", "Total PCIe logits download bytes saved by batched GPU argmax."),
    ("pcie_pingpong_prevented", "nexus_pcie_pingpong_prevented_total", "counter", "Total partial-layer PCIe ping-pong transfers prevented by atomic whole-layer partitioning."),
    ("dual_bus_ffn_split_calls", "nexus_dual_bus_ffn_split_calls_total", "counter", "Total dual-bus FFN row-split calls across VRAM and host DDR4."),
    ("dual_bus_argmax_pcie_saved_bytes", "nexus_dual_bus_argmax_pcie_saved_bytes_total", "counter", "Total PCIe logits download bytes saved by zero-logits dual-bus argmax."),
    ("gpu_mtp_calls", "nexus_gpu_mtp_calls_total", "counter", "Total 100% GPU-resident NextN/MTP speculative draft proposal calls."),
    ("kquant_soa_tensors_uploaded", "nexus_kquant_soa_tensors_total", "gauge", "Total K-quant SoA tensors uploaded to GPU VRAM."),
    ("mtp_chain_proposals", "nexus_mtp_chain_proposals_total", "counter", "Total multi-step GPU NextN/MTP speculative chain proposals."),
    ("mtp_chain_accepted", "nexus_mtp_chain_accepted_total", "counter", "Total multi-step GPU NextN/MTP speculative chain draft tokens accepted."),
    ("kv_vram_saved_bytes", "nexus_kv_vram_saved_bytes", "gauge", "VRAM bytes saved by GPU compressed or streaming KV modes."),
    ("moe_dual_bus_parallel_calls", "nexus_moe_dual_bus_parallel_calls_total", "counter", "Total concurrent dual-bus MoE expert dispatch calls."),
    ("kv_stream_prefetch_pages", "nexus_kv_stream_prefetch_pages_total", "counter", "Total streaming KV pages prefetched asynchronously."),
    ("mla_kv_bytes_saved_vs_fp32", "nexus_mla_kv_bytes_saved", "gauge", "Compressed MLA KV VRAM bytes saved versus FP32."),
    ("engram_direct_io_lookups", "nexus_engram_direct_io_lookups_total", "counter", "Total direct-IO Engram lookup operations."),
    ("engram_ram_saved_bytes_v59", "nexus_engram_ram_saved_bytes", "gauge", "Host RAM bytes saved via direct-IO Engram lookup."),
    ("expert_profile_prewarmed_slots", "nexus_expert_profile_prewarmed_slots", "gauge", "Hot MoE expert VRAM slots prewarmed from expert profile."),
    ("companion_draft_proposals", "nexus_companion_draft_proposals_total", "counter", "Total companion draft tokens proposed."),
    ("companion_draft_accepted", "nexus_companion_draft_accepted_total", "counter", "Total companion draft tokens accepted."),
    ("q8k_prefill_calls", "nexus_q8k_prefill_calls_total", "counter", "Total CPU Q8_K prefill GEMM calls."),
    ("mxfp4_gemm_calls", "nexus_mxfp4_gemm_calls_total", "counter", "Total OCP MXFP4 GEMM calls."),
    ("deltanet_wy_calls", "nexus_deltanet_wy_calls_total", "counter", "Total chunk-parallel DeltaNet WY calls."),
    ("tree_spec_waves", "nexus_tree_spec_waves_total", "counter", "Total adaptive tree-speculative verify waves."),
    ("tree_spec_accepted_tokens", "nexus_tree_spec_accepted_tokens_total", "counter", "Total accepted tokens from tree-speculative waves."),
    ("lora_apply_calls", "nexus_lora_apply_calls_total", "counter", "Total hot-swap LoRA delta apply calls."),
    ("prefix_checkpoints_saved", "nexus_prefix_checkpoints_saved_total", "counter", "Total resumable prefill prefix checkpoints saved."),
    ("prefix_checkpoints_resumed", "nexus_prefix_checkpoints_resumed_total", "counter", "Total resumable prefill prefix checkpoints resumed."),
    ("batch_step_calls", "nexus_batch_step_calls_total", "counter", "Total native continuous step_batch calls."),
    ("batch_step_tokens", "nexus_batch_step_tokens_total", "counter", "Total tokens decoded via native continuous step_batch."),
    ("batch_weight_reads_saved", "nexus_batch_weight_reads_saved_total", "counter", "Total weight reads avoided via B>1 continuous batching."),
    ("quest_pages_selected", "nexus_quest_pages_selected_total", "counter", "Total KV pages selected by Quest sparse page-bound selector."),
    ("grammar_masked_steps", "nexus_grammar_masked_steps_total", "counter", "Total decode steps constrained by grammar/JSON-schema FSM masking."),
    ("grammar_masked_tokens_total", "nexus_grammar_masked_tokens_total", "counter", "Total disallowed vocabulary tokens masked to -INFINITY by grammar FSM."),
    ("eagle_draft_proposed", "nexus_eagle_draft_proposed_total", "counter", "Total native EAGLE micro-drafter tokens proposed."),
    ("eagle_draft_accepted", "nexus_eagle_draft_accepted_total", "counter", "Total native EAGLE micro-drafter tokens accepted."),
    ("i2s_nvfp4_gemm_calls", "nexus_i2s_nvfp4_gemm_calls_total", "counter", "Total native I2_S and NVFP4 GEMM calls."),
    ("fp8_block_gemm_calls", "nexus_fp8_block_gemm_calls_total", "counter", "Total block-scaled FP8_E4M3 GEMM calls."),
)
_ALWAYS_EXPORT_V56_TELEMETRY_KEYS: frozenset[str] = frozenset(
    {
        "dual_bus_split_calls",
        "dual_bus_cpu_bytes",
        "batched_gpu_argmax_waves",
        "pcie_logits_bytes_saved",
        "pcie_pingpong_prevented",
        "dual_bus_ffn_split_calls",
        "dual_bus_argmax_pcie_saved_bytes",
        "gpu_mtp_calls",
        "kquant_soa_tensors_uploaded",
        "mtp_chain_proposals",
        "mtp_chain_accepted",
        "kv_vram_saved_bytes",
        "moe_dual_bus_parallel_calls",
        "kv_stream_prefetch_pages",
        "mla_kv_bytes_saved_vs_fp32",
        "engram_direct_io_lookups",
        "engram_ram_saved_bytes_v59",
        "expert_profile_prewarmed_slots",
        "companion_draft_proposals",
        "companion_draft_accepted",
        "q8k_prefill_calls",
        "mxfp4_gemm_calls",
        "deltanet_wy_calls",
        "tree_spec_waves",
        "tree_spec_accepted_tokens",
        "lora_apply_calls",
        "prefix_checkpoints_saved",
        "prefix_checkpoints_resumed",
        "batch_step_calls",
        "batch_step_tokens",
        "batch_weight_reads_saved",
        "quest_pages_selected",
        "grammar_masked_steps",
        "grammar_masked_tokens_total",
        "eagle_draft_proposed",
        "eagle_draft_accepted",
        "i2s_nvfp4_gemm_calls",
        "fp8_block_gemm_calls",
    }
)
_NATIVE_STREAM_SUBDICTS: tuple[str, ...] = (
    "gpu_stats_v10",
    "gpu_stats_v9",
    "gpu_stats_v8",
    "gpu_stats_v7",
    "gpu_stats_v6",
    "gpu_stats_v5",
    "gpu_stats_v4",
    "gpu_stats_v3",
    "gpu_stats_v2",
    "gpu_stats",
    "gpu",
    "resident_graph",
    "spec_runner",
    "native_streaming",
    "kv_stats",
    "kv",
    "prefix_cache",
    "prefix_vault",
    "state_cache",
)

_V54_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "gpu_resident_graph_calls": ("gpu_resident_graph_calls", "gpu_resident_graph_calls_total", "resident_graph_calls", "graph_calls"),
    "gpu_resident_syncs_saved": ("gpu_resident_syncs_saved", "gpu_resident_syncs_saved_total", "resident_syncs_saved", "syncs_saved"),
    "mmap_sliding_unmaps": ("mmap_sliding_unmaps", "mmap_sliding_unmaps_total", "sliding_unmaps"),
    "spec_pair_accepted": ("spec_pair_accepted", "spec_pair_accepted_total", "accepted"),
}

_DEFAULT_MODEL_FAMILIES: tuple[str, ...] = (
    "causal_hybrid_llm",
    "vision_language",
    "embedding_reranker",
    "diffusion_image_video",
    "audio_speech",
    "generic_tensor_graph",
)

_MULTIMODAL_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "image_url",
        "input_image",
        "image",
        "video_url",
        "input_video",
        "video",
        "input_audio",
        "audio",
    }
)


def _cancel_backend_safely(backend: Any) -> bool:
    """Trigger lock-free cancellation on backend and/or underlying native runtime."""
    called = False
    if backend is None:
        return False
    ca = getattr(backend, "cancel_active", None)
    if callable(ca):
        try:
            ca()
            called = True
        except Exception:
            pass
    sc = getattr(backend, "set_cancel", None)
    if callable(sc):
        try:
            sc(1)
            called = True
        except Exception:
            pass
    rt = getattr(backend, "_rt", None)
    if rt is not None:
        rt_sc = getattr(rt, "set_cancel", None)
        if callable(rt_sc):
            try:
                rt_sc(True)
                called = True
            except Exception:
                pass
    return called


async def watch_client_disconnect(
    request: Any,
    backend: Any,
    cancel_ev: threading.Event,
    *,
    stop_event: asyncio.Event | None = None,
    counters: dict[str, int] | None = None,
    interval_s: float = 0.10,
) -> bool:
    """Sub-250ms background watcher calling backend cancel immediately on client disconnect."""
    poll_s = max(0.01, min(0.20, float(interval_s)))
    while True:
        if stop_event is not None and stop_event.is_set():
            return False
        if cancel_ev.is_set():
            return True
        is_disc = getattr(request, "is_disconnected", None)
        if callable(is_disc):
            try:
                if await is_disc():
                    cancel_ev.set()
                    _cancel_backend_safely(backend)
                    if counters is not None:
                        counters["disconnect_cancels_total"] = int(counters.get("disconnect_cancels_total", 0)) + 1
                    return True
            except Exception:
                pass
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=poll_s)
                return False
            except asyncio.TimeoutError:
                continue
        else:
            await asyncio.sleep(poll_s)


def _is_data_uri(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.lstrip()
    return s.startswith("data:") and (";" in s[:96] or "," in s[:96])


def _messages_have_multimodal_content(messages: Sequence[Mapping[str, Any]]) -> bool:
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            ptype = str(part.get("type", "")).strip().lower()
            if ptype in _MULTIMODAL_BLOCK_TYPES:
                return True
            for k in ("url", "data", "text", "image", "video", "audio"):
                if _is_data_uri(part.get(k)):
                    return True
            for sub_k in ("image_url", "video_url", "input_audio", "image", "video", "audio"):
                sub = part.get(sub_k)
                if isinstance(sub, Mapping):
                    if _is_data_uri(sub.get("url")) or _is_data_uri(sub.get("data")):
                        return True
    return False


def _f32_round(val: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _sha256_expand_f32(seed_bytes: bytes, dim: int) -> list[float]:
    raw = bytearray()
    ctr = 0
    while len(raw) < dim:
        raw.extend(hashlib.sha256(seed_bytes + ctr.to_bytes(4, "little")).digest())
        ctr += 1
    return [(float(raw[i]) - 127.5) / 127.5 for i in range(dim)]


def _hash_embed_texts(texts: Sequence[str], *, dim: int = 64, normalize: bool = True) -> list[list[float]]:
    out: list[list[float]] = []
    for text in texts:
        s = str(text)
        raw_utf8 = s.encode("utf-8", errors="replace")
        tokens = re.findall(r"\w+", s.lower())
        if tokens:
            acc = [0.0] * dim
            counts: dict[str, int] = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            for tok, cnt in counts.items():
                w = math.sqrt(float(cnt))
                basis = _sha256_expand_f32(b"tok:" + tok.encode("utf-8", errors="replace"), dim)
                for i in range(dim):
                    acc[i] += w * basis[i]
            norm_sq = sum(v * v for v in acc)
            if norm_sq <= 1e-18:
                acc = _sha256_expand_f32(b"txt:" + raw_utf8, dim)
        else:
            acc = _sha256_expand_f32(b"txt:" + raw_utf8, dim)
        if normalize:
            norm = math.sqrt(sum(v * v for v in acc))
            if norm > 1e-12:
                acc = [v / norm for v in acc]
        out.append([_f32_round(v) for v in acc])
    return out


def _coerce_embedding_rows(raw: Any, expected_count: int) -> list[list[float]]:
    if isinstance(raw, Mapping):
        if "embeddings" in raw:
            raw = raw["embeddings"]
        elif "data" in raw and isinstance(raw["data"], list):
            rows_from_data: list[list[float]] = []
            for item in raw["data"]:
                if isinstance(item, Mapping) and "embedding" in item:
                    emb = item["embedding"]
                    rows_from_data.append([_f32_round(float(x)) for x in (emb.tolist() if hasattr(emb, "tolist") else emb)])
            if rows_from_data:
                return rows_from_data
    if hasattr(raw, "tolist") and callable(raw.tolist):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Unsupported embeddings return type: {type(raw).__name__}")
    if expected_count == 1 and raw and isinstance(raw[0], (int, float)):
        return [[_f32_round(float(x)) for x in raw]]
    rows: list[list[float]] = []
    for row in raw:
        if hasattr(row, "tolist") and callable(row.tolist):
            row = row.tolist()
        rows.append([_f32_round(float(x)) for x in row])
    return rows


def _encode_vec_base64_f32(vec: Sequence[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))).decode("ascii")


def _cosine_sim_f32(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n <= 0:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(n):
        va = float(a[i])
        vb = float(b[i])
        dot += va * vb
        na += va * va
        nb += vb * vb
    denom = math.sqrt(na) * math.sqrt(nb)
    return float(dot / denom) if denom > 1e-12 else 0.0


def _serialize_bounded_value(val: Any, max_chars: int) -> tuple[Any, bool]:
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw_b = bytes(val)
        b64 = base64.b64encode(raw_b).decode("ascii")
        if len(b64) > max_chars:
            return {"encoding": "base64", "raw_bytes": len(raw_b), "data": b64[:max_chars]}, True
        return {"encoding": "base64", "raw_bytes": len(raw_b), "data": b64}, False
    if hasattr(val, "tolist") and callable(val.tolist):
        shape = [int(s) for s in getattr(val, "shape", ())]
        dtype_s = str(getattr(val, "dtype", ""))
        flat_list = val.tolist()
        txt = json.dumps(flat_list, separators=(",", ":"))
        if len(txt) <= max_chars:
            return {"shape": shape, "dtype": dtype_s, "data": flat_list}, False
        try:
            flat_1d = val.reshape(-1)
            est_item = max(4, len(txt) // max(1, int(flat_1d.size)))
            keep_n = max(1, min(int(flat_1d.size), max_chars // est_item))
            preview = [float(x) if isinstance(x, (float,)) or "float" in dtype_s else x for x in flat_1d[:keep_n].tolist()]
        except Exception:
            preview = []
        return {"shape": shape, "dtype": dtype_s, "data_preview": preview, "preview_count": len(preview)}, True
    txt = json.dumps(val, default=str, separators=(",", ":"))
    if len(txt) > max_chars:
        return txt[:max_chars], True
    return val, False

_DEFAULT_PREFIX_VAULT_STATS: dict[str, Any] = {
    "tier0_live_hits": 0,
    "tier0_rewind_hits": 0,
    "tier1_ram_hits": 0,
    "tier2_disk_hits": 0,
    "tokens_skipped_total": 0,
    "docs_indexed": 0,
    "chunks_indexed": 0,
    "restore_ms_avg": 0.0,
}


def _extract_prefix_vault_stats(bs: Mapping[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = dict(_DEFAULT_PREFIX_VAULT_STATS)
    if not isinstance(bs, Mapping):
        return out
    sub = bs.get("prefix_vault")
    if isinstance(sub, Mapping):
        out.update(dict(sub))
    return out


def _extract_native_stream_telemetry(bs: Mapping[str, Any] | None) -> dict[str, int]:
    if not isinstance(bs, Mapping):
        return {}
    found: dict[str, int] = {}
    for key, _prom_name, _prom_type, _prom_help in _NATIVE_STREAM_TELEMETRY_SPEC:
        val: Any = None
        if key in bs and bs[key] is not None:
            val = bs[key]
        else:
            for sub_k in _NATIVE_STREAM_SUBDICTS:
                sub = bs.get(sub_k)
                if isinstance(sub, Mapping) and key in sub and sub[key] is not None:
                    val = sub[key]
                    break
        if val is not None:
            try:
                found[key] = int(val)
            except (TypeError, ValueError):
                pass
    for canon_k, aliases in _V54_METRIC_ALIASES.items():
        if canon_k in found:
            continue
        val = None
        for ak in aliases:
            if ak in bs and bs[ak] is not None:
                val = bs[ak]
                break
        if val is None:
            for sub_k in _NATIVE_STREAM_SUBDICTS:
                sub = bs.get(sub_k)
                if not isinstance(sub, Mapping):
                    continue
                for ak in aliases:
                    if ak in sub and sub[ak] is not None:
                        val = sub[ak]
                        break
                if val is not None:
                    break
        if val is not None:
            try:
                found[canon_k] = int(val)
            except (TypeError, ValueError):
                pass
    return found


def _prom_escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _empty_device_caches() -> None:
    if _torch is None:
        return
    try:
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        mps_mod = getattr(_torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
            mps_be = getattr(_torch.backends, "mps", None)
            if mps_be is not None and mps_be.is_available():
                mps_mod.empty_cache()
    except Exception:
        pass
    try:
        xpu_mod = getattr(_torch, "xpu", None)
        if xpu_mod is not None and hasattr(xpu_mod, "is_available") and xpu_mod.is_available():
            xpu_mod.empty_cache()
    except Exception:
        pass


class ModelNotFoundError(KeyError):
    """Raised when an explicit model ID is not registered in NexusModelPool."""


class PoolExhaustedError(TimeoutError):
    """Raised when NexusModelPool cannot free capacity within wait_timeout_s."""


@dataclass
class ModelSpec:
    """Declarative specification for a model managed by `NexusModelPool`."""

    id: str
    modality: str = "llm"
    source: Any = None
    aliases: tuple[str, ...] = ()
    est_ram_bytes: int = 0
    est_vram_bytes: int = 0
    precision: str = "auto"
    kv_mode: str = "fwht_q4"
    quality: str = "auto"
    pinned: bool = False
    max_concurrency: int = 4
    lazy_load: bool = True
    tier_hint: str = "auto"
    disk_context: Any = None
    ram_pages: int = 0
    weight_group: str | None = None
    shared_key: str | None = None
    continuous_batching: bool = False
    max_batch_tokens: int = 512
    kv_total_blocks: int = 0
    kv_block_size: int = 64

    def __post_init__(self) -> None:
        self.id = str(self.id).strip()
        self.modality = str(self.modality or "llm").strip().lower()
        if isinstance(self.aliases, list):
            self.aliases = tuple(str(a).strip() for a in self.aliases if str(a).strip())
        self.max_concurrency = max(1, int(self.max_concurrency))
        self.est_ram_bytes = max(0, int(self.est_ram_bytes))
        self.est_vram_bytes = max(0, int(self.est_vram_bytes))
        self.continuous_batching = bool(self.continuous_batching)
        self.max_batch_tokens = max(1, int(self.max_batch_tokens))
        self.kv_total_blocks = max(0, int(self.kv_total_blocks))
        self.kv_block_size = max(1, int(self.kv_block_size))
        if self.weight_group is not None:
            self.weight_group = str(self.weight_group).strip() or None
        if self.shared_key is not None:
            self.shared_key = str(self.shared_key).strip() or None


# ---------------------------------------------------------------------------
# Paged KV Block Pool & Continuous-Batching Scheduler (opt-in per ModelSpec)
# ---------------------------------------------------------------------------
class PagedKvBlockPool:
    """Reference-counted CoW paged KV block allocator with exact block-hash prefix caching."""

    def __init__(self, total_blocks: int, block_size: int = 64) -> None:
        self.total_blocks = max(1, int(total_blocks))
        self.block_size = max(1, int(block_size))
        self._lock = threading.Lock()
        self.block_refs: dict[int, int] = {i: 0 for i in range(self.total_blocks)}
        self._free: deque[int] = deque(range(self.total_blocks))
        self.prefix_index: dict[tuple[int, tuple[int, ...]], int] = {}
        self._block_to_prefix: dict[int, tuple[int, tuple[int, ...]]] = {}
        self._prefix_children: dict[int, set[int]] = {}
        self._prefix_lru: deque[int] = deque()
        self.prefix_hits: int = 0
        self.prefix_lookups: int = 0

    def _touch_prefix_lru_locked(self, bid: int) -> None:
        try:
            self._prefix_lru.remove(bid)
        except ValueError:
            pass
        self._prefix_lru.append(bid)

    def _evict_prefix_entry_locked(self, bid: int) -> None:
        stack = [bid]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            children = self._prefix_children.pop(cur, None)
            if children:
                stack.extend(children)
            pk = self._block_to_prefix.pop(cur, None)
            if pk is not None:
                if self.prefix_index.get(pk) == cur:
                    self.prefix_index.pop(pk, None)
                parent_id = pk[0]
                if parent_id >= 0:
                    ps = self._prefix_children.get(parent_id)
                    if ps is not None:
                        ps.discard(cur)
                        if not ps:
                            self._prefix_children.pop(parent_id, None)
            try:
                self._prefix_lru.remove(cur)
            except ValueError:
                pass

    def _pop_free_block_locked(self) -> int | None:
        if not self._free:
            return None
        # Recycle unreferenced non-prefix blocks before evicting hot prefix blocks.
        for cand in self._free:
            if cand not in self._block_to_prefix:
                self._free.remove(cand)
                return cand
        for lru_bid in list(self._prefix_lru):
            if self.block_refs.get(lru_bid, 0) == 0 and lru_bid in self._free:
                self._free.remove(lru_bid)
                return lru_bid
        return self._free.popleft()

    def alloc_block(self, prefix_key: tuple[int, tuple[int, ...]] | None = None) -> int | None:
        with self._lock:
            if prefix_key is not None:
                self.prefix_lookups += 1
                hit = self.prefix_index.get(prefix_key)
                if hit is not None:
                    self.prefix_hits += 1
                    if self.block_refs[hit] == 0:
                        try:
                            self._free.remove(hit)
                        except ValueError:
                            pass
                    self.block_refs[hit] += 1
                    self._touch_prefix_lru_locked(hit)
                    return hit
            bid = self._pop_free_block_locked()
            if bid is None:
                return None
            self._evict_prefix_entry_locked(bid)
            self.block_refs[bid] = 1
            if prefix_key is not None:
                self.prefix_index[prefix_key] = bid
                self._block_to_prefix[bid] = prefix_key
                parent_id = prefix_key[0]
                if parent_id >= 0:
                    self._prefix_children.setdefault(parent_id, set()).add(bid)
                self._touch_prefix_lru_locked(bid)
            return bid

    def register_prefix(self, block_id: int, prefix_key: tuple[int, tuple[int, ...]]) -> None:
        with self._lock:
            if block_id < 0 or block_id >= self.total_blocks:
                return
            self._evict_prefix_entry_locked(block_id)
            self.prefix_index[prefix_key] = block_id
            self._block_to_prefix[block_id] = prefix_key
            parent_id = prefix_key[0]
            if parent_id >= 0:
                self._prefix_children.setdefault(parent_id, set()).add(block_id)
            self._touch_prefix_lru_locked(block_id)

    def retain_prefix(self, token_ids: Sequence[int]) -> tuple[list[int], int]:
        """Match and retain the longest full-block prefix chain in `prefix_index`."""
        bs = self.block_size
        n_full = len(token_ids) // bs
        matched: list[int] = []
        if n_full <= 0:
            return matched, 0
        parent_id = -1
        with self._lock:
            for bi in range(n_full):
                chunk = tuple(int(t) for t in token_ids[bi * bs : (bi + 1) * bs])
                pk = (parent_id, chunk)
                self.prefix_lookups += 1
                bid = self.prefix_index.get(pk)
                if bid is None:
                    break
                self.prefix_hits += 1
                if self.block_refs[bid] == 0:
                    try:
                        self._free.remove(bid)
                    except ValueError:
                        pass
                self.block_refs[bid] += 1
                self._touch_prefix_lru_locked(bid)
                matched.append(bid)
                parent_id = bid
        return matched, len(matched) * bs

    def fork_block(self, block_id: int) -> int:
        with self._lock:
            if block_id < 0 or block_id >= self.total_blocks:
                raise IndexError(f"Invalid block_id {block_id}")
            self.block_refs[block_id] += 1
            return block_id

    def copy_on_write(self, block_id: int) -> int | None:
        with self._lock:
            if self.block_refs.get(block_id, 0) <= 1:
                return block_id
            new_id = self._pop_free_block_locked()
            if new_id is None:
                return None
            self._evict_prefix_entry_locked(new_id)
            self.block_refs[block_id] -= 1
            self.block_refs[new_id] = 1
            return new_id

    def free_block(self, block_id: int) -> None:
        with self._lock:
            refs = self.block_refs.get(block_id, 0)
            if refs <= 0:
                return
            refs -= 1
            self.block_refs[block_id] = refs
            if refs == 0:
                self._free.append(block_id)

    def free_seq_blocks(self, block_ids: Sequence[int]) -> None:
        for bid in block_ids:
            self.free_block(bid)

    def num_used(self) -> int:
        with self._lock:
            return self.total_blocks - len(self._free)

    def num_free(self) -> int:
        with self._lock:
            return len(self._free)

    def pressure(self) -> float:
        with self._lock:
            used = self.total_blocks - len(self._free)
            return float(used) / float(max(1, self.total_blocks))

    def prefix_hit_ratio(self) -> float:
        with self._lock:
            if self.prefix_lookups <= 0:
                return 0.0
            return float(self.prefix_hits) / float(self.prefix_lookups)


@dataclass
class SeqState:
    """Per-request sequence state tracked by `PagedContinuousBatchScheduler`."""

    seq_id: str
    messages: list[dict[str, Any]]
    options: dict[str, Any]
    prompt_ids: list[int] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    prefilled_tokens: int = 0
    emitted_count: int = 0
    max_new_tokens: int = 256
    status: str = "waiting"  # waiting | running | preempted | finished | cancelled
    event_queue: asyncio.Queue[Any] | None = None
    loop: asyncio.AbstractEventLoop | None = None
    slots_sem: threading.Semaphore = field(default_factory=lambda: threading.Semaphore(32))
    cancel_event: threading.Event = field(default_factory=threading.Event)
    stream_iter: Any = None
    created_ns: int = field(default_factory=time.monotonic_ns)


class PagedContinuousBatchScheduler:
    """Dedicated single-thread paged continuous-batching scheduler with chunked prefill & preemption."""

    def __init__(
        self,
        handle: Any,
        *,
        max_batch_tokens: int = 512,
        kv_total_blocks: int = 0,
        kv_block_size: int = 64,
        watermark_preempt: float = 0.90,
        max_running_seqs: int = 64,
    ) -> None:
        self.handle = handle
        self.max_batch_tokens = max(1, int(max_batch_tokens))
        self.kv_block_size = max(1, int(kv_block_size))
        eff_blocks = int(kv_total_blocks) if int(kv_total_blocks) > 0 else max(16, (self.max_batch_tokens * 4) // self.kv_block_size)
        self.kv_pool = PagedKvBlockPool(eff_blocks, block_size=self.kv_block_size)
        self.watermark_preempt = max(0.1, min(1.0, float(watermark_preempt)))
        self.max_running_seqs = max(1, int(max_running_seqs))
        self._mu = threading.Lock()
        self._cv = threading.Condition(self._mu)
        self._waiting: deque[SeqState] = deque()
        self._running: list[SeqState] = []
        self._stopping = False
        self._preemptions_total: int = 0
        self._zombies_reaped_total: int = 0
        self._sentinel = object()
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="nexus-paged-sched",
        )
        self._thread.start()

    def _prompt_pseudo_ids(self, messages: list[dict[str, Any]]) -> list[int]:
        text = _format_messages_prompt(messages)
        if not text:
            return [0]
        enc_fn = getattr(self.handle, "encode", None) if self.handle is not None else None
        if callable(enc_fn):
            try:
                toks = enc_fn(text)
                if toks:
                    return [int(t) for t in toks]
            except Exception:
                pass
        import hashlib

        return [
            int.from_bytes(hashlib.blake2b(tok.encode("utf-8", errors="replace"), digest_size=8).digest(), "little")
            for tok in text.split()
        ] or [0]

    def _emit_bounded(self, seq: SeqState, val: Any, *, is_control: bool = False) -> bool:
        loop = seq.loop
        q = seq.event_queue
        if loop is None or q is None:
            return False
        if not is_control:
            while not seq.cancel_event.is_set():
                if seq.slots_sem.acquire(timeout=0.05):
                    break
            else:
                return False
        try:
            loop.call_soon_threadsafe(q.put_nowait, val)
            return True
        except RuntimeError:
            return False

    def _finish_seq(self, seq: SeqState, *, exc: BaseException | None = None) -> None:
        if seq.stream_iter is not None:
            close_fn = getattr(seq.stream_iter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            seq.stream_iter = None
        if seq.block_table:
            self.kv_pool.free_seq_blocks(seq.block_table)
            seq.block_table.clear()
        seq.status = "cancelled" if seq.cancel_event.is_set() else "finished"
        if exc is not None and not seq.cancel_event.is_set():
            self._emit_bounded(seq, exc, is_control=True)
        self._emit_bounded(seq, self._sentinel, is_control=True)

    def _ensure_blocks_for(self, seq: SeqState, target_tokens: int) -> bool:
        bs = self.kv_block_size
        need_blocks = (target_tokens + bs - 1) // bs
        while len(seq.block_table) < need_blocks:
            bi = len(seq.block_table)
            pk: tuple[int, tuple[int, ...]] | None = None
            if (bi + 1) * bs <= len(seq.prompt_ids):
                parent_id = seq.block_table[-1] if seq.block_table else -1
                chunk = tuple(seq.prompt_ids[bi * bs : (bi + 1) * bs])
                pk = (parent_id, chunk)
            bid = self.kv_pool.alloc_block(pk)
            if bid is None:
                return False
            seq.block_table.append(bid)
        return True

    def _preempt_one_locked(self, exclude: SeqState | None = None) -> SeqState | None:
        cands = [s for s in self._running if s is not exclude]
        if not cands:
            return None
        victim = max(cands, key=lambda s: s.created_ns)
        self._running.remove(victim)
        if victim.stream_iter is not None:
            close_fn = getattr(victim.stream_iter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            victim.stream_iter = None
        if victim.block_table:
            self.kv_pool.free_seq_blocks(victim.block_table)
            victim.block_table.clear()
        victim.prefilled_tokens = 0
        victim.emitted_count = max(victim.emitted_count, len(victim.generated_ids))
        victim.generated_ids.clear()
        victim.status = "preempted"
        self._waiting.appendleft(victim)
        self._preemptions_total += 1
        return victim

    def _open_seq_stream(self, seq: SeqState) -> Any:
        be = self.handle
        if be is not None and hasattr(be, "generate_stream"):
            fn = be.generate_stream
            if _stream_fn_wants_prompt(fn):
                s_arg: Any = _format_messages_prompt(seq.messages)
                s_opts = dict(seq.options)
                try:
                    sig_p = inspect.signature(fn).parameters
                except (TypeError, ValueError):
                    sig_p = {}
                if "max_new_tokens" in sig_p and "max_tokens" not in sig_p and "max_tokens" in s_opts:
                    s_opts["max_new_tokens"] = s_opts.pop("max_tokens")
                if isinstance(s_opts.get("stop"), str):
                    s_opts["stop"] = [s_opts["stop"]]
                s_opts = {k: v for k, v in s_opts.items() if v is not None}
            else:
                s_arg = seq.messages
                s_opts = seq.options
            kw = _filter_kwargs(fn, s_opts)
            obj = fn(s_arg, **kw)
            return iter(obj)
        # Fallback for non-streaming backends
        if be is not None and hasattr(be, "generate_chat"):
            res = be.generate_chat(seq.messages, **_filter_kwargs(be.generate_chat, seq.options))
        elif be is not None and hasattr(be, "generate"):
            res = be.generate(_format_messages_prompt(seq.messages), **_filter_kwargs(be.generate, seq.options))
        elif callable(be):
            res = be(seq.messages, **_filter_kwargs(be, seq.options))
        else:
            res = {"text": ""}
        ext = _extract_result(res)
        events: list[dict[str, Any]] = []
        txt = ext["text"]
        if txt:
            for i in range(0, len(txt), 16):
                events.append({"token": txt[i : i + 16]})
        if ext["tool_calls"]:
            events.append({"tool_calls": ext["tool_calls"]})
        return iter(events)

    def _run_loop(self) -> None:
        has_step_batch = callable(getattr(self.handle, "step_batch", None))
        while True:
            batch: list[SeqState] = []
            with self._cv:
                while not self._stopping and not self._running and not self._waiting:
                    self._cv.wait(timeout=0.1)
                if self._stopping and not self._running and not self._waiting:
                    return

                # Drop cancelled waiting requests promptly
                kept_wait: deque[SeqState] = deque()
                while self._waiting:
                    cand = self._waiting.popleft()
                    if cand.cancel_event.is_set():
                        self._zombies_reaped_total += 1
                        self._finish_seq(cand)
                    else:
                        kept_wait.append(cand)
                self._waiting = kept_wait

                # Admit waiting requests while under KV watermark and concurrency limit
                oversized_fail: list[tuple[SeqState, ValueError]] = []
                while self._waiting and len(self._running) < self.max_running_seqs:
                    if self.kv_pool.pressure() >= self.watermark_preempt and self._running:
                        break
                    nxt = self._waiting[0]
                    need_total_blocks = (max(1, len(nxt.prompt_ids)) + self.kv_block_size - 1) // self.kv_block_size
                    if need_total_blocks > self.kv_pool.total_blocks:
                        self._waiting.popleft()
                        oversized_fail.append(
                            (
                                nxt,
                                ValueError(
                                    f"Prompt requires {need_total_blocks} KV blocks, exceeding pool capacity {self.kv_pool.total_blocks}"
                                ),
                            )
                        )
                        continue
                    if not nxt.block_table:
                        matched, n_tok = self.kv_pool.retain_prefix(nxt.prompt_ids)
                        if matched:
                            nxt.block_table.extend(matched)
                            nxt.prefilled_tokens = max(nxt.prefilled_tokens, n_tok)
                    init_target = max(1, min(len(nxt.prompt_ids), nxt.prefilled_tokens + 1))
                    if not self._ensure_blocks_for(nxt, init_target):
                        break
                    self._waiting.popleft()
                    nxt.status = "running"
                    self._running.append(nxt)
                for os_seq, os_exc in oversized_fail:
                    self._finish_seq(os_seq, exc=os_exc)

                # Chunked prefill + decode budget allocation
                budget = self.max_batch_tokens
                batch_cost: dict[int, int] = {}
                still_running: list[SeqState] = []
                for seq in self._running:
                    if seq.cancel_event.is_set():
                        self._zombies_reaped_total += 1
                        self._finish_seq(seq)
                        continue
                    if budget <= 0:
                        still_running.append(seq)
                        continue
                    if seq.prefilled_tokens < len(seq.prompt_ids):
                        rem_p = len(seq.prompt_ids) - seq.prefilled_tokens
                        take = min(rem_p, budget)
                        new_pos = seq.prefilled_tokens + take
                        if not self._ensure_blocks_for(seq, new_pos):
                            need_blocks = (new_pos + self.kv_block_size - 1) // self.kv_block_size
                            if len(self._running) <= 1 and need_blocks > self.kv_pool.total_blocks:
                                self._finish_seq(
                                    seq,
                                    exc=ValueError(
                                        f"Prompt requires {need_blocks} KV blocks, exceeding pool capacity {self.kv_pool.total_blocks}"
                                    ),
                                )
                                continue
                            if self.kv_pool.pressure() >= self.watermark_preempt:
                                victim = self._preempt_one_locked(exclude=seq)
                                if victim is not None:
                                    if victim in still_running:
                                        still_running.remove(victim)
                                    if victim in batch:
                                        batch.remove(victim)
                                        budget += batch_cost.pop(id(victim), 0)
                            still_running.append(seq)
                            continue
                        seq.prefilled_tokens = new_pos
                        budget -= take
                        batch_cost[id(seq)] = take
                    else:
                        target_pos = len(seq.prompt_ids) + len(seq.generated_ids) + 1
                        if not self._ensure_blocks_for(seq, target_pos):
                            need_blocks = (target_pos + self.kv_block_size - 1) // self.kv_block_size
                            if len(self._running) <= 1 and need_blocks > self.kv_pool.total_blocks:
                                self._finish_seq(
                                    seq,
                                    exc=ValueError(
                                        f"Sequence requires {need_blocks} KV blocks, exceeding pool capacity {self.kv_pool.total_blocks}"
                                    ),
                                )
                                continue
                            if self.kv_pool.pressure() >= self.watermark_preempt:
                                victim = self._preempt_one_locked(exclude=seq)
                                if victim is not None:
                                    if victim in still_running:
                                        still_running.remove(victim)
                                    if victim in batch:
                                        batch.remove(victim)
                                        budget += batch_cost.pop(id(victim), 0)
                            still_running.append(seq)
                            continue
                        budget -= 1
                        batch_cost[id(seq)] = 1
                    still_running.append(seq)
                    batch.append(seq)
                self._running = still_running

            if not batch:
                if not self._running and not self._waiting:
                    continue
                time.sleep(0.001)
                continue

            if has_step_batch:
                try:
                    outs = self.handle.step_batch(batch)
                except Exception as exc:
                    with self._cv:
                        for s in batch:
                            if s in self._running:
                                self._running.remove(s)
                            self._finish_seq(s, exc=exc)
                    continue
                done_seqs: list[SeqState] = []
                for s, ev in zip(batch, outs or ()):
                    if s.cancel_event.is_set():
                        done_seqs.append(s)
                        continue
                    if ev is None:
                        done_seqs.append(s)
                        continue
                    ev_d = _coerce_stream_event(ev)
                    if ev_d.get("token_id") is not None:
                        s.generated_ids.append(int(ev_d["token_id"]))
                    if s.emitted_count > 0:
                        s.emitted_count -= 1
                    else:
                        self._emit_bounded(s, ev_d)
                    if ev_d.get("finish_reason") or (len(s.generated_ids) >= s.max_new_tokens and s.emitted_count == 0):
                        done_seqs.append(s)
                if done_seqs:
                    with self._cv:
                        for s in done_seqs:
                            if s in self._running:
                                self._running.remove(s)
                            self._finish_seq(s)
                continue

            # Clean streaming fallback: pull one event per scheduled sequence per tick.
            done_seqs = []
            for s in batch:
                if s.cancel_event.is_set():
                    done_seqs.append(s)
                    continue
                try:
                    if s.stream_iter is None:
                        s.stream_iter = self._open_seq_stream(s)
                    item = next(s.stream_iter)
                except StopIteration:
                    done_seqs.append(s)
                    continue
                except Exception as exc:
                    with self._cv:
                        if s in self._running:
                            self._running.remove(s)
                    self._finish_seq(s, exc=exc)
                    continue
                ev_d = _coerce_stream_event(item)
                if ev_d.get("token_id") is not None:
                    s.generated_ids.append(int(ev_d["token_id"]))
                if s.emitted_count > 0:
                    s.emitted_count -= 1
                    continue
                if not self._emit_bounded(s, ev_d):
                    done_seqs.append(s)
            if done_seqs:
                with self._cv:
                    for s in done_seqs:
                        if s in self._running:
                            self._running.remove(s)
                        self._finish_seq(s)

    async def stream(self, messages: list[dict[str, Any]], *, options: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Any] = asyncio.Queue()
        seq = SeqState(
            seq_id=f"seq-{uuid.uuid4().hex[:10]}",
            messages=messages,
            options=dict(options),
            prompt_ids=self._prompt_pseudo_ids(messages),
            max_new_tokens=max(1, int(options.get("max_tokens", options.get("max_new_tokens", 256)))),
            event_queue=q,
            loop=loop,
        )
        with self._cv:
            if self._stopping:
                raise RuntimeError("PagedContinuousBatchScheduler is stopping")
            self._waiting.append(seq)
            self._cv.notify()
        try:
            while True:
                item = await q.get()
                if item is self._sentinel:
                    break
                seq.slots_sem.release()
                if isinstance(item, BaseException):
                    raise item
                yield _coerce_stream_event(item)
        finally:
            seq.cancel_event.set()
            seq.slots_sem.release()
            with self._cv:
                self._cv.notify()

    def stats(self) -> dict[str, Any]:
        with self._cv:
            running = len(self._running)
            waiting = len(self._waiting)
            preempt = self._preemptions_total
            zombies = self._zombies_reaped_total
        return {
            "running_seqs": running,
            "waiting_seqs": waiting,
            "is_processing": (running > 0 or waiting > 0),
            "kv_util": round(self.kv_pool.pressure(), 6),
            "prefix_hit_ratio": round(self.kv_pool.prefix_hit_ratio(), 6),
            "preemptions_total": preempt,
            "zombies_reaped_total": zombies,
            "kv_used_blocks": self.kv_pool.num_used(),
            "kv_total_blocks": self.kv_pool.total_blocks,
        }

    def close(self) -> None:
        with self._cv:
            self._stopping = True
            for s in list(self._waiting) + list(self._running):
                s.cancel_event.set()
                s.slots_sem.release()
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


@dataclass
class ModelSlot:
    """Live state, locks, and telemetry for one pooled model."""

    spec: ModelSpec
    handle: Any = None
    state: str = "unloaded"  # unloaded | loading | loaded | evicting
    loaded_at: float = 0.0
    last_used_ns: int = 0
    active_refs: int = 0
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "chat_requests": 0,
            "messages_requests": 0,
            "image_requests": 0,
            "audio_requests": 0,
            "onnx_requests": 0,
            "tokens_generated_total": 0,
            "degeneration_events_total": 0,
        }
    )
    ttft_s: deque[float] = field(default_factory=lambda: deque(maxlen=512))
    itl_s: deque[float] = field(default_factory=lambda: deque(maxlen=2048))
    fidelity_certificate: dict[str, Any] | None = None
    kv_disk_stats: dict[str, Any] | None = None
    backend_degen_events_total: int = 0
    evictions_total: int = 0
    access_count: int = 0
    load_seconds: float = 0.0
    scheduler: PagedContinuousBatchScheduler | None = field(default=None, repr=False)
    _loop_id: int = 0
    _load_lock: asyncio.Lock | None = field(default=None, repr=False)
    _exec_sem: asyncio.Semaphore | None = field(default=None, repr=False)

    def _ensure_sync_primitives(self) -> tuple[asyncio.Lock, asyncio.Semaphore]:
        lid = id(asyncio.get_running_loop())
        if self._loop_id != lid or self._load_lock is None or self._exec_sem is None:
            self._loop_id = lid
            self._load_lock = asyncio.Lock()
            self._exec_sem = asyncio.Semaphore(self.spec.max_concurrency)
        return self._load_lock, self._exec_sem


@dataclass
class ModelLease:
    slot: ModelSlot
    handle: Any


class OnnxSessionWrapper:
    """Lazy onnxruntime wrapper exposing .infer()/.run()/.close()/.stats() for ModelPool."""

    def __init__(self, model_path: str | os.PathLike[str], *, providers: Sequence[str] | None = None) -> None:
        import numpy as _np
        import onnxruntime as _ort  # type: ignore[import-not-found]

        self._np = _np
        self.model_path = str(model_path)
        avail = list(_ort.get_available_providers()) if hasattr(_ort, "get_available_providers") else ["CPUExecutionProvider"]
        use_providers = [p for p in (providers or avail) if p in avail] or ["CPUExecutionProvider"]
        self.providers = use_providers
        self._session = _ort.InferenceSession(self.model_path, providers=use_providers)
        self._input_meta = {inp.name: inp for inp in self._session.get_inputs()}
        self._calls = 0

    def _coerce_input(self, name: str, val: Any) -> Any:
        np = self._np
        if isinstance(val, np.ndarray):
            return val
        meta = self._input_meta.get(name)
        type_str = str(getattr(meta, "type", ""))
        if "int64" in type_str:
            return np.asarray(val, dtype=np.int64)
        if "int32" in type_str:
            return np.asarray(val, dtype=np.int32)
        if "float16" in type_str:
            return np.asarray(val, dtype=np.float16)
        if "bool" in type_str:
            return np.asarray(val, dtype=np.bool_)
        return np.asarray(val, dtype=np.float32)

    def infer(
        self,
        inputs: dict[str, Any],
        *,
        output_names: Sequence[str] | None = None,
        providers: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        del providers
        feed = {str(k): self._coerce_input(str(k), v) for k, v in inputs.items()}
        out_names = list(output_names) if output_names is not None else [o.name for o in self._session.get_outputs()]
        outs = self._session.run(out_names, feed)
        self._calls += 1
        return {n: v for n, v in zip(out_names, outs)}

    def run(self, output_names: Sequence[str] | None, inputs: dict[str, Any]) -> list[Any]:
        feed = {str(k): self._coerce_input(str(k), v) for k, v in inputs.items()}
        self._calls += 1
        return self._session.run(list(output_names) if output_names is not None else None, feed)

    def stats(self) -> dict[str, Any]:
        return {"model_path": self.model_path, "providers": list(self.providers), "calls": self._calls}

    def close(self) -> None:
        self._session = None


class DynamicBatcher:
    """Opt-in request coalescer (`max_batch_size=1` bypasses queuing with zero overhead)."""

    def __init__(
        self,
        batch_fn: Any,
        *,
        max_batch_size: int = 1,
        max_wait_ms: float = 5.0,
    ) -> None:
        self.batch_fn = batch_fn
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_s = max(0.0, float(max_wait_ms) / 1000.0)
        self._queue: deque[tuple[Any, asyncio.Future[Any]]] = deque()
        self._flush_task: asyncio.Task[None] | None = None

    async def _call_batch(self, items: list[Any]) -> list[Any]:
        if inspect.iscoroutinefunction(self.batch_fn):
            res = await self.batch_fn(items)
        else:
            res = await asyncio.to_thread(self.batch_fn, items)
        if inspect.isawaitable(res):
            res = await res
        return list(res)

    async def _drain_after_wait(self) -> None:
        try:
            if self.max_wait_s > 0.0 and len(self._queue) < self.max_batch_size:
                await asyncio.sleep(self.max_wait_s)
            while self._queue:
                batch: list[tuple[Any, asyncio.Future[Any]]] = []
                while self._queue and len(batch) < self.max_batch_size:
                    batch.append(self._queue.popleft())
                items = [x for x, _ in batch]
                try:
                    results = await self._call_batch(items)
                    if len(results) != len(batch):
                        raise RuntimeError(f"DynamicBatcher expected {len(batch)} results, got {len(results)}")
                    for (_, fut), val in zip(batch, results):
                        if not fut.done():
                            fut.set_result(val)
                except Exception as exc:
                    for _, fut in batch:
                        if not fut.done():
                            fut.set_exception(exc)
        finally:
            self._flush_task = None
            if self._queue:
                self._flush_task = asyncio.get_running_loop().create_task(self._drain_after_wait())

    async def submit(self, item: Any) -> Any:
        if self.max_batch_size <= 1:
            return (await self._call_batch([item]))[0]
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._queue.append((item, fut))
        if len(self._queue) >= self.max_batch_size:
            batch = [self._queue.popleft() for _ in range(self.max_batch_size)]
            try:
                results = await self._call_batch([x for x, _ in batch])
                if len(results) != len(batch):
                    raise RuntimeError(f"DynamicBatcher expected {len(batch)} results, got {len(results)}")
                for (_, f), val in zip(batch, results):
                    if not f.done():
                        f.set_result(val)
            except Exception as exc:
                for _, f in batch:
                    if not f.done():
                        f.set_exception(exc)
        elif self._flush_task is None or self._flush_task.done():
            self._flush_task = loop.create_task(self._drain_after_wait())
        return await fut


def _instantiate_model_spec(spec: ModelSpec) -> Any:
    """Materialize a backend handle from `ModelSpec.source` (path, callable, or live object)."""
    src = spec.source
    if src is None:
        return None
    if isinstance(src, (str, os.PathLike)):
        p = Path(src)
        if p.suffix.lower() == ".onnx":
            return OnnxSessionWrapper(p)
        if spec.modality in ("llm", "text") and p.suffix.lower() in (".gguf", ".safetensors"):
            from ..engine import NexusEngine

            return NexusEngine.from_path(
                p,
                precision=spec.precision,
                kv_mode=spec.kv_mode,
                quality=spec.quality,
                disk_context=spec.disk_context,
                ram_pages=spec.ram_pages,
            )
        from ..accelerate import accelerate

        return accelerate(
            p,
            mode=spec.modality if spec.modality not in ("llm", "text") else "auto",
            precision=spec.precision,
            kv_mode=spec.kv_mode,
            quality=spec.quality,
            disk_context=spec.disk_context,
            ram_pages=spec.ram_pages,
        )
    if callable(src) and not any(
        hasattr(src, attr) for attr in ("generate_chat", "generate_stream", "generate_images", "transcribe")
    ):
        sig = inspect.signature(src)
        if len(sig.parameters) == 0:
            return src()
    return src


def _extract_handle_telemetry(handle: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "spec_acceptance_ratio": 0.0,
        "kv_memory_bytes": 0,
        "nxar_vault_bytes": 0,
        "thrash_guard_state": "NORMAL",
        "fidelity_mode": "QUANTIZED_FAST",
        "fidelity_certificate": None,
        "kv_disk": None,
        "kv_crc32_failures_total": 0,
        "backend_degen_events": 0,
        "nan_inf_logits_total": 0,
    }
    if handle is None or not hasattr(handle, "stats") or not callable(handle.stats):
        return out
    try:
        bs = handle.stats()
    except Exception:
        return out
    if not isinstance(bs, dict):
        return out
    out["spec_acceptance_ratio"] = float(bs.get("spec_acceptance_ratio", bs.get("acceptance_rate", 0.0)))
    out["kv_memory_bytes"] = int(bs.get("kv_memory_bytes", 0))
    out["nxar_vault_bytes"] = int(bs.get("nxar_vault_bytes", 0))
    out["thrash_guard_state"] = str(bs.get("thrash_guard_state", "NORMAL"))
    fc = bs.get("fidelity_certificate")
    if isinstance(fc, dict):
        out["fidelity_certificate"] = fc
        out["fidelity_mode"] = str(fc.get("mode", "QUANTIZED_FAST"))
    elif "fidelity_mode" in bs:
        out["fidelity_mode"] = str(bs.get("fidelity_mode", "QUANTIZED_FAST"))
    kvd = bs.get("kv_disk")
    if isinstance(kvd, dict):
        out["kv_disk"] = kvd
        out["kv_crc32_failures_total"] = int(
            kvd.get("crc32_failures_total", kvd.get("kv_crc32_failures", 0))
        )
    else:
        out["kv_crc32_failures_total"] = int(
            bs.get("kv_crc32_failures_total", bs.get("kv_crc32_failures", 0))
        )
    dg = bs.get("degeneration_guard")
    if not isinstance(dg, dict):
        dg = bs.get("guard")
    if isinstance(dg, dict):
        out["backend_degen_events"] = int(dg.get("events_total", dg.get("degeneration_events", 0)))
        out["nan_inf_logits_total"] = int(dg.get("nan_inf_logits_total", dg.get("nan_inf_events", 0)))
    else:
        out["backend_degen_events"] = int(bs.get("degeneration_events_total", bs.get("degeneration_events", 0)))
        out["nan_inf_logits_total"] = int(bs.get("nan_inf_logits_total", bs.get("nan_inf_events", 0)))
    out.update(_extract_native_stream_telemetry(bs))
    return out


class NexusModelPool:
    """Bounded-memory multi-model pool with singleflight load, LRU eviction, and active-ref pinning."""

    def __init__(
        self,
        specs: Sequence[ModelSpec] = (),
        *,
        max_ram_bytes: int = 0,
        max_vram_bytes: int = 0,
        max_loaded: int = 0,
        default_model: str | None = None,
        eviction_policy: str = "lru",
        wait_timeout_s: float = 30.0,
    ) -> None:
        self.max_ram_bytes = max(0, int(max_ram_bytes))
        self.max_vram_bytes = max(0, int(max_vram_bytes))
        self.max_loaded = max(0, int(max_loaded))
        self.default_model = default_model
        self.eviction_policy = str(eviction_policy or "lru").strip().lower()
        self.wait_timeout_s = max(0.01, float(wait_timeout_s))
        self._slots: dict[str, ModelSlot] = {}
        self._aliases: dict[str, str] = {}
        self._loop_id: int = 0
        self._meta_lock: asyncio.Lock | None = None
        self._cond: asyncio.Condition | None = None
        self._rr_cursor: int = 0
        self._prefetch_tasks: dict[str, asyncio.Task[Any]] = {}

        for sp in specs:
            self.register(sp)

    def _ensure_cond(self) -> tuple[asyncio.Lock, asyncio.Condition]:
        lid = id(asyncio.get_running_loop())
        if self._loop_id != lid or self._meta_lock is None or self._cond is None:
            self._loop_id = lid
            self._meta_lock = asyncio.Lock()
            self._cond = asyncio.Condition(self._meta_lock)
        return self._meta_lock, self._cond

    def register(self, spec: ModelSpec) -> ModelSlot:
        slot = ModelSlot(spec=spec)
        self._slots[spec.id] = slot
        for alias in spec.aliases:
            self._aliases[alias] = spec.id
        if self.default_model is None:
            self.default_model = spec.id
        # If caller supplied a pre-instantiated live object (not path/factory), mark loaded when non-lazy.
        if (
            not spec.lazy_load
            and spec.source is not None
            and not isinstance(spec.source, (str, os.PathLike))
            and not (
                callable(spec.source)
                and not any(
                    hasattr(spec.source, attr)
                    for attr in ("generate_chat", "generate_stream", "generate_images", "transcribe")
                )
            )
        ):
            slot.handle = spec.source
            if slot.spec.continuous_batching and slot.spec.modality in ("llm", "text"):
                slot.scheduler = PagedContinuousBatchScheduler(
                    slot.handle,
                    max_batch_tokens=slot.spec.max_batch_tokens,
                    kv_total_blocks=slot.spec.kv_total_blocks,
                    kv_block_size=slot.spec.kv_block_size,
                    max_running_seqs=max(slot.spec.max_concurrency, 16),
                )
            slot.state = "loaded"
            slot.loaded_at = time.time()
            slot.last_used_ns = time.monotonic_ns()
        return slot

    def specs(self) -> list[ModelSpec]:
        return [s.spec for s in self._slots.values()]

    def slots(self) -> list[ModelSlot]:
        return list(self._slots.values())

    def resolve(self, req_model: str | None, modality: str = "llm") -> ModelSlot:
        mod = str(modality or "llm").strip().lower()
        if req_model:
            key = str(req_model).strip()
            if key in self._slots:
                return self._slots[key]
            aliased = self._aliases.get(key)
            if aliased is not None and aliased in self._slots:
                return self._slots[aliased]
            raise ModelNotFoundError(f"Model {key!r} is not registered in NexusModelPool")

        if self.default_model and self.default_model in self._slots:
            ds = self._slots[self.default_model]
            if ds.spec.modality == mod or mod == "llm":
                return ds
        for sl in self._slots.values():
            if sl.spec.modality == mod:
                return sl
        if self.default_model and self.default_model in self._slots:
            return self._slots[self.default_model]
        if self._slots:
            return next(iter(self._slots.values()))
        raise ModelNotFoundError(f"No models registered for modality {mod!r}")

    @staticmethod
    def _weight_group_key(slot: ModelSlot) -> str | None:
        return slot.spec.weight_group or slot.spec.shared_key

    def used_ram_bytes(self) -> int:
        total = 0
        shared_max: dict[str, int] = {}
        for s in self._slots.values():
            if s.state not in ("loaded", "loading", "evicting"):
                continue
            gk = self._weight_group_key(s)
            if gk is None:
                total += s.spec.est_ram_bytes
            else:
                prev = shared_max.get(gk, 0)
                if s.spec.est_ram_bytes > prev:
                    shared_max[gk] = s.spec.est_ram_bytes
        return total + sum(shared_max.values())

    def used_vram_bytes(self) -> int:
        total = 0
        shared_max: dict[str, int] = {}
        for s in self._slots.values():
            if s.state not in ("loaded", "loading", "evicting"):
                continue
            gk = self._weight_group_key(s)
            if gk is None:
                total += s.spec.est_vram_bytes
            else:
                prev = shared_max.get(gk, 0)
                if s.spec.est_vram_bytes > prev:
                    shared_max[gk] = s.spec.est_vram_bytes
        return total + sum(shared_max.values())

    def loaded_count(self) -> int:
        return sum(1 for s in self._slots.values() if s.state in ("loaded", "loading", "evicting"))

    def _fits_budget_for(self, target: ModelSlot) -> bool:
        target_gk = self._weight_group_key(target)
        other_unshared_ram = 0
        other_unshared_vram = 0
        shared_ram_max: dict[str, int] = {}
        shared_vram_max: dict[str, int] = {}
        other_cnt = 0
        for s in self._slots.values():
            if s is target or s.state not in ("loaded", "loading", "evicting"):
                continue
            other_cnt += 1
            gk = self._weight_group_key(s)
            if gk is None:
                other_unshared_ram += s.spec.est_ram_bytes
                other_unshared_vram += s.spec.est_vram_bytes
            else:
                if s.spec.est_ram_bytes > shared_ram_max.get(gk, 0):
                    shared_ram_max[gk] = s.spec.est_ram_bytes
                if s.spec.est_vram_bytes > shared_vram_max.get(gk, 0):
                    shared_vram_max[gk] = s.spec.est_vram_bytes
        if target_gk is None:
            proj_ram = other_unshared_ram + sum(shared_ram_max.values()) + target.spec.est_ram_bytes
            proj_vram = other_unshared_vram + sum(shared_vram_max.values()) + target.spec.est_vram_bytes
        else:
            shared_ram_max[target_gk] = max(shared_ram_max.get(target_gk, 0), target.spec.est_ram_bytes)
            shared_vram_max[target_gk] = max(shared_vram_max.get(target_gk, 0), target.spec.est_vram_bytes)
            proj_ram = other_unshared_ram + sum(shared_ram_max.values())
            proj_vram = other_unshared_vram + sum(shared_vram_max.values())
        if self.max_ram_bytes > 0 and proj_ram > self.max_ram_bytes:
            return False
        if self.max_vram_bytes > 0 and proj_vram > self.max_vram_bytes:
            return False
        if self.max_loaded > 0 and (other_cnt + 1) > self.max_loaded:
            return False
        return True

    def _pick_evict_victim_locked(self, exclude: ModelSlot) -> ModelSlot | None:
        cands = [
            s
            for s in self._slots.values()
            if s is not exclude and s.state == "loaded" and s.active_refs == 0 and not s.spec.pinned
        ]
        if not cands:
            return None
        pol = self.eviction_policy
        if pol == "lfu":
            return min(cands, key=lambda s: (s.access_count, s.last_used_ns))
        if pol == "cost_aware":
            def _cost_key(s: ModelSlot) -> tuple[int, float, int]:
                est_bytes = int(s.spec.est_ram_bytes + s.spec.est_vram_bytes)
                if est_bytes <= 0:
                    # Zero-byte models are treated as lowest-cost evictable entries instead of beating multi-GB models.
                    return (0, max(0.001, s.load_seconds) * float(1 + s.access_count), s.last_used_ns)
                return (
                    1,
                    (max(0.001, s.load_seconds) * float(1 + s.access_count)) / float(est_bytes),
                    s.last_used_ns,
                )

            return min(cands, key=_cost_key)
        return min(cands, key=lambda s: s.last_used_ns)

    async def _close_handle(self, handle: Any, scheduler: PagedContinuousBatchScheduler | None = None) -> None:
        if scheduler is not None:
            try:
                await asyncio.to_thread(scheduler.close)
            except Exception:
                pass
        if handle is None:
            return
        close_fn = getattr(handle, "close", None)
        if callable(close_fn):
            try:
                if inspect.iscoroutinefunction(close_fn):
                    await close_fn()
                else:
                    await asyncio.to_thread(close_fn)
            except Exception:
                pass
        _empty_device_caches()

    async def _ensure_loaded(self, slot: ModelSlot) -> Any:
        load_lock, _exec_sem = slot._ensure_sync_primitives()
        _, cond = self._ensure_cond()
        async with load_lock:
            if slot.state == "loaded":
                slot.last_used_ns = time.monotonic_ns()
                return slot.handle

            deadline = time.monotonic() + self.wait_timeout_s
            while True:
                victim: ModelSlot | None = None
                v_handle: Any = None
                v_sched: PagedContinuousBatchScheduler | None = None
                async with cond:
                    if self._fits_budget_for(slot):
                        slot.state = "loading"
                        break
                    victim = self._pick_evict_victim_locked(slot)
                    if victim is not None:
                        victim.state = "evicting"
                        v_handle = victim.handle
                        v_sched = victim.scheduler
                        victim.handle = None
                        victim.scheduler = None
                        victim.evictions_total += 1
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            raise PoolExhaustedError(
                                f"Model pool capacity exhausted waiting to load {slot.spec.id!r}"
                            )
                        try:
                            await asyncio.wait_for(cond.wait(), timeout=remaining)
                        except asyncio.TimeoutError as exc:
                            raise PoolExhaustedError(
                                f"Model pool capacity exhausted waiting to load {slot.spec.id!r}"
                            ) from exc
                        continue
                await self._close_handle(v_handle, v_sched)
                async with cond:
                    victim.state = "unloaded"
                    cond.notify_all()

            t0 = time.perf_counter()
            try:
                handle = await asyncio.to_thread(_instantiate_model_spec, slot.spec)
            except Exception:
                async with cond:
                    slot.state = "unloaded"
                    slot.handle = None
                    cond.notify_all()
                raise
            elapsed = max(0.0, time.perf_counter() - t0)
            tel = _extract_handle_telemetry(handle)
            async with cond:
                slot.handle = handle
                if slot.spec.continuous_batching and slot.spec.modality in ("llm", "text"):
                    slot.scheduler = PagedContinuousBatchScheduler(
                        handle,
                        max_batch_tokens=slot.spec.max_batch_tokens,
                        kv_total_blocks=slot.spec.kv_total_blocks,
                        kv_block_size=slot.spec.kv_block_size,
                        max_running_seqs=max(slot.spec.max_concurrency, 16),
                    )
                slot.state = "loaded"
                slot.loaded_at = time.time()
                slot.last_used_ns = time.monotonic_ns()
                slot.load_seconds = elapsed
                slot.fidelity_certificate = tel["fidelity_certificate"]
                slot.kv_disk_stats = tel["kv_disk"]
                cond.notify_all()
            return handle

    async def load_model(self, model_id: str) -> ModelSlot:
        slot = self.resolve(model_id)
        await self._ensure_loaded(slot)
        _, cond = self._ensure_cond()
        async with cond:
            slot.access_count += 1
            slot.last_used_ns = time.monotonic_ns()
        return slot

    def prefetch_model(self, model_id: str) -> dict[str, Any]:
        """Schedule non-blocking background warm-load for `model_id`."""
        slot = self.resolve(model_id)
        if slot.state == "loaded":
            return {"model": slot.spec.id, "status": "already_loaded"}
        existing = self._prefetch_tasks.get(slot.spec.id)
        if existing is not None and not existing.done():
            return {"model": slot.spec.id, "status": "prefetching"}
        task = asyncio.get_running_loop().create_task(self._ensure_loaded(slot))
        self._prefetch_tasks[slot.spec.id] = task

        def _cleanup(t: asyncio.Task[Any], mid: str = slot.spec.id) -> None:
            if self._prefetch_tasks.get(mid) is t:
                self._prefetch_tasks.pop(mid, None)
            try:
                t.exception()
            except Exception:
                pass

        task.add_done_callback(_cleanup)
        return {"model": slot.spec.id, "status": "scheduled"}

    async def unload_model(self, model_id: str, *, force: bool = False) -> bool:
        slot = self.resolve(model_id)
        _, cond = self._ensure_cond()
        handle_to_close: Any = None
        async with cond:
            if slot.state != "loaded":
                return False
            if slot.active_refs > 0 and not force:
                return False
            slot.state = "evicting"
            handle_to_close = slot.handle
            sched_to_close = slot.scheduler
            slot.handle = None
            slot.scheduler = None
            slot.evictions_total += 1
        await self._close_handle(handle_to_close, sched_to_close)
        async with cond:
            slot.state = "unloaded"
            cond.notify_all()
        return True

    @asynccontextmanager
    async def acquire(self, req_model: str | None = None, modality: str = "llm") -> AsyncIterator[ModelLease]:
        slot = self.resolve(req_model, modality)
        _, cond = self._ensure_cond()
        _, exec_sem = slot._ensure_sync_primitives()
        # Protect in-flight request/SSE stream BEFORE awaiting load or eviction; bump access_count only after load succeeds.
        async with cond:
            slot.active_refs += 1
            slot.last_used_ns = time.monotonic_ns()
        sem_acquired = False
        try:
            handle = await self._ensure_loaded(slot)
            async with cond:
                slot.access_count += 1
                slot.last_used_ns = time.monotonic_ns()
            await exec_sem.acquire()
            sem_acquired = True
            yield ModelLease(slot=slot, handle=handle)
        finally:
            if sem_acquired:
                exec_sem.release()
            async with cond:
                slot.active_refs = max(0, slot.active_refs - 1)
                slot.last_used_ns = time.monotonic_ns()
                cond.notify_all()

    async def close(self) -> None:
        pf_tasks = list(self._prefetch_tasks.values())
        self._prefetch_tasks.clear()
        for t in pf_tasks:
            t.cancel()
        if pf_tasks:
            await asyncio.gather(*pf_tasks, return_exceptions=True)
        _, cond = self._ensure_cond()
        handles: list[tuple[Any, PagedContinuousBatchScheduler | None]] = []
        async with cond:
            for slot in self._slots.values():
                if slot.handle is not None or slot.scheduler is not None:
                    handles.append((slot.handle, slot.scheduler))
                    slot.handle = None
                    slot.scheduler = None
                slot.state = "unloaded"
                slot.active_refs = 0
            cond.notify_all()
        for h, sch in handles:
            await self._close_handle(h, sch)

    def slot_info(self, slot: ModelSlot) -> dict[str, Any]:
        tel = _extract_handle_telemetry(slot.handle) if slot.state == "loaded" else {
            "fidelity_mode": (
                str(slot.fidelity_certificate.get("mode", "QUANTIZED_FAST"))
                if isinstance(slot.fidelity_certificate, dict)
                else "QUANTIZED_FAST"
            ),
            "fidelity_certificate": slot.fidelity_certificate,
            "kv_disk": slot.kv_disk_stats,
            "backend_degen_events": slot.backend_degen_events_total,
            "spec_acceptance_ratio": 0.0,
            "kv_memory_bytes": 0,
            "nxar_vault_bytes": 0,
            "kv_crc32_failures_total": 0,
            "nan_inf_logits_total": 0,
        }
        ttft_list = list(slot.ttft_s)
        itl_list = list(slot.itl_s)
        return {
            "id": slot.spec.id,
            "object": "model",
            "created": int(slot.loaded_at or time.time()),
            "owned_by": "nexus",
            "modality": slot.spec.modality,
            "aliases": list(slot.spec.aliases),
            "loaded": slot.state == "loaded",
            "state": slot.state,
            "pinned": slot.spec.pinned,
            "active_requests": slot.active_refs,
            "est_ram_bytes": slot.spec.est_ram_bytes,
            "est_vram_bytes": slot.spec.est_vram_bytes,
            "load_seconds": round(slot.load_seconds, 4),
            "evictions_total": slot.evictions_total,
            "fidelity_mode": tel["fidelity_mode"],
            "fidelity_certificate": tel["fidelity_certificate"] or {"available": False, "mode": tel["fidelity_mode"]},
            "kv_disk": tel["kv_disk"] or {"available": False, "crc32_failures_total": tel["kv_crc32_failures_total"]},
            "degeneration_guard": {
                "available": _degeneration_guard_available(),
                "events_total": int(tel["backend_degen_events"]) + int(slot.counters["degeneration_events_total"]),
            },
            "latency": {
                "ttft_p50_ms": round(_percentile(ttft_list, 50.0) * 1000.0, 3),
                "ttft_p95_ms": round(_percentile(ttft_list, 95.0) * 1000.0, 3),
                "itl_p50_ms": round(_percentile(itl_list, 50.0) * 1000.0, 3),
                "itl_p95_ms": round(_percentile(itl_list, 95.0) * 1000.0, 3),
            },
            "requests": dict(slot.counters),
            "runtime": tel,
        }


def _degeneration_guard_available() -> bool:
    try:
        from ..guard import DegenerationGuard  # type: ignore[import-not-found]
        return DegenerationGuard is not None
    except Exception:
        return False


def _try_create_degeneration_guard() -> Any | None:
    try:
        from ..guard import DegenerationGuard  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        return DegenerationGuard(recovery="stop")
    except Exception:
        try:
            return DegenerationGuard()
        except Exception:
            return None


_TEXT_CHUNK_RE = re.compile(r"\S+\s*|\s+")


def _synthetic_token_id(piece: str) -> int:
    return int(zlib.crc32(piece.encode("utf-8", errors="replace")) & 0x7FFFFFFF)


def _guard_observe_chunk(
    guard: Any | None,
    piece: str,
    *,
    token_id: int | None = None,
) -> tuple[bool, str, int]:
    """Feed one streaming piece to `DegenerationGuard`; return `(triggered, reason, trim_chars)`."""
    if guard is None or not piece:
        return False, "", 0
    observe_fn = getattr(guard, "observe", None)
    if callable(observe_fn):
        tid = int(token_id) if token_id is not None else _synthetic_token_id(piece)
        verdict = observe_fn(tid, piece)
        if verdict is not None and not getattr(verdict, "ok", True):
            return True, str(getattr(verdict, "reason", "") or "detected"), int(getattr(verdict, "trim_chars", 0) or 0)
        return False, "", 0
    return False, "", 0


def _guard_check_text(guard: Any | None, text: str) -> tuple[bool, str, str]:
    """Validate non-streaming text via `DegenerationGuard`, preserving valid prefix on trigger."""
    if guard is None or not text:
        return False, "", text
    observe_fn = getattr(guard, "observe", None)
    if not callable(observe_fn):
        return False, "", text
    prefix = ""
    for chunk in _TEXT_CHUNK_RE.findall(text):
        verdict = observe_fn(_synthetic_token_id(chunk), chunk)
        if verdict is not None and not getattr(verdict, "ok", True):
            reason = str(getattr(verdict, "reason", "") or "detected")
            trim_chars = int(getattr(verdict, "trim_chars", 0) or 0)
            if trim_chars > 0:
                combined = prefix + chunk
                safe = combined[: max(0, len(combined) - trim_chars)]
            else:
                safe = prefix
            return True, reason, safe
        prefix += chunk
    return False, "", text


def _format_messages_prompt(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{m.get('role', 'user')}: {_flatten_content(m.get('content', ''))}"
        for m in messages
    )


def _stream_fn_wants_prompt(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if not params:
        return False
    return params[0].name in ("prompt_or_ids", "prompt")


def _coerce_stream_event(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "text") and not isinstance(item, (str, bytes)):
        ev: dict[str, Any] = {"token": str(getattr(item, "text", "") or "")}
        if hasattr(item, "token_id"):
            tid = getattr(item, "token_id", None)
            if tid is not None:
                ev["token_id"] = int(tid)
        fr = getattr(item, "finish_reason", None)
        if fr is not None:
            ev["finish_reason"] = str(fr)
        return ev
    return {"token": str(item)}


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: Any = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = None
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    enable_thinking: bool | None = None
    reasoning_budget: int | None = Field(default=None, ge=1)
    reasoning: dict[str, Any] | None = None
    thinking: dict[str, Any] | None = None
    reasoning_loop_recovery: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None


class AnthropicMessagesRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]]
    system: Any = None
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop_sequences: list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    thinking: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    reasoning_loop_recovery: str | None = None
    stream: bool = False


class ImageGenerationRequest(BaseModel):
    model: str | None = None
    prompt: str
    n: int = Field(default=1, ge=1, le=8)
    size: str = "512x512"
    steps: int = Field(default=20, ge=1, le=200)
    guidance_scale: float = Field(default=7.5, ge=1.0)
    response_format: str = "b64_json"


class OnnxInferRequest(BaseModel):
    model: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    output_names: list[str] | None = None
    providers: list[str] | None = None


class EmbeddingsRequest(BaseModel):
    input: str | list[str]
    model: str = "nexus"
    encoding_format: str = "float"
    pooling: str = "mean"
    normalize: bool = True


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_n: int | None = None
    model: str = "nexus"


# ---------------------------------------------------------------------------
# Prefix-Stable Compaction & Reasoning Normalization Helpers
# ---------------------------------------------------------------------------
_ESSENTIAL_CODING_TOOLS: frozenset[str] = frozenset(
    {
        "bash",
        "read",
        "write",
        "edit",
        "multiedit",
        "glob",
        "grep",
        "agent",
        "skill",
        "webfetch",
        "websearch",
        "todowrite",
    }
)
_STRIP_SCHEMA_KEYS: frozenset[str] = frozenset({"$schema", "examples", "$comment", "title"})
_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>(.*?)</system-reminder>", re.DOTALL | re.IGNORECASE)


def _tool_def_name(tool: Mapping[str, Any]) -> str:
    fn = tool.get("function")
    if isinstance(fn, Mapping) and fn.get("name"):
        return str(fn["name"])
    return str(tool.get("name") or "")


def _estimate_tools_budget_tokens(tools: Sequence[Mapping[str, Any]]) -> int:
    if not tools:
        return 0
    raw = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="replace")
    return int(math.ceil(len(raw) / 2.2)) + 48 * len(tools)


def _trim_schema_text(val: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(val) <= limit:
        return val
    return val[: max(0, limit - 3)] + "..."


def _prune_tool_schema(
    node: Any,
    *,
    top_desc: int,
    nested_desc: int,
    drop_nested_desc: bool,
    depth: int = 0,
) -> Any:
    if isinstance(node, Mapping):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in _STRIP_SCHEMA_KEYS:
                continue
            if k == "additionalProperties" and v is False:
                continue
            if k == "description" and isinstance(v, str):
                if depth <= 1:
                    if top_desc > 0:
                        out[k] = _trim_schema_text(v, top_desc)
                elif not drop_nested_desc and nested_desc > 0:
                    out[k] = _trim_schema_text(v, nested_desc)
                continue
            out[k] = _prune_tool_schema(
                v,
                top_desc=top_desc,
                nested_desc=nested_desc,
                drop_nested_desc=drop_nested_desc,
                depth=depth + 1,
            )
        return out
    if isinstance(node, list):
        return [
            _prune_tool_schema(
                item,
                top_desc=top_desc,
                nested_desc=nested_desc,
                drop_nested_desc=drop_nested_desc,
                depth=depth,
            )
            for item in node
        ]
    return node


def compact_tools_for_budget(
    tools: Sequence[Mapping[str, Any]],
    max_tokens: int,
    *,
    required_tools: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prefix-stable 3-tier tool schema compactor with zero query dependence."""
    if not tools:
        return [], {
            "tier": 0,
            "before_count": 0,
            "after_count": 0,
            "before_tokens": 0,
            "after_tokens": 0,
        }
    budget = max(1, int(max_tokens))
    raw_tools = [dict(t) for t in tools]
    before_count = len(raw_tools)
    before_tokens = _estimate_tools_budget_tokens(raw_tools)

    if before_tokens <= budget:
        return raw_tools, {
            "tier": 0,
            "before_count": before_count,
            "after_count": before_count,
            "before_tokens": before_tokens,
            "after_tokens": before_tokens,
        }

    tier1 = [
        _prune_tool_schema(t, top_desc=160, nested_desc=64, drop_nested_desc=False)
        for t in raw_tools
    ]
    tier1_tokens = _estimate_tools_budget_tokens(tier1)
    if tier1_tokens <= budget:
        return tier1, {
            "tier": 1,
            "before_count": before_count,
            "after_count": len(tier1),
            "before_tokens": before_tokens,
            "after_tokens": tier1_tokens,
        }

    tier2 = [
        _prune_tool_schema(t, top_desc=64, nested_desc=0, drop_nested_desc=True)
        for t in raw_tools
    ]
    tier2_tokens = _estimate_tools_budget_tokens(tier2)
    if tier2_tokens <= budget:
        return tier2, {
            "tier": 2,
            "before_count": before_count,
            "after_count": len(tier2),
            "before_tokens": before_tokens,
            "after_tokens": tier2_tokens,
        }

    req_set = {str(r).strip().lower() for r in required_tools if r}
    ranked: list[tuple[int, int, int, dict[str, Any], int]] = []
    for idx, t in enumerate(tier2):
        nm_low = _tool_def_name(t).strip().lower()
        is_req = nm_low in req_set
        is_essential = is_req or (nm_low in _ESSENTIAL_CODING_TOOLS)
        priority = 0 if is_essential else 1
        sub_priority = 0 if is_req else 1
        t_bytes = len(json.dumps(t, ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="replace"))
        ranked.append((priority, sub_priority, idx, t, t_bytes))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))

    selected: list[tuple[int, dict[str, Any]]] = []
    used_bytes = 2  # JSON array brackets
    for _prio, _sub, idx, t, t_bytes in ranked:
        add_bytes = t_bytes + (1 if selected else 0)
        cand_tokens = int(math.ceil((used_bytes + add_bytes) / 2.2)) + 48 * (len(selected) + 1)
        if cand_tokens <= budget:
            selected.append((idx, t))
            used_bytes += add_bytes

    selected.sort(key=lambda item: item[0])
    tier3 = [t for _, t in selected]
    tier3_tokens = _estimate_tools_budget_tokens(tier3)
    return tier3, {
        "tier": 3,
        "before_count": before_count,
        "after_count": len(tier3),
        "before_tokens": before_tokens,
        "after_tokens": tier3_tokens,
    }


def compact_system_reminders(
    messages: Sequence[Mapping[str, Any]],
    *,
    per_block_max_chars: int = 1200,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prefix-stable per-block SHA-256 deduplication of `<system-reminder>` blocks."""
    cap = max(1, int(per_block_max_chars))
    seen_hashes: set[str] = set()
    archived_hashes: list[str] = []
    blocks_seen = 0
    blocks_deduped = 0
    blocks_trimmed = 0

    def _replace_match(m: re.Match[str]) -> str:
        nonlocal blocks_seen, blocks_deduped, blocks_trimmed
        blocks_seen += 1
        body = m.group(1)
        sha14 = hashlib.sha256(body.encode("utf-8", errors="replace")).hexdigest()[:14]
        if sha14 in seen_hashes:
            blocks_deduped += 1
            archived_hashes.append(sha14)
            return f"[archived-reminder:{sha14}]"
        seen_hashes.add(sha14)
        if len(body) > cap:
            blocks_trimmed += 1
            archived_hashes.append(sha14)
            head = (body[: cap - 3].rstrip() + "...") if cap > 3 else body[:cap]
            return f"<system-reminder>{head}</system-reminder>"
        return m.group(0)

    patched: list[dict[str, Any]] = []
    for msg in messages:
        mcopy = dict(msg)
        content = mcopy.get("content")
        if isinstance(content, str) and "<system-reminder>" in content.lower():
            mcopy["content"] = _SYSTEM_REMINDER_RE.sub(_replace_match, content)
        elif isinstance(content, list):
            new_blocks: list[Any] = []
            changed = False
            for block in content:
                if (
                    isinstance(block, Mapping)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                    and "<system-reminder>" in block["text"].lower()
                ):
                    bcopy = dict(block)
                    bcopy["text"] = _SYSTEM_REMINDER_RE.sub(_replace_match, block["text"])
                    new_blocks.append(bcopy)
                    changed = True
                else:
                    new_blocks.append(block)
            if changed:
                mcopy["content"] = new_blocks
        patched.append(mcopy)

    return patched, {
        "blocks_seen": blocks_seen,
        "blocks_deduped": blocks_deduped,
        "blocks_trimmed": blocks_trimmed,
        "archived_hashes": archived_hashes,
    }


def normalize_reasoning_params(
    reasoning_effort: str | None = None,
    enable_thinking: bool | None = None,
    *,
    reasoning: Mapping[str, Any] | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    allowed_efforts: Sequence[str] = ("off", "low", "high", "xhigh"),
) -> dict[str, Any]:
    """Normalize reasoning effort and thinking flags across OpenAI/template shapes."""
    from ..core.tool_parser import normalize_reasoning_params as _core_normalize_reasoning_params

    eff_raw = reasoning_effort
    if eff_raw is None and isinstance(reasoning, Mapping):
        eff_raw = reasoning.get("effort")
    if eff_raw is None and isinstance(chat_template_kwargs, Mapping):
        eff_raw = chat_template_kwargs.get("reasoning_effort")

    eth_raw = enable_thinking
    if eth_raw is None and isinstance(chat_template_kwargs, Mapping) and "enable_thinking" in chat_template_kwargs:
        eth_raw = chat_template_kwargs.get("enable_thinking")

    allowed = tuple(str(x).strip().lower() for x in allowed_efforts if str(x).strip())
    eff_norm: str | None = str(eff_raw).strip().lower() if eff_raw is not None else None
    eth_norm: bool | None = bool(eth_raw) if eth_raw is not None else None

    if eff_norm in ("balanced", "default", "auto"):
        eff_norm = "medium" if "medium" in allowed else ("low" if "low" in allowed else (allowed[0] if allowed else "low"))
    elif eff_norm is None and eth_norm is not False and messages:
        last = messages[-1]
        if isinstance(last, Mapping) and str(last.get("role") or "").strip().lower() == "tool":
            eff_norm = "low"

    return _core_normalize_reasoning_params(
        eff_norm,
        eth_norm,
        allowed_efforts=allowed_efforts,
    )


# ---------------------------------------------------------------------------
# Latency & Metrics Helpers
# ---------------------------------------------------------------------------
def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[idx])


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content) if content is not None else ""


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split())) if text else 0


def _apply_stop(text: str, stop: str | list[str] | None) -> tuple[str, str]:
    if not stop or not text:
        return text, "stop"
    stops = [stop] if isinstance(stop, str) else [str(s) for s in stop if s]
    cut_pos: int | None = None
    for s in stops:
        idx = text.find(s)
        if idx >= 0 and (cut_pos is None or idx < cut_pos):
            cut_pos = idx
    if cut_pos is not None:
        return text[:cut_pos], "stop"
    return text, "stop"


def _backend_has_guard(backend: Any) -> bool:
    """Return True when the backend already runs its own DegenerationGuard."""
    if backend is None:
        return False
    if bool(getattr(backend, "has_degeneration_guard", False)):
        return True
    if getattr(backend, "degeneration_guard", None) is not None:
        return True
    if callable(getattr(getattr(backend, "guard", None), "observe", None)):
        return True
    if hasattr(backend, "stats") and callable(backend.stats):
        try:
            bs = backend.stats()
            if isinstance(bs, dict):
                dg = bs.get("degeneration_guard")
                if not isinstance(dg, dict):
                    dg = bs.get("guard")
                if isinstance(dg, dict):
                    return bool(dg.get("enabled", True))
        except Exception:
            pass
    return False


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not raw_calls:
        return []
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:10]}")
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name", ""))
            args = fn.get("arguments", "{}")
            args_str = args if isinstance(args, str) else json.dumps(args)
        else:
            name = str(tc.get("name", ""))
            args = tc.get("input", tc.get("arguments", "{}"))
            args_str = args if isinstance(args, str) else json.dumps(args)
        out.append(
            {
                "index": idx,
                "id": tc_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return out


def _openai_calls_to_anthropic_blocks(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed_input = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                parsed_input = {"raw": raw_args}
        else:
            parsed_input = raw_args
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:10]}",
                "name": fn.get("name", ""),
                "input": parsed_input,
            }
        )
    return blocks


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _extract_result(res: Any) -> dict[str, Any]:
    if isinstance(res, dict):
        return {
            "text": str(res.get("text", res.get("content", ""))),
            "tool_calls": _normalize_tool_calls(res.get("tool_calls")),
            "reasoning_content": str(res.get("reasoning_content", "") or ""),
            "reasoning_tokens": int(res.get("reasoning_tokens", 0) or 0),
            "cached_tokens": int(res.get("cached_tokens", 0) or 0),
            "finish_reason": str(res.get("finish_reason", "") or ""),
        }
    if hasattr(res, "text") and not isinstance(res, (str, bytes)):
        return {
            "text": str(getattr(res, "text", "") or ""),
            "tool_calls": _normalize_tool_calls(getattr(res, "tool_calls", None)),
            "reasoning_content": str(getattr(res, "reasoning_content", "") or ""),
            "reasoning_tokens": int(getattr(res, "reasoning_tokens", 0) or 0),
            "cached_tokens": int(getattr(res, "cached_tokens", 0) or 0),
            "finish_reason": str(getattr(res, "finish_reason", "") or ""),
        }
    return {
        "text": str(res),
        "tool_calls": [],
        "reasoning_content": "",
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "finish_reason": "",
    }


async def _call_text_backend(
    backend: Any,
    messages: list[dict[str, Any]],
    *,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Invoke sync or async text backend without stalling the asyncio event loop."""
    if backend is None:
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = _flatten_content(msg.get("content", ""))
                break
        return {
            "text": f"[nexus-universal mock] received {len(messages)} message(s): {last_user[:120]}",
            "tool_calls": [],
        }

    if hasattr(backend, "generate_chat"):
        fn = backend.generate_chat
        kw = _filter_kwargs(fn, options)
        if inspect.iscoroutinefunction(fn):
            res = await fn(messages, **kw)
        else:
            res = await asyncio.to_thread(fn, messages, **kw)
    elif hasattr(backend, "generate"):
        fn = backend.generate
        prompt = "\n".join(f"{m.get('role', 'user')}: {_flatten_content(m.get('content', ''))}" for m in messages)
        gen_opts = dict(options)
        try:
            sig_params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            sig_params = {}
        if "max_new_tokens" in sig_params and "max_tokens" not in sig_params and "max_tokens" in gen_opts:
            gen_opts["max_new_tokens"] = gen_opts.pop("max_tokens")
        if isinstance(gen_opts.get("stop"), str):
            gen_opts["stop"] = [gen_opts["stop"]]
        gen_opts = {k: v for k, v in gen_opts.items() if v is not None}
        kw = _filter_kwargs(fn, gen_opts)
        if inspect.iscoroutinefunction(fn):
            res = await fn(prompt, **kw)
        else:
            res = await asyncio.to_thread(fn, prompt, **kw)
    elif callable(backend):
        kw = _filter_kwargs(backend, options)
        if inspect.iscoroutinefunction(backend):
            res = await backend(messages, **kw)
        else:
            res = await asyncio.to_thread(backend, messages, **kw)
    else:
        raise TypeError("Attached backend must implement generate_chat(), generate(), or __call__()")

    if inspect.isawaitable(res):
        res = await res
    return _extract_result(res)


async def _stream_backend_tokens(
    backend: Any,
    messages: list[dict[str, Any]],
    *,
    options: dict[str, Any],
) -> AsyncIterator[dict[str, Any]]:
    """Yield incremental token/tool_call events without buffering full completions."""
    if backend is not None and hasattr(backend, "generate_stream"):
        fn = backend.generate_stream
        if _stream_fn_wants_prompt(fn):
            stream_arg: Any = _format_messages_prompt(messages)
            stream_opts: dict[str, Any] = dict(options)
            try:
                sig_params = inspect.signature(fn).parameters
            except (TypeError, ValueError):
                sig_params = {}
            if "max_new_tokens" in sig_params and "max_tokens" not in sig_params and "max_tokens" in stream_opts:
                stream_opts["max_new_tokens"] = stream_opts.pop("max_tokens")
            if isinstance(stream_opts.get("stop"), str):
                stream_opts["stop"] = [stream_opts["stop"]]
            stream_opts = {k: v for k, v in stream_opts.items() if v is not None}
        else:
            stream_arg = messages
            stream_opts = options
        kw = _filter_kwargs(fn, stream_opts)
        stream_obj = fn(stream_arg, **kw)
        if inspect.isasyncgen(stream_obj) or hasattr(stream_obj, "__aiter__"):
            async for item in stream_obj:
                yield _coerce_stream_event(item)
            return
        if inspect.isgenerator(stream_obj) or hasattr(stream_obj, "__iter__"):
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[Any] = asyncio.Queue()
            slots_sem = threading.Semaphore(32)
            cancel_event = threading.Event()
            sentinel = object()

            def _put_with_backpressure(val: Any, *, is_control: bool = False) -> bool:
                if not is_control:
                    while not cancel_event.is_set():
                        if slots_sem.acquire(timeout=0.05):
                            break
                    else:
                        return False
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, val)
                    return True
                except RuntimeError:
                    return False

            def _pump() -> None:
                try:
                    for item in stream_obj:
                        if cancel_event.is_set():
                            break
                        if not _put_with_backpressure(item):
                            break
                except Exception as exc:
                    if not cancel_event.is_set():
                        _put_with_backpressure(exc, is_control=True)
                finally:
                    if hasattr(stream_obj, "close") and callable(stream_obj.close):
                        try:
                            stream_obj.close()
                        except Exception:
                            pass
                    _put_with_backpressure(sentinel, is_control=True)

            threading.Thread(target=_pump, daemon=True, name="nexus-stream-pump").start()
            try:
                while True:
                    item = await queue.get()
                    if item is sentinel:
                        break
                    slots_sem.release()
                    if isinstance(item, Exception):
                        raise item
                    yield _coerce_stream_event(item)
            finally:
                cancel_event.set()
                slots_sem.release()
                if hasattr(stream_obj, "close") and callable(stream_obj.close):
                    try:
                        stream_obj.close()
                    except Exception:
                        pass
            return

    # Fallback for non-streaming backends (runs off the event loop via to_thread)
    res = await _call_text_backend(backend, messages, options=options)
    if res["text"]:
        text = res["text"]
        for i in range(0, len(text), 16):
            yield {"token": text[i : i + 16]}
    if res["tool_calls"]:
        yield {"tool_calls": res["tool_calls"]}


def create_app(
    backend: Any = None,
    *,
    model_name: str = "nexus-universal",
    diffusion_backend: Any = None,
    audio_backend: Any = None,
    vision_accelerator: Any = None,
    cloud_cube: Any = None,
    coordinator: Any = None,
    vault: Any = None,
    prefix_vault: Any = None,
    nexter_runtime: Any = None,
    api_key: str | None = None,
    ping_interval_s: float = 5.0,
    first_read_max_tokens: int = 0,
    pool: NexusModelPool | None = None,
    lifespan: Any = None,
    prefill_engine: Any = None,
    supercluster: Any = None,
    max_output_tokens: int | None = None,
    responses_dir: str | os.PathLike[str] | None = None,
    enable_ui: bool = True,
) -> FastAPI:
    """Create a production model-agnostic FastAPI application for NEXUS (single or multi-model pool)."""
    from collections import OrderedDict
    from ..core.context_compactor import PrefixStableCompactor
    from ..core.tool_parser import (
        PegToolCallParser,
        StreamingTokenSanitizer,
        StreamingToolCallState,
        parse_tool_calls_universal,
        split_thinking_blocks,
    )
    from ..guard import (
        apply_cross_turn_loop_breaker,
        detect_cross_turn_tool_loop,
        has_cjk_bleed,
    )

    async def _safe_close_backend(_app: FastAPI) -> None:
        be = getattr(_app.state, "backend", None)
        if be is None:
            return
        if bool(getattr(be, "_closed", False)) or bool(getattr(be, "closed", False)):
            return
        close_fn = getattr(be, "close", None)
        if not callable(close_fn):
            return
        try:
            if inspect.iscoroutinefunction(close_fn):
                await close_fn()
            else:
                close_fn()
        except Exception:
            pass

    @asynccontextmanager
    async def _server_lifespan(_app: FastAPI):
        if lifespan is not None:
            try:
                async with lifespan(_app):
                    yield
            finally:
                await _safe_close_backend(_app)
        else:
            try:
                yield
            finally:
                await _safe_close_backend(_app)

    app_kwargs: dict[str, Any] = {
        "title": f"{VERSION_LABEL} API",
        "version": __version__,
        "lifespan": _server_lifespan,
    }
    app = FastAPI(**app_kwargs)
    started_at = time.time()
    effective_api_key = os.environ.get("NEXUS_API_KEY", "") if api_key is None else str(api_key)
    env_max_out = os.environ.get("NEXUS_MAX_OUTPUT_TOKENS", "").strip()
    effective_max_out = (
        int(max_output_tokens)
        if max_output_tokens is not None
        else (int(env_max_out) if env_max_out.isdigit() and int(env_max_out) > 0 else None)
    )
    compactor = PrefixStableCompactor(vault=vault)
    responses_store: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    responses_store_dir = Path(responses_dir) if responses_dir is not None else None
    if responses_store_dir is not None:
        responses_store_dir.mkdir(parents=True, exist_ok=True)

    def _clamp_max_tokens(val: int) -> int:
        v = max(1, int(val))
        return min(v, effective_max_out) if effective_max_out is not None else v

    counters: dict[str, int] = {
        "chat_requests": 0,
        "messages_requests": 0,
        "responses_requests": 0,
        "compact_requests": 0,
        "video_requests": 0,
        "image_requests": 0,
        "audio_requests": 0,
        "onnx_requests": 0,
        "tokens_generated_total": 0,
        "degeneration_events_total": 0,
        "cross_turn_loops_broken_total": 0,
        "cjk_bleed_detected_total": 0,
        "sse_heartbeats_total": 0,
        "prefill_cancellations_total": 0,
        "first_read_ingests_total": 0,
        "first_read_tokens_saved_total": 0,
        "multimodal_ingests_total": 0,
        "multimodal_units_saved_total": 0,
        "embeddings_requests_total": 0,
        "dsml_tool_calls_parsed_total": 0,
        "reasoning_loop_recoveries_total": 0,
        "disconnect_cancels_total": 0,
    }
    ttft_samples_s: deque[float] = deque(maxlen=512)
    itl_samples_s: deque[float] = deque(maxlen=2048)

    from ..core.scheduler import ContinuousBatchScheduler

    _sched_native_rt = backend if (backend is not None and callable(getattr(backend, "step_batch", None))) else getattr(backend, "_rt", None)
    app.state.continuous_scheduler = ContinuousBatchScheduler(
        max_batch_size=32,
        native_runtime=_sched_native_rt,
    )

    app.state.backend = backend
    app.state.diffusion_backend = diffusion_backend
    app.state.audio_backend = audio_backend
    app.state.vision_accelerator = vision_accelerator
    app.state.cloud_cube = cloud_cube
    app.state.coordinator = coordinator
    app.state.vault = vault
    app.state.prefix_vault = prefix_vault
    app.state.nexter_runtime = nexter_runtime
    app.state.model_name = model_name
    app.state.api_key = effective_api_key
    app.state.pool = pool
    app.state.prefill_engine = prefill_engine
    app.state.supercluster = supercluster
    app.state.active_resource_preset = None
    app.state.active_resource_budget = None
    from ..core.prefix_vault import (
        FirstReadDocumentIngestor,
        UniversalFirstReadPipeline,
        compute_effective_bandwidth_report,
    )
    existing_fr = getattr(backend, "_first_read", None) if backend is not None else None
    existing_dm = getattr(backend, "_doc_memory", None) if backend is not None else None
    app.state.doc_ingestor = (
        existing_fr
        if existing_fr is not None
        else FirstReadDocumentIngestor(doc_memory=existing_dm)
    )
    app.state.multimodal_ingestor = UniversalFirstReadPipeline(doc_ingestor=app.state.doc_ingestor)
    try:
        _env_fr = int(os.environ.get("NEXUS_FIRST_READ_MAX_TOKENS", "0") or "0")
    except ValueError:
        _env_fr = 0
    effective_first_read_tokens = max(0, int(first_read_max_tokens or _env_fr))

    def _maybe_condense_first_read(request: Request, in_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        hdr_raw = request.headers.get("x-nexus-first-read-budget")
        try:
            eff_b = int(hdr_raw) if hdr_raw is not None and str(hdr_raw).strip() else effective_first_read_tokens
        except ValueError:
            eff_b = effective_first_read_tokens
        if _messages_have_multimodal_content(in_msgs):
            mm_thresh = max(eff_b, int(eff_b * 1.5)) if eff_b > 0 else 1_000_000_000
            mm_target = eff_b if eff_b > 0 else 1_000_000_000
            new_msgs, fr_info = app.state.multimodal_ingestor.condense_multimodal_messages(
                in_msgs,
                threshold_tokens=mm_thresh,
                target_tokens=mm_target,
            )
            counters["first_read_ingests_total"] += int(fr_info.get("condensed_count", 0))
            counters["first_read_tokens_saved_total"] += int(fr_info.get("tokens_saved", 0))
            dedup_cnt = int(fr_info.get("media_dedup_count", 0))
            dedup_saved = int(fr_info.get("media_dedup_units_saved", 0))
            if dedup_cnt > 0:
                counters["multimodal_ingests_total"] += dedup_cnt
                counters["multimodal_units_saved_total"] += dedup_saved
            return new_msgs
        if eff_b <= 0:
            return in_msgs
        new_msgs, fr_info = app.state.doc_ingestor.condense_messages(
            in_msgs,
            threshold_tokens=max(eff_b, int(eff_b * 1.5)),
            target_tokens=eff_b,
        )
        counters["first_read_ingests_total"] += int(fr_info.get("condensed_count", 0))
        counters["first_read_tokens_saved_total"] += int(fr_info.get("tokens_saved", 0))
        return new_msgs
    app.state.active_resource_report = None
    app.state.telemetry_history = deque(maxlen=120)

    @app.middleware("http")
    async def request_id_and_auth_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-Id") or f"req-{uuid.uuid4().hex[:16]}"
        path = request.url.path
        cfg_key = str(getattr(app.state, "api_key", "") or "")
        if cfg_key and path.startswith("/v1/"):
            auth_hdr = request.headers.get("Authorization", "")
            x_api_key = request.headers.get("x-api-key", "")
            expected_bearer = f"Bearer {cfg_key}"
            ok_bearer = bool(auth_hdr) and hmac.compare_digest(auth_hdr, expected_bearer)
            ok_xkey = bool(x_api_key) and hmac.compare_digest(x_api_key, cfg_key)
            if not (ok_bearer or ok_xkey):
                return JSONResponse(
                    status_code=401,
                    content={"error": {"type": "authentication_error", "message": "Invalid or missing API key"}},
                    headers={"X-Request-Id": req_id},
                )
        response = await call_next(request)
        response.headers["X-Request-Id"] = req_id
        return response

    def _collect_runtime_telemetry() -> dict[str, Any]:
        spec_acc = 0.0
        kv_bytes = 0
        nxar_bytes = 0
        thrash_state = "NORMAL"
        peers_alive = 0
        failovers = 0
        tier_migrations = 0
        fidelity_mode = "QUANTIZED_FAST"
        kv_crc32_failures = 0
        backend_degen_events = 0
        backend_prefill_cancellations = 0
        nan_inf_logits = 0
        moe_cache_hit_rate = 0.0
        mla_kv_compression_ratio = 1.0
        selfspec_tokens_per_verify = 1.0
        e2e_speedup_vs_ar = 1.0
        native_stream_tel: dict[str, int] = {}
        eff_bus_mult_x = 0.0

        be = app.state.backend
        if be is not None and hasattr(be, "stats") and callable(be.stats):
            try:
                bs = be.stats()
                if isinstance(bs, dict):
                    native_stream_tel = _extract_native_stream_telemetry(bs)
                    gv7_sub = bs.get("gpu_stats_v7") if isinstance(bs.get("gpu_stats_v7"), Mapping) else {}
                    if bs.get("effective_bus_multiplier_x") is not None:
                        eff_bus_mult_x = float(bs["effective_bus_multiplier_x"])
                    elif gv7_sub.get("effective_bus_multiplier_x") is not None:
                        eff_bus_mult_x = float(gv7_sub["effective_bus_multiplier_x"])
                    elif bs.get("effective_bus_multiplier_x100") is not None:
                        eff_bus_mult_x = float(bs["effective_bus_multiplier_x100"]) / 100.0
                    elif gv7_sub.get("effective_bus_multiplier_x100") is not None:
                        eff_bus_mult_x = float(gv7_sub["effective_bus_multiplier_x100"]) / 100.0
                    spec_acc = float(bs.get("spec_acceptance_ratio", bs.get("acceptance_rate", spec_acc)))
                    kv_bytes = int(bs.get("kv_memory_bytes", kv_bytes))
                    nxar_bytes = int(bs.get("nxar_vault_bytes", nxar_bytes))
                    thrash_state = str(bs.get("thrash_guard_state", thrash_state))
                    fc = bs.get("fidelity_certificate")
                    if isinstance(fc, dict):
                        fidelity_mode = str(fc.get("mode", fidelity_mode))
                    elif "fidelity_mode" in bs:
                        fidelity_mode = str(bs.get("fidelity_mode", fidelity_mode))
                    kvd = bs.get("kv_disk")
                    if isinstance(kvd, dict):
                        kv_crc32_failures = int(
                            kvd.get("crc32_failures_total", kvd.get("kv_crc32_failures", kv_crc32_failures))
                        )
                    else:
                        kv_crc32_failures = int(
                            bs.get("kv_crc32_failures_total", bs.get("kv_crc32_failures", kv_crc32_failures))
                        )
                    dg = bs.get("degeneration_guard")
                    if not isinstance(dg, dict):
                        dg = bs.get("guard")
                    if isinstance(dg, dict):
                        backend_degen_events = int(
                            dg.get("events_total", dg.get("degeneration_events", backend_degen_events))
                        )
                        nan_inf_logits = int(
                            dg.get("nan_inf_logits_total", dg.get("nan_inf_events", nan_inf_logits))
                        )
                    else:
                        backend_degen_events = int(
                            bs.get("degeneration_events_total", bs.get("degeneration_events", backend_degen_events))
                        )
                    nan_inf_logits = int(
                        bs.get("nan_inf_logits_total", bs.get("nan_inf_events", nan_inf_logits))
                    )
                    backend_prefill_cancellations = int(
                        bs.get("prefill_cancellations_total", backend_prefill_cancellations)
                    )
                    moe_cache_hit_rate = float(bs.get("moe_cache_hit_rate", moe_cache_hit_rate))
                    mla_kv_compression_ratio = float(
                        bs.get("mla_kv_compression_ratio", mla_kv_compression_ratio)
                    )
                    selfspec_tokens_per_verify = float(
                        bs.get(
                            "selfspec_tokens_per_verify",
                            bs.get("tokens_per_verify", selfspec_tokens_per_verify),
                        )
                    )
                    e2e_speedup_vs_ar = float(
                        bs.get(
                            "e2e_speedup_vs_ar",
                            bs.get("effective_speedup", e2e_speedup_vs_ar),
                        )
                    )
            except Exception:
                pass

        state_fc = getattr(app.state, "fidelity_certificate", None)
        if isinstance(state_fc, dict) and "mode" in state_fc:
            fidelity_mode = str(state_fc["mode"])
        elif hasattr(state_fc, "to_dict") and callable(state_fc.to_dict):
            try:
                fc_d = state_fc.to_dict()
                if isinstance(fc_d, dict) and "mode" in fc_d:
                    fidelity_mode = str(fc_d["mode"])
            except Exception:
                pass

        v = app.state.vault
        if v is not None and hasattr(v, "telemetry") and callable(v.telemetry):
            try:
                vt = v.telemetry()
                nxar_bytes = int(round(float(vt.get("vault_stored_mb", 0.0)) * 1024 * 1024))
                thrash_state = str(vt.get("thrash_guard_state", thrash_state))
                tier_migrations += int(vt.get("tier_migrations", 0))
            except Exception:
                pass

        coord = app.state.coordinator
        cube = app.state.cloud_cube
        if coord is None and cube is not None:
            coord = getattr(cube, "coordinator", None)
        if coord is not None and hasattr(coord, "wire_stats"):
            try:
                ws = coord.wire_stats()
                peers_alive = int(ws.get("alive_peers", 0))
                failovers = len(ws.get("failover_events", []))
            except Exception:
                pass
        if cube is not None and hasattr(cube, "pooled_nexter_unit"):
            try:
                pu = cube.pooled_nexter_unit()
                peers_alive = int(pu.get("alive_peers", peers_alive))
            except Exception:
                pass

        nr = getattr(app.state, "nexter_runtime", None)
        if nr is not None:
            try:
                ns_fn = getattr(nr, "telemetry_snapshot", None) or getattr(nr, "status", None)
                ns = ns_fn() if callable(ns_fn) else None
                if isinstance(ns, dict):
                    nv = ns.get("vault") if isinstance(ns.get("vault"), dict) else {}
                    ncp = ns.get("control_plane") if isinstance(ns.get("control_plane"), dict) else {}
                    nmig = ncp.get("migrator") if isinstance(ncp.get("migrator"), dict) else {}
                    nmoe = ncp.get("moe_residency") if isinstance(ncp.get("moe_residency"), dict) else (
                        nmig.get("moe_residency") if isinstance(nmig.get("moe_residency"), dict) else {}
                    )
                    nmesh = ns.get("mesh") if isinstance(ns.get("mesh"), dict) else {}
                    if nxar_bytes == 0 and nv:
                        nxar_bytes = int(nv.get("bytes_stored", 0))
                    if thrash_state == "NORMAL" and ncp.get("thrash_state"):
                        thrash_state = str(ncp["thrash_state"])
                    tier_migrations += int(nmig.get("total_migrations", 0))
                    if moe_cache_hit_rate == 0.0 and nmoe:
                        moe_cache_hit_rate = float(nmoe.get("cache_hit_rate", moe_cache_hit_rate))
                    if peers_alive == 0 and nmesh:
                        peers_alive = int(
                            nmesh.get("alive_peers", nmesh.get("peers_alive", nmesh.get("peers", peers_alive)))
                        )
                    if failovers == 0 and nmesh:
                        failovers = int(nmesh.get("failovers", failovers))
            except Exception:
                pass

        rt_out: dict[str, Any] = {
            "spec_acceptance_ratio": spec_acc,
            "kv_memory_bytes": kv_bytes,
            "nxar_vault_bytes": nxar_bytes,
            "thrash_guard_state": thrash_state,
            "thrash_guard_state_num": _THRASH_STATE_MAP.get(thrash_state.upper(), 0),
            "mesh_peers_alive": peers_alive,
            "mesh_failovers_total": failovers,
            "tier_migrations_total": tier_migrations,
            "fidelity_mode": fidelity_mode,
            "fidelity_mode_num": _FIDELITY_MODE_MAP.get(fidelity_mode.upper(), 0),
            "kv_crc32_failures_total": kv_crc32_failures,
            "degeneration_events_total": backend_degen_events + counters["degeneration_events_total"],
            "prefill_cancellations_total": backend_prefill_cancellations + counters["prefill_cancellations_total"],
            "disconnect_cancels_total": counters["disconnect_cancels_total"],
            "first_read_ingests_total": counters["first_read_ingests_total"],
            "first_read_tokens_saved_total": counters["first_read_tokens_saved_total"],
            "multimodal_ingests_total": counters["multimodal_ingests_total"],
            "multimodal_units_saved_total": counters["multimodal_units_saved_total"],
            "effective_input_multiplier": float(
                app.state.multimodal_ingestor.stats().get("effective_input_multiplier", 1.0)
            ),
            "cross_turn_loops_broken_total": counters["cross_turn_loops_broken_total"],
            "cjk_bleed_detected_total": counters["cjk_bleed_detected_total"],
            "nan_inf_logits_total": nan_inf_logits,
            "moe_cache_hit_rate": moe_cache_hit_rate,
            "mla_kv_compression_ratio": mla_kv_compression_ratio,
            "selfspec_tokens_per_verify": selfspec_tokens_per_verify,
            "e2e_speedup_vs_ar": e2e_speedup_vs_ar,
            "effective_bus_multiplier_x": eff_bus_mult_x,
        }
        if native_stream_tel:
            rt_out.update(native_stream_tel)
        return rt_out

    def _collect_prefill_stats() -> dict[str, Any]:
        default_stats: dict[str, Any] = {
            "status": "idle",
            "tokens_total": 0,
            "tokens_reused_total": 0,
            "last_tok_per_sec": 0.0,
            "prefix_hit_rate": 0.0,
            "requests_total": 0,
        }
        pe = getattr(app.state, "prefill_engine", None)
        if pe is None:
            return default_stats
        fn = getattr(pe, "get_stats", None)
        if not callable(fn):
            return default_stats
        try:
            res = fn()
            return dict(res) if isinstance(res, dict) else default_stats
        except Exception as exc:
            out = dict(default_stats)
            out["status"] = "error"
            out["error"] = str(exc)
            return out

    def _collect_supercluster_status() -> dict[str, Any]:
        default_status: dict[str, Any] = {
            "status": "idle",
            "active_workers": 0,
            "dead_workers": 0,
            "total_workers": 0,
            "nvme_streamed_stages": 0,
            "wire_bytes_sent": 0,
            "raw_fp32_bytes": 0,
            "wire_compression_ratio": 1.0,
            "stage_latencies_ms": [],
            "failover_events": 0,
            "bytes_streamed_from_disk": 0,
        }
        sc = getattr(app.state, "supercluster", None)
        if sc is None:
            return default_status
        fn = getattr(sc, "status", None)
        if not callable(fn):
            return default_status
        try:
            res = fn()
            return dict(res) if isinstance(res, dict) else default_status
        except Exception as exc:
            out = dict(default_status)
            out["status"] = "error"
            out["error"] = str(exc)
            return out

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": f"nexus-{CODENAME.lower()}",
            "version": __version__,
            "codename": CODENAME,
            "model": app.state.model_name,
            "native_lib": native_available,
            "isa": isa_name(),
            "auth_enabled": bool(app.state.api_key),
            "uptime_s": round(max(0.0, time.time() - started_at), 2),
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        rt = _collect_runtime_telemetry()
        total_reqs = (
            counters["chat_requests"]
            + counters["messages_requests"]
            + counters["image_requests"]
            + counters["audio_requests"]
            + counters["onnx_requests"]
        )
        ttft_p50 = _percentile(list(ttft_samples_s), 50.0)
        ttft_p95 = _percentile(list(ttft_samples_s), 95.0)
        itl_p50 = _percentile(list(itl_samples_s), 50.0)
        itl_p95 = _percentile(list(itl_samples_s), 95.0)

        lines = [
            "# HELP nexus_requests_total Total inference API requests handled.",
            "# TYPE nexus_requests_total counter",
            f"nexus_requests_total {total_reqs}",
            "# HELP nexus_tokens_generated_total Total generated tokens emitted.",
            "# TYPE nexus_tokens_generated_total counter",
            f"nexus_tokens_generated_total {counters['tokens_generated_total']}",
            "# HELP nexus_ttft_seconds Time to first token latency in seconds.",
            "# TYPE nexus_ttft_seconds gauge",
            f'nexus_ttft_seconds{{quantile="0.5"}} {ttft_p50:.6f}',
            f'nexus_ttft_seconds{{quantile="0.95"}} {ttft_p95:.6f}',
            "# HELP nexus_itl_seconds Inter-token latency in seconds.",
            "# TYPE nexus_itl_seconds gauge",
            f'nexus_itl_seconds{{quantile="0.5"}} {itl_p50:.6f}',
            f'nexus_itl_seconds{{quantile="0.95"}} {itl_p95:.6f}',
            "# HELP nexus_spec_acceptance_ratio Speculative decoding acceptance ratio.",
            "# TYPE nexus_spec_acceptance_ratio gauge",
            f"nexus_spec_acceptance_ratio {rt['spec_acceptance_ratio']:.6f}",
            "# HELP nexus_kv_memory_bytes KV cache memory footprint in bytes.",
            "# TYPE nexus_kv_memory_bytes gauge",
            f"nexus_kv_memory_bytes {rt['kv_memory_bytes']}",
            "# HELP nexus_nxar_vault_bytes Cold NXAR vault stored size in bytes.",
            "# TYPE nexus_nxar_vault_bytes gauge",
            f"nexus_nxar_vault_bytes {rt['nxar_vault_bytes']}",
            "# HELP nexus_thrash_guard_state ThrashGuardFSM state (0=NORMAL,1=SUSPECT,2=BYPASS_RAW).",
            "# TYPE nexus_thrash_guard_state gauge",
            f"nexus_thrash_guard_state {rt['thrash_guard_state_num']}",
            "# HELP nexus_mesh_peers_alive Alive mesh peer worker count.",
            "# TYPE nexus_mesh_peers_alive gauge",
            f"nexus_mesh_peers_alive {rt['mesh_peers_alive']}",
            "# HELP nexus_mesh_failovers_total Total mesh failover events.",
            "# TYPE nexus_mesh_failovers_total counter",
            f"nexus_mesh_failovers_total {rt['mesh_failovers_total']}",
            "# HELP nexus_tier_migrations_total Total vault tier migration operations.",
            "# TYPE nexus_tier_migrations_total counter",
            f"nexus_tier_migrations_total {rt['tier_migrations_total']}",
            "# HELP nexus_fidelity_mode Runtime fidelity certification mode (2=LOSSLESS_BIT_EXACT,1=BOUNDED_CERTIFIED,0=QUANTIZED_FAST).",
            "# TYPE nexus_fidelity_mode gauge",
            f"nexus_fidelity_mode {rt['fidelity_mode_num']}",
            "# HELP nexus_kv_crc32_failures_total Total disk KV cache CRC32 integrity failures.",
            "# TYPE nexus_kv_crc32_failures_total counter",
            f"nexus_kv_crc32_failures_total {rt['kv_crc32_failures_total']}",
            "# HELP nexus_degeneration_events_total Total degeneration guard termination events.",
            "# TYPE nexus_degeneration_events_total counter",
            f"nexus_degeneration_events_total {rt['degeneration_events_total']}",
            "# HELP nexus_cross_turn_loops_broken_total Total cross-turn tool loops broken by guard.",
            "# TYPE nexus_cross_turn_loops_broken_total counter",
            f"nexus_cross_turn_loops_broken_total {counters['cross_turn_loops_broken_total']}",
            "# HELP nexus_cjk_bleed_detected_total Total CJK bleed detections on non-CJK prompts.",
            "# TYPE nexus_cjk_bleed_detected_total counter",
            f"nexus_cjk_bleed_detected_total {counters['cjk_bleed_detected_total']}",
            "# HELP nexus_nan_inf_logits_total Total non-finite NaN/Inf logit detections.",
            "# TYPE nexus_nan_inf_logits_total counter",
            f"nexus_nan_inf_logits_total {rt['nan_inf_logits_total']}",
            "# HELP nexus_moe_cache_hit_rate MoE expert hypervisor tier0+tier1 cache hit rate.",
            "# TYPE nexus_moe_cache_hit_rate gauge",
            f"nexus_moe_cache_hit_rate {rt['moe_cache_hit_rate']:.6f}",
            "# HELP nexus_mla_kv_compression_ratio MLA latent KV compression ratio vs multi-head FP16 KV.",
            "# TYPE nexus_mla_kv_compression_ratio gauge",
            f"nexus_mla_kv_compression_ratio {rt['mla_kv_compression_ratio']:.6f}",
            "# HELP nexus_selfspec_tokens_per_verify Mean exact tokens emitted per self-speculative verify step.",
            "# TYPE nexus_selfspec_tokens_per_verify gauge",
            f"nexus_selfspec_tokens_per_verify {rt['selfspec_tokens_per_verify']:.6f}",
            "# HELP nexus_e2e_speedup_vs_ar End-to-end decoding speedup relative to autoregressive baseline.",
            "# TYPE nexus_e2e_speedup_vs_ar gauge",
            f"nexus_e2e_speedup_vs_ar {rt['e2e_speedup_vs_ar']:.6f}",
        ]
        for ns_key, ns_prom, ns_type, ns_help in _NATIVE_STREAM_TELEMETRY_SPEC:
            if ns_key in rt or ns_key in _ALWAYS_EXPORT_V56_TELEMETRY_KEYS:
                lines.extend([
                    f"# HELP {ns_prom} {ns_help}",
                    f"# TYPE {ns_prom} {ns_type}",
                    f"{ns_prom} {int(rt.get(ns_key, 0))}",
                ])
        active_batch_seqs = 0
        cs_obj = getattr(app.state, "continuous_scheduler", None)
        if cs_obj is not None and callable(getattr(cs_obj, "stats", None)):
            try:
                active_batch_seqs = int(cs_obj.stats().get("active_seqs", 0))
            except Exception:
                active_batch_seqs = 0
        lines.extend([
            "# HELP nexus_effective_bus_multiplier Effective speculative bus multiplier ratio (NOT physical wire widening).",
            "# TYPE nexus_effective_bus_multiplier gauge",
            f"nexus_effective_bus_multiplier {float(rt.get('effective_bus_multiplier_x', 0.0)):.2f}",
            "# HELP nexus_continuous_batch_active_seqs Active sequences currently running in ContinuousBatchScheduler.",
            "# TYPE nexus_continuous_batch_active_seqs gauge",
            f"nexus_continuous_batch_active_seqs {active_batch_seqs}",
            "# HELP nexus_disconnect_cancels_total Total requests cancelled by sub-250ms client-disconnect watcher.",
            "# TYPE nexus_disconnect_cancels_total counter",
            f"nexus_disconnect_cancels_total {int(counters['disconnect_cancels_total'])}",
        ])
        active_pool: NexusModelPool | None = app.state.pool
        sched_running = 0
        sched_waiting = 0
        sched_kv_util = 0.0
        sched_prefix_hit = 0.0
        sched_preemptions = 0
        sched_zombies = 0
        if active_pool is not None:
            sched_stats_list: list[tuple[str, dict[str, Any]]] = []
            for sl in active_pool.slots():
                if sl.scheduler is not None:
                    ss = sl.scheduler.stats()
                    sched_stats_list.append((_prom_escape(sl.spec.id), ss))
                    sched_running += int(ss["running_seqs"])
                    sched_waiting += int(ss["waiting_seqs"])
                    sched_kv_util = max(sched_kv_util, float(ss["kv_util"]))
                    sched_prefix_hit = max(sched_prefix_hit, float(ss["prefix_hit_ratio"]))
                    sched_preemptions += int(ss["preemptions_total"])
                    sched_zombies += int(ss.get("zombies_reaped_total", 0))
            lines.extend([
                "# HELP nexus_sched_running_seqs Running sequences in paged continuous-batching schedulers.",
                "# TYPE nexus_sched_running_seqs gauge",
                f"nexus_sched_running_seqs {sched_running}",
                "# HELP nexus_sched_waiting_seqs Waiting sequences in paged continuous-batching schedulers.",
                "# TYPE nexus_sched_waiting_seqs gauge",
                f"nexus_sched_waiting_seqs {sched_waiting}",
                "# HELP nexus_sched_kv_util Paged KV block pool utilization ratio.",
                "# TYPE nexus_sched_kv_util gauge",
                f"nexus_sched_kv_util {sched_kv_util:.6f}",
                "# HELP nexus_sched_prefix_hit_ratio Paged KV prefix cache hit ratio.",
                "# TYPE nexus_sched_prefix_hit_ratio gauge",
                f"nexus_sched_prefix_hit_ratio {sched_prefix_hit:.6f}",
                "# HELP nexus_sched_preemptions_total Total scheduler preemptions triggered at watermark.",
                "# TYPE nexus_sched_preemptions_total counter",
                f"nexus_sched_preemptions_total {sched_preemptions}",
                "# HELP nexus_sched_zombies_reaped_total Total cancelled zombie sequences reaped by scheduler.",
                "# TYPE nexus_sched_zombies_reaped_total counter",
                f"nexus_sched_zombies_reaped_total {sched_zombies}",
            ])
            for ml_s, ss in sched_stats_list:
                lines.extend([
                    f'nexus_sched_running_seqs{{model="{ml_s}"}} {ss["running_seqs"]}',
                    f'nexus_sched_waiting_seqs{{model="{ml_s}"}} {ss["waiting_seqs"]}',
                    f'nexus_sched_kv_util{{model="{ml_s}"}} {float(ss["kv_util"]):.6f}',
                    f'nexus_sched_prefix_hit_ratio{{model="{ml_s}"}} {float(ss["prefix_hit_ratio"]):.6f}',
                    f'nexus_sched_preemptions_total{{model="{ml_s}"}} {ss["preemptions_total"]}',
                ])
            lines.extend([
                "# HELP nexus_pool_ram_used_bytes Estimated RAM used by loaded pooled models.",
                "# TYPE nexus_pool_ram_used_bytes gauge",
                f"nexus_pool_ram_used_bytes {active_pool.used_ram_bytes()}",
                "# HELP nexus_pool_vram_used_bytes Estimated VRAM used by loaded pooled models.",
                "# TYPE nexus_pool_vram_used_bytes gauge",
                f"nexus_pool_vram_used_bytes {active_pool.used_vram_bytes()}",
            ])
            for sl in active_pool.slots():
                ml = _prom_escape(sl.spec.id)
                mod_l = _prom_escape(sl.spec.modality)
                sinfo = active_pool.slot_info(sl)
                srt = sinfo["runtime"]
                sl_reqs = (
                    sl.counters["chat_requests"]
                    + sl.counters["messages_requests"]
                    + sl.counters["image_requests"]
                    + sl.counters["audio_requests"]
                    + sl.counters["onnx_requests"]
                )
                lines.extend([
                    f'nexus_requests_total{{model="{ml}",modality="{mod_l}"}} {sl_reqs}',
                    f'nexus_tokens_generated_total{{model="{ml}"}} {sl.counters["tokens_generated_total"]}',
                    f'nexus_ttft_seconds{{model="{ml}",quantile="0.5"}} {_percentile(list(sl.ttft_s), 50.0):.6f}',
                    f'nexus_ttft_seconds{{model="{ml}",quantile="0.95"}} {_percentile(list(sl.ttft_s), 95.0):.6f}',
                    f'nexus_itl_seconds{{model="{ml}",quantile="0.5"}} {_percentile(list(sl.itl_s), 50.0):.6f}',
                    f'nexus_itl_seconds{{model="{ml}",quantile="0.95"}} {_percentile(list(sl.itl_s), 95.0):.6f}',
                    f'nexus_spec_acceptance_ratio{{model="{ml}"}} {srt["spec_acceptance_ratio"]:.6f}',
                    f'nexus_kv_memory_bytes{{model="{ml}"}} {srt["kv_memory_bytes"]}',
                    f'nexus_nxar_vault_bytes{{model="{ml}"}} {srt["nxar_vault_bytes"]}',
                    f'nexus_fidelity_mode{{model="{ml}"}} {_FIDELITY_MODE_MAP.get(str(srt["fidelity_mode"]).upper(), 0)}',
                    f'nexus_kv_crc32_failures_total{{model="{ml}"}} {srt["kv_crc32_failures_total"]}',
                    f'nexus_degeneration_events_total{{model="{ml}"}} {sinfo["degeneration_guard"]["events_total"]}',
                    f'nexus_nan_inf_logits_total{{model="{ml}"}} {srt["nan_inf_logits_total"]}',
                    f'nexus_model_loaded{{model="{ml}"}} {1 if sl.state == "loaded" else 0}',
                    f'nexus_model_active_requests{{model="{ml}"}} {sl.active_refs}',
                    f'nexus_model_evictions_total{{model="{ml}"}} {sl.evictions_total}',
                    f'nexus_model_load_seconds{{model="{ml}"}} {sl.load_seconds:.6f}',
                ])
        else:
            ml = _prom_escape(app.state.model_name)
            lines.extend([
                f'nexus_requests_total{{model="{ml}",modality="llm"}} {total_reqs}',
                f'nexus_tokens_generated_total{{model="{ml}"}} {counters["tokens_generated_total"]}',
                f'nexus_model_loaded{{model="{ml}"}} {1 if app.state.backend is not None else 0}',
                f'nexus_model_active_requests{{model="{ml}"}} 0',
                f'nexus_model_evictions_total{{model="{ml}"}} 0',
                f'nexus_model_load_seconds{{model="{ml}"}} 0.000000',
            ])
        pv_obj = getattr(app.state, "prefix_vault", None)
        if pv_obj is not None and hasattr(pv_obj, "stats") and callable(pv_obj.stats):
            try:
                pvs = pv_obj.stats()
                if isinstance(pvs, dict):
                    lines.extend([
                        "# HELP nexus_prefix_slots_count Active persisted NXPS4200 prefix slots.",
                        "# TYPE nexus_prefix_slots_count gauge",
                        f"nexus_prefix_slots_count {int(pvs.get('slots', 0))}",
                        "# HELP nexus_prefix_slot_saves_total Total PrefixSlotVault saves.",
                        "# TYPE nexus_prefix_slot_saves_total counter",
                        f"nexus_prefix_slot_saves_total {int(pvs.get('saves_total', 0))}",
                        "# HELP nexus_prefix_slot_restores_total Total PrefixSlotVault restores.",
                        "# TYPE nexus_prefix_slot_restores_total counter",
                        f"nexus_prefix_slot_restores_total {int(pvs.get('restores_total', 0))}",
                        "# HELP nexus_prefix_slot_hits_total Total PrefixSlotVault prefix match hits.",
                        "# TYPE nexus_prefix_slot_hits_total counter",
                        f"nexus_prefix_slot_hits_total {int(pvs.get('prefix_hits', 0))}",
                        "# HELP nexus_prefix_slot_misses_total Total PrefixSlotVault prefix match misses.",
                        "# TYPE nexus_prefix_slot_misses_total counter",
                        f"nexus_prefix_slot_misses_total {int(pvs.get('prefix_misses', 0))}",
                        "# HELP nexus_prefix_slot_ssm_slab_bytes SSM state slab footprint in bytes.",
                        "# TYPE nexus_prefix_slot_ssm_slab_bytes gauge",
                        f"nexus_prefix_slot_ssm_slab_bytes {int(pvs.get('ssm_slab_bytes', 0))}",
                        "# HELP nexus_prefix_slot_crc_failures_total Total PrefixSlotVault CRC32 failures.",
                        "# TYPE nexus_prefix_slot_crc_failures_total counter",
                        f"nexus_prefix_slot_crc_failures_total {int(pvs.get('crc_failures', 0))}",
                    ])
            except Exception:
                pass
        pf_stats = _collect_prefill_stats()
        sc_stats = _collect_supercluster_status()
        lines.extend([
            "# HELP nexus_prefill_tokens_total Total prompt prefill tokens processed.",
            "# TYPE nexus_prefill_tokens_total counter",
            f"nexus_prefill_tokens_total {int(pf_stats.get('tokens_total', 0))}",
            "# HELP nexus_prefill_tokens_reused_total Total prompt prefill tokens reused from cache.",
            "# TYPE nexus_prefill_tokens_reused_total counter",
            f"nexus_prefill_tokens_reused_total {int(pf_stats.get('tokens_reused_total', 0))}",
            "# HELP nexus_prefill_last_tok_per_sec Last prefill pass throughput in tokens per second.",
            "# TYPE nexus_prefill_last_tok_per_sec gauge",
            f"nexus_prefill_last_tok_per_sec {float(pf_stats.get('last_tok_per_sec', 0.0)):.6f}",
            "# HELP nexus_supercluster_active_workers Active worker nodes in the local-cloud supercluster.",
            "# TYPE nexus_supercluster_active_workers gauge",
            f"nexus_supercluster_active_workers {int(sc_stats.get('active_workers', 0))}",
            "# HELP nexus_supercluster_failover_events_total Total supercluster stage failover events.",
            "# TYPE nexus_supercluster_failover_events_total counter",
            f"nexus_supercluster_failover_events_total {int(sc_stats.get('failover_events', 0))}",
            "# HELP nexus_supercluster_wire_compression_ratio Supercluster activation wire compression ratio vs FP32.",
            "# TYPE nexus_supercluster_wire_compression_ratio gauge",
            f"nexus_supercluster_wire_compression_ratio {float(sc_stats.get('wire_compression_ratio', 1.0)):.6f}",
            "# HELP nexus_sse_heartbeats_total Total JSON SSE idle heartbeat chunks emitted.",
            "# TYPE nexus_sse_heartbeats_total counter",
            f"nexus_sse_heartbeats_total {counters['sse_heartbeats_total']}",
            "# HELP nexus_prefill_cancellations_total Total prefill requests aborted on client disconnect.",
            "# TYPE nexus_prefill_cancellations_total counter",
            f"nexus_prefill_cancellations_total {int(rt.get('prefill_cancellations_total', counters['prefill_cancellations_total']))}",
            "# HELP nexus_first_read_ingests_total Total oversized documents condensed via first-read ingestor.",
            "# TYPE nexus_first_read_ingests_total counter",
            f"nexus_first_read_ingests_total {counters['first_read_ingests_total']}",
            "# HELP nexus_first_read_tokens_saved_total Total estimated prompt tokens avoided via first-read indexing.",
            "# TYPE nexus_first_read_tokens_saved_total counter",
            f"nexus_first_read_tokens_saved_total {counters['first_read_tokens_saved_total']}",
            "# HELP nexus_multimodal_ingests_total Total multimodal artifacts ingested via universal first-read pipeline.",
            "# TYPE nexus_multimodal_ingests_total counter",
            f"nexus_multimodal_ingests_total {counters['multimodal_ingests_total']}",
            "# HELP nexus_multimodal_units_saved_total Total multimodal patch/frame/token units avoided via lossless dedup & compression.",
            "# TYPE nexus_multimodal_units_saved_total counter",
            f"nexus_multimodal_units_saved_total {counters['multimodal_units_saved_total']}",
            "# HELP nexus_effective_input_multiplier Effective input work-avoidance multiplier across multimodal and prefix pipelines.",
            "# TYPE nexus_effective_input_multiplier gauge",
            f"nexus_effective_input_multiplier {float(rt.get('effective_input_multiplier', 1.0)):.6f}",
            "# HELP nexus_responses_requests_total Total OpenAI /v1/responses requests handled.",
            "# TYPE nexus_responses_requests_total counter",
            f"nexus_responses_requests_total {counters['responses_requests']}",
            "# HELP nexus_compact_requests_total Total /v1/compact requests handled.",
            "# TYPE nexus_compact_requests_total counter",
            f"nexus_compact_requests_total {counters['compact_requests']}",
            "# HELP nexus_gpu_resident_graph_calls_total Total GPU resident-graph execution calls.",
            "# TYPE nexus_gpu_resident_graph_calls_total counter",
            f"nexus_gpu_resident_graph_calls_total {int(rt.get('gpu_resident_graph_calls', 0))}",
            "# HELP nexus_gpu_resident_syncs_saved_total Total host-device syncs saved by GPU resident graphs.",
            "# TYPE nexus_gpu_resident_syncs_saved_total counter",
            f"nexus_gpu_resident_syncs_saved_total {int(rt.get('gpu_resident_syncs_saved', 0))}",
            "# HELP nexus_mmap_sliding_unmaps_total Total sliding-window mmap unmap operations.",
            "# TYPE nexus_mmap_sliding_unmaps_total counter",
            f"nexus_mmap_sliding_unmaps_total {int(rt.get('mmap_sliding_unmaps', 0))}",
            "# HELP nexus_spec_pair_accepted_total Total draft tokens accepted by SpeculativePairRunner.",
            "# TYPE nexus_spec_pair_accepted_total counter",
            f"nexus_spec_pair_accepted_total {int(rt.get('spec_pair_accepted', 0))}",
            "# HELP nexus_embeddings_requests_total Total /v1/embeddings requests handled.",
            "# TYPE nexus_embeddings_requests_total counter",
            f"nexus_embeddings_requests_total {counters['embeddings_requests_total']}",
            "# HELP nexus_dsml_tool_calls_parsed_total Total parallel DSML/universal tool calls parsed.",
            "# TYPE nexus_dsml_tool_calls_parsed_total counter",
            f"nexus_dsml_tool_calls_parsed_total {int(counters['dsml_tool_calls_parsed_total']) + int(rt.get('dsml_tool_calls_parsed_total', 0))}",
            "# HELP nexus_reasoning_loop_recoveries_total Total reasoning-loop degeneration recoveries performed.",
            "# TYPE nexus_reasoning_loop_recoveries_total counter",
            f"nexus_reasoning_loop_recoveries_total {int(counters['reasoning_loop_recoveries_total']) + int(rt.get('reasoning_loop_recoveries_total', 0))}",
        ])
        nr = getattr(app.state, "nexter_runtime", None)
        if nr is not None and callable(getattr(nr, "prometheus_metrics", None)):
            try:
                nr_prom = nr.prometheus_metrics()
                if isinstance(nr_prom, str) and nr_prom.strip():
                    lines.extend(nr_prom.strip().splitlines())
            except Exception:
                pass
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            models = [active_pool.slot_info(sl) for sl in active_pool.slots()]
            return {"object": "list", "data": models}
        now = int(time.time())
        rt = _collect_runtime_telemetry()
        has_vision = bool(
            app.state.vision_accelerator is not None
            or getattr(app.state.backend, "has_vision", False)
            or getattr(app.state.backend, "mmproj_path", None)
        )
        models = [
            {
                "id": app.state.model_name,
                "object": "model",
                "created": now,
                "owned_by": "nexus",
                "loaded": app.state.backend is not None,
                "active_requests": 0,
                "fidelity_mode": rt["fidelity_mode"],
                "est_ram_bytes": 0,
                "est_vram_bytes": 0,
                "modalities": ["text", "image"] if has_vision else ["text"],
                "capabilities": {
                    "text": True,
                    "tools": True,
                    "vision": has_vision,
                    "image_generation": app.state.diffusion_backend is not None,
                    "audio_transcription": app.state.audio_backend is not None,
                },
            }
        ]
        return {"object": "list", "data": models}

    @app.post("/v1/models/load")
    async def admin_load_model(request: Request) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is None:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "No NexusModelPool attached."}},
            )
        body = await request.json()
        model_id = str(body.get("model") or body.get("id") or "").strip()
        try:
            slot = await active_pool.load_model(model_id)
        except ModelNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
        except PoolExhaustedError as exc:
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                headers={"Retry-After": "1"},
            )
        return active_pool.slot_info(slot)

    @app.post("/v1/models/prefetch")
    async def admin_prefetch_model(request: Request) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is None:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "No NexusModelPool attached."}},
            )
        body = await request.json()
        model_id = str(body.get("model") or body.get("id") or "").strip()
        try:
            info = active_pool.prefetch_model(model_id)
        except ModelNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
        return JSONResponse(status_code=202, content=info)

    @app.post("/v1/models/unload")
    async def admin_unload_model(request: Request) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is None:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "No NexusModelPool attached."}},
            )
        body = await request.json()
        model_id = str(body.get("model") or body.get("id") or "").strip()
        force = bool(body.get("force", False))
        try:
            unloaded = await active_pool.unload_model(model_id, force=force)
        except ModelNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
        return {"model": model_id, "unloaded": unloaded}

    @app.get("/v1/models/{model_id}")
    async def get_model_detail(model_id: str) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            try:
                slot = active_pool.resolve(model_id)
            except ModelNotFoundError as exc:
                return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
            return active_pool.slot_info(slot)
        if model_id != app.state.model_name:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "model_not_found", "message": f"Unknown model {model_id!r}"}},
            )
        rt = _collect_runtime_telemetry()
        return {
            "id": app.state.model_name,
            "object": "model",
            "owned_by": "nexus",
            "loaded": app.state.backend is not None,
            "active_requests": 0,
            "fidelity_mode": rt["fidelity_mode"],
        }

    @app.get("/v1/nexus/prefill/stats")
    async def nexus_prefill_stats() -> dict[str, Any]:
        return _collect_prefill_stats()

    @app.get("/v1/nexus/supercluster/status")
    async def nexus_supercluster_status() -> dict[str, Any]:
        return _collect_supercluster_status()

    @app.get("/v1/nexus/stats")
    async def nexus_stats() -> dict[str, Any]:
        ttft_list = list(ttft_samples_s)
        itl_list = list(itl_samples_s)
        rt_stats = _collect_runtime_telemetry()
        out: dict[str, Any] = {
            "version": __version__,
            "codename": CODENAME,
            "model": app.state.model_name,
            "uptime_s": round(max(0.0, time.time() - started_at), 2),
            "native_lib": native_available,
            "isa": isa_name(),
            "requests": dict(counters),
            "latency": {
                "ttft_p50_ms": round(_percentile(ttft_list, 50.0) * 1000.0, 3),
                "ttft_p95_ms": round(_percentile(ttft_list, 95.0) * 1000.0, 3),
                "itl_p50_ms": round(_percentile(itl_list, 50.0) * 1000.0, 3),
                "itl_p95_ms": round(_percentile(itl_list, 95.0) * 1000.0, 3),
            },
            "runtime": rt_stats,
            "moe_cache_hit_rate": rt_stats["moe_cache_hit_rate"],
            "mla_kv_compression_ratio": rt_stats["mla_kv_compression_ratio"],
            "selfspec_tokens_per_verify": rt_stats["selfspec_tokens_per_verify"],
            "e2e_speedup_vs_ar": rt_stats["e2e_speedup_vs_ar"],
        }
        ns_snapshot = {
            ns_key: rt_stats[ns_key]
            for ns_key, _prom, _ptype, _help in _NATIVE_STREAM_TELEMETRY_SPEC
            if ns_key in rt_stats
        }
        if ns_snapshot:
            out["native_streaming"] = ns_snapshot
        for label, obj in (
            ("text_backend", app.state.backend),
            ("diffusion", app.state.diffusion_backend),
            ("audio", app.state.audio_backend),
            ("vision", app.state.vision_accelerator),
        ):
            if obj is not None and hasattr(obj, "stats") and callable(obj.stats):
                try:
                    out[label] = obj.stats()
                except Exception as exc:
                    out[label] = {"error": str(exc)}
            else:
                out[label] = {"attached": obj is not None}

        if app.state.vault is not None and hasattr(app.state.vault, "telemetry"):
            try:
                out["vault"] = app.state.vault.telemetry()
            except Exception as exc:
                out["vault"] = {"error": str(exc)}
        nr = getattr(app.state, "nexter_runtime", None)
        if nr is not None:
            try:
                ns_fn = getattr(nr, "telemetry_snapshot", None) or getattr(nr, "status", None)
                out["nexter"] = ns_fn() if callable(ns_fn) else {"attached": True}
            except Exception as exc:
                out["nexter"] = {"error": str(exc)}
        be_stats = out.get("text_backend") if isinstance(out.get("text_backend"), dict) else {}
        if isinstance(be_stats.get("gpu_stats_v4"), Mapping):
            out["gpu_stats_v4"] = dict(be_stats["gpu_stats_v4"])
        if isinstance(be_stats.get("gpu_stats_v5"), Mapping):
            out["gpu_stats_v5"] = dict(be_stats["gpu_stats_v5"])
        else:
            out["gpu_stats_v5"] = _stream_gpu_stats_v5_to_dict(None)
        if isinstance(be_stats.get("gpu_stats_v6"), Mapping):
            out["gpu_stats_v6"] = dict(be_stats["gpu_stats_v6"])
        else:
            out["gpu_stats_v6"] = _stream_gpu_stats_v6_to_dict(None, v5_base=out["gpu_stats_v5"])
        if isinstance(be_stats.get("gpu_stats_v7"), Mapping):
            out["gpu_stats_v7"] = dict(be_stats["gpu_stats_v7"])
        else:
            out["gpu_stats_v7"] = _stream_gpu_stats_v7_to_dict(None, v6_base=out["gpu_stats_v6"])
        if isinstance(be_stats.get("gpu_stats_v8"), Mapping):
            out["gpu_stats_v8"] = dict(be_stats["gpu_stats_v8"])
        else:
            out["gpu_stats_v8"] = _stream_gpu_stats_v8_to_dict(None, v7_base=out["gpu_stats_v7"])
        if isinstance(be_stats.get("gpu_stats_v9"), Mapping):
            out["gpu_stats_v9"] = dict(be_stats["gpu_stats_v9"])
        else:
            out["gpu_stats_v9"] = _stream_gpu_stats_v9_to_dict(None, v8_base=out["gpu_stats_v8"])
        if isinstance(be_stats.get("gpu_stats_v10"), Mapping):
            out["gpu_stats_v10"] = dict(be_stats["gpu_stats_v10"])
        else:
            out["gpu_stats_v10"] = _stream_gpu_stats_v10_to_dict(None, v9_base=out["gpu_stats_v9"])
        cs_obj = getattr(app.state, "continuous_scheduler", None)
        out["continuous_scheduler"] = (
            cs_obj.stats()
            if (cs_obj is not None and callable(getattr(cs_obj, "stats", None)))
            else {"active_seqs": 0, "max_batch_size": 32}
        )
        out["batch_caps"] = (
            cs_obj.get_batch_caps()
            if (cs_obj is not None and callable(getattr(cs_obj, "get_batch_caps", None)))
            else {
                "max_slots": 32,
                "feature_mask": 0,
                "supports_ple": False,
                "supports_shared_kv": False,
                "supports_ssm": False,
                "supports_mla": False,
            }
        )
        out["dsml_tool_calls_parsed_total"] = int(counters["dsml_tool_calls_parsed_total"]) + int(be_stats.get("dsml_tool_calls_parsed_total", 0) or 0)
        out["reasoning_loop_recoveries_total"] = int(counters["reasoning_loop_recoveries_total"]) + int(be_stats.get("reasoning_loop_recoveries_total", 0) or 0)
        out["effective_bus_multiplier_x"] = float(
            be_stats.get(
                "effective_bus_multiplier_x",
                out["gpu_stats_v7"].get("effective_bus_multiplier_x", 0.0),
            )
            or 0.0
        )
        be_pv = be_stats.get("prefix_vault") if isinstance(be_stats.get("prefix_vault"), Mapping) else None
        if app.state.prefix_vault is not None and hasattr(app.state.prefix_vault, "stats") and callable(app.state.prefix_vault.stats):
            try:
                pv_merged = dict(app.state.prefix_vault.stats())
                if be_pv is not None:
                    for pv_k, pv_v in be_pv.items():
                        pv_merged.setdefault(pv_k, pv_v)
                out["prefix_vault"] = pv_merged
            except Exception as exc:
                out["prefix_vault"] = {"error": str(exc)}
        elif be_pv is not None:
            out["prefix_vault"] = _extract_prefix_vault_stats(be_stats)
        else:
            out["prefix_vault"] = {"available": False}
        if app.state.cloud_cube is not None and hasattr(app.state.cloud_cube, "snapshot"):
            try:
                out["mesh"] = app.state.cloud_cube.snapshot()
            except Exception as exc:
                out["mesh"] = {"error": str(exc)}
        elif app.state.coordinator is not None and hasattr(app.state.coordinator, "wire_stats"):
            try:
                out["mesh"] = app.state.coordinator.wire_stats()
            except Exception as exc:
                out["mesh"] = {"error": str(exc)}

        fc_out = be_stats.get("fidelity_certificate")
        if fc_out is None:
            state_fc = getattr(app.state, "fidelity_certificate", None) or getattr(app.state.backend, "fidelity_certificate", None)
            if isinstance(state_fc, dict):
                fc_out = state_fc
            elif hasattr(state_fc, "to_dict") and callable(state_fc.to_dict):
                try:
                    fc_out = state_fc.to_dict()
                except Exception as exc:
                    fc_out = {"error": str(exc)}
            else:
                fc_out = {"available": False, "mode": out["runtime"]["fidelity_mode"]}
        out["fidelity_certificate"] = fc_out

        kv_disk_out = be_stats.get("kv_disk")
        if kv_disk_out is None:
            state_kvd = getattr(app.state, "kv_disk", None)
            if isinstance(state_kvd, dict):
                kv_disk_out = state_kvd
            elif state_kvd is not None and hasattr(state_kvd, "stats") and callable(state_kvd.stats):
                try:
                    kv_disk_out = state_kvd.stats()
                except Exception as exc:
                    kv_disk_out = {"error": str(exc)}
            else:
                kv_disk_out = {"available": False, "crc32_failures_total": out["runtime"]["kv_crc32_failures_total"]}
        out["kv_disk"] = kv_disk_out

        dg_raw = be_stats.get("degeneration_guard")
        if not isinstance(dg_raw, dict):
            dg_raw = be_stats.get("guard")
        dg_be = dg_raw if isinstance(dg_raw, dict) else {}
        dg_out = dict(dg_be)
        dg_out.setdefault("available", _degeneration_guard_available())
        dg_out["events_total"] = out["runtime"]["degeneration_events_total"]
        out["degeneration_guard"] = dg_out
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            out["models"] = {sl.spec.id: active_pool.slot_info(sl) for sl in active_pool.slots()}
            out["pool"] = {
                "max_ram_bytes": active_pool.max_ram_bytes,
                "used_ram_bytes": active_pool.used_ram_bytes(),
                "max_vram_bytes": active_pool.max_vram_bytes,
                "used_vram_bytes": active_pool.used_vram_bytes(),
                "max_loaded": active_pool.max_loaded,
                "loaded_count": active_pool.loaded_count(),
                "eviction_policy": active_pool.eviction_policy,
            }
        return out

    def _prefix_slot_to_dict(ckpt: Any) -> dict[str, Any]:
        sh = getattr(ckpt, "slot_hash", b"")
        ph = getattr(ckpt, "parent_hash", b"")
        return {
            "slot_id": getattr(ckpt, "slot_id", ""),
            "slot_hash": sh.hex() if isinstance(sh, (bytes, bytearray)) else str(sh),
            "parent_slot_id": getattr(ckpt, "parent_slot_id", None),
            "parent_hash": ph.hex() if isinstance(ph, (bytes, bytearray)) else str(ph),
            "model_fingerprint": getattr(ckpt, "model_fingerprint", ""),
            "kv_mode": getattr(ckpt, "kv_mode", ""),
            "page_size": int(getattr(ckpt, "page_size", 0)),
            "num_layers": int(getattr(ckpt, "num_layers", 0)),
            "num_kv_heads": int(getattr(ckpt, "num_kv_heads", 0)),
            "head_dim": int(getattr(ckpt, "head_dim", 0)),
            "prefix_tokens": int(getattr(ckpt, "prefix_tokens", 0)),
            "parent_tokens": int(getattr(ckpt, "parent_tokens", 0)),
            "delta_blocks": int(getattr(ckpt, "delta_blocks", 0)),
            "tail_tokens": int(getattr(ckpt, "tail_tokens", 0)),
            "has_ssm_state": bool(getattr(ckpt, "has_ssm_state", False)),
            "ssm_codec_id": int(getattr(ckpt, "ssm_codec_id", 0)),
            "ssm_raw_bytes": int(getattr(ckpt, "ssm_raw_bytes", 0)),
            "ssm_comp_bytes": int(getattr(ckpt, "ssm_comp_bytes", 0)),
            "ssm_slab_off": int(getattr(ckpt, "ssm_slab_off", 0)),
            "ssm_crc32": int(getattr(ckpt, "ssm_crc32", 0)),
            "metadata": dict(getattr(ckpt, "metadata", {}) or {}),
            "created_at_s": float(getattr(ckpt, "created_at_s", 0.0)),
        }

    def _prefix_vault_unavailable() -> JSONResponse:
        return JSONResponse(
            status_code=501,
            content={"error": {"type": "not_implemented", "message": "PrefixSlotVault is not configured."}},
        )

    @app.post("/v1/nexus/prefix/warm")
    async def nexus_prefix_warm(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": {"type": "invalid_request_error", "message": "Invalid JSON body."}},
            )
        if not isinstance(body, Mapping):
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": {"type": "invalid_request_error", "message": "Request body must be a JSON object."}},
            )
        target: Any = None
        if body.get("messages") is not None:
            msgs = body.get("messages")
            if not isinstance(msgs, list) or len(msgs) == 0:
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "error": {"type": "invalid_request_error", "message": "'messages' must be a non-empty list."}},
                )
            target = msgs
        elif body.get("text") is not None:
            txt = body.get("text")
            if not isinstance(txt, str) or not txt:
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "error": {"type": "invalid_request_error", "message": "'text' must be a non-empty string."}},
                )
            target = txt
        else:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": {"type": "invalid_request_error", "message": "Provide 'messages' or 'text'."}},
            )
        label = str(body.get("label") or "")
        be = app.state.backend
        warm_fn = getattr(be, "warm_prefix", None) if be is not None else None
        if not callable(warm_fn):
            return JSONResponse(
                status_code=501,
                content={"ok": False, "reason": "backend_does_not_support_prefix_warm"},
            )
        res = warm_fn(target, label=label)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, dict):
            return res
        return {"ok": True, "result": res}

    @app.get("/v1/nexus/prefix/stats")
    async def nexus_prefix_stats() -> dict[str, Any]:
        be = app.state.backend
        if be is not None and hasattr(be, "stats") and callable(be.stats):
            try:
                bs = be.stats()
                if isinstance(bs, Mapping):
                    return _extract_prefix_vault_stats(bs)
            except Exception:
                pass
        return dict(_DEFAULT_PREFIX_VAULT_STATS)

    @app.post("/v1/nexus/documents/ingest")
    async def nexus_documents_ingest(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Invalid JSON body."}})
        if not isinstance(body, Mapping) or not isinstance(body.get("text"), str):
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Provide string field 'text'."}})
        res = app.state.doc_ingestor.ingest_and_condense(
            str(body["text"]),
            query=str(body.get("query") or ""),
            doc_id=(str(body["doc_id"]) if body.get("doc_id") is not None else None),
            target_tokens=max(128, int(body.get("target_tokens") or 900)),
        )
        if res.get("condensed"):
            counters["first_read_ingests_total"] += 1
            counters["first_read_tokens_saved_total"] += max(0, int(res["raw_tokens_est"]) - int(res["condensed_tokens_est"]))
        return res

    @app.post("/v1/nexus/documents/recall")
    async def nexus_documents_recall(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Invalid JSON body."}})
        if not isinstance(body, Mapping):
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Request body must be a JSON object."}})
        if body.get("doc_id") and body.get("start_line") is not None:
            doc_id = str(body["doc_id"])
            s_line = max(1, int(body.get("start_line") or 1))
            e_line = int(body["end_line"]) if body.get("end_line") is not None else None
            txt = app.state.doc_ingestor.doc_memory.get_lines(doc_id, start_line=s_line, end_line=e_line)
            return {"ok": bool(txt), "doc_id": doc_id, "start_line": s_line, "end_line": e_line, "text": txt}
        q = str(body.get("query") or "")
        top_k = max(1, min(32, int(body.get("top_k") or 4)))
        hits = app.state.doc_ingestor.doc_memory.recall(q, top_k=top_k)
        return {"ok": True, "query": q, "hits": hits}

    @app.get("/v1/nexus/documents/stats")
    async def nexus_documents_stats() -> dict[str, Any]:
        return app.state.doc_ingestor.stats()

    @app.post("/v1/nexus/multimodal/ingest")
    async def nexus_multimodal_ingest(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Invalid JSON body."}})
        if not isinstance(body, Mapping):
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Request body must be a JSON object."}})
        modality = str(body.get("modality") or "").strip().lower()
        aid = str(body["artifact_id"]) if body.get("artifact_id") is not None else None
        mm = app.state.multimodal_ingestor
        try:
            if modality == "text":
                if not isinstance(body.get("text"), str):
                    return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Provide string field 'text'."}})
                res = mm.ingest_text(
                    str(body["text"]),
                    query=str(body.get("query") or ""),
                    doc_id=aid or (str(body["doc_id"]) if body.get("doc_id") is not None else None),
                    target_tokens=max(128, int(body.get("target_tokens") or 900)),
                )
            elif modality == "image":
                src = body.get("data") if "data" in body else body.get("image")
                if src is None:
                    return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Provide 'data' or 'image'."}})
                res = mm.ingest_image(
                    src,
                    artifact_id=aid,
                    patch_size=max(1, int(body.get("patch_size") or 16)),
                    target_tokens=max(1, int(body.get("target_tokens") or 64)),
                )
            elif modality == "video":
                src = body.get("frames") if "frames" in body else body.get("data")
                if src is None:
                    return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Provide 'frames' or 'data'."}})
                tpf = body.get("target_tokens_per_frame", 32)
                res = mm.ingest_video(
                    src,
                    artifact_id=aid,
                    sim_thresh=float(body.get("sim_thresh", 0.95)),
                    max_skip=max(1, int(body.get("max_skip", 16))),
                    target_tokens_per_frame=(None if tpf is None else max(1, int(tpf))),
                    patch_size=max(1, int(body.get("patch_size") or 16)),
                )
            elif modality == "audio":
                src = body.get("samples") if "samples" in body else body.get("data")
                if src is None:
                    return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Provide 'samples' or 'data'."}})
                res = mm.ingest_audio(
                    src,
                    sample_rate=max(1, int(body.get("sample_rate") or 16000)),
                    artifact_id=aid,
                    frame_ms=float(body.get("frame_ms", 25.0)),
                    hop_ms=float(body.get("hop_ms", 10.0)),
                    energy_ratio=float(body.get("energy_ratio", 0.05)),
                    flux_thresh=float(body.get("flux_thresh", 0.15)),
                    min_rms=float(body.get("min_rms", 1e-3)),
                )
            else:
                return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "modality must be one of: text, image, video, audio."}})
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": str(exc)}})

        counters["multimodal_ingests_total"] += 1
        counters["multimodal_units_saved_total"] += int(res.get("units_saved", 0))
        if modality == "text" and res.get("condensed"):
            counters["first_read_ingests_total"] += 1
            counters["first_read_tokens_saved_total"] += int(res.get("units_saved", 0))
        # Omit large nested ndarray payload from JSON HTTP response.
        json_out: dict[str, Any] = {}
        for k, v in res.items():
            if k in ("condensed_tokens", "condensed_features"):
                if v is not None and hasattr(v, "shape"):
                    json_out[f"{k}_shape"] = [int(s) for s in v.shape]
                continue
            json_out[k] = v
        return json_out

    async def _embed_texts_with_fallback(
        texts: list[str],
        *,
        pooling: str = "mean",
        normalize: bool = True,
        model: str = "nexus",
    ) -> tuple[list[list[float]], bool]:
        be = getattr(app.state, "backend", None)
        if be is not None and callable(getattr(be, "embed", None)):
            fn = be.embed
            kw = _filter_kwargs(fn, {"pooling": pooling, "normalize": normalize, "model": model})
            if inspect.iscoroutinefunction(fn):
                raw = await fn(texts, **kw)
            else:
                raw = await asyncio.to_thread(fn, texts, **kw)
            if inspect.isawaitable(raw):
                raw = await raw
            return _coerce_embedding_rows(raw, len(texts)), True
        return _hash_embed_texts(texts, dim=64, normalize=normalize), False

    @app.post("/v1/embeddings")
    async def create_embeddings(req: EmbeddingsRequest) -> Any:
        enc_fmt = str(req.encoding_format or "float").strip().lower()
        if enc_fmt not in ("float", "base64"):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "encoding_format must be 'float' or 'base64'.",
                    }
                },
            )
        texts = [req.input] if isinstance(req.input, str) else [str(x) for x in req.input]
        counters["embeddings_requests_total"] += 1
        eff_model = str(req.model or app.state.model_name or "nexus")
        pooling = str(req.pooling or "mean").strip().lower()
        normalize = bool(req.normalize)
        try:
            vectors, _used_backend = await _embed_texts_with_fallback(
                texts,
                pooling=pooling,
                normalize=normalize,
                model=eff_model,
            )
        except Exception as exc:
            return JSONResponse(
                status_code=500,
                content={"error": {"type": "backend_error", "message": f"Embedding failed: {exc}"}},
            )
        data: list[dict[str, Any]] = []
        for i, vec in enumerate(vectors):
            emb_val: Any = _encode_vec_base64_f32(vec) if enc_fmt == "base64" else vec
            data.append({"object": "embedding", "index": i, "embedding": emb_val})
        n_toks = sum(max(1, len(t.split())) if t.strip() else 0 for t in texts)
        return {
            "object": "list",
            "data": data,
            "model": eff_model,
            "usage": {"prompt_tokens": n_toks, "total_tokens": n_toks},
        }

    @app.post("/v1/rerank")
    async def create_rerank(req: RerankRequest) -> Any:
        if req.top_n is not None and int(req.top_n) < 0:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "top_n must be >= 0 when specified.",
                    }
                },
            )
        eff_model = str(req.model or app.state.model_name or "nexus")
        docs = [str(d) for d in req.documents]
        if not docs:
            return {"model": eff_model, "results": []}
        be = getattr(app.state, "backend", None)
        if be is not None and callable(getattr(be, "rerank", None)):
            fn = be.rerank
            kw = _filter_kwargs(fn, {"top_n": req.top_n, "model": eff_model})
            try:
                if inspect.iscoroutinefunction(fn):
                    raw = await fn(req.query, docs, **kw)
                else:
                    raw = await asyncio.to_thread(fn, req.query, docs, **kw)
                if inspect.isawaitable(raw):
                    raw = await raw
            except Exception as exc:
                return JSONResponse(
                    status_code=500,
                    content={"error": {"type": "backend_error", "message": f"Rerank failed: {exc}"}},
                )
            if isinstance(raw, Mapping) and "results" in raw:
                out_res = dict(raw)
                out_res.setdefault("model", eff_model)
                return out_res
            results_list: list[dict[str, Any]] = []
            for item in (raw or []):
                if isinstance(item, Mapping):
                    idx = int(item.get("index", 0))
                    score = float(item.get("relevance_score", item.get("score", 0.0)))
                    doc_field = item.get("document")
                    if isinstance(doc_field, Mapping):
                        doc_obj = dict(doc_field)
                    elif doc_field is not None:
                        doc_obj = {"text": str(doc_field)}
                    else:
                        doc_obj = {"text": docs[idx] if 0 <= idx < len(docs) else ""}
                    results_list.append({"index": idx, "relevance_score": score, "document": doc_obj})
                elif isinstance(item, (tuple, list)) and len(item) >= 2:
                    idx = int(item[0])
                    score = float(item[1])
                    results_list.append({
                        "index": idx,
                        "relevance_score": score,
                        "document": {"text": docs[idx] if 0 <= idx < len(docs) else ""},
                    })
            return {"model": eff_model, "results": results_list}

        try:
            vectors, _used_backend = await _embed_texts_with_fallback(
                [str(req.query), *docs],
                pooling="mean",
                normalize=True,
                model=eff_model,
            )
        except Exception as exc:
            return JSONResponse(
                status_code=500,
                content={"error": {"type": "backend_error", "message": f"Rerank embedding failed: {exc}"}},
            )
        q_vec = vectors[0]
        scored = [
            (orig_idx, _cosine_sim_f32(q_vec, vectors[orig_idx + 1]), doc)
            for orig_idx, doc in enumerate(docs)
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        if req.top_n is not None:
            scored = scored[: int(req.top_n)]
        return {
            "model": eff_model,
            "results": [
                {
                    "index": int(orig_idx),
                    "relevance_score": float(score),
                    "document": {"text": doc},
                }
                for orig_idx, score, doc in scored
            ],
        }

    @app.post("/v1/nexus/multimodal/recall")
    async def nexus_multimodal_recall(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Invalid JSON body."}})
        if not isinstance(body, Mapping) or not str(body.get("artifact_id") or "").strip():
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": "Provide non-empty string field 'artifact_id'."}})
        aid = str(body["artifact_id"]).strip()
        query = body.get("query")
        start_line = body.get("start_line")
        end_line = body.get("end_line")
        region = body.get("region")
        frame_range = body.get("frame_range")
        time_range = body.get("time_range")
        max_chars = max(64, int(body.get("max_chars", 4000) or 4000))

        mm = app.state.multimodal_ingestor
        dm = mm.doc_ingestor.doc_memory

        media_modality: str | None = None
        media_meta: dict[str, Any] = {}
        with mm._lock:
            entry = mm._artifacts.get(aid)
            if entry is not None:
                media_modality = str(entry[0])
                media_meta = dict(entry[2]) if isinstance(entry[2], Mapping) else {}

        if media_modality is None:
            with dm._lock:
                has_doc = aid in dm._docs
            if not has_doc:
                return JSONResponse(
                    status_code=404,
                    content={"ok": False, "error": {"type": "not_found", "message": f"Unknown artifact_id: {aid}"}},
                )
            if query is not None and str(query).strip():
                q_str = str(query).strip()
                raw_hits = dm.recall(q_str, top_k=16)
                doc_hits = [h for h in raw_hits if h.get("doc_id") == aid]
                joined = "\n\n".join(str(h.get("text", "")) for h in doc_hits)
                truncated = len(joined) > max_chars
                content_out = joined[:max_chars] if truncated else joined
                return {
                    "ok": True,
                    "artifact_id": aid,
                    "modality": "text",
                    "query": q_str,
                    "content": content_out,
                    "hits": doc_hits,
                    "truncated": truncated,
                    "metadata": {"match_count": len(doc_hits), "max_chars": max_chars},
                }
            s_line = max(1, int(start_line)) if start_line is not None else 1
            e_line = int(end_line) if end_line is not None else None
            txt = dm.get_lines(aid, start_line=s_line, end_line=e_line)
            truncated = len(txt) > max_chars
            return {
                "ok": True,
                "artifact_id": aid,
                "modality": "text",
                "content": (txt[:max_chars] if truncated else txt),
                "truncated": truncated,
                "metadata": {"start_line": s_line, "end_line": e_line, "max_chars": max_chars},
            }

        try:
            if media_modality == "image":
                if isinstance(region, Mapping):
                    payload = mm.recall_image_crop(
                        aid,
                        y0=int(region.get("y0", 0) or 0),
                        y1=(int(region["y1"]) if region.get("y1") is not None else None),
                        x0=int(region.get("x0", 0) or 0),
                        x1=(int(region["x1"]) if region.get("x1") is not None else None),
                    )
                elif isinstance(region, (list, tuple)) and len(region) >= 2:
                    y0 = int(region[0])
                    y1 = int(region[1]) if region[1] is not None else None
                    x0 = int(region[2]) if len(region) >= 3 and region[2] is not None else 0
                    x1 = int(region[3]) if len(region) >= 4 and region[3] is not None else None
                    payload = mm.recall_image_crop(aid, y0=y0, y1=y1, x0=x0, x1=x1)
                else:
                    payload = mm.recall_artifact(aid)
                ser, trunc = _serialize_bounded_value(payload, max_chars)
                return {
                    "ok": True,
                    "artifact_id": aid,
                    "modality": "image",
                    "content": ser,
                    "truncated": trunc,
                    "metadata": {**media_meta, "region": region, "max_chars": max_chars},
                }

            if media_modality == "video":
                total_frames = int(media_meta.get("num_frames", 0) or 0)
                if isinstance(frame_range, (list, tuple)) and len(frame_range) >= 1:
                    f0 = max(0, int(frame_range[0]))
                    if len(frame_range) >= 2 and frame_range[1] is not None:
                        f1_raw = int(frame_range[1])
                        f1 = (f0 + 1) if f1_raw == f0 else f1_raw
                    else:
                        f1 = f0 + 1
                    f1 = min(total_frames, f1) if total_frames > 0 else f1
                    frames_out: list[Any] = []
                    indices_out: list[int] = []
                    for fi in range(f0, max(f0, f1)):
                        fr = mm.recall_video_frame(aid, fi)
                        if fr is not None:
                            frames_out.append(fr.tolist() if hasattr(fr, "tolist") else fr)
                            indices_out.append(fi)
                    ser, trunc = _serialize_bounded_value(frames_out, max_chars)
                    return {
                        "ok": True,
                        "artifact_id": aid,
                        "modality": "video",
                        "content": ser,
                        "truncated": trunc,
                        "metadata": {**media_meta, "frame_indices": indices_out, "max_chars": max_chars},
                    }
                payload = mm.recall_artifact(aid)
                ser, trunc = _serialize_bounded_value(payload, max_chars)
                return {
                    "ok": True,
                    "artifact_id": aid,
                    "modality": "video",
                    "content": ser,
                    "truncated": trunc,
                    "metadata": {**media_meta, "max_chars": max_chars},
                }

            if media_modality == "audio":
                if isinstance(time_range, (list, tuple)) and len(time_range) >= 1:
                    t0 = float(time_range[0] or 0.0)
                    t1 = float(time_range[1]) if len(time_range) >= 2 and time_range[1] is not None else None
                    payload = mm.recall_audio_segment(aid, start_s=t0, end_s=t1)
                else:
                    payload = mm.recall_artifact(aid)
                ser, trunc = _serialize_bounded_value(payload, max_chars)
                return {
                    "ok": True,
                    "artifact_id": aid,
                    "modality": "audio",
                    "content": ser,
                    "truncated": trunc,
                    "metadata": {**media_meta, "time_range": time_range, "max_chars": max_chars},
                }

            payload = mm.recall_artifact(aid)
            ser, trunc = _serialize_bounded_value(payload, max_chars)
            return {
                "ok": True,
                "artifact_id": aid,
                "modality": media_modality,
                "content": ser,
                "truncated": trunc,
                "metadata": {**media_meta, "max_chars": max_chars},
            }
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": {"type": "invalid_request_error", "message": str(exc)}})

    @app.get("/v1/nexus/capabilities")
    async def nexus_capabilities() -> dict[str, Any]:
        try:
            from ..core.universal_loader import MODEL_FAMILIES

            model_families = list(MODEL_FAMILIES)
        except Exception:
            model_families = list(_DEFAULT_MODEL_FAMILIES)

        bs: dict[str, Any] = {}
        be = getattr(app.state, "backend", None)
        if be is not None and callable(getattr(be, "stats", None)):
            try:
                raw_bs = be.stats()
                if isinstance(raw_bs, Mapping):
                    bs = dict(raw_bs)
            except Exception:
                bs = {}

        tel = _extract_native_stream_telemetry(bs)
        raw_tier = bs.get("gpu_hook_tier")
        if isinstance(raw_tier, str) and raw_tier.strip():
            gpu_hook_tier = raw_tier.strip().lower()
        elif bs.get("gpu_v3_attached") or int(bs.get("gpu_hooks_version", 0) or 0) >= 3:
            gpu_hook_tier = "v3"
        elif bs.get("gpu_v2_attached") or int(bs.get("gpu_hooks_version", 0) or 0) == 2:
            gpu_hook_tier = "v2"
        elif bs.get("gpu_v1_attached") or int(bs.get("gpu_hooks_version", 0) or 0) == 1:
            gpu_hook_tier = "v1"
        else:
            gpu_hook_tier = "cpu"

        rg_raw = bs.get("resident_graph")
        if isinstance(rg_raw, Mapping):
            resident_graph = dict(rg_raw)
        else:
            resident_graph = {
                "enabled": gpu_hook_tier == "v3",
                "calls_total": int(tel.get("gpu_resident_graph_calls", 0)),
                "syncs_saved_total": int(tel.get("gpu_resident_syncs_saved", 0)),
                "mmap_sliding_unmaps_total": int(tel.get("mmap_sliding_unmaps", 0)),
            }

        sr_raw = bs.get("spec_runner")
        if isinstance(sr_raw, Mapping):
            spec_runner_info = dict(sr_raw)
        else:
            spec_runner_info = {
                "available": True,
                "class": "SpeculativePairRunner",
                "kl_mode": "EXACT_ZERO",
                "modes": ["paired_draft_target", "self_ngram"],
                "accepted_total": int(tel.get("spec_pair_accepted", 0)),
            }

        return {
            "version": __version__,
            "codename": CODENAME,
            "version_label": VERSION_LABEL,
            "model_families": model_families,
            "supported_formats": [".gguf", ".safetensors", ".pt", ".pth", ".onnx", ".npz"],
            "native_dtypes": {
                "direct": ["F16", "BF16", "F32"],
                "quantized_families": [
                    "Q2_K",
                    "Q3_K",
                    "Q4_0",
                    "Q4_K",
                    "Q5_K",
                    "Q6_K",
                    "Q8_0",
                    "IQ1_S",
                    "IQ2_XXS",
                    "IQ2_XS",
                    "IQ2_S",
                    "IQ3_S",
                    "IQ4_NL",
                    "IQ4_XS",
                    "NXQ2_H",
                    "NXQ4_H",
                    "NXQ2_E8",
                    "NXQ_MIX",
                    "MXFP4",
                    "I2_S",
                    "NVFP4",
                    "FP8_E4M3",
                ],
            },
            "gpu_hook_tier": gpu_hook_tier,
            "resident_graph": resident_graph,
            "spec_runner": spec_runner_info,
            "grammar_engine": {
                "recursive_json": True,
                "gbnf": True,
                "incremental_masking": True,
                "modes": ["json_object", "json_schema", "gbnf"],
            },
            "batch_caps": (
                app.state.continuous_scheduler.get_batch_caps()
                if (
                    getattr(app.state, "continuous_scheduler", None) is not None
                    and callable(getattr(app.state.continuous_scheduler, "get_batch_caps", None))
                )
                else {
                    "max_slots": 32,
                    "feature_mask": 0,
                    "supports_ple": False,
                    "supports_shared_kv": False,
                    "supports_ssm": False,
                    "supports_mla": False,
                }
            ),
            "endpoints": [
                "/health",
                "/metrics",
                "/v1/models",
                "/v1/chat/completions",
                "/v1/messages",
                "/v1/responses",
                "/v1/embeddings",
                "/v1/rerank",
                "/v1/compact",
                "/v1/images/generations",
                "/v1/audio/transcriptions",
                "/v1/video/analyze",
                "/v1/onnx/infer",
                "/v1/nexus/stats",
                "/v1/nexus/capabilities",
                "/v1/nexus/bus-probe",
                "/v1/nexus/auto-profile",
                "/v1/nexus/frontier-profile",
                "/v1/nexus/absolute-profile",
                "/v1/nexus/omnipotence-profile",
                "/v1/nexus/sovereignty-profile",
                "/v1/nexus/batch/step",
                "/v1/nexus/grammar/compile",
                "/v1/nexus/scheduler/stats",
                "/v1/nexus/lora/load",
                "/v1/nexus/lora/unload",
                "/v1/nexus/bandwidth/report",
                "/v1/nexus/documents/ingest",
                "/v1/nexus/documents/recall",
                "/v1/nexus/documents/stats",
                "/v1/nexus/multimodal/ingest",
                "/v1/nexus/multimodal/recall",
                "/v1/nexus/prefix/warm",
                "/v1/nexus/prefix/stats",
            ],
        }

    @app.get("/v1/nexus/bus-probe")
    async def nexus_bus_probe(
        probe_dir: str | None = None,
        num_layers: int = 32,
        layer_bytes: int = 128 * 1024 * 1024,
        vram_budget_mb: int = 4096,
        ram_budget_mb: int = 8192,
        lm_head_bytes: int = 0,
    ) -> dict[str, Any]:
        from ..core.bus_probe import _probe_buses_both, compute_bus_partition_plan

        be = getattr(app.state, "backend", None)
        cloud_h = getattr(be, "_cloud", None) if be is not None else None
        probe, agg = _probe_buses_both(
            probe_dir=probe_dir,
            include_gpu=cloud_h is not None,
            cloud_handle=cloud_h,
        )
        n_layers = max(0, int(num_layers))
        l_bytes = max(0, int(layer_bytes))
        partition_plan = compute_bus_partition_plan(
            total_layer_bytes=n_layers * l_bytes,
            num_layers=n_layers,
            vram_budget_bytes=max(0, int(vram_budget_mb)) * 1024 * 1024,
            ram_budget_bytes=max(0, int(ram_budget_mb)) * 1024 * 1024,
            gpu_ro_vram_gbps=(agg.gpu_ro_vram_gbps if agg.gpu_ro_vram_gbps > 0.0 else agg.gpu_d2d_vram_gbps),
            ram_bw_gbps=agg.ram_bw_gbps,
            pcie_gbps=agg.gpu_pcie_bw_gbps,
            lm_head_bytes=max(0, int(lm_head_bytes)),
        )
        return {
            "version": __version__,
            "codename": CODENAME,
            **probe.to_dict(),
            "gpu_ro_vram_gbps": agg.gpu_ro_vram_gbps,
            "gpu_d2d_vram_gbps": agg.gpu_d2d_vram_gbps,
            "aggregate_local_bw_gbps": agg.aggregate_local_bw_gbps,
            "bus_partition_plan": partition_plan.to_dict(),
            "honest_note": agg.honest_note,
        }

    @app.get("/v1/nexus/auto-profile")
    async def nexus_auto_profile(
        ctx: int = 4096,
        ram_mb: int = 0,
        vram_mb: int = 0,
        model_path: str | None = None,
    ) -> dict[str, Any]:
        from ..core.bus_probe import compute_auto_launch_profile

        be = getattr(app.state, "backend", None)
        target_manifest: Any = None
        cand_path_raw = model_path or getattr(be, "model_path", None)
        if cand_path_raw:
            cand_p = Path(str(cand_path_raw))
            if cand_p.exists():
                target_manifest = cand_p
        if target_manifest is None:
            be_stats: dict[str, Any] = {}
            if be is not None and callable(getattr(be, "stats", None)):
                try:
                    raw_bs = be.stats()
                    if isinstance(raw_bs, Mapping):
                        be_stats = dict(raw_bs)
                except Exception:
                    be_stats = {}
            target_manifest = {
                "format": str(be_stats.get("source_format") or be_stats.get("native_format") or "unknown"),
                "structural_kind": "dense",
                "total_model_bytes": int(be_stats.get("total_model_bytes") or 0),
                "num_layers": int(be_stats.get("num_layers") or 0),
                "hidden_dim": int(be_stats.get("hidden_dim") or 0),
                "vocab_size": int(be_stats.get("vocab_size") or 0),
            }
        prof = compute_auto_launch_profile(
            target_manifest,
            ram_budget_bytes=(int(ram_mb) * 1024 * 1024 if int(ram_mb) > 0 else None),
            vram_budget_bytes=(int(vram_mb) * 1024 * 1024 if int(vram_mb) > 0 else None),
            context_tokens=max(128, int(ctx)),
        )
        return prof.to_dict()

    @app.get("/v1/nexus/frontier-profile")
    async def nexus_frontier_profile(
        ctx: int = 1048576,
        ram_mb: int = 0,
        vram_mb: int = 0,
        mla_kv_mode: str = "auto",
        has_engram: bool | None = None,
        engram_bytes: int = 0,
        mmproj_path: str | None = None,
        vision_mode: str = "cpu",
        draft_path: str | None = None,
        expert_profile_path: str | None = None,
        model_path: str | None = None,
    ) -> dict[str, Any]:
        from ..core.bus_probe import compute_frontier_launch_profile

        be = getattr(app.state, "backend", None)
        target_manifest: Any = None
        cand_path_raw = model_path or getattr(be, "model_path", None)
        if cand_path_raw:
            cand_p = Path(str(cand_path_raw))
            if cand_p.exists():
                target_manifest = cand_p
        if target_manifest is None:
            be_stats: dict[str, Any] = {}
            if be is not None and callable(getattr(be, "stats", None)):
                try:
                    raw_bs = be.stats()
                    if isinstance(raw_bs, Mapping):
                        be_stats = dict(raw_bs)
                except Exception:
                    be_stats = {}
            target_manifest = {
                "format": str(be_stats.get("source_format") or be_stats.get("native_format") or "unknown"),
                "structural_kind": "dense",
                "total_model_bytes": int(be_stats.get("total_model_bytes") or 0),
                "num_layers": int(be_stats.get("num_layers") or 0),
                "hidden_dim": int(be_stats.get("hidden_dim") or 0),
                "vocab_size": int(be_stats.get("vocab_size") or 0),
            }
        prof = compute_frontier_launch_profile(
            target_manifest,
            ram_budget_bytes=(int(ram_mb) * 1024 * 1024 if int(ram_mb) > 0 else None),
            vram_budget_bytes=(int(vram_mb) * 1024 * 1024 if int(vram_mb) > 0 else None),
            context_tokens=max(128, int(ctx)),
            mla_kv_mode=str(mla_kv_mode or "auto"),
            has_engram=has_engram,
            engram_bytes=max(0, int(engram_bytes or 0)),
            mmproj_path=mmproj_path or getattr(be, "mmproj_path", None),
            vision_mode=str(vision_mode or getattr(be, "vision_mode", "cpu") or "cpu"),
            draft_path=draft_path or getattr(be, "draft_model_path", None),
            expert_profile_path=expert_profile_path or getattr(be, "expert_profile_path", None),
        )
        return prof.to_dict()

    @app.get("/v1/nexus/absolute-profile")
    async def nexus_absolute_profile(
        ctx: int = 300000,
        ram_mb: int = 0,
        vram_mb: int = 0,
        backend: str = "auto",
        metal: bool = False,
        mla_kv_mode: str = "auto",
        tree_spec: bool = True,
        continuous_batch: bool = True,
        max_batch_size: int = 16,
        prefill_checkpoint_interval: int = 4096,
        lora_path: str | None = None,
        model_path: str | None = None,
    ) -> dict[str, Any]:
        from ..core.bus_probe import compute_absolute_launch_profile

        if model_path is not None and "\x00" in model_path:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail="invalid model_path")
        if lora_path is not None and "\x00" in lora_path:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail="invalid lora_path")
        be = getattr(app.state, "backend", None)
        target_manifest: Any = None
        cand_path_raw = model_path or getattr(be, "model_path", None)
        if cand_path_raw:
            cand_p = Path(str(cand_path_raw))
            if cand_p.exists():
                target_manifest = cand_p
        if target_manifest is None:
            be_stats: dict[str, Any] = {}
            if be is not None and callable(getattr(be, "stats", None)):
                try:
                    raw_bs = be.stats()
                    if isinstance(raw_bs, Mapping):
                        be_stats = dict(raw_bs)
                except Exception:
                    be_stats = {}
            target_manifest = {
                "format": str(be_stats.get("source_format") or be_stats.get("native_format") or "unknown"),
                "structural_kind": "dense",
                "total_model_bytes": int(be_stats.get("total_model_bytes") or 0),
                "num_layers": int(be_stats.get("num_layers") or 0),
                "hidden_dim": int(be_stats.get("hidden_dim") or 0),
                "vocab_size": int(be_stats.get("vocab_size") or 0),
            }
        prof = compute_absolute_launch_profile(
            target_manifest,
            ram_budget_bytes=(int(ram_mb) * 1024 * 1024 if int(ram_mb) > 0 else None),
            vram_budget_bytes=(int(vram_mb) * 1024 * 1024 if int(vram_mb) > 0 else None),
            context_tokens=max(128, int(ctx)),
            preferred_backend=str(backend or "auto"),
            prefer_metal=bool(metal),
            mla_kv_mode=str(mla_kv_mode or "auto"),
            lora_path=lora_path,
            tree_spec=bool(tree_spec),
            continuous_batch=bool(continuous_batch),
            max_batch_size=max(1, int(max_batch_size)),
            prefill_checkpoint_interval=max(256, int(prefill_checkpoint_interval)),
        )
        return prof.to_dict()

    @app.get("/v1/nexus/omnipotence-profile")
    async def nexus_omnipotence_profile(
        ctx: int = 300000,
        ram_mb: int = 0,
        vram_mb: int = 0,
        backend: str = "auto",
        metal: bool = False,
        mla_kv_mode: str = "auto",
        quest_kv: bool | None = None,
        quest_page_size: int = 64,
        quest_budget_pages: int = 0,
        eagle_head: bool | None = None,
        step_batch_size: int = 0,
        max_batch_size: int = 16,
        grammar_fsm: bool = True,
        prefill_checkpoint_interval: int = 4096,
        lora_path: str | None = None,
        model_path: str | None = None,
    ) -> dict[str, Any]:
        from ..core.bus_probe import compute_omnipotence_launch_profile

        if model_path is not None and "\x00" in model_path:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail="invalid model_path")
        if lora_path is not None and "\x00" in lora_path:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail="invalid lora_path")
        be = getattr(app.state, "backend", None)
        target_manifest: Any = None
        cand_path_raw = model_path or getattr(be, "model_path", None)
        if cand_path_raw:
            cand_p = Path(str(cand_path_raw))
            if cand_p.exists():
                target_manifest = cand_p
        if target_manifest is None:
            be_stats: dict[str, Any] = {}
            if be is not None and callable(getattr(be, "stats", None)):
                try:
                    raw_bs = be.stats()
                    if isinstance(raw_bs, Mapping):
                        be_stats = dict(raw_bs)
                except Exception:
                    be_stats = {}
            target_manifest = {
                "format": str(be_stats.get("source_format") or be_stats.get("native_format") or "unknown"),
                "structural_kind": "dense",
                "total_model_bytes": int(be_stats.get("total_model_bytes") or 0),
                "num_layers": int(be_stats.get("num_layers") or 0),
                "hidden_dim": int(be_stats.get("hidden_dim") or 0),
                "vocab_size": int(be_stats.get("vocab_size") or 0),
            }
        prof = compute_omnipotence_launch_profile(
            target_manifest,
            ram_budget_bytes=(int(ram_mb) * 1024 * 1024 if int(ram_mb) > 0 else None),
            vram_budget_bytes=(int(vram_mb) * 1024 * 1024 if int(vram_mb) > 0 else None),
            context_tokens=max(128, int(ctx)),
            preferred_backend=str(backend or "auto"),
            prefer_metal=bool(metal),
            mla_kv_mode=str(mla_kv_mode or "auto"),
            quest_kv=quest_kv,
            quest_page_size=max(8, int(quest_page_size)),
            quest_budget_pages=max(0, int(quest_budget_pages)),
            eagle_head=eagle_head,
            step_batch_size=max(0, int(step_batch_size)),
            max_batch_size=max(1, min(16, int(max_batch_size))),
            grammar_fsm=bool(grammar_fsm),
            lora_path=lora_path,
            prefill_checkpoint_interval=max(256, int(prefill_checkpoint_interval)),
        )
        return prof.to_dict()

    @app.get("/v1/nexus/sovereignty-profile")
    async def nexus_sovereignty_profile(
        ctx: int = 300000,
        ram_mb: int = 0,
        vram_mb: int = 0,
        backend: str = "auto",
        metal: bool = False,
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
        prefill_checkpoint_interval: int = 4096,
        lora_path: str | None = None,
        model_path: str | None = None,
    ) -> dict[str, Any]:
        from ..core.native_backend import compute_sovereignty_launch_profile

        if model_path is not None and "\x00" in model_path:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail="invalid model_path")
        if lora_path is not None and "\x00" in lora_path:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail="invalid lora_path")
        be = getattr(app.state, "backend", None)
        target_manifest: Any = None
        cand_path_raw = model_path or getattr(be, "model_path", None)
        if cand_path_raw:
            cand_p = Path(str(cand_path_raw))
            if cand_p.exists():
                target_manifest = cand_p
        if target_manifest is None:
            be_stats: dict[str, Any] = {}
            if be is not None and callable(getattr(be, "stats", None)):
                try:
                    raw_bs = be.stats()
                    if isinstance(raw_bs, Mapping):
                        be_stats = dict(raw_bs)
                except Exception:
                    be_stats = {}
            target_manifest = {
                "format": str(be_stats.get("source_format") or be_stats.get("native_format") or "unknown"),
                "structural_kind": "dense",
                "total_model_bytes": int(be_stats.get("total_model_bytes") or 0),
                "num_layers": int(be_stats.get("num_layers") or 0),
                "hidden_dim": int(be_stats.get("hidden_dim") or 0),
                "vocab_size": int(be_stats.get("vocab_size") or 0),
            }
        cs_obj = getattr(app.state, "continuous_scheduler", None)
        caps = (
            cs_obj.get_batch_caps()
            if (cs_obj is not None and callable(getattr(cs_obj, "get_batch_caps", None)))
            else {"feature_mask": 31}
        )
        prof = compute_sovereignty_launch_profile(
            target_manifest,
            ram_budget_bytes=(int(ram_mb) * 1024 * 1024 if int(ram_mb) > 0 else None),
            vram_budget_bytes=(int(vram_mb) * 1024 * 1024 if int(vram_mb) > 0 else None),
            context_tokens=max(128, int(ctx)),
            preferred_backend=str(backend or "auto"),
            prefer_metal=bool(metal),
            mla_kv_mode=str(mla_kv_mode or "auto"),
            quest_kv=quest_kv,
            quest_page_size=max(8, int(quest_page_size)),
            quest_budget_pages=max(0, int(quest_budget_pages)),
            eagle_head=eagle_head,
            step_batch_size=max(0, int(step_batch_size)),
            max_batch_size=max(1, min(32, int(max_batch_size))),
            grammar_fsm=bool(grammar_fsm),
            gbnf_enabled=bool(gbnf_enabled),
            shm_ring_pd=bool(shm_ring_pd),
            pd_max_concurrent_connections=max(1, min(1024, int(pd_max_concurrent_connections))),
            lora_path=lora_path,
            prefill_checkpoint_interval=max(256, int(prefill_checkpoint_interval)),
            batch_caps_feature_mask=int(caps.get("feature_mask", 31) or 31),
        )
        return prof.to_dict()

    @app.post("/v1/nexus/batch/step")
    async def nexus_batch_step(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, Mapping):
            return JSONResponse({"ok": False, "error": "JSON object required"}, status_code=400)
        cs_obj = getattr(app.state, "continuous_scheduler", None)
        if cs_obj is None or not callable(getattr(cs_obj, "step_batch", None)):
            return JSONResponse({"ok": False, "error": "continuous scheduler unavailable"}, status_code=503)
        sub_list = body.get("submit")
        if sub_list is not None:
            if not isinstance(sub_list, list) or len(sub_list) > 64:
                return JSONResponse({"ok": False, "error": "submit must be a list of <= 64 entries"}, status_code=400)
            for item in sub_list:
                if not isinstance(item, Mapping):
                    return JSONResponse({"ok": False, "error": "each submit entry must be an object"}, status_code=400)
                sid = str(item.get("seq_id") or "").strip()
                ptoks = item.get("prompt_tokens")
                if not sid or not isinstance(ptoks, list) or len(ptoks) > 131072:
                    return JSONResponse({"ok": False, "error": "submit requires seq_id and prompt_tokens list"}, status_code=400)
                try:
                    cs_obj.submit(
                        sid,
                        [int(t) for t in ptoks],
                        max_new_tokens=max(1, int(item.get("max_new_tokens", 16))),
                        priority=int(item.get("priority", 0)),
                    )
                except ValueError as exc:
                    return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        tok_map_raw = body.get("token_ids")
        tok_map: dict[str, int] | None = None
        if isinstance(tok_map_raw, Mapping):
            try:
                tok_map = {str(k): int(v) for k, v in tok_map_raw.items()}
            except (TypeError, ValueError):
                return JSONResponse({"ok": False, "error": "token_ids values must be integers"}, status_code=400)
        try:
            vocab_sz = max(0, int(body.get("vocab_size", 0) or 0))
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": "vocab_size must be an integer"}, status_code=400)
        res = cs_obj.step_batch(tok_map, vocab_size=vocab_sz)
        logits = res.pop("logits", None)
        if logits is not None:
            res["has_logits"] = True
            res["logits_shape"] = list(getattr(logits, "shape", ()))
        else:
            res["has_logits"] = False
        return JSONResponse({"version": __version__, "codename": CODENAME, **res})

    @app.post("/v1/nexus/grammar/compile")
    async def nexus_grammar_compile(request: Request) -> JSONResponse:
        from ..core.native_backend import compile_json_grammar_fsm

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, Mapping):
            return JSONResponse({"ok": False, "error": "JSON object required"}, status_code=400)
        if "response_format" in body and isinstance(body["response_format"], Mapping):
            rf = dict(body["response_format"])
        elif "gbnf" in body and isinstance(body["gbnf"], str):
            rf = {"type": "gbnf", "gbnf": str(body["gbnf"])}
        elif "grammar" in body and isinstance(body["grammar"], str):
            rf = {"type": "gbnf", "gbnf": str(body["grammar"])}
        elif "json_schema" in body and isinstance(body["json_schema"], Mapping):
            rf = {"type": "json_schema", "json_schema": dict(body["json_schema"])}
        elif "schema" in body and isinstance(body["schema"], Mapping):
            rf = {"type": "json_schema", "json_schema": {"schema": dict(body["schema"])}}
        elif "type" in body:
            rf = dict(body)
        else:
            rf = {"type": "json_object"}
        try:
            vocab_sz = max(0, int(body.get("vocab_size", 0) or 0))
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": "vocab_size must be an integer"}, status_code=400)
        be = getattr(app.state, "backend", None)
        tok = getattr(be, "_tok", None) if be is not None else None
        compiled = compile_json_grammar_fsm(rf, tokenizer=tok, vocab_size=vocab_sz)
        status = 200 if compiled.get("ok") else 400
        return JSONResponse({"version": __version__, "codename": CODENAME, **compiled}, status_code=status)

    @app.get("/v1/nexus/scheduler/stats")
    async def nexus_scheduler_stats() -> dict[str, Any]:
        cs_obj = getattr(app.state, "continuous_scheduler", None)
        snap = (
            cs_obj.stats()
            if (cs_obj is not None and callable(getattr(cs_obj, "stats", None)))
            else {"active_seqs": 0, "running_seqs": 0, "waiting_seqs": 0, "max_batch_size": 32}
        )
        return {"version": __version__, "codename": CODENAME, **snap}

    @app.post("/v1/nexus/lora/load")
    async def nexus_lora_load(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, Mapping):
            return JSONResponse({"ok": False, "error": "JSON object required"}, status_code=400)
        try:
            layer_idx = int(body.get("layer_idx", 0))
            rank = int(body.get("rank", 8))
            scale = float(body.get("scale", 1.0))
        except (TypeError, ValueError):
            return JSONResponse(
                {"ok": False, "error": "layer_idx, rank, and scale must be numeric"},
                status_code=400,
            )
        if layer_idx < 0:
            return JSONResponse({"ok": False, "error": "layer_idx must be >= 0"}, status_code=400)
        if rank < 1 or rank > 64:
            return JSONResponse({"ok": False, "error": "rank must be in [1, 64]"}, status_code=400)
        if not math.isfinite(scale):
            return JSONResponse({"ok": False, "error": "scale must be finite"}, status_code=400)
        be = getattr(app.state, "backend", None)
        if be is None:
            return JSONResponse({"ok": False, "error": "no backend attached"}, status_code=503)
        attach_fn = getattr(be, "attach_lora", None)
        if not callable(attach_fn):
            return JSONResponse(
                {"ok": False, "error": "backend does not support hot-swap LoRA"},
                status_code=501,
            )
        import numpy as _np

        a_raw = body.get("a")
        if a_raw is None:
            a_raw = body.get("lora_a")
        b_raw = body.get("b")
        if b_raw is None:
            b_raw = body.get("lora_b")
        if (a_raw is None) != (b_raw is None):
            return JSONResponse(
                {"ok": False, "error": "both a and b LoRA matrices are required together"},
                status_code=400,
            )
        if a_raw is not None and b_raw is not None:
            def _elem_count(obj: Any) -> int:
                if isinstance(obj, _np.ndarray):
                    return int(obj.size)
                if isinstance(obj, (list, tuple)):
                    total = 0
                    for row in obj:
                        if isinstance(row, (list, tuple)):
                            total += len(row)
                        else:
                            total += 1
                    return total
                return 0

            max_lora_elems = 64 * 65536
            if _elem_count(a_raw) > max_lora_elems or _elem_count(b_raw) > max_lora_elems:
                return JSONResponse(
                    {"ok": False, "error": f"LoRA matrix exceeds element cap ({max_lora_elems})"},
                    status_code=400,
                )
            try:
                a_arr = _np.ascontiguousarray(a_raw, dtype=_np.float32)
                b_arr = _np.ascontiguousarray(b_raw, dtype=_np.float32)
            except (TypeError, ValueError):
                return JSONResponse(
                    {"ok": False, "error": "LoRA a and b must be convertible to float32 arrays"},
                    status_code=400,
                )
            if a_arr.size > max_lora_elems or b_arr.size > max_lora_elems:
                return JSONResponse(
                    {"ok": False, "error": f"LoRA matrix exceeds element cap ({max_lora_elems})"},
                    status_code=400,
                )
            if a_arr.ndim != 2 or b_arr.ndim != 2:
                return JSONResponse(
                    {"ok": False, "error": "LoRA a and b must be 2D matrices"},
                    status_code=400,
                )
            if a_arr.shape[0] != rank or b_arr.shape[1] != rank:
                return JSONResponse(
                    {"ok": False, "error": "expected a.shape[0] == rank and b.shape[1] == rank"},
                    status_code=400,
                )
            if a_arr.shape[1] != b_arr.shape[0] or a_arr.shape[1] == 0:
                return JSONResponse(
                    {"ok": False, "error": "expected non-empty matching hidden dim a.shape[1] == b.shape[0]"},
                    status_code=400,
                )
            be_hidden = 0
            try:
                rt_obj = getattr(be, "_rt", None)
                if rt_obj is not None:
                    be_hidden = int(getattr(rt_obj, "_hidden_dim", 0) or 0)
                if be_hidden <= 0 and callable(getattr(be, "stats", None)):
                    be_st = be.stats()
                    if isinstance(be_st, Mapping):
                        be_hidden = int(be_st.get("hidden_dim", 0) or 0)
            except Exception:
                be_hidden = 0
            if be_hidden > 0 and int(a_arr.shape[1]) != be_hidden:
                return JSONResponse(
                    {"ok": False, "error": f"LoRA hidden dim {a_arr.shape[1]} != backend hidden_dim {be_hidden}"},
                    status_code=400,
                )
            if not (_np.all(_np.isfinite(a_arr)) and _np.all(_np.isfinite(b_arr))):
                return JSONResponse(
                    {"ok": False, "error": "LoRA a and b must contain only finite values"},
                    status_code=400,
                )
            res = attach_fn(layer_idx, rank, scale, a_arr, b_arr)
            return JSONResponse(res if isinstance(res, dict) else {"ok": bool(res)})
        # Metadata-only load request when adapter weights are provided via path
        meta_path = str(body.get("path") or "")
        if "\x00" in meta_path:
            return JSONResponse({"ok": False, "error": "invalid path containing NUL byte"}, status_code=400)
        return JSONResponse(
            {
                "ok": True,
                "layer_idx": layer_idx,
                "rank": rank,
                "scale": scale,
                "path": meta_path,
                "native_attached": False,
                "note": "metadata accepted; provide float32 a/b arrays for live native attachment",
            }
        )

    @app.post("/v1/nexus/lora/unload")
    async def nexus_lora_unload() -> JSONResponse:
        be = getattr(app.state, "backend", None)
        if be is None:
            return JSONResponse({"ok": True, "native_detached": False, "adapters_removed": 0})
        detach_fn = getattr(be, "detach_lora", None)
        if not callable(detach_fn):
            return JSONResponse({"ok": True, "native_detached": False, "adapters_removed": 0})
        res = detach_fn()
        return JSONResponse(res if isinstance(res, dict) else {"ok": bool(res)})

    @app.get("/v1/nexus/bandwidth/report")
    async def nexus_bandwidth_report() -> dict[str, Any]:
        rt_stats = _collect_runtime_telemetry()
        pf_stats = _collect_prefill_stats()
        mm_stats = app.state.multimodal_ingestor.stats()
        report = compute_effective_bandwidth_report(
            rt_stats,
            prefix_stats={
                "prefill_tokens_total": int(pf_stats.get("tokens_total", 0)),
                "tokens_skipped_total": max(
                    int(rt_stats.get("tokens_skipped_total", 0)),
                    int(pf_stats.get("tokens_reused_total", 0)),
                ),
            },
            multimodal_stats=mm_stats,
        )
        report["multimodal"] = mm_stats
        return report

    @app.get("/v1/nexus/prefix_slots/stats")
    async def prefix_slots_stats() -> Any:
        pv = getattr(app.state, "prefix_vault", None)
        if pv is None:
            return _prefix_vault_unavailable()
        return pv.stats()

    @app.get("/v1/nexus/prefix_slots")
    async def prefix_slots_list() -> Any:
        pv = getattr(app.state, "prefix_vault", None)
        if pv is None:
            return _prefix_vault_unavailable()
        slots = pv.list_slots()
        return {"slots": [_prefix_slot_to_dict(s) for s in slots], "count": len(slots)}

    @app.post("/v1/nexus/prefix_slots/save")
    async def prefix_slots_save(request: Request) -> Any:
        pv = getattr(app.state, "prefix_vault", None)
        if pv is None:
            return _prefix_vault_unavailable()
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body."}},
            )
        if not isinstance(body, dict) or not body.get("slot_id"):
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "slot_id is required."}},
            )
        slot_id = str(body["slot_id"])
        token_ids = body.get("token_ids") or []
        raw_lp = body.get("layer_pages")
        ssm_b64 = body.get("ssm_state_b64")
        ssm_bytes = None
        if ssm_b64 is not None:
            try:
                ssm_bytes = base64.b64decode(str(ssm_b64), validate=True)
            except Exception as exc:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": f"Invalid ssm_state_b64: {exc}"}},
                )
        try:
            if raw_lp is not None:
                lp = {int(k): [int(p) for p in v] for k, v in dict(raw_lp).items()}
                ckpt = pv.save_prefix_slot(
                    slot_id,
                    token_ids,
                    lp,
                    ssm_state=ssm_bytes,
                    parent_slot_id=body.get("parent_slot_id"),
                    kv_mode=body.get("kv_mode"),
                    num_kv_heads=int(body.get("num_kv_heads", 0)),
                    head_dim=int(body.get("head_dim", 0)),
                    min_gain_pct=int(body.get("min_gain_pct", 5)),
                    allow_nxar_v9=bool(body.get("allow_nxar_v9", True)),
                    metadata=dict(body.get("metadata") or {}),
                    overwrite=bool(body.get("overwrite", False)),
                )
            else:
                sess = getattr(app.state, "kv_disk", None) or getattr(app.state.backend, "disk_context", None)
                if sess is None:
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"type": "invalid_request_error", "message": "layer_pages or active disk_context session is required."}},
                    )
                ckpt = pv.save_from_session(
                    slot_id,
                    sess,
                    token_ids,
                    ssm_state=ssm_bytes,
                    parent_slot_id=body.get("parent_slot_id"),
                    metadata=dict(body.get("metadata") or {}),
                    overwrite=bool(body.get("overwrite", False)),
                )
        except FileExistsError as exc:
            return JSONResponse(status_code=409, content={"error": {"type": "conflict", "message": str(exc)}})
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": {"type": "forbidden", "message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"type": "prefix_slot_error", "message": str(exc)}})
        return {"slot": _prefix_slot_to_dict(ckpt)}

    @app.post("/v1/nexus/prefix_slots/restore")
    async def prefix_slots_restore(request: Request) -> Any:
        pv = getattr(app.state, "prefix_vault", None)
        if pv is None:
            return _prefix_vault_unavailable()
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body."}},
            )
        if not isinstance(body, dict) or not body.get("slot_id"):
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "slot_id is required."}},
            )
        slot_id = str(body["slot_id"])
        verify_crc = bool(body.get("verify_crc", True))
        try:
            res = pv.restore_prefix_slot(slot_id, verify_crc=verify_crc)
        except FileNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": {"type": "not_found", "message": str(exc)}})
        except Exception as exc:
            if type(exc).__name__ == "KVCacheCorruptionError":
                return JSONResponse(status_code=422, content={"error": {"type": "corruption_error", "message": str(exc)}})
            return JSONResponse(status_code=500, content={"error": {"type": "prefix_slot_error", "message": str(exc)}})
        out_res: dict[str, Any] = {
            "slot": _prefix_slot_to_dict(res.checkpoint),
            "chain_slot_ids": list(res.chain_slot_ids),
            "layer_pages": {str(k): v for k, v in res.layer_pages.items()},
            "tail_token_ids": list(res.tail_token_ids),
            "restore_ms": float(res.restore_ms),
        }
        if isinstance(res.ssm_state, (bytes, bytearray)):
            out_res["ssm_state_b64"] = base64.b64encode(bytes(res.ssm_state)).decode("ascii")
        return out_res

    @app.delete("/v1/nexus/prefix_slots/{slot_id}")
    async def prefix_slots_delete(slot_id: str, cascade: bool = False) -> Any:
        pv = getattr(app.state, "prefix_vault", None)
        if pv is None:
            return _prefix_vault_unavailable()
        try:
            deleted = pv.delete_slot(slot_id, cascade=cascade)
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": {"type": "forbidden", "message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=409, content={"error": {"type": "conflict", "message": str(exc)}})
        if not deleted:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found", "message": f"Prefix slot {slot_id!r} not found."}},
            )
        return {"deleted": True, "slot_id": slot_id}

    @app.get("/v1/slots")
    async def list_slots() -> dict[str, Any]:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            slots_out: list[dict[str, Any]] = []
            for sl in active_pool.slots():
                s_info: dict[str, Any] = {
                    "id": sl.spec.id,
                    "state": sl.state,
                    "active_requests": sl.active_refs,
                    "is_processing": sl.active_refs > 0,
                }
                if sl.scheduler is not None:
                    ss = sl.scheduler.stats()
                    s_info.update(ss)
                    s_info["is_processing"] = bool(s_info["is_processing"] or ss.get("is_processing"))
                slots_out.append(s_info)
            return {"slots": slots_out, "count": len(slots_out)}
        return {
            "slots": [
                {
                    "id": app.state.model_name,
                    "state": "loaded" if app.state.backend is not None else "mock",
                    "active_requests": 0,
                    "running_seqs": 0,
                    "waiting_seqs": 0,
                    "zombies_reaped_total": 0,
                    "is_processing": False,
                }
            ],
            "count": 1,
        }

    @app.post("/v1/compact")
    async def compact_context(request: Request) -> Any:
        counters["compact_requests"] += 1
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body."}})
        messages = list(body.get("messages") or [])
        tools = body.get("tools")
        target = int(body.get("target_tokens") or compactor.max_context_tokens)
        stable = bool(body.get("stable_prefix", True))
        req_tools = list(body.get("required_tools") or ())
        q_text = body.get("query_text")
        msgs_c, tools_c, st = compactor.compact_messages(
            messages,
            target_tokens=target,
            tools=tools,
            stable_prefix=stable,
            required_tools=req_tools,
            query_text=q_text,
        )
        return {
            "messages": msgs_c,
            "tools": tools_c,
            "prefix_hash": st.get("prefix_hash", ""),
            "stats": st,
        }

    @app.post("/v1/video/analyze")
    async def video_analyze(request: Request) -> Any:
        counters["video_requests"] += 1
        from ..core.mmproj import MmprojVisionEncoder
        import numpy as _np

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body."}})
        raw_frames = body.get("frames") or []
        if not isinstance(raw_frames, list) or not raw_frames:
            return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": "Non-empty 'frames' list required."}})
        decoded_frames: list[Any] = []
        for f in raw_frames:
            if isinstance(f, str):
                decoded_frames.append(base64.b64decode(f))
            else:
                decoded_frames.append(_np.asarray(f, dtype=_np.float32))
        max_frames = max(1, int(body.get("max_frames", 6)))
        thr = float(body.get("dedup_threshold", 0.92))
        kept_idx, _mask = MmprojVisionEncoder.select_keyframes_dedup(
            decoded_frames, max_frames=max_frames, dedup_threshold=thr
        )
        red_pct = round((1.0 - float(len(kept_idx)) / float(len(decoded_frames))) * 100.0, 2)
        out: dict[str, Any] = {
            "frames_in": len(decoded_frames),
            "frames_kept": len(kept_idx),
            "kept_indices": kept_idx,
            "reduction_pct": red_pct,
        }
        prompt = body.get("prompt")
        if prompt and app.state.backend is not None:
            res = await _call_text_backend(
                app.state.backend,
                [{"role": "user", "content": f"{prompt}\n[keyframes={kept_idx}]"}],
                options={"max_tokens": _clamp_max_tokens(int(body.get("max_tokens", 256)))},
            )
            out["analysis"] = res["text"]
        return out

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> Any:
        from ..core.context_compactor import estimate_tokens_conservative

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body."}})
        msgs = list(body.get("messages") or [])
        if body.get("system"):
            msgs = [{"role": "system", "content": _flatten_content(body.get("system"))}] + msgs
        tools = body.get("tools") or []
        n_tok = estimate_tokens_conservative(msgs) + (
            estimate_tokens_conservative(tools, num_tools=len(tools)) if tools else 0
        )
        return {"input_tokens": int(n_tok)}

    @app.post("/v1/responses")
    async def openai_responses(request: Request) -> Any:
        counters["responses_requests"] += 1
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body."}})
        model_id = str(body.get("model") or app.state.model_name)
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        prev_id = body.get("previous_response_id")
        history_msgs: list[dict[str, Any]] = []
        if prev_id:
            if prev_id in responses_store:
                history_msgs = list(responses_store[prev_id])
                responses_store.move_to_end(prev_id)
            elif responses_store_dir is not None:
                p_prev = responses_store_dir / f"{prev_id}.json"
                if p_prev.is_file():
                    try:
                        history_msgs = json.loads(p_prev.read_text(encoding="utf-8"))
                    except Exception:
                        history_msgs = []
        msgs: list[dict[str, Any]] = []
        if body.get("instructions"):
            msgs.append({"role": "system", "content": str(body["instructions"])})
        msgs.extend(history_msgs)
        raw_input = body.get("input", "")
        if isinstance(raw_input, str):
            msgs.append({"role": "user", "content": raw_input})
        elif isinstance(raw_input, list):
            for item in raw_input:
                if isinstance(item, dict) and "role" in item:
                    msgs.append({"role": str(item["role"]), "content": item.get("content", "")})
                else:
                    msgs.append({"role": "user", "content": str(item)})
        req_max = int(body.get("max_output_tokens") or body.get("max_tokens") or 256)
        msgs = _maybe_condense_first_read(request, msgs)
        r_cfg = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else None
        r_think = body.get("thinking") if isinstance(body.get("thinking"), dict) else None
        ct_kw = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else None
        resp_eth = body.get("enable_thinking")
        if resp_eth is None and r_think is not None:
            t_type = str(r_think.get("type", "")).strip().lower()
            if t_type == "enabled":
                resp_eth = True
            elif t_type == "disabled":
                resp_eth = False
        norm_r = normalize_reasoning_params(
            body.get("reasoning_effort"),
            resp_eth,
            reasoning=r_cfg,
            chat_template_kwargs=ct_kw,
            messages=msgs,
            allowed_efforts=("off", "low", "medium", "high", "xhigh", "max"),
        )
        options: dict[str, Any] = {
            "max_tokens": _clamp_max_tokens(req_max),
            "temperature": float(body.get("temperature", 0.0)),
            "tools": body.get("tools"),
            "thinking": r_think,
            "reasoning_loop_recovery": str(body.get("reasoning_loop_recovery") or os.environ.get("NEXUS_REASONING_LOOP_RECOVERY", "recover")),
            **norm_r,
        }

        def _persist(all_msgs: list[dict[str, Any]]) -> None:
            responses_store[resp_id] = list(all_msgs)
            while len(responses_store) > 128:
                responses_store.popitem(last=False)
            if responses_store_dir is not None:
                try:
                    (responses_store_dir / f"{resp_id}.json").write_text(json.dumps(all_msgs), encoding="utf-8")
                except Exception:
                    pass

        if body.get("stream"):
            sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

            async def _sse_resp() -> AsyncIterator[str]:
                created_ev = {
                    "type": "response.created",
                    "response": {"id": resp_id, "object": "response", "status": "in_progress", "model": model_id},
                }
                yield f"event: response.created\ndata: {json.dumps(created_ev)}\n\n"
                resp_cancel_ev = threading.Event()
                resp_opts = {**options, "cancel_event": resp_cancel_ev}
                stream_it = _stream_backend_tokens(app.state.backend, msgs, options=resp_opts).__aiter__()
                acc_text = ""
                resp_tc_state = StreamingToolCallState(parse_tools=True)
                resp_tool_calls_acc: list[dict[str, Any]] = []
                _END = object()

                async def _nx() -> Any:
                    try:
                        return await stream_it.__anext__()
                    except StopAsyncIteration:
                        return _END

                ntask: asyncio.Task[Any] | None = None
                ping_wait = max(0.05, float(ping_interval_s))
                poll_s = min(0.10, ping_wait)
                last_hb_t = time.perf_counter()
                disc_stop_ev = asyncio.Event()
                disc_task = asyncio.create_task(
                    watch_client_disconnect(
                        request,
                        app.state.backend,
                        resp_cancel_ev,
                        stop_event=disc_stop_ev,
                        counters=counters,
                        interval_s=0.10,
                    )
                )
                try:
                    while True:
                        if resp_cancel_ev.is_set() or await request.is_disconnected():
                            resp_cancel_ev.set()
                            _cancel_backend_safely(app.state.backend)
                            if not acc_text:
                                counters["prefill_cancellations_total"] += 1
                            break
                        if ntask is None:
                            ntask = asyncio.create_task(_nx())
                        done_s, _ = await asyncio.wait({ntask}, timeout=poll_s)
                        if not done_s:
                            if resp_cancel_ev.is_set() or await request.is_disconnected():
                                resp_cancel_ev.set()
                                _cancel_backend_safely(app.state.backend)
                                if not acc_text:
                                    counters["prefill_cancellations_total"] += 1
                                break
                            if (time.perf_counter() - last_hb_t) >= ping_wait:
                                last_hb_t = time.perf_counter()
                                counters["sse_heartbeats_total"] += 1
                                hb = {"type": "response.heartbeat", "response_id": resp_id}
                                yield ": keepalive\n\n"
                                yield f"event: response.heartbeat\ndata: {json.dumps(hb)}\n\n"
                            continue
                        ev = ntask.result()
                        ntask = None
                        if ev is _END:
                            break
                        tok = ev.get("token")
                        if tok:
                            sd_r = resp_tc_state.feed(str(tok))
                            if sd_r.tool_calls:
                                calls_r = _normalize_tool_calls(sd_r.tool_calls)
                                counters["dsml_tool_calls_parsed_total"] += len(calls_r)
                                resp_tool_calls_acc.extend(calls_r)
                                yield f"event: response.function_call_arguments.delta\ndata: {json.dumps({'type': 'response.function_call_arguments.delta', 'tool_calls': calls_r})}\n\n"
                            piece = sd_r.text
                            if not piece:
                                continue
                            acc_text += piece
                            dev = {"type": "response.output_text.delta", "delta": piece}
                            yield f"event: response.output_text.delta\ndata: {json.dumps(dev)}\n\n"
                finally:
                    disc_stop_ev.set()
                    disc_task.cancel()
                    try:
                        await disc_task
                    except (asyncio.CancelledError, Exception):
                        pass
                    if ntask is not None and not ntask.done():
                        resp_cancel_ev.set()
                        _cancel_backend_safely(app.state.backend)
                        ntask.cancel()
                        try:
                            await ntask
                        except (asyncio.CancelledError, StopAsyncIteration, Exception):
                            pass
                    aclose = getattr(stream_it, "aclose", None)
                    if callable(aclose):
                        try:
                            await aclose()
                        except Exception:
                            pass
                resp_tail = resp_tc_state.flush()
                if resp_tail.tool_calls:
                    calls_rt = _normalize_tool_calls(resp_tail.tool_calls)
                    counters["dsml_tool_calls_parsed_total"] += len(calls_rt)
                    resp_tool_calls_acc.extend(calls_rt)
                    yield f"event: response.function_call_arguments.delta\ndata: {json.dumps({'type': 'response.function_call_arguments.delta', 'tool_calls': calls_rt})}\n\n"
                if resp_tail.text:
                    acc_text += resp_tail.text
                    yield f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta', 'delta': resp_tail.text})}\n\n"
                _persist(msgs + [{"role": "assistant", "content": acc_text}])
                done_payload: dict[str, Any] = {
                    "id": resp_id,
                    "object": "response",
                    "status": "completed",
                    "model": model_id,
                    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": acc_text}]}],
                }
                if resp_tool_calls_acc:
                    done_payload["tool_calls"] = resp_tool_calls_acc
                done_ev = {
                    "type": "response.completed",
                    "response": done_payload,
                }
                yield f"event: response.completed\ndata: {json.dumps(done_ev)}\n\n"

            return StreamingResponse(_sse_resp(), media_type="text/event-stream", headers=sse_headers)

        res = await _call_text_backend(app.state.backend, msgs, options=options)
        txt = res["text"]
        resp_tcs = list(res["tool_calls"])
        if not resp_tcs and ("DSML" in txt or (body.get("tools") and "<tool_call>" in txt)):
            txt, parsed_rt = parse_tool_calls_universal(txt, strip_thinking=True)
            resp_tcs = _normalize_tool_calls(parsed_rt)
            if resp_tcs:
                counters["dsml_tool_calls_parsed_total"] += len(resp_tcs)
        _persist(msgs + [{"role": "assistant", "content": txt}])
        resp_out: dict[str, Any] = {
            "id": resp_id,
            "object": "response",
            "status": "completed",
            "model": model_id,
            "output_text": txt,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": txt}],
                }
            ],
            "previous_response_id": prev_id,
        }
        if resp_tcs:
            resp_out["tool_calls"] = resp_tcs
        return resp_out

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        target_slot: ModelSlot | None = None
        if active_pool is not None:
            try:
                target_slot = active_pool.resolve(req.model, "llm")
            except ModelNotFoundError as exc:
                return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
            model_id = target_slot.spec.id
            target_slot.counters["chat_requests"] += 1
        else:
            model_id = req.model or app.state.model_name
        counters["chat_requests"] += 1
        msgs = [m.model_dump(exclude_none=True) for m in req.messages]
        msgs = _maybe_condense_first_read(request, msgs)
        created = int(time.time())
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        prompt_flat_text = " ".join(_flatten_content(m.get("content", "")) for m in msgs)
        prompt_tok = _estimate_tokens(prompt_flat_text)
        eff_max_tok = _clamp_max_tokens(req.max_completion_tokens or req.max_tokens)
        req_thinking = req.thinking if isinstance(req.thinking, Mapping) else None
        req_eff_think = req.enable_thinking
        req_think_budget = req.reasoning_budget
        if req_thinking is not None:
            t_type = str(req_thinking.get("type", "")).strip().lower()
            if t_type == "enabled":
                req_eff_think = True
                if req_thinking.get("budget_tokens") is not None:
                    req_think_budget = max(1, int(req_thinking["budget_tokens"]))
            elif t_type == "disabled":
                req_eff_think = False
        elif req_eff_think is None and req.reasoning_effort is None and os.environ.get("NEXUS_DEFAULT_THINKING", "").strip().lower() in ("off", "false", "0", "none"):
            req_eff_think = False
        norm_r = normalize_reasoning_params(
            req.reasoning_effort,
            req_eff_think,
            reasoning=req.reasoning,
            chat_template_kwargs=req.chat_template_kwargs,
            messages=msgs,
            allowed_efforts=("off", "low", "medium", "high", "xhigh", "max"),
        )
        if req_think_budget is not None and eff_max_tok > 32:
            answer_room = min(max(16, eff_max_tok // 4), 256)
            req_think_budget = min(req_think_budget, max(16, eff_max_tok - answer_room))
        if req.response_format is not None and isinstance(req.response_format, Mapping):
            _rf_type = str(req.response_format.get("type", "")).strip().lower()
            if _rf_type in ("json_object", "json_schema", "gbnf"):
                from ..core.grammar_compiler import GrammarCompilationError, IncrementalGrammarEngine

                _tok_obj = getattr(app.state.backend, "_tok", None) if app.state.backend is not None else None
                try:
                    IncrementalGrammarEngine.from_response_format(
                        req.response_format,
                        tokenizer=_tok_obj,
                    )
                except GrammarCompilationError as exc:
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"type": "invalid_request_error", "message": f"Invalid response_format: {exc}"}},
                    )
        options: dict[str, Any] = {
            "max_tokens": eff_max_tok,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "seed": req.seed,
            "stop": req.stop,
            "tools": req.tools,
            "tool_choice": req.tool_choice,
            "parallel_tool_calls": req.parallel_tool_calls,
            "response_format": req.response_format,
            "reasoning_budget": req_think_budget,
            "thinking": dict(req_thinking) if req_thinking is not None else None,
            "reasoning_loop_recovery": req.reasoning_loop_recovery or os.environ.get("NEXUS_REASONING_LOOP_RECOVERY", "recover"),
            **norm_r,
        }
        loop_info = detect_cross_turn_tool_loop(msgs)
        if loop_info is not None:
            msgs, loop_floors = apply_cross_turn_loop_breaker(msgs, loop_info)
            counters["cross_turn_loops_broken_total"] += 1
            options["temperature"] = max(float(options.get("temperature") or 0.0), loop_floors["temperature_floor"])
            options["dry_multiplier"] = max(float(options.get("dry_multiplier") or 0.0), loop_floors["dry_multiplier_floor"])
            options["presence_penalty"] = max(float(options.get("presence_penalty") or 0.0), loop_floors["presence_penalty_floor"])
        include_usage = bool((req.stream_options or {}).get("include_usage", False))

        if req.stream:
            sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
            stops_list = (
                [req.stop]
                if isinstance(req.stop, str) and req.stop
                else [str(s) for s in (req.stop or []) if s]
            )
            max_stop_len = max((len(s) for s in stops_list), default=0)

            lease_cm = active_pool.acquire(model_id, "llm") if active_pool is not None else None
            lease = None
            if lease_cm is not None:
                try:
                    lease = await lease_cm.__aenter__()
                except PoolExhaustedError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                        headers={"Retry-After": "1"},
                    )

            async def _sse_openai() -> AsyncIterator[str]:
                t_start = time.perf_counter()
                t_prev: float | None = None
                emitted_text = ""
                emitted_calls: list[dict[str, Any]] = []
                comp_tok = 0
                finish_reason = "stop"
                backend_finish_reason: str | None = None
                stop_hit = False
                pending = ""
                emitted_reasoning = ""
                sanitizer = StreamingToolCallState(parse_tools=bool(req.tools))
                _END = object()
                next_task: asyncio.Task[Any] | None = None
                ping_wait_s = max(0.05, float(ping_interval_s))
                poll_s = min(0.10, ping_wait_s)
                last_hb_t = time.perf_counter()
                oai_cancel_ev = threading.Event()
                stream_opts = {**options, "cancel_event": oai_cancel_ev}
                token_iter = None
                eff_be = None
                oai_disc_stop = asyncio.Event()
                oai_disc_task: asyncio.Task[Any] | None = None

                try:
                    eff_be = lease.handle if lease is not None else app.state.backend
                    oai_disc_task = asyncio.create_task(
                        watch_client_disconnect(
                            request,
                            eff_be,
                            oai_cancel_ev,
                            stop_event=oai_disc_stop,
                            counters=counters,
                            interval_s=0.10,
                        )
                    )
                    use_server_guard = not _backend_has_guard(eff_be)
                    guard = _try_create_degeneration_guard() if use_server_guard else None

                    first_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(first_chunk)}\n\n"

                    eff_sched = lease.slot.scheduler if lease is not None else None
                    token_iter = (
                        eff_sched.stream(msgs, options=stream_opts)
                        if eff_sched is not None
                        else _stream_backend_tokens(eff_be, msgs, options=stream_opts)
                    ).__aiter__()

                    async def _next_ev() -> Any:
                        try:
                            return await token_iter.__anext__()
                        except StopAsyncIteration:
                            return _END

                    while True:
                        if oai_cancel_ev.is_set() or await request.is_disconnected():
                            oai_cancel_ev.set()
                            _cancel_backend_safely(eff_be)
                            if t_prev is None:
                                counters["prefill_cancellations_total"] += 1
                            finish_reason = "cancelled"
                            break
                        if next_task is None:
                            next_task = asyncio.create_task(_next_ev())
                        done_set, _ = await asyncio.wait({next_task}, timeout=poll_s)
                        if not done_set:
                            if oai_cancel_ev.is_set() or await request.is_disconnected():
                                oai_cancel_ev.set()
                                _cancel_backend_safely(eff_be)
                                if t_prev is None:
                                    counters["prefill_cancellations_total"] += 1
                                finish_reason = "cancelled"
                                break
                            if (time.perf_counter() - last_hb_t) >= ping_wait_s:
                                last_hb_t = time.perf_counter()
                                # Emit SSE comment + valid OpenAI JSON heartbeat chunk (resets idle timers).
                                counters["sse_heartbeats_total"] += 1
                                hb_chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                                }
                                yield ": keepalive\n\n"
                                yield f"data: {json.dumps(hb_chunk)}\n\n"
                            continue
                        ev = next_task.result()
                        next_task = None
                        if ev is _END:
                            break

                        now = time.perf_counter()
                        if t_prev is None:
                            dt = max(0.0, now - t_start)
                            ttft_samples_s.append(dt)
                            if lease is not None:
                                lease.slot.ttft_s.append(dt)
                        else:
                            dt = max(0.0, now - t_prev)
                            itl_samples_s.append(dt)
                            if lease is not None:
                                lease.slot.itl_s.append(dt)
                        t_prev = now

                        ev_fr = ev.get("finish_reason")
                        if ev_fr:
                            backend_finish_reason = str(ev_fr)

                        tok = ev.get("token")
                        if tok:
                            sd = sanitizer.feed(str(tok))
                            if sd.reasoning and norm_r.get("enable_thinking", True) is not False:
                                emitted_reasoning += sd.reasoning
                            if sd.tool_calls:
                                calls_p = _normalize_tool_calls(sd.tool_calls)
                                counters["dsml_tool_calls_parsed_total"] += len(calls_p)
                                emitted_calls.extend(calls_p)
                                payload_tc = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": {"tool_calls": calls_p}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(payload_tc)}\n\n"
                            piece = sd.text
                            if piece and use_server_guard:
                                triggered, reason, _trim = _guard_observe_chunk(
                                    guard, piece, token_id=ev.get("token_id")
                                )
                                if triggered:
                                    counters["degeneration_events_total"] += 1
                                    if lease is not None:
                                        lease.slot.counters["degeneration_events_total"] += 1
                                    finish_reason = f"degeneration_guard:{reason}"
                                    break
                            if piece:
                                if stops_list:
                                    pending += piece
                                    cut_pos: int | None = None
                                    for s in stops_list:
                                        idx = pending.find(s)
                                        if idx >= 0 and (cut_pos is None or idx < cut_pos):
                                            cut_pos = idx
                                    if cut_pos is not None:
                                        flush_piece = pending[:cut_pos]
                                        pending = ""
                                        stop_hit = True
                                    elif len(pending) >= max_stop_len:
                                        keep = max(0, max_stop_len - 1)
                                        flush_piece = pending[: len(pending) - keep]
                                        pending = pending[len(pending) - keep :]
                                    else:
                                        flush_piece = ""
                                else:
                                    flush_piece = piece
                                if flush_piece:
                                    emitted_text += flush_piece
                                    comp_tok += 1
                                    payload = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [{"index": 0, "delta": {"content": flush_piece}, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(payload)}\n\n"
                                if stop_hit:
                                    finish_reason = "stop"
                                    break

                        if ev.get("tool_calls"):
                            calls = _normalize_tool_calls(ev["tool_calls"])
                            emitted_calls.extend(calls)
                            payload = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"

                    san_tail = sanitizer.flush()
                    if san_tail.reasoning and norm_r.get("enable_thinking", True) is not False:
                        emitted_reasoning += san_tail.reasoning
                    if san_tail.tool_calls and not stop_hit and finish_reason != "cancelled":
                        calls_t = _normalize_tool_calls(san_tail.tool_calls)
                        counters["dsml_tool_calls_parsed_total"] += len(calls_t)
                        emitted_calls.extend(calls_t)
                        yield f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'delta': {'tool_calls': calls_t}, 'finish_reason': None}]})}\n\n"
                    if san_tail.text and not stop_hit and finish_reason != "cancelled" and not finish_reason.startswith("degeneration_guard:"):
                        pending += san_tail.text

                    if pending and not stop_hit and finish_reason != "cancelled" and not finish_reason.startswith("degeneration_guard:"):
                        emitted_text += pending
                        comp_tok += 1
                        payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": pending}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"

                    if emitted_text and has_cjk_bleed(prompt_flat_text, emitted_text):
                        counters["cjk_bleed_detected_total"] += 1
                    counters["tokens_generated_total"] += comp_tok
                    if lease is not None:
                        lease.slot.counters["tokens_generated_total"] += comp_tok
                    if finish_reason != "cancelled":
                        if not finish_reason.startswith("degeneration_guard:") and not stop_hit:
                            if backend_finish_reason:
                                finish_reason = backend_finish_reason
                            elif emitted_calls:
                                finish_reason = "tool_calls"
                            else:
                                finish_reason = "stop"
                        end_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        yield f"data: {json.dumps(end_chunk)}\n\n"

                        if include_usage:
                            r_tok_s = _estimate_tokens(emitted_reasoning) if (emitted_reasoning and norm_r.get("enable_thinking", True) is not False) else 0
                            usage_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tok,
                                    "completion_tokens": max(comp_tok, _estimate_tokens(emitted_text)),
                                    "total_tokens": prompt_tok + max(comp_tok, _estimate_tokens(emitted_text)),
                                    "prompt_tokens_details": {"cached_tokens": 0},
                                    "completion_tokens_details": {"reasoning_tokens": r_tok_s},
                                },
                            }
                            yield f"data: {json.dumps(usage_chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                finally:
                    oai_disc_stop.set()
                    if oai_disc_task is not None:
                        oai_disc_task.cancel()
                        try:
                            await oai_disc_task
                        except (asyncio.CancelledError, Exception):
                            pass
                    if next_task is not None and not next_task.done():
                        oai_cancel_ev.set()
                        _cancel_backend_safely(eff_be)
                        next_task.cancel()
                        try:
                            await next_task
                        except (asyncio.CancelledError, StopAsyncIteration, Exception):
                            pass
                    if token_iter is not None:
                        aclose = getattr(token_iter, "aclose", None)
                        if callable(aclose):
                            try:
                                await aclose()
                            except Exception:
                                pass
                    if lease_cm is not None:
                        await lease_cm.__aexit__(None, None, None)

            return StreamingResponse(_sse_openai(), media_type="text/event-stream", headers=sse_headers)

        t0 = time.perf_counter()
        if active_pool is not None:
            try:
                async with active_pool.acquire(model_id, "llm") as lease:
                    eff_be = lease.handle
                    result = await _call_text_backend(eff_be, msgs, options=options)
                    dt0 = max(0.0, time.perf_counter() - t0)
                    ttft_samples_s.append(dt0)
                    lease.slot.ttft_s.append(dt0)
                    text, finish_reason = _apply_stop(result["text"], req.stop)
                    if not _backend_has_guard(eff_be):
                        guard = _try_create_degeneration_guard()
                        triggered, reason, safe_text = _guard_check_text(guard, text)
                        if triggered:
                            counters["degeneration_events_total"] += 1
                            lease.slot.counters["degeneration_events_total"] += 1
                            text = safe_text
                            finish_reason = f"degeneration_guard:{reason}"
                    tool_calls = result["tool_calls"]
                    comp_tok = _estimate_tokens(text) + len(tool_calls)
                    lease.slot.counters["tokens_generated_total"] += comp_tok
            except PoolExhaustedError as exc:
                return JSONResponse(
                    status_code=503,
                    content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                    headers={"Retry-After": "1"},
                )
        else:
            result = await _call_text_backend(app.state.backend, msgs, options=options)
            ttft_samples_s.append(max(0.0, time.perf_counter() - t0))
            text, finish_reason = _apply_stop(result["text"], req.stop)
            if not _backend_has_guard(app.state.backend):
                guard = _try_create_degeneration_guard()
                triggered, reason, safe_text = _guard_check_text(guard, text)
                if triggered:
                    counters["degeneration_events_total"] += 1
                    text = safe_text
                    finish_reason = f"degeneration_guard:{reason}"
            tool_calls = list(result["tool_calls"])
            reasoning_text = str(result.get("reasoning_content") or "")
            reasoning_tok = int(result.get("reasoning_tokens") or 0)
            cached_tok = int(result.get("cached_tokens") or 0)
            if "<think>" in text:
                text, split_r = split_thinking_blocks(text)
                if split_r and not reasoning_text:
                    reasoning_text = split_r
            if norm_r.get("enable_thinking") is False:
                reasoning_text = ""
                reasoning_tok = 0
            elif reasoning_text and reasoning_tok <= 0:
                reasoning_tok = _estimate_tokens(reasoning_text)
            if not tool_calls and (
                (req.tools and ("<tool_call>" in text or "<atem:function_calls>" in text or "<invoke " in text or "DSML" in text))
                or ("<\uff5cDSML\uff5c" in text or "<|DSML|" in text)
            ):
                text, parsed_tcs = parse_tool_calls_universal(text, strip_thinking=True)
                tool_calls = _normalize_tool_calls(parsed_tcs)
                if tool_calls:
                    counters["dsml_tool_calls_parsed_total"] += len(tool_calls)
            comp_tok = _estimate_tokens(text) + len(tool_calls)

        message: dict[str, Any] = {"role": "assistant", "content": text if (text or not tool_calls) else None}
        if tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": tc["function"],
                }
                for tc in tool_calls
            ]
            if not finish_reason.startswith("degeneration_guard:"):
                finish_reason = "tool_calls"

        if text and has_cjk_bleed(prompt_flat_text, text):
            counters["cjk_bleed_detected_total"] += 1
        counters["tokens_generated_total"] += comp_tok
        cached_tok_out = cached_tok if active_pool is None else int(result.get("cached_tokens") or 0)
        reasoning_tok_out = (
            reasoning_tok
            if active_pool is None
            else (0 if norm_r.get("enable_thinking") is False else int(result.get("reasoning_tokens") or 0))
        )
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": prompt_tok + comp_tok,
                "prompt_tokens_details": {"cached_tokens": cached_tok_out},
                "completion_tokens_details": {"reasoning_tokens": reasoning_tok_out},
            },
        }

    @app.post("/v1/messages")
    async def anthropic_messages(req: AnthropicMessagesRequest, request: Request) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            try:
                target_slot = active_pool.resolve(req.model, "llm")
            except ModelNotFoundError as exc:
                return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
            model_id = target_slot.spec.id
            target_slot.counters["messages_requests"] += 1
        else:
            model_id = req.model or app.state.model_name
        counters["messages_requests"] += 1
        msgs: list[dict[str, Any]] = []
        if req.system:
            msgs.append({"role": "system", "content": _flatten_content(req.system)})
        msgs.extend(req.messages)
        msgs = _maybe_condense_first_read(request, msgs)
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        prompt_tok = _estimate_tokens(" ".join(_flatten_content(m.get("content", "")) for m in msgs))
        ant_thinking = req.thinking if isinstance(req.thinking, Mapping) else None
        ant_eff_think: bool | None = None
        ant_think_budget: int | None = None
        if ant_thinking is not None:
            t_type = str(ant_thinking.get("type", "")).strip().lower()
            if t_type == "enabled":
                ant_eff_think = True
                if ant_thinking.get("budget_tokens") is not None:
                    ant_think_budget = max(1, int(ant_thinking["budget_tokens"]))
            elif t_type == "disabled":
                ant_eff_think = False
        ant_norm_r = normalize_reasoning_params(
            req.reasoning_effort,
            ant_eff_think,
            messages=msgs,
            allowed_efforts=("off", "low", "medium", "high", "xhigh", "max"),
        )
        ant_max_tok = _clamp_max_tokens(req.max_tokens)
        if ant_think_budget is not None and ant_max_tok > 32:
            ant_think_budget = min(ant_think_budget, max(16, ant_max_tok - min(max(16, ant_max_tok // 4), 256)))
        options: dict[str, Any] = {
            "max_tokens": ant_max_tok,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "stop": req.stop_sequences,
            "tools": req.tools,
            "tool_choice": req.tool_choice,
            "thinking": dict(ant_thinking) if ant_thinking is not None else None,
            "reasoning_budget": ant_think_budget,
            "reasoning_loop_recovery": req.reasoning_loop_recovery or os.environ.get("NEXUS_REASONING_LOOP_RECOVERY", "recover"),
            **ant_norm_r,
        }

        if req.stream:
            sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
            stops_list = [str(s) for s in (req.stop_sequences or []) if s]
            max_stop_len = max((len(s) for s in stops_list), default=0)

            lease_cm = active_pool.acquire(model_id, "llm") if active_pool is not None else None
            lease = None
            if lease_cm is not None:
                try:
                    lease = await lease_cm.__aenter__()
                except PoolExhaustedError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                        headers={"Retry-After": "1"},
                    )

            async def _sse_anthropic() -> AsyncIterator[str]:
                t_start = time.perf_counter()
                t_prev: float | None = None
                start_ev = {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model_id,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": prompt_tok, "output_tokens": 0},
                    },
                }
                yield f"event: message_start\ndata: {json.dumps(start_ev)}\n\n"
                yield f"event: ping\ndata: {json.dumps({'type': 'ping'})}\n\n"

                eff_be = lease.handle if lease is not None else app.state.backend
                eff_sched = lease.slot.scheduler if lease is not None else None
                ant_cancel_ev = threading.Event()
                ant_opts = {**options, "cancel_event": ant_cancel_ev}
                stream_iter = (
                    eff_sched.stream(msgs, options=ant_opts)
                    if eff_sched is not None
                    else _stream_backend_tokens(eff_be, msgs, options=ant_opts)
                ).__aiter__()
                emitted_text = ""
                tool_calls_acc: list[dict[str, Any]] = []
                ant_tc_state = StreamingToolCallState(parse_tools=True)
                text_block_open = False
                blk_idx = 0
                comp_tok = 0
                use_server_guard = not _backend_has_guard(eff_be)
                guard = _try_create_degeneration_guard() if use_server_guard else None
                degen_stop_reason: str | None = None
                backend_finish_reason: str | None = None
                stop_seq_hit: str | None = None
                pending = ""
                ant_cancelled = False

                _END = object()

                async def _next_ev() -> Any:
                    try:
                        return await stream_iter.__anext__()
                    except StopAsyncIteration:
                        return _END

                next_task: asyncio.Task[Any] | None = None
                ping_wait_s = max(0.05, float(ping_interval_s))
                poll_s = min(0.10, ping_wait_s)
                last_hb_t = time.perf_counter()
                ant_disc_stop = asyncio.Event()
                ant_disc_task = asyncio.create_task(
                    watch_client_disconnect(
                        request,
                        eff_be,
                        ant_cancel_ev,
                        stop_event=ant_disc_stop,
                        counters=counters,
                        interval_s=0.10,
                    )
                )
                try:
                    while True:
                        if ant_cancel_ev.is_set() or await request.is_disconnected():
                            ant_cancel_ev.set()
                            _cancel_backend_safely(eff_be)
                            if t_prev is None:
                                counters["prefill_cancellations_total"] += 1
                            ant_cancelled = True
                            break
                        if next_task is None:
                            next_task = asyncio.create_task(_next_ev())
                        done_set, _ = await asyncio.wait({next_task}, timeout=poll_s)
                        if not done_set:
                            if ant_cancel_ev.is_set() or await request.is_disconnected():
                                ant_cancel_ev.set()
                                _cancel_backend_safely(eff_be)
                                if t_prev is None:
                                    counters["prefill_cancellations_total"] += 1
                                ant_cancelled = True
                                break
                            if (time.perf_counter() - last_hb_t) >= ping_wait_s:
                                last_hb_t = time.perf_counter()
                                counters["sse_heartbeats_total"] += 1
                                yield ": keepalive\n\n"
                                yield f"event: ping\ndata: {json.dumps({'type': 'ping'})}\n\n"
                            continue
                        ev = next_task.result()
                        next_task = None
                        if ev is _END:
                            break

                        now = time.perf_counter()
                        if t_prev is None:
                            dt = max(0.0, now - t_start)
                            ttft_samples_s.append(dt)
                            if lease is not None:
                                lease.slot.ttft_s.append(dt)
                        else:
                            dt = max(0.0, now - t_prev)
                            itl_samples_s.append(dt)
                            if lease is not None:
                                lease.slot.itl_s.append(dt)
                        t_prev = now

                        ev_fr = ev.get("finish_reason")
                        if ev_fr:
                            backend_finish_reason = str(ev_fr)

                        tok = ev.get("token")
                        if tok:
                            sd_a = ant_tc_state.feed(str(tok))
                            if sd_a.tool_calls:
                                calls_a = _normalize_tool_calls(sd_a.tool_calls)
                                counters["dsml_tool_calls_parsed_total"] += len(calls_a)
                                tool_calls_acc.extend(calls_a)
                            piece = sd_a.text
                            if not piece:
                                continue
                            if use_server_guard:
                                triggered, reason, _trim = _guard_observe_chunk(
                                    guard, piece, token_id=ev.get("token_id")
                                )
                                if triggered:
                                    counters["degeneration_events_total"] += 1
                                    if lease is not None:
                                        lease.slot.counters["degeneration_events_total"] += 1
                                    degen_stop_reason = f"degeneration_guard:{reason}"
                                    break
                            if stops_list:
                                pending += piece
                                cut_pos: int | None = None
                                matched_s: str | None = None
                                for s in stops_list:
                                    idx = pending.find(s)
                                    if idx >= 0 and (cut_pos is None or idx < cut_pos):
                                        cut_pos = idx
                                        matched_s = s
                                if cut_pos is not None:
                                    flush_piece = pending[:cut_pos]
                                    pending = ""
                                    stop_seq_hit = matched_s
                                elif len(pending) >= max_stop_len:
                                    keep = max(0, max_stop_len - 1)
                                    flush_piece = pending[: len(pending) - keep]
                                    pending = pending[len(pending) - keep :]
                                else:
                                    flush_piece = ""
                            else:
                                flush_piece = piece
                            if flush_piece:
                                if not text_block_open:
                                    cb_start = {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {"type": "text", "text": ""},
                                    }
                                    yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"
                                    text_block_open = True
                                emitted_text += flush_piece
                                comp_tok += 1
                                cb_delta = {
                                    "type": "content_block_delta",
                                    "index": blk_idx,
                                    "delta": {"type": "text_delta", "text": flush_piece},
                                }
                                yield f"event: content_block_delta\ndata: {json.dumps(cb_delta)}\n\n"
                            if stop_seq_hit is not None:
                                break

                        if ev.get("tool_calls"):
                            tool_calls_acc.extend(_normalize_tool_calls(ev["tool_calls"]))

                    ant_tail = ant_tc_state.flush()
                    if ant_tail.tool_calls:
                        calls_at = _normalize_tool_calls(ant_tail.tool_calls)
                        counters["dsml_tool_calls_parsed_total"] += len(calls_at)
                        tool_calls_acc.extend(calls_at)
                    if ant_tail.text and stop_seq_hit is None and degen_stop_reason is None:
                        pending += ant_tail.text

                    if pending and stop_seq_hit is None and degen_stop_reason is None:
                        if not text_block_open:
                            cb_start = {
                                "type": "content_block_start",
                                "index": blk_idx,
                                "content_block": {"type": "text", "text": ""},
                            }
                            yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"
                            text_block_open = True
                        emitted_text += pending
                        comp_tok += 1
                        cb_delta = {
                            "type": "content_block_delta",
                            "index": blk_idx,
                            "delta": {"type": "text_delta", "text": pending},
                        }
                        yield f"event: content_block_delta\ndata: {json.dumps(cb_delta)}\n\n"
                finally:
                    ant_disc_stop.set()
                    ant_disc_task.cancel()
                    try:
                        await ant_disc_task
                    except (asyncio.CancelledError, Exception):
                        pass
                    if next_task is not None and not next_task.done():
                        ant_cancel_ev.set()
                        _cancel_backend_safely(eff_be)
                        next_task.cancel()
                        try:
                            await next_task
                        except (asyncio.CancelledError, StopAsyncIteration, Exception):
                            pass
                    aclose = getattr(stream_iter, "aclose", None)
                    if callable(aclose):
                        try:
                            await aclose()
                        except Exception:
                            pass
                    if lease_cm is not None:
                        await lease_cm.__aexit__(None, None, None)

                if ant_cancelled:
                    return

                if text_block_open:
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    blk_idx += 1

                tool_blocks = _openai_calls_to_anthropic_blocks(tool_calls_acc)
                if not text_block_open and not tool_blocks:
                    cb_start = {
                        "type": "content_block_start",
                        "index": blk_idx,
                        "content_block": {"type": "text", "text": ""},
                    }
                    yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    blk_idx += 1

                for tb in tool_blocks:
                    comp_tok += 1
                    cb_start = {
                        "type": "content_block_start",
                        "index": blk_idx,
                        "content_block": {"type": "tool_use", "id": tb["id"], "name": tb["name"], "input": {}},
                    }
                    yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"
                    cb_delta = {
                        "type": "content_block_delta",
                        "index": blk_idx,
                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(tb["input"])},
                    }
                    yield f"event: content_block_delta\ndata: {json.dumps(cb_delta)}\n\n"
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    blk_idx += 1

                counters["tokens_generated_total"] += comp_tok
                if lease is not None:
                    lease.slot.counters["tokens_generated_total"] += comp_tok
                if degen_stop_reason is not None:
                    stop_reason = degen_stop_reason
                elif stop_seq_hit is not None:
                    stop_reason = "stop_sequence"
                elif backend_finish_reason is not None:
                    stop_reason = "max_tokens" if backend_finish_reason == "length" else backend_finish_reason
                else:
                    stop_reason = "tool_use" if tool_blocks else "end_turn"
                msg_delta = {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq_hit},
                    "usage": {"output_tokens": comp_tok},
                }
                yield f"event: message_delta\ndata: {json.dumps(msg_delta)}\n\n"
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"

            return StreamingResponse(_sse_anthropic(), media_type="text/event-stream", headers=sse_headers)

        t0 = time.perf_counter()
        if active_pool is not None:
            try:
                async with active_pool.acquire(model_id, "llm") as lease:
                    eff_be = lease.handle
                    res = await _call_text_backend(eff_be, msgs, options=options)
                    dt0 = max(0.0, time.perf_counter() - t0)
                    ttft_samples_s.append(dt0)
                    lease.slot.ttft_s.append(dt0)
                    text, _ = _apply_stop(res["text"], req.stop_sequences)
                    stop_reason_ns: str | None = None
                    if not _backend_has_guard(eff_be):
                        guard = _try_create_degeneration_guard()
                        triggered, reason, safe_text = _guard_check_text(guard, text)
                        if triggered:
                            counters["degeneration_events_total"] += 1
                            lease.slot.counters["degeneration_events_total"] += 1
                            text = safe_text
                            stop_reason_ns = f"degeneration_guard:{reason}"
                    tool_blocks = _openai_calls_to_anthropic_blocks(res["tool_calls"])
                    comp_tok = _estimate_tokens(text) + len(tool_blocks)
                    lease.slot.counters["tokens_generated_total"] += comp_tok
            except PoolExhaustedError as exc:
                return JSONResponse(
                    status_code=503,
                    content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                    headers={"Retry-After": "1"},
                )
        else:
            res = await _call_text_backend(app.state.backend, msgs, options=options)
            ttft_samples_s.append(max(0.0, time.perf_counter() - t0))
            text, _ = _apply_stop(res["text"], req.stop_sequences)
            stop_reason_ns = None
            if not _backend_has_guard(app.state.backend):
                guard = _try_create_degeneration_guard()
                triggered, reason, safe_text = _guard_check_text(guard, text)
                if triggered:
                    counters["degeneration_events_total"] += 1
                    text = safe_text
                    stop_reason_ns = f"degeneration_guard:{reason}"
            ant_tcs = list(res["tool_calls"])
            if not ant_tcs and ("DSML" in text or (req.tools and ("<tool_call>" in text or "<invoke " in text))):
                text, parsed_at = parse_tool_calls_universal(text, strip_thinking=True)
                ant_tcs = _normalize_tool_calls(parsed_at)
                if ant_tcs:
                    counters["dsml_tool_calls_parsed_total"] += len(ant_tcs)
            tool_blocks = _openai_calls_to_anthropic_blocks(ant_tcs)
            comp_tok = _estimate_tokens(text) + len(tool_blocks)
        content_blocks: list[dict[str, Any]] = []
        if text or not tool_blocks:
            content_blocks.append({"type": "text", "text": text})
        content_blocks.extend(tool_blocks)
        counters["tokens_generated_total"] += comp_tok
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": content_blocks,
            "stop_reason": stop_reason_ns or ("tool_use" if tool_blocks else "end_turn"),
            "stop_sequence": None,
            "usage": {"input_tokens": prompt_tok, "output_tokens": comp_tok},
        }

    @app.post("/v1/images/generations")
    async def image_generations(req: ImageGenerationRequest) -> Any:
        counters["image_requests"] += 1
        active_pool: NexusModelPool | None = app.state.pool

        async def _invoke_diff(diff_be: Any) -> Any:
            if hasattr(diff_be, "generate_images"):
                fn = diff_be.generate_images
                kw = {
                    "prompt": req.prompt,
                    "n": req.n,
                    "size": req.size,
                    "steps": req.steps,
                    "guidance_scale": req.guidance_scale,
                    "response_format": req.response_format,
                }
                res = await fn(**kw) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, **kw)
            elif callable(diff_be):
                res = await diff_be(req.model_dump()) if inspect.iscoroutinefunction(diff_be) else await asyncio.to_thread(diff_be, req.model_dump())
            else:
                return JSONResponse(
                    status_code=501,
                    content={"error": {"type": "invalid_backend", "message": "Diffusion backend is not callable."}},
                )
            if inspect.isawaitable(res):
                res = await res
            return res if isinstance(res, dict) else {"created": int(time.time()), "data": res}

        if active_pool is not None and (req.model is not None or app.state.diffusion_backend is None):
            try:
                slot = active_pool.resolve(req.model, "diffusion")
            except ModelNotFoundError as exc:
                if req.model is not None:
                    return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
                slot = None
            if slot is not None and slot.spec.modality == "diffusion":
                slot.counters["image_requests"] += 1
                try:
                    async with active_pool.acquire(slot.spec.id, "diffusion") as lease:
                        return await _invoke_diff(lease.handle)
                except PoolExhaustedError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                        headers={"Retry-After": "1"},
                    )

        diff_be = app.state.diffusion_backend
        if diff_be is None:
            return JSONResponse(
                status_code=501,
                content={
                    "error": {
                        "type": "not_implemented",
                        "message": "No diffusion backend attached to this NEXUS server.",
                    }
                },
            )
        return await _invoke_diff(diff_be)

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request) -> Any:
        counters["audio_requests"] += 1
        active_pool: NexusModelPool | None = app.state.pool
        ct = (request.headers.get("content-type") or "").lower()
        file_obj: Any = None
        model: str | None = request.query_params.get("model")
        language: str | None = request.query_params.get("language")
        filename = request.query_params.get("filename") or "audio.wav"
        if "multipart/form-data" in ct or "application/x-www-form-urlencoded" in ct:
            try:
                form = await request.form()
            except (RuntimeError, ImportError, AssertionError):
                return JSONResponse(
                    status_code=501,
                    content={
                        "error": {
                            "type": "missing_dependency",
                            "message": "Multipart form upload requires python-multipart (`pip install python-multipart`).",
                        }
                    },
                )
            file_obj = form.get("file")
            if form.get("model") is not None:
                model = str(form.get("model"))
            if form.get("language") is not None:
                language = str(form.get("language"))
        if file_obj is not None and hasattr(file_obj, "read"):
            raw_audio = await file_obj.read()
            if getattr(file_obj, "filename", None):
                filename = str(file_obj.filename)
        elif isinstance(file_obj, (bytes, bytearray)):
            raw_audio = bytes(file_obj)
        else:
            raw_audio = await request.body()

        async def _invoke_aud(aud_be: Any) -> Any:
            if hasattr(aud_be, "transcribe"):
                fn = aud_be.transcribe
                kw = {"filename": filename, "model": model, "language": language}
                res = await fn(raw_audio, **kw) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, raw_audio, **kw)
            elif callable(aud_be):
                kw = {"filename": filename, "model": model, "language": language}
                res = await aud_be(raw_audio, **kw) if inspect.iscoroutinefunction(aud_be) else await asyncio.to_thread(aud_be, raw_audio, **kw)
            else:
                return JSONResponse(
                    status_code=501,
                    content={"error": {"type": "invalid_backend", "message": "Audio backend is not callable."}},
                )
            if inspect.isawaitable(res):
                res = await res
            return res if isinstance(res, dict) else {"text": str(res)}

        if active_pool is not None and (model is not None or app.state.audio_backend is None):
            try:
                slot = active_pool.resolve(model, "audio")
            except ModelNotFoundError as exc:
                if model is not None:
                    return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
                slot = None
            if slot is not None and slot.spec.modality == "audio":
                slot.counters["audio_requests"] += 1
                try:
                    async with active_pool.acquire(slot.spec.id, "audio") as lease:
                        return await _invoke_aud(lease.handle)
                except PoolExhaustedError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                        headers={"Retry-After": "1"},
                    )

        aud_be = app.state.audio_backend
        if aud_be is None:
            return JSONResponse(
                status_code=501,
                content={
                    "error": {
                        "type": "not_implemented",
                        "message": "No audio transcription backend attached to this NEXUS server.",
                    }
                },
            )
        return await _invoke_aud(aud_be)

    @app.post("/v1/onnx/infer")
    async def onnx_infer(req: OnnxInferRequest) -> Any:
        counters["onnx_requests"] += 1
        active_pool: NexusModelPool | None = app.state.pool
        has_ort = importlib.util.find_spec("onnxruntime") is not None

        def _jsonable(val: Any) -> Any:
            if hasattr(val, "tolist") and callable(val.tolist):
                return val.tolist()
            if isinstance(val, dict):
                return {str(k): _jsonable(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return [_jsonable(v) for v in val]
            return val

        if active_pool is None:
            if not has_ort:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "type": "missing_dependency",
                            "message": "onnxruntime is not installed.",
                        }
                    },
                )
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "No NexusModelPool attached."}},
            )

        try:
            slot = active_pool.resolve(req.model, "onnx")
        except ModelNotFoundError as exc:
            if not has_ort:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "type": "missing_dependency",
                            "message": "onnxruntime is not installed.",
                        }
                    },
                )
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "model_not_found", "message": str(exc)}},
            )

        slot.counters["onnx_requests"] += 1
        try:
            async with active_pool.acquire(req.model, "onnx") as lease:
                handle = lease.handle
                if handle is None:
                    if not has_ort:
                        return JSONResponse(
                            status_code=503,
                            content={
                                "error": {
                                    "type": "missing_dependency",
                                    "message": "onnxruntime is not installed.",
                                }
                            },
                        )
                    return JSONResponse(
                        status_code=501,
                        content={"error": {"type": "invalid_backend", "message": "ONNX model handle is empty."}},
                    )
                if hasattr(handle, "infer"):
                    fn = handle.infer
                    kw = _filter_kwargs(
                        fn,
                        {
                            "inputs": req.inputs,
                            "output_names": req.output_names,
                            "providers": req.providers,
                        },
                    )
                    if "inputs" in kw or (
                        any(p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(fn).parameters.values())
                    ):
                        res = await fn(**kw) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, **kw)
                    else:
                        res = await fn(req.inputs) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, req.inputs)
                elif hasattr(handle, "run"):
                    fn = handle.run
                    res = (
                        await fn(req.output_names, req.inputs)
                        if inspect.iscoroutinefunction(fn)
                        else await asyncio.to_thread(fn, req.output_names, req.inputs)
                    )
                elif callable(handle):
                    res = await handle(req.inputs) if inspect.iscoroutinefunction(handle) else await asyncio.to_thread(handle, req.inputs)
                else:
                    return JSONResponse(
                        status_code=501,
                        content={"error": {"type": "invalid_backend", "message": "ONNX backend is not callable."}},
                    )
                if inspect.isawaitable(res):
                    res = await res
                return {
                    "model": lease.slot.spec.id,
                    "outputs": _jsonable(res),
                }
        except (ImportError, ModuleNotFoundError) as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "missing_dependency",
                        "message": f"onnxruntime unavailable: {exc}",
                    }
                },
            )
        except PoolExhaustedError as exc:
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                headers={"Retry-After": "1"},
            )

    from ..ui.routes import register_studio_routes

    register_studio_routes(
        app,
        {
            "started_at": started_at,
            "counters": counters,
            "ttft_samples_s": ttft_samples_s,
            "itl_samples_s": itl_samples_s,
            "percentile": _percentile,
            "collect_runtime_telemetry": _collect_runtime_telemetry,
            "collect_prefill_stats": _collect_prefill_stats,
            "collect_supercluster_status": _collect_supercluster_status,
        },
        enable_ui=enable_ui,
    )
    return app


__all__ = [
    "DynamicBatcher",
    "ModelLease",
    "ModelNotFoundError",
    "ModelSlot",
    "ModelSpec",
    "NexusModelPool",
    "OnnxSessionWrapper",
    "PagedContinuousBatchScheduler",
    "PagedKvBlockPool",
    "PoolExhaustedError",
    "SeqState",
    "compact_system_reminders",
    "compact_tools_for_budget",
    "create_app",
    "normalize_reasoning_params",
]
