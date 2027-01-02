"""NEXUS v62.0 SOVEREIGNTY — Universal real-model benchmark & inspection harness.

Evaluates any local model checkpoint honestly without hardcoded model names,
brand strings, synthetic mocks, or blocking waits:
  - `.gguf` (single or `*-NNNNN-of-MMMMM.gguf` sharded) via native C++20
    `nexus_streaming_runtime_open_gguf` + `nexus_tokenizer_load_gguf`
  - `.safetensors` (single or `*.safetensors.index.json` sharded) & HF-style
    model directories via native C++20 `nexus_streaming_runtime_open_safetensors`
    + `nexus_tokenizer_load_hf_json` (with fallback to `SafetensorsStreamingRunner`)
  - Optional OpenCL GPU offload via `NexusStreamGpuHooksV8` / `NexusStreamGpuStatsV10`
    (falling back to V7/V9..V1 on older DLLs) (`--gpu off|auto|on`)
  - Honest effective weight bandwidth & 256 GB/s nominal bus utilization for
    fully-resident GPU decode (`streamed_layers == 0`), plus speculative
    `effective_bus_gbps_with_spec` clearly footnoted as NOT raw wire speed
  - Honest warm-wave `decode_tok_s` timing (never subtracts cold `ttft_ms` from warm `gen_ms`)
  - `forward_last_f32` / chunked `prefill_chunk_f32` prefill + optional `M=64`
    prefill sweep (`--prefill-sweep`, default on for `streamed_layers == 0`)
  - `.onnx`, `.pt`/`.pth`/`.bin`, `.nxls` (`NXLS4300`), `.nxar`

When `--anonymize` is passed, strips ALL filesystem paths, filenames, hostnames,
repo URLs, raw metadata names, and model brand strings from the emitted JSON,
replacing them with purely structural labels such as
`"1.5B dense BF16 SAFETENSORS"`, `"4.6B dense Q4_0/Q6_K GGUF"`,
`"9.2B hybrid Q4_K/Q6_K GGUF"`, or `"27.3B oversize hybrid Q4_K/Q3_K/IQ4_XS GGUF"`.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import re
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Mapping

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# C-ABI Struct Mirrors (native/nexus_c_api.h v49..v57)
# ---------------------------------------------------------------------------
NEXUS_RT_KV_FP32 = 0
NEXUS_RT_KV_DISK_PAGED = 3
NEXUS_STREAM_GPU_FLAG_UNIFIED_MEMORY = 1 << 0
NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR = 1 << 1
_PREFILL_CHUNK_TOKENS = 64
_NEXUS_VERSION = "62.0.0"
_NEXUS_CODENAME = "SOVEREIGNTY"
_NXLS_MAGIC = b"NXLS4300"
_SAFE_READ_CHUNK = 4 * 1024 * 1024
_DEFAULT_PROMPT = "Explain in two concise sentences how paged virtual memory works."

_GGML_TYPE_BPW: dict[str, float] = {
    "F32": 32.0,
    "F16": 16.0,
    "BF16": 16.0,
    "Q4_0": 4.5,
    "Q4_1": 5.0,
    "Q5_0": 5.5,
    "Q5_1": 6.0,
    "Q8_0": 8.5,
    "Q8_1": 9.0,
    "Q2_K": 2.625,
    "Q3_K": 3.4375,
    "Q4_K": 4.5,
    "Q5_K": 5.5,
    "Q6_K": 6.5625,
    "Q8_K": 9.125,
    "IQ2_XXS": 2.0625,
    "IQ2_XS": 2.3125,
    "IQ3_XXS": 3.0625,
    "IQ1_S": 1.5625,
    "IQ4_NL": 4.5,
    "IQ3_S": 3.4375,
    "IQ2_S": 2.5625,
    "IQ4_XS": 4.25,
    "IQ1_M": 1.75,
    "F64": 64.0,
    "I8": 8.0,
    "I16": 16.0,
    "I32": 32.0,
    "I64": 64.0,
}

_ST_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

_PATH_SCRUB_RE = re.compile(
    r"(?:[A-Za-z]:[\\/][^\s\"',;)]+|\\\\[^\s\"',;)]+|/(?:home|Users|root|tmp|var|opt|mnt|media|data|srv|etc|usr)/[^\s\"',;)]+)"
)
_URL_SCRUB_RE = re.compile(
    r"(?:https?|ftp|file|hf|ssh|git)://[^\s\"',;)]+|git@[^\s\"',;)]+"
)
_FILENAME_SCRUB_RE = re.compile(
    r"\b[^\s/\\:;,\"']+\.(?:gguf|safetensors|onnx|nxls|nxar|pth|pt|bin|json|tokenizer|model)\b",
    re.IGNORECASE,
)


class _NexusGenerateParamsC(ctypes.Structure):
    _fields_ = [
        ("max_new_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("eos_token_id", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("enable_guard", ctypes.c_int32),
        ("enable_spec_ngram", ctypes.c_int32),
        ("max_draft_len", ctypes.c_uint32),
    ]


class _NexusGenerateStatsC(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_uint32),
        ("generated_tokens", ctypes.c_uint32),
        ("verify_calls", ctypes.c_uint32),
        ("accepted_draft_tokens", ctypes.c_uint32),
        ("guard_stopped", ctypes.c_uint32),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
    ]


class _NexusRuntimeDenseConfigC(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("inter_dim", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("num_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rms_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("kv_mode", ctypes.c_int32),
    ]


class _NexusStreamingConfigC(ctypes.Structure):
    _fields_ = [
        ("max_seq_len", ctypes.c_uint32),
        ("ring_slots", ctypes.c_uint32),
        ("kv_mode", ctypes.c_int32),
        ("kv_codec_mode", ctypes.c_int32),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("kv_ram_cache_bytes", ctypes.c_uint64),
        ("kv_disk_dir_utf8", ctypes.c_char_p),
        ("pinned_hot_layers", ctypes.c_uint32),
        ("head_tile_rows", ctypes.c_uint32),
        ("enable_ngram_draft", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _NexusStreamingStatsC(ctypes.Structure):
    _fields_ = [
        ("num_layers", ctypes.c_uint32),
        ("pinned_layers", ctypes.c_uint32),
        ("streamed_layers", ctypes.c_uint32),
        ("cur_pos", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("total_model_bytes", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("ram_bytes_current", ctypes.c_uint64),
        ("ram_bytes_peak", ctypes.c_uint64),
        ("disk_bytes_read", ctypes.c_uint64),
        ("disk_reads", ctypes.c_uint64),
        ("verify_waves", ctypes.c_uint64),
        ("draft_proposed", ctypes.c_uint64),
        ("draft_accepted", ctypes.c_uint64),
        ("tokens_emitted", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
    ]


class _NexusStreamGpuHooksC(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuHooks (56 B, native/nexus_c_api.h)."""

    _fields_ = [
        ("user_ctx", ctypes.c_void_p),
        ("put_tensor", ctypes.c_void_p),
        ("linear_f32", ctypes.c_void_p),
        ("stream_linear_f32", ctypes.c_void_p),
        ("remove_tensor", ctypes.c_void_p),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("stream_vram_cap_bytes", ctypes.c_uint64),
    ]


class _NexusStreamGpuHooksV2C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuHooksV2 (96 B, native/nexus_c_api.h)."""

    _fields_ = [
        ("base", _NexusStreamGpuHooksC),
        ("multi_linear_shared_x_f32", ctypes.c_void_p),
        ("ffn_act_down_f32", ctypes.c_void_p),
        ("argmax_linear_f32", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("min_gpu_m", ctypes.c_uint32),
        ("put_tensor_zerocopy", ctypes.c_void_p),
    ]


class _NexusStreamGpuStatsV2C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV2 (112 B, 14 uint64 fields)."""

    _fields_ = [
        ("vram_layers", ctypes.c_uint64),
        ("vram_bytes_used", ctypes.c_uint64),
        ("gpu_calls", ctypes.c_uint64),
        ("cpu_calls", ctypes.c_uint64),
        ("fused_gpu_calls", ctypes.c_uint64),
        ("fused_projections_saved", ctypes.c_uint64),
        ("ram_reclaimed_bytes", ctypes.c_uint64),
        ("ple_cached_bytes", ctypes.c_uint64),
        ("promoted_layers", ctypes.c_uint64),
        ("gpu_argmax_calls", ctypes.c_uint64),
        ("zero_copy_bytes", ctypes.c_uint64),
        ("uma_cpu_routed_calls", ctypes.c_uint64),
        ("moe_hot_cache_hits", ctypes.c_uint64),
        ("moe_prefetch_calls", ctypes.c_uint64),
    ]


class _NexusStreamGpuHooksV3C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuHooksV3 (160 B)."""

    _fields_ = [
        ("v2", _NexusStreamGpuHooksV2C),
        ("create_resident_session", ctypes.c_void_p),
        ("destroy_resident_session", ctypes.c_void_p),
        ("run_resident_graph_f32", ctypes.c_void_p),
        ("sync_resident_state_to_host", ctypes.c_void_p),
        ("sync_resident_state_from_host", ctypes.c_void_p),
        ("reset_resident_state", ctypes.c_void_p),
        ("snapshot_resident_ssm", ctypes.c_void_p),
        ("restore_resident_ssm", ctypes.c_void_p),
    ]


class _NexusStreamGpuStatsV3C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV3 (192 B)."""

    _fields_ = [
        ("v2", _NexusStreamGpuStatsV2C),
        ("resident_graph_layers", ctypes.c_uint64),
        ("resident_graph_calls", ctypes.c_uint64),
        ("resident_syncs_saved", ctypes.c_uint64),
        ("mmap_sliding_unmaps", ctypes.c_uint64),
        ("vram_moe_hits", ctypes.c_uint64),
        ("vram_moe_misses", ctypes.c_uint64),
        ("vram_moe_evictions", ctypes.c_uint64),
        ("vram_moe_slots_used", ctypes.c_uint64),
        ("engram_direct_io_bytes", ctypes.c_uint64),
        ("engram_ram_saved_bytes", ctypes.c_uint64),
    ]


class _NexusStreamGpuStatsV4C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV4 (240 B)."""

    _fields_ = [
        ("v3", _NexusStreamGpuStatsV3C),
        ("multi_bus_cpu_stream_calls", ctypes.c_uint64),
        ("pcie_bytes_avoided", ctypes.c_uint64),
        ("mtp_layers_loaded", ctypes.c_uint64),
        ("mtp_draft_proposed", ctypes.c_uint64),
        ("mtp_draft_accepted", ctypes.c_uint64),
        ("active_stream_gpu_min_m", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class _NexusStreamGpuStatsV5C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV5 (304 B)."""

    _fields_ = [
        ("v4", _NexusStreamGpuStatsV4C),
        ("dual_bus_split_calls", ctypes.c_uint64),
        ("dual_bus_gpu_bytes", ctypes.c_uint64),
        ("dual_bus_cpu_bytes", ctypes.c_uint64),
        ("batched_gpu_argmax_waves", ctypes.c_uint64),
        ("pcie_logits_bytes_saved", ctypes.c_uint64),
        ("gpu_sparse_ffn_blocks_skipped", ctypes.c_uint64),
        ("gpu_sparse_ffn_blocks_total", ctypes.c_uint64),
        ("gpu_ro_vram_gbps_x100", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


assert ctypes.sizeof(_NexusStreamGpuStatsV5C) == 304, "_NexusStreamGpuStatsV5C must be 304 B"


class _NexusStreamGpuHooksV4C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuHooksV4 (40 B on 64-bit, v57.0 HYPERBUS)."""

    _fields_ = [
        ("linear_argmax_f32", ctypes.c_void_p),
        ("set_resident_ple_proj", ctypes.c_void_p),
        ("set_resident_mtp", ctypes.c_void_p),
        ("propose_mtp_gpu", ctypes.c_void_p),
        ("get_kquant_soa_count", ctypes.c_void_p),
    ]


class _NexusStreamGpuStatsV6C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV6 (368 B, v57.0 HYPERBUS)."""

    _fields_ = [
        ("v5", _NexusStreamGpuStatsV5C),
        ("bus_partition_mode", ctypes.c_uint64),
        ("pcie_pingpong_prevented", ctypes.c_uint64),
        ("dual_bus_ffn_split_calls", ctypes.c_uint64),
        ("dual_bus_argmax_pcie_saved_bytes", ctypes.c_uint64),
        ("gpu_mtp_calls", ctypes.c_uint64),
        ("ple_fused_resident_calls", ctypes.c_uint64),
        ("mt_ram_ro_bw_gbps_x100", ctypes.c_uint64),
        ("kquant_soa_tensors_uploaded", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_NexusStreamGpuStatsV6C) == 368, "_NexusStreamGpuStatsV6C must be 368 B"


class _NexusStreamGpuHooksV5C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuHooksV5 (32 B on 64-bit, v58.0 SUPERNOVA)."""

    _fields_ = [
        ("set_resident_mtp_block", ctypes.c_void_p),
        ("sync_mtp_kv_gpu", ctypes.c_void_p),
        ("propose_mtp_chain_gpu", ctypes.c_void_p),
        ("set_resident_kv_mode", ctypes.c_void_p),
    ]


class _NexusStreamGpuStatsV7C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV7 (456 B, v58.0 SUPERNOVA)."""

    _fields_ = [
        ("v6", _NexusStreamGpuStatsV6C),
        ("mtp_full_block_loaded", ctypes.c_uint64),
        ("mtp_chain_proposals", ctypes.c_uint64),
        ("mtp_chain_accepted", ctypes.c_uint64),
        ("mtp_early_stops_conf", ctypes.c_uint64),
        ("kv_gpu_mode", ctypes.c_uint64),
        ("kv_vram_saved_bytes", ctypes.c_uint64),
        ("kv_stream_prefetch_pages", ctypes.c_uint64),
        ("moe_dual_bus_parallel_calls", ctypes.c_uint64),
        ("moe_lookahead_prefetch_hits", ctypes.c_uint64),
        ("dual_bus_pool_dispatches", ctypes.c_uint64),
        ("effective_bus_multiplier_x100", ctypes.c_uint64),
    ]


if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert ctypes.sizeof(_NexusStreamGpuHooksV5C) == 32, "_NexusStreamGpuHooksV5C must be 32 B"
assert ctypes.sizeof(_NexusStreamGpuStatsV7C) == 456, "_NexusStreamGpuStatsV7C must be 456 B"


class _NexusStreamGpuHooksV6C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuHooksV6 (40 B on 64-bit, v59.0 FRONTIER)."""

    _fields_ = [
        ("mla_kv_pack_gpu", ctypes.c_void_p),
        ("mla_attend_paged_gpu", ctypes.c_void_p),
        ("sparse_indexer_scores_gpu", ctypes.c_void_p),
        ("moe_expert_cache_init_gpu", ctypes.c_void_p),
        ("moe_expert_exec_gpu", ctypes.c_void_p),
    ]


class _NexusStreamGpuStatsV8C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV8 (552 B, v59.0 FRONTIER)."""

    _fields_ = [
        ("v7", _NexusStreamGpuStatsV7C),
        ("mla_kv_mode", ctypes.c_uint64),
        ("mla_kv_bytes_allocated", ctypes.c_uint64),
        ("mla_kv_bytes_saved_vs_fp32", ctypes.c_uint64),
        ("mla_kv_pages_active", ctypes.c_uint64),
        ("engram_direct_io_lookups", ctypes.c_uint64),
        ("engram_direct_io_bytes_v59", ctypes.c_uint64),
        ("engram_ram_saved_bytes_v59", ctypes.c_uint64),
        ("expert_profile_prewarmed_slots", ctypes.c_uint64),
        ("companion_draft_proposals", ctypes.c_uint64),
        ("companion_draft_accepted", ctypes.c_uint64),
        ("vision_mmproj_calls", ctypes.c_uint64),
        ("vision_vram_bytes_used", ctypes.c_uint64),
    ]


if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert ctypes.sizeof(_NexusStreamGpuHooksV6C) == 40, "_NexusStreamGpuHooksV6C must be 40 B"
assert ctypes.sizeof(_NexusStreamGpuStatsV8C) == 552, "_NexusStreamGpuStatsV8C must be 552 B"


class _NexusStreamGpuHooksV7C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuHooksV7 (48 B on 64-bit, v60.0 ABSOLUTE)."""

    _fields_ = [
        ("q4_k_gemv_m1_v2_gpu", ctypes.c_void_p),
        ("soa_gemm_prefill_v2_gpu", ctypes.c_void_p),
        ("deltanet_chunk_wy_gpu", ctypes.c_void_p),
        ("tree_spec_attend_gpu", ctypes.c_void_p),
        ("flash_mla_decode_fp4_gpu", ctypes.c_void_p),
        ("lora_delta_add_gpu", ctypes.c_void_p),
    ]


class _NexusStreamGpuStatsV9C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV9 (648 B, v60.0 ABSOLUTE)."""

    _fields_ = [
        ("v8", _NexusStreamGpuStatsV8C),
        ("q8k_prefill_calls", ctypes.c_uint64),
        ("mxfp4_gemm_calls", ctypes.c_uint64),
        ("deltanet_wy_calls", ctypes.c_uint64),
        ("tree_spec_waves", ctypes.c_uint64),
        ("tree_spec_accepted_tokens", ctypes.c_uint64),
        ("lora_adapters_loaded", ctypes.c_uint64),
        ("lora_apply_calls", ctypes.c_uint64),
        ("prefix_checkpoints_saved", ctypes.c_uint64),
        ("prefix_checkpoints_resumed", ctypes.c_uint64),
        ("mtp_dynamic_k_avg_x100", ctypes.c_uint64),
        ("opencl_prefill_v2_calls", ctypes.c_uint64),
        ("self_draft_pauses", ctypes.c_uint64),
    ]


if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert ctypes.sizeof(_NexusStreamGpuHooksV7C) == 48, "_NexusStreamGpuHooksV7C must be 48 B"
assert ctypes.sizeof(_NexusStreamGpuStatsV9C) == 648, "_NexusStreamGpuStatsV9C must be 648 B"


class _NexusStreamGpuHooksV8C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuHooksV8 (48 B on 64-bit, v61.0 OMNIPOTENCE)."""

    _fields_ = [
        ("soa_gemm_prefill_v3_gpu", ctypes.c_void_p),
        ("batch_seq_gqa_attend_gpu", ctypes.c_void_p),
        ("quest_page_bounds_gpu", ctypes.c_void_p),
        ("i2s_gemv_m1_gpu", ctypes.c_void_p),
        ("nvfp4_gemv_m1_gpu", ctypes.c_void_p),
        ("fp8_block_gemm_gpu", ctypes.c_void_p),
    ]


class _NexusStreamGpuStatsV10C(ctypes.Structure):
    """Exact ABI mirror of NexusStreamGpuStatsV10 (744 B, v61.0 OMNIPOTENCE)."""

    _fields_ = [
        ("v9", _NexusStreamGpuStatsV9C),
        ("batch_step_calls", ctypes.c_uint64),
        ("batch_step_tokens", ctypes.c_uint64),
        ("batch_weight_reads_saved", ctypes.c_uint64),
        ("quest_pages_total", ctypes.c_uint64),
        ("quest_pages_selected", ctypes.c_uint64),
        ("grammar_masked_steps", ctypes.c_uint64),
        ("grammar_masked_tokens_total", ctypes.c_uint64),
        ("eagle_draft_proposed", ctypes.c_uint64),
        ("eagle_draft_accepted", ctypes.c_uint64),
        ("i2s_nvfp4_gemm_calls", ctypes.c_uint64),
        ("fp8_block_gemm_calls", ctypes.c_uint64),
        ("opencl_prefill_v3_calls", ctypes.c_uint64),
    ]


if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert ctypes.sizeof(_NexusStreamGpuHooksV8C) == 48, "_NexusStreamGpuHooksV8C must be 48 B"
assert ctypes.sizeof(_NexusStreamGpuStatsV10C) == 744, "_NexusStreamGpuStatsV10C must be 744 B"


# ---------------------------------------------------------------------------
# Process Memory (no psutil hard dependency)
# ---------------------------------------------------------------------------
def get_peak_rss_mb() -> float:
    """Return process peak RSS in MiB using OS-native APIs."""
    if sys.platform == "win32":
        try:
            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            get_proc = k32.GetCurrentProcess
            get_proc.restype = ctypes.c_void_p
            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(pmc)
            fn = getattr(k32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
                fn = psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_uint32]
            fn.restype = ctypes.c_int32
            if fn(get_proc(), ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
        return 0.0
    try:
        import resource  # type: ignore[import-not-found]

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        return 0.0


def _detect_system_ram_bytes() -> int:
    if sys.platform == "win32":
        try:
            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            st = _MemStatusEx()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return int(st.ullTotalPhys)
        except Exception:
            return 0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        return int(pages) * int(page_sz)
    except Exception:
        return 0


def _scrub_sensitive(text: str) -> str:
    out = _URL_SCRUB_RE.sub("<url>", text)
    out = _PATH_SCRUB_RE.sub("<path>", out)
    out = _FILENAME_SCRUB_RE.sub("<file>", out)
    for getter in (socket.gethostname, socket.getfqdn):
        try:
            hn = getter().strip()
        except Exception:
            hn = ""
        if hn and len(hn) >= 3 and hn.lower() != "localhost":
            out = re.sub(re.escape(hn), "<host>", out, flags=re.IGNORECASE)
    return out


# ---------------------------------------------------------------------------
# Native Library Loaders & Bindings
# ---------------------------------------------------------------------------
def _get_core_lib() -> ctypes.CDLL | None:
    try:
        from nexus import native_ffi as ffi

        getter = getattr(ffi, "_get_core_lib", None)
        if callable(getter):
            lib = getter()
            if lib is not None:
                return lib
        loader = getattr(ffi, "load_core_lib", None)
        if callable(loader):
            return loader()
    except Exception:
        return None
    return None


def _get_cloud_lib() -> ctypes.CDLL | None:
    try:
        from nexus import native_ffi as ffi

        getter = getattr(ffi, "_get_cloud_lib", None)
        if callable(getter):
            lib = getter()
            if lib is not None:
                return lib
        loader = getattr(ffi, "load_cloud_lib", None)
        if callable(loader):
            return loader()
    except Exception:
        return None
    return None


def _bind_core_runtime(lib: ctypes.CDLL) -> dict[str, Any]:
    fns: dict[str, Any] = {}

    def _b(name: str, res: Any, args: list[Any]) -> None:
        if hasattr(lib, name):
            fns[name] = ctypes.CFUNCTYPE(res, *args)((name, lib))

    _b("nexus_tokenizer_load_gguf", ctypes.c_void_p, [ctypes.c_char_p])
    _b("nexus_tokenizer_load_hf_json", ctypes.c_void_p, [ctypes.c_char_p])
    _b("nexus_tokenizer_destroy", None, [ctypes.c_void_p])
    _b("nexus_tokenizer_vocab_size", ctypes.c_uint32, [ctypes.c_void_p])
    _b(
        "nexus_tokenizer_special_ids",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ],
    )
    _b(
        "nexus_tokenizer_encode",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ],
    )
    _b(
        "nexus_tokenizer_decode",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ],
    )
    _b("nexus_runtime_load_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32])
    _b("nexus_runtime_destroy", None, [ctypes.c_void_p])
    _b("nexus_runtime_reset_cache", None, [ctypes.c_void_p])
    _b(
        "nexus_runtime_get_info",
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.POINTER(_NexusRuntimeDenseConfigC), ctypes.POINTER(ctypes.c_uint32)],
    )
    _b(
        "nexus_runtime_forward_f32",
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p],
    )
    _b(
        "nexus_runtime_generate_tokens",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_NexusGenerateParamsC),
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_NexusGenerateStatsC),
        ],
    )
    _b("nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_NexusStreamingConfigC)])
    _b("nexus_streaming_runtime_open_safetensors", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_NexusStreamingConfigC)])
    _b("nexus_streaming_runtime_attach_gpu", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuHooksC)])
    _b("nexus_streaming_runtime_attach_gpu_v2", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuHooksV2C)])
    _b("nexus_streaming_runtime_attach_gpu_v3", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuHooksV3C)])
    _b(
        "nexus_streaming_runtime_attach_gpu_v4",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(_NexusStreamGpuHooksC),
            ctypes.POINTER(_NexusStreamGpuHooksV2C),
            ctypes.POINTER(_NexusStreamGpuHooksV3C),
            ctypes.POINTER(_NexusStreamGpuHooksV4C),
        ],
    )
    _b(
        "nexus_streaming_runtime_get_gpu_stats",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ],
    )
    _b("nexus_streaming_runtime_get_gpu_stats_v2", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV2C)])
    _b("nexus_streaming_runtime_get_gpu_stats_v3", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV3C)])
    _b("nexus_streaming_runtime_get_gpu_stats_v4", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV4C)])
    _b("nexus_streaming_runtime_get_gpu_stats_v5", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV5C)])
    _b("nexus_streaming_runtime_get_gpu_stats_v6", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV6C)])
    _b(
        "nexus_streaming_runtime_attach_gpu_v5",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(_NexusStreamGpuHooksC),
            ctypes.POINTER(_NexusStreamGpuHooksV2C),
            ctypes.POINTER(_NexusStreamGpuHooksV3C),
            ctypes.POINTER(_NexusStreamGpuHooksV4C),
            ctypes.POINTER(_NexusStreamGpuHooksV5C),
        ],
    )
    _b("nexus_streaming_runtime_get_gpu_stats_v7", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV7C)])
    _b(
        "nexus_streaming_runtime_attach_gpu_v6",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(_NexusStreamGpuHooksC),
            ctypes.POINTER(_NexusStreamGpuHooksV2C),
            ctypes.POINTER(_NexusStreamGpuHooksV3C),
            ctypes.POINTER(_NexusStreamGpuHooksV4C),
            ctypes.POINTER(_NexusStreamGpuHooksV5C),
            ctypes.POINTER(_NexusStreamGpuHooksV6C),
        ],
    )
    _b("nexus_streaming_runtime_get_gpu_stats_v8", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV8C)])
    _b(
        "nexus_streaming_runtime_attach_gpu_v7",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(_NexusStreamGpuHooksC),
            ctypes.POINTER(_NexusStreamGpuHooksV2C),
            ctypes.POINTER(_NexusStreamGpuHooksV3C),
            ctypes.POINTER(_NexusStreamGpuHooksV4C),
            ctypes.POINTER(_NexusStreamGpuHooksV5C),
            ctypes.POINTER(_NexusStreamGpuHooksV6C),
            ctypes.POINTER(_NexusStreamGpuHooksV7C),
        ],
    )
    _b("nexus_streaming_runtime_get_gpu_stats_v9", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV9C)])
    _b(
        "nexus_streaming_runtime_attach_gpu_v8",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(_NexusStreamGpuHooksC),
            ctypes.POINTER(_NexusStreamGpuHooksV2C),
            ctypes.POINTER(_NexusStreamGpuHooksV3C),
            ctypes.POINTER(_NexusStreamGpuHooksV4C),
            ctypes.POINTER(_NexusStreamGpuHooksV5C),
            ctypes.POINTER(_NexusStreamGpuHooksV6C),
            ctypes.POINTER(_NexusStreamGpuHooksV7C),
            ctypes.POINTER(_NexusStreamGpuHooksV8C),
        ],
    )
    _b("nexus_streaming_runtime_get_gpu_stats_v10", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamGpuStatsV10C)])
    _b(
        "nexus_streaming_runtime_step_batch",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ],
    )
    _b("nexus_streaming_runtime_reset_slot", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint32])
    _b("nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    _b("nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    _b("nexus_streaming_runtime_get_stats", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_NexusStreamingStatsC)])
    _b(
        "nexus_streaming_runtime_forward_f32",
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
    )
    _b(
        "nexus_streaming_runtime_forward_last_f32",
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p],
    )
    _b(
        "nexus_streaming_runtime_prefill_chunk_f32",
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
    )
    if getattr(lib, "nexus_streaming_runtime_save_state_mem", None) is not None:
        _b(
            "nexus_streaming_runtime_save_state_mem",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)],
        )
    if getattr(lib, "nexus_streaming_runtime_load_state_mem", None) is not None:
        _b(
            "nexus_streaming_runtime_load_state_mem",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64],
        )
    _b(
        "nexus_streaming_runtime_generate_wave",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_NexusGenerateParamsC),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
    )
    return fns


def _bind_cloud_hooks(lib: ctypes.CDLL) -> Any:
    name = "nexus_cloud_fill_stream_gpu_hooks"
    if not hasattr(lib, name):
        return None
    return ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(_NexusStreamGpuHooksC),
    )((name, lib))


def _bind_cloud_hooks_v2(lib: ctypes.CDLL) -> Any:
    name = "nexus_cloud_fill_stream_gpu_hooks_v2"
    if not hasattr(lib, name):
        return None
    return ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(_NexusStreamGpuHooksV2C),
    )((name, lib))


def _bind_cloud_hooks_v3(lib: ctypes.CDLL) -> Any:
    name = "nexus_cloud_fill_stream_gpu_hooks_v3"
    if not hasattr(lib, name):
        return None
    return ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(_NexusStreamGpuHooksV3C),
    )((name, lib))


def _bind_cloud_hooks_v4(lib: ctypes.CDLL) -> _NexusStreamGpuHooksV4C | None:
    def _addr(sym: str) -> int:
        fn = getattr(lib, sym, None)
        if fn is None:
            return 0
        try:
            return int(ctypes.cast(fn, ctypes.c_void_p).value or 0)
        except Exception:
            return 0

    addrs = {
        "linear_argmax_f32": _addr("nexus_cloud_linear_argmax_f32"),
        "set_resident_ple_proj": _addr("nexus_cloud_set_resident_ple_proj"),
        "set_resident_mtp": _addr("nexus_cloud_set_resident_mtp"),
        "propose_mtp_gpu": _addr("nexus_cloud_propose_mtp_gpu"),
        "get_kquant_soa_count": _addr("nexus_cloud_get_kquant_soa_count"),
    }
    if not any(addrs.values()):
        return None
    return _NexusStreamGpuHooksV4C(
        linear_argmax_f32=ctypes.c_void_p(addrs["linear_argmax_f32"]),
        set_resident_ple_proj=ctypes.c_void_p(addrs["set_resident_ple_proj"]),
        set_resident_mtp=ctypes.c_void_p(addrs["set_resident_mtp"]),
        propose_mtp_gpu=ctypes.c_void_p(addrs["propose_mtp_gpu"]),
        get_kquant_soa_count=ctypes.c_void_p(addrs["get_kquant_soa_count"]),
    )


def _bind_cloud_hooks_v5(lib: ctypes.CDLL) -> _NexusStreamGpuHooksV5C | None:
    def _addr(sym: str) -> int:
        fn = getattr(lib, sym, None)
        if fn is None:
            return 0
        try:
            return int(ctypes.cast(fn, ctypes.c_void_p).value or 0)
        except Exception:
            return 0

    addrs = {
        "set_resident_mtp_block": _addr("nexus_cloud_set_resident_mtp_block"),
        "sync_mtp_kv_gpu": _addr("nexus_cloud_sync_mtp_kv_gpu"),
        "propose_mtp_chain_gpu": _addr("nexus_cloud_propose_mtp_chain_gpu"),
        "set_resident_kv_mode": _addr("nexus_cloud_set_resident_kv_mode"),
    }
    if not any(addrs.values()):
        return None
    return _NexusStreamGpuHooksV5C(
        set_resident_mtp_block=ctypes.c_void_p(addrs["set_resident_mtp_block"]),
        sync_mtp_kv_gpu=ctypes.c_void_p(addrs["sync_mtp_kv_gpu"]),
        propose_mtp_chain_gpu=ctypes.c_void_p(addrs["propose_mtp_chain_gpu"]),
        set_resident_kv_mode=ctypes.c_void_p(addrs["set_resident_kv_mode"]),
    )


def _bind_cloud_hooks_v6(lib: ctypes.CDLL) -> _NexusStreamGpuHooksV6C | None:
    def _addr(sym: str) -> int:
        fn = getattr(lib, sym, None)
        if fn is None:
            return 0
        try:
            return int(ctypes.cast(fn, ctypes.c_void_p).value or 0)
        except Exception:
            return 0

    addrs = {
        "mla_kv_pack_gpu": _addr("nexus_cloud_mla_kv_pack_gpu"),
        "mla_attend_paged_gpu": _addr("nexus_cloud_mla_attend_paged_gpu"),
        "sparse_indexer_scores_gpu": _addr("nexus_cloud_sparse_indexer_scores_gpu"),
        "moe_expert_cache_init_gpu": _addr("nexus_cloud_moe_expert_cache_init_gpu"),
        "moe_expert_exec_gpu": _addr("nexus_cloud_moe_expert_exec_gpu"),
    }
    if not any(addrs.values()):
        return None
    return _NexusStreamGpuHooksV6C(
        mla_kv_pack_gpu=ctypes.c_void_p(addrs["mla_kv_pack_gpu"]),
        mla_attend_paged_gpu=ctypes.c_void_p(addrs["mla_attend_paged_gpu"]),
        sparse_indexer_scores_gpu=ctypes.c_void_p(addrs["sparse_indexer_scores_gpu"]),
        moe_expert_cache_init_gpu=ctypes.c_void_p(addrs["moe_expert_cache_init_gpu"]),
        moe_expert_exec_gpu=ctypes.c_void_p(addrs["moe_expert_exec_gpu"]),
    )


def _bind_cloud_hooks_v7(lib: ctypes.CDLL) -> _NexusStreamGpuHooksV7C | None:
    def _addr(sym: str) -> int:
        fn = getattr(lib, sym, None)
        if fn is None:
            return 0
        try:
            return int(ctypes.cast(fn, ctypes.c_void_p).value or 0)
        except Exception:
            return 0

    addrs = {
        "q4_k_gemv_m1_v2_gpu": _addr("nexus_cloud_q4_k_gemv_m1_v2_gpu"),
        "soa_gemm_prefill_v2_gpu": _addr("nexus_cloud_soa_gemm_prefill_v2_gpu"),
        "deltanet_chunk_wy_gpu": _addr("nexus_cloud_deltanet_chunk_wy_gpu"),
        "tree_spec_attend_gpu": _addr("nexus_cloud_tree_spec_attend_gpu"),
        "flash_mla_decode_fp4_gpu": _addr("nexus_cloud_flash_mla_decode_fp4_gpu"),
        "lora_delta_add_gpu": _addr("nexus_cloud_lora_delta_add_gpu"),
    }
    if not any(addrs.values()):
        return None
    return _NexusStreamGpuHooksV7C(
        q4_k_gemv_m1_v2_gpu=ctypes.c_void_p(addrs["q4_k_gemv_m1_v2_gpu"]),
        soa_gemm_prefill_v2_gpu=ctypes.c_void_p(addrs["soa_gemm_prefill_v2_gpu"]),
        deltanet_chunk_wy_gpu=ctypes.c_void_p(addrs["deltanet_chunk_wy_gpu"]),
        tree_spec_attend_gpu=ctypes.c_void_p(addrs["tree_spec_attend_gpu"]),
        flash_mla_decode_fp4_gpu=ctypes.c_void_p(addrs["flash_mla_decode_fp4_gpu"]),
        lora_delta_add_gpu=ctypes.c_void_p(addrs["lora_delta_add_gpu"]),
    )


def _bind_cloud_hooks_v8(lib: ctypes.CDLL) -> _NexusStreamGpuHooksV8C | None:
    def _addr(sym: str) -> int:
        fn = getattr(lib, sym, None)
        if fn is None:
            return 0
        try:
            return int(ctypes.cast(fn, ctypes.c_void_p).value or 0)
        except Exception:
            return 0

    addrs = {
        "soa_gemm_prefill_v3_gpu": _addr("nexus_cloud_soa_gemm_prefill_v3_gpu"),
        "batch_seq_gqa_attend_gpu": _addr("nexus_cloud_batch_seq_gqa_attend_gpu"),
        "quest_page_bounds_gpu": _addr("nexus_cloud_quest_page_bounds_gpu"),
        "i2s_gemv_m1_gpu": _addr("nexus_cloud_i2s_gemv_m1_gpu"),
        "nvfp4_gemv_m1_gpu": _addr("nexus_cloud_nvfp4_gemv_m1_gpu"),
        "fp8_block_gemm_gpu": _addr("nexus_cloud_fp8_block_gemm_gpu"),
    }
    if not any(addrs.values()):
        return None
    return _NexusStreamGpuHooksV8C(
        soa_gemm_prefill_v3_gpu=ctypes.c_void_p(addrs["soa_gemm_prefill_v3_gpu"]),
        batch_seq_gqa_attend_gpu=ctypes.c_void_p(addrs["batch_seq_gqa_attend_gpu"]),
        quest_page_bounds_gpu=ctypes.c_void_p(addrs["quest_page_bounds_gpu"]),
        i2s_gemv_m1_gpu=ctypes.c_void_p(addrs["i2s_gemv_m1_gpu"]),
        nvfp4_gemv_m1_gpu=ctypes.c_void_p(addrs["nvfp4_gemv_m1_gpu"]),
        fp8_block_gemm_gpu=ctypes.c_void_p(addrs["fp8_block_gemm_gpu"]),
    )


# ---------------------------------------------------------------------------
# Optional OpenCL GPU Offload Lifecycle (v61 V8 -> V7 -> V6 -> V5 -> V4 -> V3 -> V2 -> V1 fallback)
# ---------------------------------------------------------------------------
def _attach_stream_gpu(
    fns: dict[str, Any],
    rt_stream: Any,
    *,
    gpu_mode: str,
    vram_mb: int,
    stream_vram_mb: int,
) -> tuple[Any, bool, float, str, str, str]:
    """Attach optional OpenCL GPU offload hooks (V7 preferred, V6..V1 fallback).

    Returns `(cloud_handle, gpu_attached, attach_gpu_ms, backend_mode, error_detail, hook_tier)`.
    Caller MUST detach (`_detach_and_close_gpu(..., hook_tier=hook_tier)`) and close `cloud_handle`.
    """
    mode = str(gpu_mode or "off").strip().lower()
    if mode == "off":
        return None, False, 0.0, "cpu_streaming", "", "cpu"
    has_v8_rt = "nexus_streaming_runtime_attach_gpu_v8" in fns
    has_v7_rt = "nexus_streaming_runtime_attach_gpu_v7" in fns
    has_v6_rt = "nexus_streaming_runtime_attach_gpu_v6" in fns
    has_v5_rt = "nexus_streaming_runtime_attach_gpu_v5" in fns
    has_v4_rt = "nexus_streaming_runtime_attach_gpu_v4" in fns
    has_v3_rt = "nexus_streaming_runtime_attach_gpu_v3" in fns
    has_v2_rt = "nexus_streaming_runtime_attach_gpu_v2" in fns
    has_v1_rt = "nexus_streaming_runtime_attach_gpu" in fns
    if not has_v8_rt and not has_v7_rt and not has_v6_rt and not has_v5_rt and not has_v4_rt and not has_v3_rt and not has_v2_rt and not has_v1_rt:
        return None, False, 0.0, "cpu_streaming_no_gpu_abi", "missing nexus_streaming_runtime_attach_gpu[_v2.._v8]", "cpu"

    cloud_lib = _get_cloud_lib()
    hooks_v8 = _bind_cloud_hooks_v8(cloud_lib) if (cloud_lib is not None and has_v8_rt) else None
    hooks_v7 = _bind_cloud_hooks_v7(cloud_lib) if (cloud_lib is not None and (has_v7_rt or has_v8_rt)) else None
    hooks_v6 = _bind_cloud_hooks_v6(cloud_lib) if (cloud_lib is not None and (has_v6_rt or has_v7_rt or has_v8_rt)) else None
    hooks_v5 = _bind_cloud_hooks_v5(cloud_lib) if (cloud_lib is not None and (has_v5_rt or has_v6_rt or has_v7_rt or has_v8_rt)) else None
    hooks_v4 = _bind_cloud_hooks_v4(cloud_lib) if (cloud_lib is not None and (has_v4_rt or has_v5_rt or has_v6_rt or has_v7_rt or has_v8_rt)) else None
    fill_v3 = _bind_cloud_hooks_v3(cloud_lib) if cloud_lib is not None else None
    fill_v2 = _bind_cloud_hooks_v2(cloud_lib) if cloud_lib is not None else None
    fill_v1 = _bind_cloud_hooks(cloud_lib) if cloud_lib is not None else None
    if cloud_lib is None or (fill_v3 is None and fill_v2 is None and fill_v1 is None):
        return None, False, 0.0, "cpu_streaming_gpu_unavailable", "nexus_cloud_fill_stream_gpu_hooks[_v2|_v3] unavailable", "cpu"

    handle_obj = None
    raw_h = None
    vram_info_mb = 0
    try:
        from nexus import native_ffi as ffi

        if getattr(ffi, "cloud_available", False):
            cand = ffi.NexusCloudHandle("gpu://opencl:0")
            ginfo = cand.gpu_info()
            if ginfo.get("available"):
                handle_obj = cand
                raw_h = getattr(cand, "_handle", None)
                vram_info_mb = int(ginfo.get("vram_free_mb") or ginfo.get("vram_total_mb") or 0)
            else:
                cand.close()
    except Exception as exc:
        return None, False, 0.0, "cpu_streaming_gpu_unavailable", str(exc), "cpu"

    if handle_obj is None or not raw_h:
        if handle_obj is not None:
            handle_obj.close()
        return None, False, 0.0, "cpu_streaming_gpu_unavailable", "OpenCL GPU device unavailable", "cpu"

    if int(vram_mb) > 0:
        vram_budget_bytes = int(vram_mb) * 1024 * 1024
    elif vram_info_mb > 0:
        vram_budget_bytes = int(vram_info_mb * 0.70) * 1024 * 1024
    else:
        vram_budget_bytes = 0
    stream_cap_bytes = max(0, int(stream_vram_mb)) * 1024 * 1024

    if has_v8_rt and hooks_v8 is not None and fill_v3 is not None:
        hooks_v3 = _NexusStreamGpuHooksV3C()
        rc_fill = int(fill_v3(ctypes.c_void_p(int(raw_h)), vram_budget_bytes, stream_cap_bytes, ctypes.byref(hooks_v3)))
        if rc_fill == 1:
            t0 = time.perf_counter()
            rc_att = int(
                fns["nexus_streaming_runtime_attach_gpu_v8"](
                    rt_stream,
                    ctypes.byref(hooks_v3.v2.base),
                    ctypes.byref(hooks_v3.v2),
                    ctypes.byref(hooks_v3),
                    None if hooks_v4 is None else ctypes.byref(hooks_v4),
                    None if hooks_v5 is None else ctypes.byref(hooks_v5),
                    None if hooks_v6 is None else ctypes.byref(hooks_v6),
                    None if hooks_v7 is None else ctypes.byref(hooks_v7),
                    ctypes.byref(hooks_v8),
                )
            )
            attach_ms = (time.perf_counter() - t0) * 1e3
            if rc_att == 0:
                return handle_obj, True, round(attach_ms, 3), "gpu_v8_omnipotence", "", "v8"

    if has_v7_rt and hooks_v7 is not None and fill_v3 is not None:
        hooks_v3 = _NexusStreamGpuHooksV3C()
        rc_fill = int(fill_v3(ctypes.c_void_p(int(raw_h)), vram_budget_bytes, stream_cap_bytes, ctypes.byref(hooks_v3)))
        if rc_fill == 1:
            t0 = time.perf_counter()
            rc_att = int(
                fns["nexus_streaming_runtime_attach_gpu_v7"](
                    rt_stream,
                    ctypes.byref(hooks_v3.v2.base),
                    ctypes.byref(hooks_v3.v2),
                    ctypes.byref(hooks_v3),
                    None if hooks_v4 is None else ctypes.byref(hooks_v4),
                    None if hooks_v5 is None else ctypes.byref(hooks_v5),
                    None if hooks_v6 is None else ctypes.byref(hooks_v6),
                    ctypes.byref(hooks_v7),
                )
            )
            attach_ms = (time.perf_counter() - t0) * 1e3
            if rc_att == 0:
                return handle_obj, True, round(attach_ms, 3), "gpu_v7_absolute", "", "v7"

    if has_v6_rt and hooks_v6 is not None and fill_v3 is not None:
        hooks_v3 = _NexusStreamGpuHooksV3C()
        rc_fill = int(fill_v3(ctypes.c_void_p(int(raw_h)), vram_budget_bytes, stream_cap_bytes, ctypes.byref(hooks_v3)))
        if rc_fill == 1:
            t0 = time.perf_counter()
            rc_att = int(
                fns["nexus_streaming_runtime_attach_gpu_v6"](
                    rt_stream,
                    ctypes.byref(hooks_v3.v2.base),
                    ctypes.byref(hooks_v3.v2),
                    ctypes.byref(hooks_v3),
                    None if hooks_v4 is None else ctypes.byref(hooks_v4),
                    None if hooks_v5 is None else ctypes.byref(hooks_v5),
                    ctypes.byref(hooks_v6),
                )
            )
            attach_ms = (time.perf_counter() - t0) * 1e3
            if rc_att == 0:
                return handle_obj, True, round(attach_ms, 3), "gpu_v6_frontier", "", "v6"

    if has_v5_rt and hooks_v5 is not None and fill_v3 is not None:
        hooks_v3 = _NexusStreamGpuHooksV3C()
        rc_fill = int(fill_v3(ctypes.c_void_p(int(raw_h)), vram_budget_bytes, stream_cap_bytes, ctypes.byref(hooks_v3)))
        if rc_fill == 1:
            t0 = time.perf_counter()
            rc_att = int(
                fns["nexus_streaming_runtime_attach_gpu_v5"](
                    rt_stream,
                    ctypes.byref(hooks_v3.v2.base),
                    ctypes.byref(hooks_v3.v2),
                    ctypes.byref(hooks_v3),
                    None if hooks_v4 is None else ctypes.byref(hooks_v4),
                    ctypes.byref(hooks_v5),
                )
            )
            attach_ms = (time.perf_counter() - t0) * 1e3
            if rc_att == 0:
                return handle_obj, True, round(attach_ms, 3), "gpu_v5_supernova", "", "v5"

    if has_v4_rt and hooks_v4 is not None and fill_v3 is not None:
        hooks_v3 = _NexusStreamGpuHooksV3C()
        rc_fill = int(fill_v3(ctypes.c_void_p(int(raw_h)), vram_budget_bytes, stream_cap_bytes, ctypes.byref(hooks_v3)))
        if rc_fill == 1:
            t0 = time.perf_counter()
            rc_att = int(
                fns["nexus_streaming_runtime_attach_gpu_v4"](
                    rt_stream,
                    ctypes.byref(hooks_v3.v2.base),
                    ctypes.byref(hooks_v3.v2),
                    ctypes.byref(hooks_v3),
                    ctypes.byref(hooks_v4),
                )
            )
            attach_ms = (time.perf_counter() - t0) * 1e3
            if rc_att == 0:
                return handle_obj, True, round(attach_ms, 3), "gpu_v4_hyperbus", "", "v4"

    if has_v3_rt and fill_v3 is not None:
        hooks_v3 = _NexusStreamGpuHooksV3C()
        rc_fill = int(fill_v3(ctypes.c_void_p(int(raw_h)), vram_budget_bytes, stream_cap_bytes, ctypes.byref(hooks_v3)))
        if rc_fill == 1:
            t0 = time.perf_counter()
            rc_att = int(fns["nexus_streaming_runtime_attach_gpu_v3"](rt_stream, ctypes.byref(hooks_v3)))
            attach_ms = (time.perf_counter() - t0) * 1e3
            if rc_att == 0:
                return handle_obj, True, round(attach_ms, 3), "gpu_v3_resident", "", "v3"
            # Fall through to V2/V1 only if V3 attach unexpectedly returned non-zero.

    if has_v2_rt and fill_v2 is not None:
        hooks_v2 = _NexusStreamGpuHooksV2C()
        rc_fill = int(fill_v2(ctypes.c_void_p(int(raw_h)), vram_budget_bytes, stream_cap_bytes, ctypes.byref(hooks_v2)))
        if rc_fill == 1:
            t0 = time.perf_counter()
            rc_att = int(fns["nexus_streaming_runtime_attach_gpu_v2"](rt_stream, ctypes.byref(hooks_v2)))
            attach_ms = (time.perf_counter() - t0) * 1e3
            if rc_att != 0:
                handle_obj.close()
                return None, False, round(attach_ms, 3), "cpu_streaming_gpu_attach_failed", f"attach_gpu_v2 failed rc={rc_att}", "cpu"
            return handle_obj, True, round(attach_ms, 3), "opencl_gpu_streaming_v2", "", "v2"

    if has_v1_rt and fill_v1 is not None:
        hooks = _NexusStreamGpuHooksC()
        rc_fill = int(fill_v1(ctypes.c_void_p(int(raw_h)), vram_budget_bytes, stream_cap_bytes, ctypes.byref(hooks)))
        if rc_fill != 1:
            handle_obj.close()
            return None, False, 0.0, "cpu_streaming_gpu_unavailable", f"fill_stream_gpu_hooks failed rc={rc_fill}", "cpu"

        t0 = time.perf_counter()
        rc_att = int(fns["nexus_streaming_runtime_attach_gpu"](rt_stream, ctypes.byref(hooks)))
        attach_ms = (time.perf_counter() - t0) * 1e3
        if rc_att != 0:
            handle_obj.close()
            return None, False, round(attach_ms, 3), "cpu_streaming_gpu_attach_failed", f"attach_gpu failed rc={rc_att}", "cpu"
        return handle_obj, True, round(attach_ms, 3), "opencl_gpu_streaming", "", "v1"

    handle_obj.close()
    return None, False, 0.0, "cpu_streaming_gpu_unavailable", "no compatible GPU hook ABI available", "cpu"


def _detach_and_close_gpu(
    fns: dict[str, Any],
    rt_stream: Any,
    cloud_handle: Any,
    *,
    is_v2: bool = False,
    hook_tier: str = "",
) -> None:
    tier = hook_tier or ("v2" if is_v2 else "v1")
    if rt_stream is not None:
        try:
            if tier == "v8" and "nexus_streaming_runtime_attach_gpu_v8" in fns:
                fns["nexus_streaming_runtime_attach_gpu_v8"](rt_stream, None, None, None, None, None, None, None, None)
            elif tier == "v7" and "nexus_streaming_runtime_attach_gpu_v7" in fns:
                fns["nexus_streaming_runtime_attach_gpu_v7"](rt_stream, None, None, None, None, None, None, None)
            elif tier == "v6" and "nexus_streaming_runtime_attach_gpu_v6" in fns:
                fns["nexus_streaming_runtime_attach_gpu_v6"](rt_stream, None, None, None, None, None, None)
            elif tier == "v5" and "nexus_streaming_runtime_attach_gpu_v5" in fns:
                fns["nexus_streaming_runtime_attach_gpu_v5"](rt_stream, None, None, None, None, None)
            elif tier == "v4" and "nexus_streaming_runtime_attach_gpu_v4" in fns:
                fns["nexus_streaming_runtime_attach_gpu_v4"](rt_stream, None, None, None, None)
            elif tier == "v3" and "nexus_streaming_runtime_attach_gpu_v3" in fns:
                fns["nexus_streaming_runtime_attach_gpu_v3"](rt_stream, None)
            elif tier == "v2" and "nexus_streaming_runtime_attach_gpu_v2" in fns:
                fns["nexus_streaming_runtime_attach_gpu_v2"](rt_stream, None)
            elif "nexus_streaming_runtime_attach_gpu" in fns:
                fns["nexus_streaming_runtime_attach_gpu"](rt_stream, None)
        except Exception:
            pass
    if cloud_handle is not None:
        try:
            cloud_handle.close()
        except Exception:
            pass


def _prefill_last_logits(
    fns: dict[str, Any],
    rt_stream: Any,
    p_arr: np.ndarray,
    vocab: int,
    *,
    chunk_size: int = _PREFILL_CHUNK_TOKENS,
) -> tuple[int, np.ndarray]:
    """Run prefill returning only the final-token logits [vocab]."""
    n_tok = int(p_arr.size)
    last_logits = np.empty(max(1, vocab), dtype=np.float32)
    if n_tok > chunk_size and "nexus_streaming_runtime_prefill_chunk_f32" in fns:
        pos = 0
        while pos < n_tok:
            take = min(chunk_size, n_tok - pos)
            is_last = (pos + take) >= n_tok
            sub = np.ascontiguousarray(p_arr[pos : pos + take], dtype=np.int32)
            out_ptr = last_logits.ctypes.data if is_last else None
            rc = int(fns["nexus_streaming_runtime_prefill_chunk_f32"](rt_stream, sub.ctypes.data, take, pos, 1, out_ptr))
            if rc != 0:
                return rc, last_logits
            pos += take
        return 0, last_logits
    if "nexus_streaming_runtime_forward_last_f32" in fns:
        rc = int(fns["nexus_streaming_runtime_forward_last_f32"](rt_stream, p_arr.ctypes.data, n_tok, 0, last_logits.ctypes.data))
        return rc, last_logits
    if "nexus_streaming_runtime_prefill_chunk_f32" in fns:
        rc = int(fns["nexus_streaming_runtime_prefill_chunk_f32"](rt_stream, p_arr.ctypes.data, n_tok, 0, 1, last_logits.ctypes.data))
        return rc, last_logits
    full_logits = np.empty((n_tok, max(1, vocab)), dtype=np.float32)
    rc = int(fns["nexus_streaming_runtime_forward_f32"](rt_stream, p_arr.ctypes.data, n_tok, 1, full_logits.ctypes.data))
    if rc == 0:
        last_logits[:] = full_logits[-1]
    return rc, last_logits


# ---------------------------------------------------------------------------
# Lazy Header Inspection & Structural Anonymized Labels
# ---------------------------------------------------------------------------
def _quant_mix_label(quant_breakdown: dict[str, Any]) -> str:
    if not quant_breakdown:
        return "UNKNOWN"
    scored: list[tuple[int, str]] = []
    float_types = {"F32", "F16", "BF16"}
    total_bytes = 0
    quant_bytes = 0
    for k, v in quant_breakdown.items():
        score = int(v.get("bytes", v.get("tensors", 0))) if isinstance(v, dict) else int(v)
        name = str(k).upper()
        total_bytes += score
        if name not in float_types:
            quant_bytes += score
        scored.append((score, name))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    if quant_bytes > 0 and quant_bytes * 2 >= max(total_bytes, 1):
        pool = [(s, n) for s, n in scored if n not in float_types and s > 0]
        denom = float(quant_bytes)
    else:
        pool = [(s, n) for s, n in scored if s > 0]
        denom = float(max(total_bytes, 1))
    if not pool:
        return scored[0][1]
    chosen = [pool[0][1]]
    for s, n in pool[1:]:
        if len(chosen) >= 3:
            break
        if float(s) / denom >= 0.03:
            chosen.append(n)
    return "/".join(chosen)


def _dominant_quant_label(quant_breakdown: dict[str, Any]) -> str:
    if not quant_breakdown:
        return "UNKNOWN"
    best_name = "UNKNOWN"
    best_score = -1
    for k, v in quant_breakdown.items():
        score = int(v.get("bytes", v.get("tensors", 0))) if isinstance(v, dict) else int(v)
        if score > best_score:
            best_score = score
            best_name = str(k).upper()
    return best_name


def _structural_arch_kind(profile: dict[str, Any] | None, layers: int) -> str:
    if not profile:
        return "dense" if layers > 0 else "generic"
    has_vl = bool(profile.get("has_mmproj") or profile.get("has_vl_spatial_merger"))
    has_moe = bool(profile.get("has_moe") or profile.get("has_quant_3d_moe"))
    has_ssm = bool(profile.get("has_ssm"))
    has_hc = bool(profile.get("has_hyper_connections") or profile.get("has_lowrank_hc"))
    has_mla = bool(profile.get("has_mla"))
    has_swa = bool(profile.get("has_swa") or profile.get("has_shared_kv") or profile.get("has_ple"))
    parts: list[str] = []
    if has_vl:
        parts.append("vl")
    if has_ssm or has_hc or has_swa:
        parts.append("hybrid")
    if has_mla:
        parts.append("mla")
    if has_moe:
        parts.append("moe")
    if not parts:
        return "dense"
    return " ".join(parts)


def _format_params_label(params_b: float) -> str:
    if params_b <= 0.0:
        return "0B"
    if params_b >= 100.0:
        return f"{params_b:.0f}B"
    if params_b >= 1.0:
        return f"{params_b:.1f}B"
    return f"{params_b * 1000.0:.0f}M"


def _inspect_nxls(path: pathlib.Path) -> dict[str, Any]:
    size_bytes = path.stat().st_size
    info: dict[str, Any] = {
        "format": "nxls",
        "file_size_bytes": size_bytes,
        "shard_count": 1,
        "total_param_bytes": size_bytes,
        "tensor_count": 0,
    }
    with open(path, "rb") as f:
        hdr = f.read(64)
    if len(hdr) >= 32 and hdr[:8] == _NXLS_MAGIC:
        version, flags, num_records = struct.unpack_from("<IIQ", hdr, 8)
        info["version"] = int(version)
        info["flags"] = int(flags)
        info["tensor_count"] = int(num_records)
        if len(hdr) >= 48:
            index_offset, total_disk_bytes, total_raw_bytes = struct.unpack_from("<QQQ", hdr, 24)
            info["index_offset"] = int(index_offset)
            info["total_disk_bytes"] = int(total_disk_bytes)
            info["total_param_bytes"] = int(total_raw_bytes) or size_bytes
    else:
        info["metadata_note"] = "Header magic mismatch or compact slab"
    return info


def _inspect_nxar(path: pathlib.Path) -> dict[str, Any]:
    size_bytes = path.stat().st_size
    with open(path, "rb") as f:
        hdr = f.read(16)
    magic_tag = hdr[:4].decode("ascii", errors="replace") if len(hdr) >= 4 else ""
    return {
        "format": "nxar",
        "file_size_bytes": size_bytes,
        "shard_count": 1,
        "total_param_bytes": size_bytes,
        "magic_valid": bool(magic_tag.startswith("NX")),
        "tensor_count": 0,
    }


def _read_safetensors_header(path: pathlib.Path) -> tuple[dict[str, Any], int]:
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file header (len={len(hdr_len_bytes)})")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Safetensors header exceeds 256 MiB limit ({hdr_len})")
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    return header, 8 + int(hdr_len)


def _infer_layers_from_names(names: list[str]) -> int:
    layer_idxs: set[int] = set()
    rx = re.compile(r"(?:^|\.)(?:blk|layers|h|blocks|layer)\.(\d+)\.")
    for n in names:
        m = rx.search(n)
        if m:
            layer_idxs.add(int(m.group(1)))
    return (max(layer_idxs) + 1) if layer_idxs else 0


def _inspect_safetensors_shards(shards: list[pathlib.Path], config_data: dict[str, Any] | None = None) -> dict[str, Any]:
    from nexus.universal_adapter import detect_checkpoint_architecture

    dtypes: dict[str, int] = {}
    dtype_bytes: dict[str, int] = {}
    tensor_names: list[str] = []
    total_param_bytes = 0
    total_elements = 0
    total_file_bytes = 0
    hidden_dim = 0
    vocab_size = 0
    probe_spans: list[tuple[pathlib.Path, int, int, str]] = []

    for sp in shards:
        total_file_bytes += sp.stat().st_size
        header, data_base = _read_safetensors_header(sp)
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            tensor_names.append(name)
            dt = str(meta.get("dtype", "UNKNOWN")).upper()
            shape = meta.get("shape", [])
            offs = meta.get("data_offsets", [0, 0])
            nbytes = max(0, int(offs[1]) - int(offs[0])) if len(offs) == 2 else 0
            numel = 1
            for d in shape:
                numel *= max(1, int(d))
            if not shape:
                numel = nbytes // max(1, _ST_DTYPE_BYTES.get(dt, 2))
            dtypes[dt] = dtypes.get(dt, 0) + 1
            dtype_bytes[dt] = dtype_bytes.get(dt, 0) + nbytes
            total_param_bytes += nbytes
            total_elements += numel
            low = name.lower()
            if vocab_size == 0 and ("embed_tokens" in low or "tok_embeddings" in low or "token_embd" in low) and len(shape) == 2:
                vocab_size = int(shape[0])
                hidden_dim = int(shape[1])
            elif hidden_dim == 0 and ("norm.weight" in low or "ln_f.weight" in low) and len(shape) == 1:
                hidden_dim = int(shape[0])
            if nbytes > 0 and len(probe_spans) < 64:
                probe_spans.append((sp, data_base + int(offs[0]), nbytes, name))

    cfg = config_data or {}
    layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or _infer_layers_from_names(tensor_names))
    if hidden_dim == 0:
        hidden_dim = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model") or 0)
    if vocab_size == 0:
        vocab_size = int(cfg.get("vocab_size") or 0)

    profile = detect_checkpoint_architecture(tensor_names, cfg, dtype_breakdown=dtypes).to_dict()
    if layers > 0 and int(profile.get("num_layers", 0)) == 0:
        profile["num_layers"] = layers
    quant_breakdown = {k: {"tensors": dtypes[k], "bytes": dtype_bytes.get(k, 0)} for k in sorted(dtypes)}
    return {
        "format": "safetensors_sharded" if len(shards) > 1 else "safetensors",
        "file_size_bytes": total_file_bytes,
        "shard_count": len(shards),
        "tensor_count": len(tensor_names),
        "total_param_bytes": total_param_bytes,
        "total_elements": total_elements,
        "layers": layers,
        "hidden_dim": hidden_dim,
        "vocab_size": vocab_size,
        "quant_breakdown": quant_breakdown,
        "architecture_raw": str(cfg.get("model_type") or profile.get("family") or "transformer"),
        "architecture_profile": profile,
        "_probe_spans": probe_spans,
    }


def _extract_gguf_dims(metadata: dict[str, Any], arch: str) -> tuple[int, int, int]:
    def _lookup_int(suffix: str) -> int:
        keys = [f"{arch}.{suffix}", suffix] if arch and arch != "unknown" else [suffix]
        for k in keys:
            if k in metadata:
                try:
                    return int(metadata[k])
                except Exception:
                    pass
        tail = f".{suffix}"
        for k, v in metadata.items():
            if k.endswith(tail):
                try:
                    return int(v)
                except Exception:
                    pass
        return 0

    layers = _lookup_int("block_count")
    hidden = _lookup_int("embedding_length")
    vocab = _lookup_int("vocab_size")
    if vocab == 0:
        toks = metadata.get("tokenizer.ggml.tokens")
        if isinstance(toks, (list, tuple)):
            vocab = len(toks)
    return layers, hidden, vocab


def inspect_any_model(path: pathlib.Path) -> tuple[dict[str, Any], pathlib.Path, list[pathlib.Path]]:
    """Inspect any supported model file or HF directory without loading weights into RAM."""
    from nexus.gguf_loader import GGUFReader, discover_gguf_shards
    from nexus.universal_adapter import inspect_model_file

    target = path
    config_data: dict[str, Any] = {}
    if path.is_dir():
        cfg_p = path / "config.json"
        if cfg_p.is_file():
            try:
                config_data = json.loads(cfg_p.read_text(encoding="utf-8"))
            except Exception:
                config_data = {}
        ggufs = sorted(path.glob("*.gguf"))
        st_idx = sorted(path.glob("*.safetensors.index.json"))
        sts = sorted(path.glob("*.safetensors"))
        if ggufs:
            target = ggufs[0]
        elif st_idx:
            target = st_idx[0]
        elif sts:
            info = _inspect_safetensors_shards(sts, config_data=config_data)
            info["hf_dir"] = True
            return info, sts[0], sts
        else:
            for pattern in ("*.onnx", "*.nxls", "*.nxar", "*.pt", "*.pth", "*.bin"):
                hits = sorted(path.glob(pattern))
                if hits:
                    target = hits[0]
                    break
            else:
                raise FileNotFoundError(f"No supported model artifacts found in directory: {path}")

    low_name = target.name.lower()
    if low_name.endswith(".safetensors.index.json"):
        idx_obj = json.loads(target.read_text(encoding="utf-8"))
        weight_map = idx_obj.get("weight_map", {})
        shard_names = sorted(set(str(v) for v in weight_map.values()))
        shards = [target.parent / sn for sn in shard_names if (target.parent / sn).is_file()]
        if not shards:
            raise FileNotFoundError(f"Index file references no readable shards: {target}")
        if not config_data:
            cfg_p = target.parent / "config.json"
            if cfg_p.is_file():
                try:
                    config_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                except Exception:
                    config_data = {}
        info = _inspect_safetensors_shards(shards, config_data=config_data)
        return info, shards[0], shards

    ext = target.suffix.lower()
    if ext == ".gguf":
        shards = discover_gguf_shards(target)
        total_file_bytes = sum(s.stat().st_size for s in shards if s.is_file())
        with GGUFReader.open_auto(target) as reader:
            rep = reader.summary()
            meta = dict(getattr(reader, "metadata", {}) or {})
        arch_raw = str(rep.get("architecture", "unknown"))
        layers, hidden, vocab = _extract_gguf_dims(meta, arch_raw)
        profile = rep.get("architecture_profile") or {}
        if layers == 0:
            layers = int(profile.get("num_layers", 0))
        info = {
            "format": "gguf_sharded" if len(shards) > 1 else "gguf",
            "version": int(rep.get("version", 0)),
            "file_size_bytes": total_file_bytes,
            "shard_count": len(shards),
            "tensor_count": int(rep.get("tensor_count", 0)),
            "total_param_bytes": int(rep.get("total_param_bytes", total_file_bytes)),
            "total_elements": int(rep.get("total_elements", 0)),
            "layers": layers,
            "hidden_dim": hidden,
            "vocab_size": vocab,
            "quant_breakdown": rep.get("quant_breakdown", {}),
            "architecture_raw": arch_raw,
            "architecture_profile": profile,
        }
        return info, shards[0], shards

    if ext == ".safetensors":
        if not config_data:
            cfg_p = target.parent / "config.json"
            if cfg_p.is_file():
                try:
                    config_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                except Exception:
                    config_data = {}
        info = _inspect_safetensors_shards([target], config_data=config_data)
        return info, target, [target]

    if ext == ".nxls":
        return _inspect_nxls(target), target, [target]
    if ext == ".nxar":
        return _inspect_nxar(target), target, [target]

    rep = inspect_model_file(target)
    fbytes = int(rep.get("file_size_bytes", target.stat().st_size))
    pbytes = int(rep.get("total_param_bytes", fbytes))
    info = {
        "format": str(rep.get("format", ext.lstrip(".") or "unknown")),
        "file_size_bytes": fbytes,
        "shard_count": 1,
        "tensor_count": int(rep.get("initializer_count", rep.get("storage_entries", 0))),
        "total_param_bytes": pbytes,
        "total_elements": 0,
        "layers": int(config_data.get("num_hidden_layers", 0)),
        "hidden_dim": int(config_data.get("hidden_size", 0)),
        "vocab_size": int(config_data.get("vocab_size", 0)),
        "quant_breakdown": {},
        "architecture_raw": str(config_data.get("model_type", rep.get("format", "generic"))),
        "architecture_profile": None,
        "extra_meta": {
            k: rep[k]
            for k in ("ir_version", "node_count", "initializer_count", "storage_entries", "archive_entries")
            if k in rep
        },
    }
    return info, target, [target]


# ---------------------------------------------------------------------------
# Tier Planning
# ---------------------------------------------------------------------------
def compute_tier_plan(
    *,
    total_model_bytes: int,
    num_layers: int,
    ram_mb: int,
    vram_mb: int,
) -> dict[str, Any]:
    eff_layers = max(1, int(num_layers))
    eff_total = max(1, int(total_model_bytes))
    layer_bytes = (eff_total + eff_layers - 1) // eff_layers
    ram_bytes = int(ram_mb) * 1024 * 1024 if ram_mb > 0 else max(0, int(_detect_system_ram_bytes() * 0.6))
    vram_bytes = int(vram_mb) * 1024 * 1024 if vram_mb > 0 else 0

    for mod_name in ("nexus.core.planner", "nexus.universal_adapter", "nexus.core.elastic_hypervisor"):
        try:
            mod = __import__(mod_name, fromlist=["UniversalHardwareAutoTuner"])
            tuner_cls = getattr(mod, "UniversalHardwareAutoTuner", None)
            if tuner_cls is not None:
                tuner = tuner_cls()
                for meth in ("plan_tiers", "compute_plan", "plan"):
                    fn = getattr(tuner, meth, None)
                    if callable(fn):
                        res = fn(
                            total_model_bytes=eff_total,
                            layer_bytes=layer_bytes,
                            num_layers=eff_layers,
                            ram_budget_bytes=ram_bytes,
                            vram_budget_bytes=vram_bytes,
                        )
                        if isinstance(res, dict):
                            return {"ok": True, "planner_backend": "UniversalHardwareAutoTuner", **res}
                        if hasattr(res, "to_dict"):
                            return {"ok": True, "planner_backend": "UniversalHardwareAutoTuner", **res.to_dict()}
        except Exception:
            pass

    cloud_lib = _get_cloud_lib()
    if cloud_lib is not None and hasattr(cloud_lib, "nexus_gpu_compute_tier_plan"):
        handle_obj = None
        raw_h = None
        try:
            from nexus import native_ffi as ffi

            if getattr(ffi, "cloud_available", False):
                cand = ffi.NexusCloudHandle("gpu://opencl:0")
                if cand.gpu_info().get("available"):
                    handle_obj = cand
                    raw_h = getattr(cand, "_handle", None)
                else:
                    cand.close()
        except Exception:
            handle_obj = None
            raw_h = None
        try:
            fn = ctypes.CFUNCTYPE(
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int32),
            )(("nexus_gpu_compute_tier_plan", cloud_lib))
            vl = ctypes.c_uint64(0)
            rl = ctypes.c_uint64(0)
            dl = ctypes.c_uint64(0)
            sb = ctypes.c_uint64(0)
            dkv = ctypes.c_int32(0)
            rc = int(
                fn(
                    raw_h,
                    eff_total,
                    layer_bytes,
                    eff_layers,
                    ram_bytes,
                    vram_bytes,
                    ctypes.byref(vl),
                    ctypes.byref(rl),
                    ctypes.byref(dl),
                    ctypes.byref(sb),
                    ctypes.byref(dkv),
                )
            )
            if rc == 1:
                reported_vram_bytes = vram_bytes
                if reported_vram_bytes == 0 and handle_obj is not None:
                    try:
                        reported_vram_bytes = int(handle_obj.gpu_info().get("vram_total_mb", 0)) * 1024 * 1024
                    except Exception:
                        reported_vram_bytes = 0
                return {
                    "ok": True,
                    "planner_backend": "nexus_gpu_compute_tier_plan",
                    "vram_layers": int(vl.value),
                    "ram_layers": int(rl.value),
                    "disk_layers": int(dl.value),
                    "staging_bytes": int(sb.value),
                    "use_disk_kv": bool(dkv.value),
                    "ram_budget_bytes": ram_bytes,
                    "vram_budget_bytes": reported_vram_bytes,
                }
        finally:
            if handle_obj is not None:
                handle_obj.close()

    return {
        "ok": False,
        "planner_backend": "unavailable",
        "ram_budget_bytes": ram_bytes,
        "vram_budget_bytes": vram_bytes,
    }


# ---------------------------------------------------------------------------
# Bounded-RAM Lazy Positional Read Throughput Probe
# ---------------------------------------------------------------------------
def _probe_positional_reads(
    spans: list[tuple[pathlib.Path, int, int, str]],
    *,
    max_total_bytes: int = 64 * 1024 * 1024,
    ram_cap_bytes: int = _SAFE_READ_CHUNK,
) -> dict[str, Any]:
    buf = bytearray(min(_SAFE_READ_CHUNK, max(1, ram_cap_bytes)))
    mv = memoryview(buf)
    bytes_read = 0
    tensors_probed = 0
    t0 = time.perf_counter()
    for sp, offset, nbytes, _name in spans:
        if bytes_read >= max_total_bytes or nbytes <= 0:
            break
        remaining = min(nbytes, max_total_bytes - bytes_read)
        with open(sp, "rb") as f:
            f.seek(offset)
            while remaining > 0:
                want = min(remaining, len(buf))
                got = f.readinto(mv[:want])
                if not got:
                    break
                bytes_read += got
                remaining -= got
        tensors_probed += 1
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    read_mb_s = (bytes_read / (1024.0 * 1024.0)) / max(elapsed_ms * 1e-3, 1e-9)
    return {
        "mode": "bounded_positional_stream_probe",
        "bytes_read": bytes_read,
        "tensors_probed": tensors_probed,
        "ram_cap_bytes": len(buf),
        "read_elapsed_ms": round(elapsed_ms, 3),
        "read_mb_s": round(read_mb_s, 2),
        "peak_rss_mb": round(get_peak_rss_mb(), 2),
    }


# ---------------------------------------------------------------------------
# Native Tokenizer & Streaming Runtime Probe (GGUF + Safetensors/HF Dir)
# ---------------------------------------------------------------------------
def _tok_encode(fns: dict[str, Any], tok_h: Any, text: str) -> list[int]:
    data = text.encode("utf-8")
    need = ctypes.c_uint32(0)
    fns["nexus_tokenizer_encode"](tok_h, data, len(data), 1, 0, None, 0, ctypes.byref(need))
    cap = max(1, int(need.value) + 8)
    buf = np.empty(cap, dtype=np.int32)
    out_len = ctypes.c_uint32(0)
    rc = int(fns["nexus_tokenizer_encode"](tok_h, data, len(data), 1, 0, buf.ctypes.data, cap, ctypes.byref(out_len)))
    if rc != 0:
        raise RuntimeError(f"nexus_tokenizer_encode failed rc={rc}")
    return buf[: int(out_len.value)].tolist()


def _tok_decode(fns: dict[str, Any], tok_h: Any, ids: list[int]) -> str:
    if not ids:
        return ""
    arr = np.ascontiguousarray(ids, dtype=np.int32)
    need = ctypes.c_uint32(0)
    fns["nexus_tokenizer_decode"](tok_h, arr.ctypes.data, int(arr.size), 1, None, 0, ctypes.byref(need))
    cap = max(1, int(need.value) + 8)
    cb = ctypes.create_string_buffer(cap)
    out_len = ctypes.c_uint32(0)
    rc = int(fns["nexus_tokenizer_decode"](tok_h, arr.ctypes.data, int(arr.size), 1, cb, cap, ctypes.byref(out_len)))
    if rc != 0:
        return ""
    return cb.raw[: int(out_len.value)].decode("utf-8", errors="replace")


def _execute_streaming_probe(
    fns: dict[str, Any],
    *,
    rt_stream: Any,
    tok_h: Any,
    prompt_ids: list[int],
    eos_id: int,
    max_tokens: int,
    info: dict[str, Any],
    open_ms: float,
    gpu_mode: str,
    vram_mb: int,
    stream_vram_mb: int,
    anonymize: bool,
    tokenizer_mode: str,
    mode_label: str,
    prefill_sweep: bool = True,
) -> dict[str, Any]:
    from nexus.guard import DegenerationGuard

    cloud_handle = None
    hook_tier = "cpu"
    is_v2 = False
    try:
        cloud_handle, gpu_attached, attach_gpu_ms, gpu_backend_mode, gpu_err, hook_tier = _attach_stream_gpu(
            fns,
            rt_stream,
            gpu_mode=gpu_mode,
            vram_mb=vram_mb,
            stream_vram_mb=stream_vram_mb,
        )
        is_v2 = hook_tier in ("v2", "v3", "v4", "v5", "v6")
        if gpu_mode == "on" and not gpu_attached:
            return {
                "status": "gpu_unavailable",
                "version": _NEXUS_VERSION,
                "codename": _NEXUS_CODENAME,
                "backend_mode": gpu_backend_mode,
                "open_ms": round(open_ms, 3),
                "load_ms": round(open_ms, 3),
                "attach_gpu_ms": round(attach_gpu_ms, 3),
                "detail": gpu_err or "OpenCL GPU offload requested with --gpu on but unavailable",
            }

        st0 = _NexusStreamingStatsC()
        fns["nexus_streaming_runtime_get_stats"](rt_stream, ctypes.byref(st0))
        vocab = int(st0.vocab_size) or int(info.get("vocab_size", 0))
        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)

        t_pf0 = time.perf_counter()
        rc_pf, last_logits = _prefill_last_logits(fns, rt_stream, p_arr, vocab)
        cold_ttft_ms = (time.perf_counter() - t_pf0) * 1e3
        if rc_pf != 0:
            return {
                "status": "unsupported_arch_op",
                "version": _NEXUS_VERSION,
                "codename": _NEXUS_CODENAME,
                "mode": mode_label,
                "backend_mode": gpu_backend_mode if gpu_attached else mode_label,
                "open_ms": round(open_ms, 3),
                "load_ms": round(open_ms, 3),
                "attach_gpu_ms": round(attach_gpu_ms, 3),
                "detail": f"streaming forward failed rc={rc_pf}",
            }

        guard = DegenerationGuard()
        l_verdict = guard.check_logits(last_logits)
        finite_logits = bool(np.all(np.isfinite(last_logits)))

        out_buf = np.empty(max(1, max_tokens), dtype=np.int32)
        n_gen = ctypes.c_uint32(0)
        # Keep C guard off so greedy decode can invoke GPU argmax_linear_f32;
        # DegenerationGuard runs directly on prefill logits and generated output below.
        gp = _NexusGenerateParamsC(
            max_new_tokens=max_tokens,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.0,
            eos_token_id=eos_id,
            seed=42,
            enable_guard=0,
            enable_spec_ngram=1,
            max_draft_len=8,
        )
        fns["nexus_streaming_runtime_reset"](rt_stream)
        t_g0 = time.perf_counter()
        rc_g = int(
            fns["nexus_streaming_runtime_generate_wave"](
                rt_stream,
                p_arr.ctypes.data,
                len(prompt_ids),
                max_tokens,
                ctypes.byref(gp),
                8,
                out_buf.ctypes.data,
                ctypes.byref(n_gen),
            )
        )
        gen_ms = (time.perf_counter() - t_g0) * 1e3
        st_after = _NexusStreamingStatsC()
        fns["nexus_streaming_runtime_get_stats"](rt_stream, ctypes.byref(st_after))
        if rc_g != 0:
            return {
                "status": "unsupported_arch_op",
                "version": _NEXUS_VERSION,
                "codename": _NEXUS_CODENAME,
                "mode": mode_label,
                "backend_mode": gpu_backend_mode if gpu_attached else mode_label,
                "open_ms": round(open_ms, 3),
                "load_ms": round(open_ms, 3),
                "attach_gpu_ms": round(attach_gpu_ms, 3),
                "detail": f"generate_wave failed rc={rc_g}",
            }

        gs10 = _NexusStreamGpuStatsV10C()
        have_v10_stats = False
        if "nexus_streaming_runtime_get_gpu_stats_v10" in fns:
            rc_gs10 = int(fns["nexus_streaming_runtime_get_gpu_stats_v10"](rt_stream, ctypes.byref(gs10)))
            have_v10_stats = rc_gs10 == 0
        gs9 = gs10.v9 if have_v10_stats else _NexusStreamGpuStatsV9C()
        have_v9_stats = have_v10_stats
        if not have_v9_stats and "nexus_streaming_runtime_get_gpu_stats_v9" in fns:
            rc_gs9 = int(fns["nexus_streaming_runtime_get_gpu_stats_v9"](rt_stream, ctypes.byref(gs9)))
            have_v9_stats = rc_gs9 == 0
            if have_v9_stats:
                gs10.v9 = gs9
        gs8 = gs9.v8 if have_v9_stats else _NexusStreamGpuStatsV8C()
        have_v8_stats = have_v9_stats
        if not have_v8_stats and "nexus_streaming_runtime_get_gpu_stats_v8" in fns:
            rc_gs8 = int(fns["nexus_streaming_runtime_get_gpu_stats_v8"](rt_stream, ctypes.byref(gs8)))
            have_v8_stats = rc_gs8 == 0
            if have_v8_stats:
                gs9.v8 = gs8
        gs7 = gs8.v7 if have_v8_stats else _NexusStreamGpuStatsV7C()
        have_v7_stats = have_v8_stats
        if not have_v7_stats and "nexus_streaming_runtime_get_gpu_stats_v7" in fns:
            rc_gs7 = int(fns["nexus_streaming_runtime_get_gpu_stats_v7"](rt_stream, ctypes.byref(gs7)))
            have_v7_stats = rc_gs7 == 0
            if have_v7_stats:
                gs8.v7 = gs7
        gs6 = gs7.v6 if have_v7_stats else _NexusStreamGpuStatsV6C()
        have_v6_stats = have_v7_stats
        if not have_v6_stats and "nexus_streaming_runtime_get_gpu_stats_v6" in fns:
            rc_gs6 = int(fns["nexus_streaming_runtime_get_gpu_stats_v6"](rt_stream, ctypes.byref(gs6)))
            have_v6_stats = rc_gs6 == 0
            if have_v6_stats:
                gs7.v6 = gs6
        gs5 = gs6.v5 if have_v6_stats else _NexusStreamGpuStatsV5C()
        have_v5_stats = have_v6_stats
        if not have_v5_stats and "nexus_streaming_runtime_get_gpu_stats_v5" in fns:
            rc_gs5 = int(fns["nexus_streaming_runtime_get_gpu_stats_v5"](rt_stream, ctypes.byref(gs5)))
            have_v5_stats = rc_gs5 == 0
            if have_v5_stats:
                gs6.v5 = gs5
        gs4 = gs5.v4 if have_v5_stats else _NexusStreamGpuStatsV4C()
        have_v4_stats = have_v5_stats
        if not have_v4_stats and "nexus_streaming_runtime_get_gpu_stats_v4" in fns:
            rc_gs4 = int(fns["nexus_streaming_runtime_get_gpu_stats_v4"](rt_stream, ctypes.byref(gs4)))
            have_v4_stats = rc_gs4 == 0
            if have_v4_stats:
                gs5.v4 = gs4
        gs3 = gs4.v3 if have_v4_stats else _NexusStreamGpuStatsV3C()
        have_v3_stats = have_v4_stats
        if not have_v3_stats and "nexus_streaming_runtime_get_gpu_stats_v3" in fns:
            rc_gs3 = int(fns["nexus_streaming_runtime_get_gpu_stats_v3"](rt_stream, ctypes.byref(gs3)))
            have_v3_stats = rc_gs3 == 0
            if have_v3_stats:
                gs4.v3 = gs3
        gs2 = gs3.v2 if have_v3_stats else _NexusStreamGpuStatsV2C()
        have_v2_stats = have_v3_stats
        if not have_v2_stats and "nexus_streaming_runtime_get_gpu_stats_v2" in fns:
            rc_gs2 = int(fns["nexus_streaming_runtime_get_gpu_stats_v2"](rt_stream, ctypes.byref(gs2)))
            have_v2_stats = rc_gs2 == 0
        if not have_v2_stats and gpu_attached and "nexus_streaming_runtime_get_gpu_stats" in fns:
            vl_c, vb_c, gc_c, cc_c = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
            fns["nexus_streaming_runtime_get_gpu_stats"](
                rt_stream,
                ctypes.byref(vl_c),
                ctypes.byref(vb_c),
                ctypes.byref(gc_c),
                ctypes.byref(cc_c),
            )
            gs2.vram_layers = vl_c.value
            gs2.vram_bytes_used = vb_c.value
            gs2.gpu_calls = gc_c.value
            gs2.cpu_calls = cc_c.value

        instant_recall_metrics: dict[str, Any] = {}
        save_mem_fn = fns.get("nexus_streaming_runtime_save_state_mem")
        load_mem_fn = fns.get("nexus_streaming_runtime_load_state_mem")
        if (
            int(st_after.streamed_layers) == 0
            and len(prompt_ids) >= 3
            and save_mem_fn is not None
            and load_mem_fn is not None
        ):
            n_pref = len(prompt_ids) - 2
            pref_arr = np.ascontiguousarray(p_arr[:n_pref], dtype=np.int32)
            delta_arr = np.ascontiguousarray(p_arr[n_pref:], dtype=np.int32)
            fns["nexus_streaming_runtime_reset"](rt_stream)
            if "nexus_streaming_runtime_prefill_chunk_f32" in fns:
                rc_ir_p = int(fns["nexus_streaming_runtime_prefill_chunk_f32"](rt_stream, pref_arr.ctypes.data, n_pref, 0, 1, None))
            else:
                tmp_l = np.empty(max(1, vocab), dtype=np.float32)
                rc_ir_p = int(fns["nexus_streaming_runtime_forward_last_f32"](rt_stream, pref_arr.ctypes.data, n_pref, 0, tmp_l.ctypes.data))
            sz_c = ctypes.c_uint64(0)
            rc_ir_q = int(save_mem_fn(rt_stream, None, 0, ctypes.byref(sz_c))) if rc_ir_p == 0 else -1
            if rc_ir_q in (0, -2) and int(sz_c.value) > 0:
                ir_buf = (ctypes.c_uint8 * int(sz_c.value))()
                ir_written = ctypes.c_uint64(0)
                rc_ir_s = int(save_mem_fn(rt_stream, ir_buf, int(sz_c.value), ctypes.byref(ir_written)))
                if rc_ir_s == 0 and int(ir_written.value) > 0:
                    ref_delta = np.empty(max(1, vocab), dtype=np.float32)
                    if "nexus_streaming_runtime_forward_last_f32" in fns:
                        rc_ir_ref = int(fns["nexus_streaming_runtime_forward_last_f32"](rt_stream, delta_arr.ctypes.data, 2, n_pref, ref_delta.ctypes.data))
                    elif "nexus_streaming_runtime_prefill_chunk_f32" in fns:
                        rc_ir_ref = int(fns["nexus_streaming_runtime_prefill_chunk_f32"](rt_stream, delta_arr.ctypes.data, 2, n_pref, 1, ref_delta.ctypes.data))
                    else:
                        rc_ir_ref = -1
                    fns["nexus_streaming_runtime_reset"](rt_stream)
                    t_ir_r0 = time.perf_counter()
                    rc_ir_l = int(load_mem_fn(rt_stream, ir_buf, int(ir_written.value)))
                    ir_restore_ms = (time.perf_counter() - t_ir_r0) * 1e3
                    warm_delta = np.empty(max(1, vocab), dtype=np.float32)
                    t_ir_d0 = time.perf_counter()
                    if "nexus_streaming_runtime_forward_last_f32" in fns:
                        rc_ir_d = int(fns["nexus_streaming_runtime_forward_last_f32"](rt_stream, delta_arr.ctypes.data, 2, n_pref, warm_delta.ctypes.data))
                    elif "nexus_streaming_runtime_prefill_chunk_f32" in fns:
                        rc_ir_d = int(fns["nexus_streaming_runtime_prefill_chunk_f32"](rt_stream, delta_arr.ctypes.data, 2, n_pref, 1, warm_delta.ctypes.data))
                    else:
                        rc_ir_d = -1
                    ir_delta_ms = (time.perf_counter() - t_ir_d0) * 1e3
                    ir_ttft_ms = ir_restore_ms + ir_delta_ms
                    ir_speedup = cold_ttft_ms / max(ir_ttft_ms, 1e-6)
                    ir_parity = bool(
                        rc_ir_ref == 0
                        and rc_ir_l == 0
                        and rc_ir_d == 0
                        and np.all(np.isfinite(warm_delta))
                        and float(np.max(np.abs(warm_delta - ref_delta))) < 1e-3
                    )
                    instant_recall_metrics = {
                        "instant_recall_restore_ms": round(ir_restore_ms, 3),
                        "instant_recall_ttft_ms": round(ir_ttft_ms, 3),
                        "instant_recall_speedup_x": round(ir_speedup, 2),
                        "instant_recall_exact_parity": ir_parity,
                        "instant_recall_blob_mb": round(float(ir_written.value) / (1024.0 * 1024.0), 3),
                    }

        prefill_64_tok_s: float | None = None
        prefill_64_ms: float | None = None
        if prefill_sweep and int(st_after.streamed_layers) == 0 and len(prompt_ids) > 0:
            rep = (64 + len(prompt_ids) - 1) // len(prompt_ids)
            p64 = np.ascontiguousarray((prompt_ids * rep)[:64], dtype=np.int32)
            fns["nexus_streaming_runtime_reset"](rt_stream)
            t64 = time.perf_counter()
            rc_64, _l64 = _prefill_last_logits(fns, rt_stream, p64, vocab)
            dt64_ms = (time.perf_counter() - t64) * 1e3
            if rc_64 == 0 and dt64_ms > 0.0:
                prefill_64_ms = round(dt64_ms, 3)
                prefill_64_tok_s = round(64.0 / max(dt64_ms * 1e-3, 1e-6), 3)

        gen_ids = out_buf[: int(n_gen.value)].tolist()
        # Honest warm decode timing: measure generate_wave(1) separately AFTER capturing
        # unpolluted V7 stats; NEVER subtract cold prefill TTFT from warm total_gen_ms.
        warm_prefill_1_ms: float | None = None
        if int(st_after.streamed_layers) == 0 and len(gen_ids) >= 2:
            gp_one = _NexusGenerateParamsC(
                max_new_tokens=1,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                eos_token_id=eos_id,
                seed=42,
                enable_guard=0,
                enable_spec_ngram=1,
                max_draft_len=8,
            )
            one_out = np.empty(1, dtype=np.int32)
            one_n = ctypes.c_uint32(0)
            fns["nexus_streaming_runtime_reset"](rt_stream)
            t_w1 = time.perf_counter()
            rc_w1 = int(
                fns["nexus_streaming_runtime_generate_wave"](
                    rt_stream,
                    p_arr.ctypes.data,
                    len(prompt_ids),
                    1,
                    ctypes.byref(gp_one),
                    8,
                    one_out.ctypes.data,
                    ctypes.byref(one_n),
                )
            )
            w1_ms = (time.perf_counter() - t_w1) * 1e3
            if rc_w1 == 0 and w1_ms > 0.0:
                best_w1 = w1_ms
                if w1_ms < 1500.0:
                    fns["nexus_streaming_runtime_reset"](rt_stream)
                    t_w2 = time.perf_counter()
                    rc_w2 = int(
                        fns["nexus_streaming_runtime_generate_wave"](
                            rt_stream,
                            p_arr.ctypes.data,
                            len(prompt_ids),
                            1,
                            ctypes.byref(gp_one),
                            8,
                            one_out.ctypes.data,
                            ctypes.byref(one_n),
                        )
                    )
                    w2_ms = (time.perf_counter() - t_w2) * 1e3
                    if rc_w2 == 0 and 0.0 < w2_ms < best_w1:
                        best_w1 = w2_ms
                warm_prefill_1_ms = best_w1

        ttft_ms = warm_prefill_1_ms if (warm_prefill_1_ms is not None and warm_prefill_1_ms > 0.0) else cold_ttft_ms
        e2e_tok_s = float(len(gen_ids)) / (gen_ms / 1000.0) if (gen_ids and gen_ms > 0.0) else 0.0
        if warm_prefill_1_ms is not None and len(gen_ids) >= 2 and gen_ms > warm_prefill_1_ms and (gen_ms - warm_prefill_1_ms) >= 1.0:
            decode_ms = gen_ms - warm_prefill_1_ms
            decode_tokens_timed = len(gen_ids) - 1
            decode_tok_s = float(decode_tokens_timed) / max(decode_ms * 1e-3, 1e-6)
            decode_timing_mode = "warm_wave_delta"
        elif len(gen_ids) == 1:
            decode_ms = max(gen_ms, 1e-3)
            decode_tokens_timed = 1
            decode_tok_s = e2e_tok_s
            decode_timing_mode = "single_token"
        elif int(st_after.streamed_layers) > 0:
            decode_ms = max(gen_ms, 1e-3)
            decode_tokens_timed = len(gen_ids)
            decode_tok_s = e2e_tok_s
            decode_timing_mode = "e2e_bound_oversize"
        else:
            decode_ms = max(gen_ms, 1e-3)
            decode_tokens_timed = len(gen_ids)
            decode_tok_s = e2e_tok_s
            decode_timing_mode = "e2e_bound_fallback"

        text = _tok_decode(fns, tok_h, gen_ids) if tok_h is not None else ""
        guard.reset()
        t_verdict = guard.observe_batch(gen_ids, text) if (gen_ids and tok_h is not None) else l_verdict
        guard_ok = bool(finite_logits and l_verdict.ok and t_verdict.ok)

        prefill_tok_s = float(len(prompt_ids)) / max(ttft_ms * 1e-3, 1e-6)
        ram_peak_mb = float(st_after.ram_bytes_peak) / (1024.0 * 1024.0)
        ram_budget_mb = float(st_after.ram_budget_bytes) / (1024.0 * 1024.0)
        vram_used_mb = float(gs2.vram_bytes_used) / (1024.0 * 1024.0)

        if gpu_attached:
            if hook_tier == "v8" and int(gs3.resident_graph_calls) > 0:
                backend_mode = "gpu_v8_omnipotence" if int(gs2.cpu_calls) == 0 else "gpu_v8_omnipotence_hybrid"
            elif hook_tier == "v7" and int(gs3.resident_graph_calls) > 0:
                backend_mode = "gpu_v7_absolute" if int(gs2.cpu_calls) == 0 else "gpu_v7_absolute_hybrid"
            elif hook_tier == "v6" and int(gs3.resident_graph_calls) > 0:
                backend_mode = "gpu_v6_frontier" if int(gs2.cpu_calls) == 0 else "gpu_v6_frontier_hybrid"
            elif hook_tier == "v5" and int(gs3.resident_graph_calls) > 0:
                backend_mode = "gpu_v5_supernova" if int(gs2.cpu_calls) == 0 else "gpu_v5_supernova_hybrid"
            elif hook_tier == "v4" and int(gs3.resident_graph_calls) > 0:
                backend_mode = "gpu_v4_hyperbus" if int(gs2.cpu_calls) == 0 else "gpu_v4_hyperbus_hybrid"
            elif hook_tier == "v3" and int(gs3.resident_graph_calls) > 0:
                backend_mode = "gpu_v3_resident" if int(gs2.cpu_calls) == 0 else "gpu_v3_resident_hybrid"
            elif int(gs2.gpu_calls) > 0 and int(gs2.cpu_calls) > 0:
                backend_mode = "opencl_gpu_hybrid_v2" if is_v2 else "opencl_gpu_hybrid"
            elif int(gs2.gpu_calls) > 0:
                backend_mode = "opencl_gpu_v2" if is_v2 else "opencl_gpu"
            else:
                backend_mode = "opencl_gpu_cpu_fallback"
        else:
            backend_mode = gpu_backend_mode if gpu_mode != "off" else mode_label

        file_weight_bytes = int(info.get("file_size_bytes") or st_after.total_model_bytes or 0)
        engram_saved = int(gs3.engram_ram_saved_bytes)
        vram_bytes_used = int(gs2.vram_bytes_used)
        non_engram_bytes = max(0, file_weight_bytes - engram_saved)
        is_fully_resident = int(st_after.streamed_layers) == 0
        if is_fully_resident and backend_mode.startswith("gpu_"):
            active_bytes = vram_bytes_used if vram_bytes_used > 0 else non_engram_bytes
        else:
            active_bytes = non_engram_bytes
        active_weight_bytes_est: int | None = active_bytes if (is_fully_resident and active_bytes > 0) else None
        effective_weight_gbps: float | None = None
        bus_utilization_pct_256g: float | None = None
        effective_bus_multiplier_x = round(float(gs7.effective_bus_multiplier_x100) / 100.0, 2)
        effective_bus_gbps_with_spec: float | None = None
        if decode_tok_s > 0.0 and active_bytes > 0 and is_fully_resident and backend_mode.startswith("gpu_"):
            eff_gbps = (float(active_bytes) * decode_tok_s) / 1e9
            effective_weight_gbps = round(eff_gbps, 3)
            bus_utilization_pct_256g = round(100.0 * eff_gbps / 256.0, 2)
            if effective_bus_multiplier_x > 0.0:
                effective_bus_gbps_with_spec = round(effective_weight_gbps * effective_bus_multiplier_x, 3)
            honest_ceiling_note = (
                "Resident VRAM weight read lower bound (vram_bytes_used * decode_tok_s) "
                "at 256 GB/s nominal bus (excludes KV/activation traffic and WDDM launch overhead). "
                "effective_bus_gbps_with_spec = effective_weight_gbps * effective_bus_multiplier_x "
                "(speculative acceptance multiplier, NOT raw single-token DRAM/VRAM wire speed)."
            )
        else:
            honest_ceiling_note = (
                "Effective full-weight VRAM utilization reported only for "
                "fully-resident (streamed_layers==0) GPU decode. "
                "effective_bus_gbps_with_spec = effective_weight_gbps * effective_bus_multiplier_x "
                "(NOT raw single-token DRAM/VRAM wire speed)."
            )

        res: dict[str, Any] = {
            "status": "ok",
            "version": _NEXUS_VERSION,
            "codename": _NEXUS_CODENAME,
            "mode": mode_label,
            "backend_mode": backend_mode,
            "tokenizer_mode": tokenizer_mode,
            "gpu_hook_tier": hook_tier,
            "gpu_hooks_v2": bool(is_v2),
            "resident_graph_layers": int(gs3.resident_graph_layers),
            "resident_graph_calls": int(gs3.resident_graph_calls),
            "resident_syncs_saved": int(gs3.resident_syncs_saved),
            "mmap_sliding_unmaps": int(gs3.mmap_sliding_unmaps),
            "vram_moe_hits": int(gs3.vram_moe_hits),
            "vram_moe_misses": int(gs3.vram_moe_misses),
            "vram_moe_evictions": int(gs3.vram_moe_evictions),
            "vram_moe_slots_used": int(gs3.vram_moe_slots_used),
            "engram_direct_io_bytes": int(gs3.engram_direct_io_bytes),
            "engram_ram_saved_bytes": int(gs3.engram_ram_saved_bytes),
            "multi_bus_cpu_stream_calls": int(gs4.multi_bus_cpu_stream_calls),
            "pcie_bytes_avoided": int(gs4.pcie_bytes_avoided),
            "mtp_layers_loaded": int(gs4.mtp_layers_loaded),
            "mtp_draft_proposed": int(gs4.mtp_draft_proposed),
            "mtp_draft_accepted": int(gs4.mtp_draft_accepted),
            "active_stream_gpu_min_m": int(gs4.active_stream_gpu_min_m),
            "dual_bus_split_calls": int(gs5.dual_bus_split_calls),
            "dual_bus_gpu_bytes": int(gs5.dual_bus_gpu_bytes),
            "dual_bus_cpu_bytes": int(gs5.dual_bus_cpu_bytes),
            "batched_gpu_argmax_waves": int(gs5.batched_gpu_argmax_waves),
            "pcie_logits_bytes_saved": int(gs5.pcie_logits_bytes_saved),
            "gpu_sparse_ffn_blocks_skipped": int(gs5.gpu_sparse_ffn_blocks_skipped),
            "gpu_sparse_ffn_blocks_total": int(gs5.gpu_sparse_ffn_blocks_total),
            "gpu_ro_vram_gbps_x100": int(gs5.gpu_ro_vram_gbps_x100),
            "bus_partition_mode": int(gs6.bus_partition_mode),
            "pcie_pingpong_prevented": int(gs6.pcie_pingpong_prevented),
            "dual_bus_ffn_split_calls": int(gs6.dual_bus_ffn_split_calls),
            "dual_bus_argmax_pcie_saved_bytes": int(gs6.dual_bus_argmax_pcie_saved_bytes),
            "gpu_mtp_calls": int(gs6.gpu_mtp_calls),
            "ple_fused_resident_calls": int(gs6.ple_fused_resident_calls),
            "mt_ram_ro_bw_gbps_x100": int(gs6.mt_ram_ro_bw_gbps_x100),
            "mt_ram_ro_bw_gbps": round(float(gs6.mt_ram_ro_bw_gbps_x100) / 100.0, 2),
            "kquant_soa_tensors_uploaded": int(gs6.kquant_soa_tensors_uploaded),
            "mtp_full_block_loaded": int(gs7.mtp_full_block_loaded),
            "mtp_chain_proposals": int(gs7.mtp_chain_proposals),
            "mtp_chain_accepted": int(gs7.mtp_chain_accepted),
            "mtp_early_stops_conf": int(gs7.mtp_early_stops_conf),
            "kv_gpu_mode": int(gs7.kv_gpu_mode),
            "kv_vram_saved_bytes": int(gs7.kv_vram_saved_bytes),
            "kv_stream_prefetch_pages": int(gs7.kv_stream_prefetch_pages),
            "moe_dual_bus_parallel_calls": int(gs7.moe_dual_bus_parallel_calls),
            "moe_lookahead_prefetch_hits": int(gs7.moe_lookahead_prefetch_hits),
            "dual_bus_pool_dispatches": int(gs7.dual_bus_pool_dispatches),
            "effective_bus_multiplier_x100": int(gs7.effective_bus_multiplier_x100),
            "effective_bus_multiplier_x": effective_bus_multiplier_x,
            "mla_kv_mode": int(gs8.mla_kv_mode),
            "mla_kv_bytes_allocated": int(gs8.mla_kv_bytes_allocated),
            "mla_kv_bytes_saved_vs_fp32": int(gs8.mla_kv_bytes_saved_vs_fp32),
            "mla_kv_pages_active": int(gs8.mla_kv_pages_active),
            "engram_direct_io_lookups": int(gs8.engram_direct_io_lookups),
            "engram_direct_io_bytes_v59": int(gs8.engram_direct_io_bytes_v59),
            "engram_ram_saved_bytes_v59": int(gs8.engram_ram_saved_bytes_v59),
            "expert_profile_prewarmed_slots": int(gs8.expert_profile_prewarmed_slots),
            "q8k_prefill_calls": int(gs9.q8k_prefill_calls),
            "mxfp4_gemm_calls": int(gs9.mxfp4_gemm_calls),
            "deltanet_wy_calls": int(gs9.deltanet_wy_calls),
            "tree_spec_waves": int(gs9.tree_spec_waves),
            "tree_spec_accepted_tokens": int(gs9.tree_spec_accepted_tokens),
            "lora_adapters_loaded": int(gs9.lora_adapters_loaded),
            "lora_apply_calls": int(gs9.lora_apply_calls),
            "prefix_checkpoints_saved": int(gs9.prefix_checkpoints_saved),
            "prefix_checkpoints_resumed": int(gs9.prefix_checkpoints_resumed),
            "mtp_dynamic_k_avg_x100": int(gs9.mtp_dynamic_k_avg_x100),
            "opencl_prefill_v2_calls": int(gs9.opencl_prefill_v2_calls),
            "self_draft_pauses": int(gs9.self_draft_pauses),
            "batch_step_calls": int(gs10.batch_step_calls),
            "batch_step_tokens": int(gs10.batch_step_tokens),
            "batch_weight_reads_saved": int(gs10.batch_weight_reads_saved),
            "quest_pages_total": int(gs10.quest_pages_total),
            "quest_pages_selected": int(gs10.quest_pages_selected),
            "grammar_masked_steps": int(gs10.grammar_masked_steps),
            "grammar_masked_tokens_total": int(gs10.grammar_masked_tokens_total),
            "eagle_draft_proposed": int(gs10.eagle_draft_proposed),
            "eagle_draft_accepted": int(gs10.eagle_draft_accepted),
            "i2s_nvfp4_gemm_calls": int(gs10.i2s_nvfp4_gemm_calls),
            "fp8_block_gemm_calls": int(gs10.fp8_block_gemm_calls),
            "opencl_prefill_v3_calls": int(gs10.opencl_prefill_v3_calls),
            "warm_wave_delta": {
                "mode": decode_timing_mode,
                "decode_ms": round(decode_ms, 3),
                "decode_tokens_timed": int(decode_tokens_timed),
                "decode_tok_s": round(decode_tok_s, 3),
                "warm_prefill_1_ms": (round(warm_prefill_1_ms, 3) if warm_prefill_1_ms is not None else None),
            },
            "companion_draft_proposals": int(gs8.companion_draft_proposals),
            "companion_draft_accepted": int(gs8.companion_draft_accepted),
            "vision_mmproj_calls": int(gs8.vision_mmproj_calls),
            "vision_vram_bytes_used": int(gs8.vision_vram_bytes_used),
            "gpu_stats_v8": {
                "mla_kv_mode": int(gs8.mla_kv_mode),
                "mla_kv_bytes_allocated": int(gs8.mla_kv_bytes_allocated),
                "mla_kv_bytes_saved_vs_fp32": int(gs8.mla_kv_bytes_saved_vs_fp32),
                "mla_kv_pages_active": int(gs8.mla_kv_pages_active),
                "engram_direct_io_lookups": int(gs8.engram_direct_io_lookups),
                "engram_direct_io_bytes_v59": int(gs8.engram_direct_io_bytes_v59),
                "engram_ram_saved_bytes_v59": int(gs8.engram_ram_saved_bytes_v59),
                "expert_profile_prewarmed_slots": int(gs8.expert_profile_prewarmed_slots),
            "q8k_prefill_calls": int(gs9.q8k_prefill_calls),
            "mxfp4_gemm_calls": int(gs9.mxfp4_gemm_calls),
            "deltanet_wy_calls": int(gs9.deltanet_wy_calls),
            "tree_spec_waves": int(gs9.tree_spec_waves),
            "tree_spec_accepted_tokens": int(gs9.tree_spec_accepted_tokens),
            "lora_adapters_loaded": int(gs9.lora_adapters_loaded),
            "lora_apply_calls": int(gs9.lora_apply_calls),
            "prefix_checkpoints_saved": int(gs9.prefix_checkpoints_saved),
            "prefix_checkpoints_resumed": int(gs9.prefix_checkpoints_resumed),
            "mtp_dynamic_k_avg_x100": int(gs9.mtp_dynamic_k_avg_x100),
            "opencl_prefill_v2_calls": int(gs9.opencl_prefill_v2_calls),
            "self_draft_pauses": int(gs9.self_draft_pauses),
            "batch_step_calls": int(gs10.batch_step_calls),
            "batch_step_tokens": int(gs10.batch_step_tokens),
            "batch_weight_reads_saved": int(gs10.batch_weight_reads_saved),
            "quest_pages_total": int(gs10.quest_pages_total),
            "quest_pages_selected": int(gs10.quest_pages_selected),
            "grammar_masked_steps": int(gs10.grammar_masked_steps),
            "grammar_masked_tokens_total": int(gs10.grammar_masked_tokens_total),
            "eagle_draft_proposed": int(gs10.eagle_draft_proposed),
            "eagle_draft_accepted": int(gs10.eagle_draft_accepted),
            "i2s_nvfp4_gemm_calls": int(gs10.i2s_nvfp4_gemm_calls),
            "fp8_block_gemm_calls": int(gs10.fp8_block_gemm_calls),
            "opencl_prefill_v3_calls": int(gs10.opencl_prefill_v3_calls),
            "warm_wave_delta": {
                "mode": decode_timing_mode,
                "decode_ms": round(decode_ms, 3),
                "decode_tokens_timed": int(decode_tokens_timed),
                "decode_tok_s": round(decode_tok_s, 3),
                "warm_prefill_1_ms": (round(warm_prefill_1_ms, 3) if warm_prefill_1_ms is not None else None),
            },
                "companion_draft_proposals": int(gs8.companion_draft_proposals),
                "companion_draft_accepted": int(gs8.companion_draft_accepted),
                "vision_mmproj_calls": int(gs8.vision_mmproj_calls),
                "vision_vram_bytes_used": int(gs8.vision_vram_bytes_used),
            },
            "active_weight_bytes_est": active_weight_bytes_est,
            "effective_weight_gbps": effective_weight_gbps,
            "effective_bus_gbps_with_spec": effective_bus_gbps_with_spec,
            "bus_utilization_pct_256g": bus_utilization_pct_256g,
            "honest_ceiling_note": honest_ceiling_note,
            "open_ms": round(open_ms, 3),
            "load_ms": round(open_ms, 3),
            "attach_gpu_ms": round(attach_gpu_ms, 3),
            "prompt_tokens": len(prompt_ids),
            "tokens_generated": len(gen_ids),
            "ttft_cold_ms": round(cold_ttft_ms, 3),
            "ttft_ms": round(ttft_ms, 3),
            "warm_prefill_1_ms": (round(warm_prefill_1_ms, 3) if warm_prefill_1_ms is not None else None),
            "decode_ms": round(decode_ms, 3),
            "decode_tokens_timed": int(decode_tokens_timed),
            "decode_timing_mode": decode_timing_mode,
            "total_gen_ms": round(gen_ms, 3),
            "prefill_tok_s": round(prefill_tok_s, 3),
            "decode_tok_s": round(decode_tok_s, 3),
            "e2e_tok_s": round(e2e_tok_s, 3),
            "ram_peak_mb": round(ram_peak_mb, 3),
            "ram_budget_mb": round(ram_budget_mb, 3),
            "ram_bytes_peak": int(st_after.ram_bytes_peak),
            "ram_budget_bytes": int(st_after.ram_budget_bytes),
            "vram_layers": int(gs2.vram_layers),
            "vram_mb": round(vram_used_mb, 3),
            "gpu_calls": int(gs2.gpu_calls),
            "cpu_calls": int(gs2.cpu_calls),
            "fused_gpu_calls": int(gs2.fused_gpu_calls),
            "fused_projections_saved": int(gs2.fused_projections_saved),
            "ram_reclaimed_mb": round(float(gs2.ram_reclaimed_bytes) / (1024.0 * 1024.0), 3),
            "ple_cached_mb": round(float(gs2.ple_cached_bytes) / (1024.0 * 1024.0), 3),
            "promoted_layers": int(gs2.promoted_layers),
            "gpu_argmax_calls": int(gs2.gpu_argmax_calls),
            "zero_copy_mb": round(float(gs2.zero_copy_bytes) / (1024.0 * 1024.0), 3),
            "uma_cpu_routed_calls": int(gs2.uma_cpu_routed_calls),
            "moe_hot_cache_hits": int(gs2.moe_hot_cache_hits),
            "moe_prefetch_calls": int(gs2.moe_prefetch_calls),
            "streamed_layers": int(st_after.streamed_layers),
            "pinned_layers": int(st_after.pinned_layers),
            "disk_bytes_read": int(st_after.disk_bytes_read),
            "draft_proposed": int(st_after.draft_proposed),
            "draft_accepted": int(st_after.draft_accepted),
            "verify_waves": int(st_after.verify_waves),
            "finite_logits": finite_logits,
            "guard_ok": guard_ok,
            "peak_rss_mb": round(get_peak_rss_mb(), 2),
            "text_sanity": {
                "non_empty": bool(len(text.strip()) > 0) if tok_h is not None else False,
                "finite_logits": finite_logits,
                "no_nan_inf": bool(finite_logits and l_verdict.reason != "nan_inf_logits"),
                "guard_ok": guard_ok,
                "guard_reason": str(t_verdict.reason if not t_verdict.ok else l_verdict.reason),
                "decoded_chars": len(text),
            },
        }
        if instant_recall_metrics:
            res.update(instant_recall_metrics)
        if prefill_64_tok_s is not None:
            res["prefill_64_tok_s"] = prefill_64_tok_s
            res["prefill_64_ms"] = prefill_64_ms
        if not anonymize and tok_h is not None:
            preview = text[:240]
            res["generated_preview"] = preview
            res["sample_text"] = preview
        return res
    finally:
        _detach_and_close_gpu(fns, rt_stream, cloud_handle, is_v2=is_v2, hook_tier=hook_tier)


def _run_gguf_native(
    first_shard: pathlib.Path,
    info: dict[str, Any],
    *,
    ram_mb: int,
    vram_mb: int,
    stream_vram_mb: int,
    gpu_mode: str,
    max_tokens: int,
    prompt: str,
    anonymize: bool,
    prefill_sweep: bool = True,
) -> dict[str, Any]:
    from nexus.guard import DegenerationGuard

    lib = _get_core_lib()
    if lib is None:
        return {"status": "native_core_unavailable", "detail": "native core library could not be loaded"}
    fns = _bind_core_runtime(lib)
    if "nexus_tokenizer_load_gguf" not in fns or "nexus_streaming_runtime_open_gguf" not in fns:
        return {"status": "missing_v53_abi", "detail": "native core missing tokenizer or streaming runtime exports"}

    shard_b = str(first_shard).encode("utf-8")
    tok_h = fns["nexus_tokenizer_load_gguf"](shard_b)
    if not tok_h:
        return {"status": "unsupported_tokenizer", "detail": "nexus_tokenizer_load_gguf returned NULL for this checkpoint"}

    rt_stream = None
    rt_dense = None
    try:
        try:
            prompt_ids = _tok_encode(fns, tok_h, prompt)
        except Exception as exc:
            return {"status": "unsupported_tokenizer", "detail": str(exc)}
        if not prompt_ids:
            return {"status": "unsupported_tokenizer", "detail": "encoded prompt produced 0 tokens"}

        bos = ctypes.c_int32(-1)
        eos = ctypes.c_int32(-1)
        unk = ctypes.c_int32(-1)
        pad = ctypes.c_int32(-1)
        if "nexus_tokenizer_special_ids" in fns:
            fns["nexus_tokenizer_special_ids"](tok_h, ctypes.byref(bos), ctypes.byref(eos), ctypes.byref(unk), ctypes.byref(pad))
        eos_id = int(eos.value)

        total_bytes = int(info.get("file_size_bytes", 0))
        sys_ram = _detect_system_ram_bytes()
        is_sharded = int(info.get("shard_count", 1)) > 1
        max_seq = max(128, len(prompt_ids) + max_tokens + 16)
        ram_budget_bytes = int(ram_mb) * 1024 * 1024 if ram_mb > 0 else 0
        prefer_dense = (gpu_mode == "off") and (ram_mb == 0) and (not is_sharded) and (sys_ram == 0 or total_bytes <= int(sys_ram * 0.55))

        t_load0 = time.perf_counter()
        mode = "streaming"
        if prefer_dense and "nexus_runtime_load_gguf" in fns:
            rt_dense = fns["nexus_runtime_load_gguf"](shard_b, max_seq, NEXUS_RT_KV_FP32)
            if rt_dense:
                mode = "dense_ram"

        if rt_dense is None:
            use_disk_kv = (ram_budget_bytes > 0 and total_bytes > ram_budget_bytes) or (sys_ram > 0 and total_bytes > int(sys_ram * 0.55))
            scfg = _NexusStreamingConfigC(
                max_seq_len=max_seq,
                ring_slots=2,
                kv_mode=NEXUS_RT_KV_DISK_PAGED if use_disk_kv else NEXUS_RT_KV_FP32,
                kv_codec_mode=0,
                ram_budget_bytes=ram_budget_bytes,
                kv_ram_cache_bytes=min(ram_budget_bytes // 4, 64 * 1024 * 1024) if ram_budget_bytes > 0 else (64 * 1024 * 1024 if use_disk_kv else 0),
                kv_disk_dir_utf8=None,
                pinned_hot_layers=0,
                head_tile_rows=0,
                enable_ngram_draft=1,
                reserved=0,
            )
            rt_stream = fns["nexus_streaming_runtime_open_gguf"](shard_b, ctypes.byref(scfg))
            mode = "cpu_streaming"
        open_ms = (time.perf_counter() - t_load0) * 1e3

        if rt_dense is None and rt_stream is None:
            profile = info.get("architecture_profile") or {}
            detail = (
                f"runtime loader returned NULL "
                f"(has_moe={bool(profile.get('has_moe'))}, has_ssm={bool(profile.get('has_ssm'))}, "
                f"has_hc={bool(profile.get('has_hyper_connections'))}, "
                f"quants={sorted((info.get('quant_breakdown') or {}).keys())})"
            )
            return {"status": "unsupported_arch_op", "open_ms": round(open_ms, 3), "load_ms": round(open_ms, 3), "detail": detail}

        if rt_stream is not None:
            return _execute_streaming_probe(
                fns,
                rt_stream=rt_stream,
                tok_h=tok_h,
                prompt_ids=prompt_ids,
                eos_id=eos_id,
                max_tokens=max_tokens,
                info=info,
                open_ms=open_ms,
                gpu_mode=gpu_mode,
                vram_mb=vram_mb,
                stream_vram_mb=stream_vram_mb,
                anonymize=anonymize,
                tokenizer_mode="gguf_native",
                mode_label=mode,
                prefill_sweep=prefill_sweep,
            )

        # Dense RAM path (CPU)
        dcfg = _NexusRuntimeDenseConfigC()
        cur_pos = ctypes.c_uint32(0)
        vocab = int(info.get("vocab_size", 0))
        if "nexus_runtime_get_info" in fns:
            fns["nexus_runtime_get_info"](rt_dense, ctypes.byref(dcfg), ctypes.byref(cur_pos))
            vocab = int(dcfg.vocab_size) or vocab
        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
        logits = np.empty((1, max(1, vocab)), dtype=np.float32)
        guard = DegenerationGuard()
        t_pf0 = time.perf_counter()
        rc_pf = int(fns["nexus_runtime_forward_f32"](rt_dense, p_arr.ctypes.data, len(prompt_ids), 0, 1, 1, logits.ctypes.data))
        cold_ttft_ms = (time.perf_counter() - t_pf0) * 1e3
        if rc_pf != 0:
            return {"status": "unsupported_arch_op", "mode": mode, "open_ms": round(open_ms, 3), "load_ms": round(open_ms, 3), "detail": f"dense forward failed rc={rc_pf}"}
        l_verdict = guard.check_logits(logits[-1])
        finite_logits = bool(np.all(np.isfinite(logits)))

        out_buf = np.empty(max(1, max_tokens), dtype=np.int32)
        gp = _NexusGenerateParamsC(
            max_new_tokens=max_tokens,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.0,
            eos_token_id=eos_id,
            seed=42,
            enable_guard=1,
            enable_spec_ngram=1,
            max_draft_len=8,
        )
        gst = _NexusGenerateStatsC()
        fns["nexus_runtime_reset_cache"](rt_dense)
        t_g0 = time.perf_counter()
        rc_g = int(
            fns["nexus_runtime_generate_tokens"](
                rt_dense,
                p_arr.ctypes.data,
                len(prompt_ids),
                ctypes.byref(gp),
                out_buf.ctypes.data,
                max_tokens,
                ctypes.byref(gst),
            )
        )
        gen_ms = (time.perf_counter() - t_g0) * 1e3
        if rc_g != 0:
            return {"status": "unsupported_arch_op", "mode": mode, "open_ms": round(open_ms, 3), "load_ms": round(open_ms, 3), "detail": f"dense generate failed rc={rc_g}"}

        gen_ids = out_buf[: int(gst.generated_tokens)].tolist()
        text = _tok_decode(fns, tok_h, gen_ids)
        guard.reset()
        t_verdict = guard.observe_batch(gen_ids, text) if gen_ids else l_verdict
        guard_ok = bool(finite_logits and l_verdict.ok and t_verdict.ok)
        e2e_tok_s = float(len(gen_ids)) / (gen_ms / 1000.0) if (gen_ids and gen_ms > 0.0) else 0.0
        warm_prefill_1_ms: float | None = None
        if float(gst.decode_ms) > 0.0 and len(gen_ids) > 0:
            ttft_ms = float(gst.prefill_ms) if float(gst.prefill_ms) > 0.0 else cold_ttft_ms
            decode_ms = float(gst.decode_ms)
            decode_tokens_timed = len(gen_ids)
            decode_tok_s = float(decode_tokens_timed) / max(decode_ms * 1e-3, 1e-6)
            decode_timing_mode = "native_c_stats"
        else:
            if len(gen_ids) >= 2:
                gp_one = _NexusGenerateParamsC(
                    max_new_tokens=1,
                    temperature=0.0,
                    top_k=0,
                    top_p=1.0,
                    min_p=0.0,
                    repetition_penalty=1.0,
                    eos_token_id=eos_id,
                    seed=42,
                    enable_guard=1,
                    enable_spec_ngram=1,
                    max_draft_len=8,
                )
                one_out = np.empty(1, dtype=np.int32)
                one_st = _NexusGenerateStatsC()
                fns["nexus_runtime_reset_cache"](rt_dense)
                t_w1 = time.perf_counter()
                rc_w1 = int(
                    fns["nexus_runtime_generate_tokens"](
                        rt_dense, p_arr.ctypes.data, len(prompt_ids), ctypes.byref(gp_one), one_out.ctypes.data, 1, ctypes.byref(one_st)
                    )
                )
                w1_ms = (time.perf_counter() - t_w1) * 1e3
                if rc_w1 == 0 and w1_ms > 0.0:
                    warm_prefill_1_ms = w1_ms
            ttft_ms = warm_prefill_1_ms if (warm_prefill_1_ms is not None and warm_prefill_1_ms > 0.0) else cold_ttft_ms
            if warm_prefill_1_ms is not None and len(gen_ids) >= 2 and gen_ms > warm_prefill_1_ms and (gen_ms - warm_prefill_1_ms) >= 1.0:
                decode_ms = gen_ms - warm_prefill_1_ms
                decode_tokens_timed = len(gen_ids) - 1
                decode_tok_s = float(decode_tokens_timed) / max(decode_ms * 1e-3, 1e-6)
                decode_timing_mode = "warm_wave_delta"
            else:
                decode_ms = max(gen_ms, 1e-3)
                decode_tokens_timed = len(gen_ids)
                decode_tok_s = e2e_tok_s
                decode_timing_mode = "e2e_bound_fallback"
        prefill_tok_s = float(len(prompt_ids)) / max(ttft_ms * 1e-3, 1e-6)
        peak_rss = round(get_peak_rss_mb(), 2)
        res: dict[str, Any] = {
            "status": "ok",
            "version": _NEXUS_VERSION,
            "codename": _NEXUS_CODENAME,
            "mode": mode,
            "backend_mode": "cpu_dense_ram",
            "tokenizer_mode": "gguf_native",
            "gpu_hooks_v2": False,
            "open_ms": round(open_ms, 3),
            "load_ms": round(open_ms, 3),
            "attach_gpu_ms": 0.0,
            "prompt_tokens": len(prompt_ids),
            "tokens_generated": len(gen_ids),
            "ttft_cold_ms": round(cold_ttft_ms, 3),
            "ttft_ms": round(ttft_ms, 3),
            "warm_prefill_1_ms": (round(warm_prefill_1_ms, 3) if warm_prefill_1_ms is not None else None),
            "decode_ms": round(decode_ms, 3),
            "decode_tokens_timed": int(decode_tokens_timed),
            "decode_timing_mode": decode_timing_mode,
            "total_gen_ms": round(gen_ms, 3),
            "prefill_tok_s": round(prefill_tok_s, 3),
            "decode_tok_s": round(decode_tok_s, 3),
            "e2e_tok_s": round(e2e_tok_s, 3),
            "ram_peak_mb": peak_rss,
            "ram_budget_mb": round(float(ram_mb), 3),
            "ram_bytes_peak": int(peak_rss * 1024 * 1024),
            "ram_budget_bytes": ram_budget_bytes,
            "vram_layers": 0,
            "vram_mb": 0.0,
            "gpu_calls": 0,
            "cpu_calls": 0,
            "fused_gpu_calls": 0,
            "fused_projections_saved": 0,
            "ram_reclaimed_mb": 0.0,
            "ple_cached_mb": 0.0,
            "promoted_layers": 0,
            "gpu_argmax_calls": 0,
            "zero_copy_mb": 0.0,
            "uma_cpu_routed_calls": 0,
            "moe_hot_cache_hits": 0,
            "moe_prefetch_calls": 0,
            "streamed_layers": 0,
            "pinned_layers": int(info.get("layers", 0)),
            "disk_bytes_read": 0,
            "draft_proposed": 0,
            "draft_accepted": int(gst.accepted_draft_tokens),
            "verify_waves": int(gst.verify_calls),
            "finite_logits": finite_logits,
            "guard_ok": guard_ok,
            "peak_rss_mb": peak_rss,
            "text_sanity": {
                "non_empty": bool(len(text.strip()) > 0),
                "finite_logits": finite_logits,
                "no_nan_inf": bool(finite_logits and l_verdict.reason != "nan_inf_logits"),
                "guard_ok": guard_ok,
                "guard_reason": str(t_verdict.reason if not t_verdict.ok else l_verdict.reason),
                "decoded_chars": len(text),
            },
        }
        if prefill_sweep and len(prompt_ids) > 0:
            rep = (64 + len(prompt_ids) - 1) // len(prompt_ids)
            p64 = np.ascontiguousarray((prompt_ids * rep)[:64], dtype=np.int32)
            l64 = np.empty((1, max(1, vocab)), dtype=np.float32)
            fns["nexus_runtime_reset_cache"](rt_dense)
            t64 = time.perf_counter()
            rc_64 = int(fns["nexus_runtime_forward_f32"](rt_dense, p64.ctypes.data, 64, 0, 1, 1, l64.ctypes.data))
            dt64_ms = (time.perf_counter() - t64) * 1e3
            if rc_64 == 0 and dt64_ms > 0.0:
                res["prefill_64_ms"] = round(dt64_ms, 3)
                res["prefill_64_tok_s"] = round(64.0 / max(dt64_ms * 1e-3, 1e-6), 3)
        if not anonymize:
            preview = text[:240]
            res["generated_preview"] = preview
            res["sample_text"] = preview
        return res
    finally:
        if rt_stream is not None and "nexus_streaming_runtime_destroy" in fns:
            fns["nexus_streaming_runtime_destroy"](rt_stream)
        if rt_dense is not None and "nexus_runtime_destroy" in fns:
            fns["nexus_runtime_destroy"](rt_dense)
        if "nexus_tokenizer_destroy" in fns:
            fns["nexus_tokenizer_destroy"](tok_h)


def _run_safetensors_native(
    raw_path: pathlib.Path,
    st_dir: pathlib.Path,
    info: dict[str, Any],
    *,
    ram_mb: int,
    vram_mb: int,
    stream_vram_mb: int,
    gpu_mode: str,
    max_tokens: int,
    prompt: str,
    anonymize: bool,
    prefill_sweep: bool = True,
) -> dict[str, Any] | None:
    lib = _get_core_lib()
    if lib is None:
        return None
    fns = _bind_core_runtime(lib)
    if "nexus_streaming_runtime_open_safetensors" not in fns:
        return None

    target_path = raw_path if (raw_path.is_dir() or raw_path.suffix.lower() == ".safetensors") else st_dir
    total_bytes = int(info.get("file_size_bytes", 0))
    sys_ram = _detect_system_ram_bytes()
    ram_budget_bytes = int(ram_mb) * 1024 * 1024 if ram_mb > 0 else 0
    use_disk_kv = (ram_budget_bytes > 0 and total_bytes > ram_budget_bytes) or (sys_ram > 0 and total_bytes > int(sys_ram * 0.55))

    tok_h = None
    rt_stream = None
    try:
        tok_json = st_dir / "tokenizer.json"
        tokenizer_mode = "synthetic_ids_no_hf_json"
        eos_id = -1
        prompt_ids = [1, 2, 3, 4]
        if tok_json.is_file() and "nexus_tokenizer_load_hf_json" in fns:
            tok_h = fns["nexus_tokenizer_load_hf_json"](str(tok_json).encode("utf-8"))
            if tok_h:
                try:
                    encoded = _tok_encode(fns, tok_h, prompt)
                    if encoded:
                        prompt_ids = encoded
                        tokenizer_mode = "hf_json_native"
                except Exception:
                    pass
                bos = ctypes.c_int32(-1)
                eos = ctypes.c_int32(-1)
                unk = ctypes.c_int32(-1)
                pad = ctypes.c_int32(-1)
                if "nexus_tokenizer_special_ids" in fns:
                    fns["nexus_tokenizer_special_ids"](tok_h, ctypes.byref(bos), ctypes.byref(eos), ctypes.byref(unk), ctypes.byref(pad))
                eos_id = int(eos.value)

        vocab_est = max(1, int(info.get("vocab_size", 0)))
        if tokenizer_mode != "hf_json_native" and vocab_est > 1:
            prompt_ids = [min(t, vocab_est - 1) for t in prompt_ids]

        max_seq = max(128, len(prompt_ids) + max_tokens + 16)
        scfg = _NexusStreamingConfigC(
            max_seq_len=max_seq,
            ring_slots=2,
            kv_mode=NEXUS_RT_KV_DISK_PAGED if use_disk_kv else NEXUS_RT_KV_FP32,
            kv_codec_mode=0,
            ram_budget_bytes=ram_budget_bytes,
            kv_ram_cache_bytes=min(ram_budget_bytes // 4, 64 * 1024 * 1024) if ram_budget_bytes > 0 else (64 * 1024 * 1024 if use_disk_kv else 0),
            kv_disk_dir_utf8=None,
            pinned_hot_layers=0,
            head_tile_rows=0,
            enable_ngram_draft=1,
            reserved=0,
        )
        t_open0 = time.perf_counter()
        rt_stream = fns["nexus_streaming_runtime_open_safetensors"](str(target_path).encode("utf-8"), ctypes.byref(scfg))
        open_ms = (time.perf_counter() - t_open0) * 1e3
        if not rt_stream:
            return None

        return _execute_streaming_probe(
            fns,
            rt_stream=rt_stream,
            tok_h=tok_h if tokenizer_mode == "hf_json_native" else None,
            prompt_ids=prompt_ids,
            eos_id=eos_id,
            max_tokens=max_tokens,
            info=info,
            open_ms=open_ms,
            gpu_mode=gpu_mode,
            vram_mb=vram_mb,
            stream_vram_mb=stream_vram_mb,
            anonymize=anonymize,
            tokenizer_mode=tokenizer_mode,
            mode_label="cpu_safetensors_streaming",
            prefill_sweep=prefill_sweep,
        )
    finally:
        if rt_stream is not None and "nexus_streaming_runtime_destroy" in fns:
            fns["nexus_streaming_runtime_destroy"](rt_stream)
        if tok_h is not None and "nexus_tokenizer_destroy" in fns:
            fns["nexus_tokenizer_destroy"](tok_h)


# ---------------------------------------------------------------------------
# External Baseline CLI Runners (list args, zero shell injection)
# ---------------------------------------------------------------------------
def _parse_baseline_bench_output(
    stdout_text: str,
    *,
    anonymize: bool = False,
    model_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Parse `llama-bench` JSON or Markdown table output for pp64/tg32/tg128 safely."""
    pp_tok_s: float | None = None
    tg_tok_s: float | None = None
    pp64_tok_s: float | None = None
    tg32_tok_s: float | None = None
    tg128_tok_s: float | None = None
    rows_out: list[dict[str, Any]] = []
    model_stem = model_path.stem if model_path is not None else ""
    model_name = model_path.name if model_path is not None else ""

    def _clean(val: str) -> str:
        s = _scrub_sensitive(val)
        if anonymize:
            for needle in (model_name, model_stem):
                if needle and len(needle) >= 3:
                    s = re.sub(re.escape(needle), "<model>", s, flags=re.IGNORECASE)
        return s

    def _record_row(n_prompt: int, n_gen: int, avg_ts: float, std_ts: float | None = None, raw_test: str = "") -> None:
        nonlocal pp_tok_s, tg_tok_s, pp64_tok_s, tg32_tok_s, tg128_tok_s
        val = round(float(avg_ts), 3)
        entry: dict[str, Any] = {
            "n_prompt": int(n_prompt),
            "n_gen": int(n_gen),
            "avg_ts": val,
        }
        if std_ts is not None:
            entry["stddev_ts"] = round(float(std_ts), 3)
        if n_prompt > 0 and n_gen == 0:
            entry["test"] = f"pp{n_prompt}"
            pp_tok_s = val
            if n_prompt == 64:
                pp64_tok_s = val
        elif n_gen > 0:
            entry["test"] = f"tg{n_gen}"
            tg_tok_s = val
            if n_gen == 32:
                tg32_tok_s = val
            elif n_gen == 128:
                tg128_tok_s = val
        elif raw_test:
            entry["test"] = _clean(raw_test) if anonymize else raw_test
        rows_out.append(entry)

    txt = stdout_text.strip()
    output_format = "unknown"
    if txt:
        parsed_json = False
        try:
            parsed = json.loads(txt)
            items = parsed if isinstance(parsed, list) else [parsed]
            for row in items:
                if not isinstance(row, dict):
                    continue
                np_v = int(row.get("n_prompt", 0) or 0)
                ng_v = int(row.get("n_gen", 0) or 0)
                if "avg_ts" in row and row["avg_ts"] is not None:
                    sd_raw = row.get("stddev_ts")
                    _record_row(
                        np_v,
                        ng_v,
                        float(row["avg_ts"]),
                        float(sd_raw) if sd_raw is not None else None,
                    )
            parsed_json = True
            output_format = "json"
        except Exception:
            parsed_json = False

        if not parsed_json:
            # Markdown table fallback: `| model | size | params | backend | threads | test | t/s |`
            md_test_re = re.compile(r"\b(pp|tg)(\d+)\b", re.IGNORECASE)
            md_ts_re = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-|\+-)\s*([0-9]+(?:\.[0-9]+)?)")
            for line in txt.splitlines():
                if "|" not in line or "---" in line:
                    continue
                cols = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cols) < 2:
                    continue
                joined_test = ""
                for col in cols:
                    mt = md_test_re.search(col)
                    if mt:
                        joined_test = mt.group(0).lower()
                        break
                if not joined_test:
                    continue
                ts_cell = cols[-1]
                ms = md_ts_re.search(ts_cell)
                avg_v: float | None = None
                std_v: float | None = None
                if ms:
                    avg_v = float(ms.group(1))
                    std_v = float(ms.group(2))
                else:
                    m_num = re.search(r"([0-9]+(?:\.[0-9]+)?)", ts_cell)
                    if m_num:
                        avg_v = float(m_num.group(1))
                if avg_v is None:
                    continue
                mt2 = md_test_re.match(joined_test)
                if not mt2:
                    continue
                kind = mt2.group(1).lower()
                cnt = int(mt2.group(2))
                if kind == "pp":
                    _record_row(cnt, 0, avg_v, std_v, raw_test=joined_test)
                else:
                    _record_row(0, cnt, avg_v, std_v, raw_test=joined_test)
                output_format = "markdown"

    res: dict[str, Any] = {
        "output_format": output_format,
        "pp_tok_s": pp_tok_s,
        "tg_tok_s": tg_tok_s,
        "pp64_tok_s": pp64_tok_s,
        "tg32_tok_s": tg32_tok_s,
        "tg128_tok_s": tg128_tok_s,
        "rows": rows_out,
        "anonymized": bool(anonymize),
    }
    if not anonymize:
        res["model_tag"] = model_stem
    return res


def _run_baseline_bench(
    exe: str,
    model_path: pathlib.Path,
    max_tokens: int,
    n_threads: int,
    *,
    anonymize: bool = False,
) -> dict[str, Any]:
    n_list = "32,128" if int(max_tokens) >= 128 else f"{max(1, int(max_tokens))},128"
    cmd = [exe, "-m", str(model_path), "-p", "64", "-n", n_list, "-t", str(n_threads), "-o", "json"]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, shell=False, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    except Exception as exc:
        detail = _scrub_sensitive(str(exc)) if anonymize else str(exc)
        return {"status": "error", "detail": detail}
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    parsed = _parse_baseline_bench_output(
        proc.stdout or "",
        anonymize=anonymize,
        model_path=model_path,
    )
    out: dict[str, Any] = {
        "status": "ok" if proc.returncode == 0 else "nonzero_exit",
        "exit_code": int(proc.returncode),
        "elapsed_ms": round(elapsed_ms, 2),
        **parsed,
    }
    if anonymize and proc.stderr:
        out["stderr_summary"] = _scrub_sensitive(proc.stderr[:240])
    return out


def _run_baseline_cli(
    exe: str,
    model_path: pathlib.Path,
    prompt: str,
    max_tokens: int,
    n_threads: int,
    anonymize: bool,
) -> dict[str, Any]:
    cmd = [
        exe,
        "-m",
        str(model_path),
        "-p",
        prompt,
        "-n",
        str(max_tokens),
        "-t",
        str(n_threads),
        "-st",
        "--no-display-prompt",
        "--simple-io",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, shell=False, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    out_txt = proc.stdout.strip()
    err_txt = proc.stderr
    pp_ms = None
    tg_tok_s = None
    m_pp = re.search(r"prompt eval time\s*=\s*([0-9.]+)\s*ms", err_txt, re.IGNORECASE)
    if m_pp:
        pp_ms = round(float(m_pp.group(1)), 3)
    m_tg = re.search(r"(?<!prompt )eval time\s*=\s*[0-9.]+\s*ms\s*/\s*\d+\s*runs\s*\([^)]*?([0-9.]+)\s*tokens per second", err_txt, re.IGNORECASE)
    if m_tg:
        tg_tok_s = round(float(m_tg.group(1)), 3)
    res: dict[str, Any] = {
        "status": "ok" if proc.returncode == 0 else "nonzero_exit",
        "exit_code": int(proc.returncode),
        "elapsed_ms": round(elapsed_ms, 2),
        "prompt_eval_ms": pp_ms,
        "eval_tok_s": tg_tok_s,
        "text_non_empty": bool(len(out_txt) > 0),
        "decoded_chars": len(out_txt),
    }
    if not anonymize:
        res["sample_text"] = out_txt[:240]
        res["generated_preview"] = out_txt[:240]
    return res


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def _compute_baseline_delta(
    results_path: pathlib.Path,
    structural_label: str,
    cur_nexus: Mapping[str, Any],
    prefix: str,
) -> dict[str, Any] | None:
    if not results_path.is_file() or not isinstance(cur_nexus, Mapping):
        return None
    if cur_nexus.get("status") != "ok":
        return None
    try:
        prev = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    ckpts = prev.get("checkpoints") if isinstance(prev, Mapping) else None
    if not isinstance(ckpts, list):
        return None
    cur_mode = str(cur_nexus.get("backend_mode", ""))
    cur_is_gpu = cur_mode.startswith("gpu_") or cur_mode.startswith("opencl_")
    match_nx: Mapping[str, Any] | None = None
    for entry in ckpts:
        if not isinstance(entry, Mapping):
            continue
        em = entry.get("manifest") or {}
        enx = entry.get("nexus") or {}
        if str(em.get("structural_label", "")) != structural_label:
            continue
        em_mode = str(enx.get("backend_mode", ""))
        em_is_gpu = em_mode.startswith("gpu_") or em_mode.startswith("opencl_")
        if em_is_gpu == cur_is_gpu:
            match_nx = enx
            break
    if match_nx is None:
        return None
    p_dec = float(match_nx.get("decode_tok_s") or 0.0)
    p_pf = float(match_nx.get("prefill_tok_s") or 0.0)
    p_pf64 = match_nx.get("prefill_64_tok_s")
    c_dec = float(cur_nexus.get("decode_tok_s") or 0.0)
    c_pf = float(cur_nexus.get("prefill_tok_s") or 0.0)
    return {
        f"{prefix}_decode_tok_s": p_dec,
        f"{prefix}_prefill_tok_s": p_pf,
        f"{prefix}_prefill_64_tok_s": p_pf64,
        "decode_speedup_x": round(c_dec / p_dec, 3) if p_dec > 0.0 else None,
        "prefill_speedup_x": round(c_pf / p_pf, 3) if p_pf > 0.0 else None,
    }


def benchmark_model(
    model_path: str | pathlib.Path,
    *,
    baseline_bench: str = "",
    baseline_cli: str = "",
    ram_mb: int = 0,
    vram_mb: int = 0,
    stream_vram_mb: int = 256,
    gpu: str = "off",
    max_tokens: int = 32,
    prompt: str = _DEFAULT_PROMPT,
    n_threads: int = 6,
    anonymize: bool = False,
    prefill_sweep: bool = True,
) -> dict[str, Any]:
    raw_path = pathlib.Path(model_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {raw_path}")

    t_ins0 = time.perf_counter()
    info, primary_file, shards = inspect_any_model(raw_path)
    inspect_ms = (time.perf_counter() - t_ins0) * 1e3
    probe_spans = info.pop("_probe_spans", None) or []

    fmt = str(info.get("format", "unknown"))
    file_size_bytes = int(info.get("file_size_bytes", 0))
    total_elems = int(info.get("total_elements", 0))
    total_param_bytes = int(info.get("total_param_bytes", file_size_bytes))
    quant_mix = _quant_mix_label(info.get("quant_breakdown") or {})
    dominant_q = _dominant_quant_label(info.get("quant_breakdown") or {})
    if total_elems > 0:
        est_params_b = float(total_elems) / 1e9
    else:
        bpw = _GGML_TYPE_BPW.get(dominant_q, 16.0 if "safetensors" in fmt else 8.0)
        est_params_b = (float(total_param_bytes) * 8.0 / max(bpw, 1.0)) / 1e9

    sys_ram = _detect_system_ram_bytes()
    is_oversize = (sys_ram > 0 and file_size_bytes > int(sys_ram * 0.55)) or (
        int(ram_mb) > 0 and file_size_bytes > int(ram_mb) * 1024 * 1024
    )
    profile = info.get("architecture_profile") or {}
    layers = int(info.get("layers", 0))
    struct_arch = _structural_arch_kind(profile, layers)
    fmt_tag = "GGUF" if fmt.startswith("gguf") else fmt.upper().replace("_SHARDED", "")
    size_tag = f"{_format_params_label(est_params_b)} oversize" if is_oversize else _format_params_label(est_params_b)
    structural_label = f"{size_tag} {struct_arch} {quant_mix} {fmt_tag}"

    manifest: dict[str, Any] = {
        "structural_label": structural_label,
        "format": fmt,
        "shard_count": int(info.get("shard_count", len(shards))),
        "file_size_bytes": file_size_bytes,
        "tensor_count": int(info.get("tensor_count", 0)),
        "inspect_ms": round(inspect_ms, 3),
        "architecture": struct_arch if anonymize else str(info.get("architecture_raw", struct_arch)),
        "layers": layers,
        "hidden_dim": int(info.get("hidden_dim", 0)),
        "vocab_size": int(info.get("vocab_size", 0)),
        "quant_summary": quant_mix,
        "estimated_params_b": round(est_params_b, 4),
    }
    if not anonymize:
        manifest["quant_breakdown"] = info.get("quant_breakdown", {})

    tier_plan = compute_tier_plan(
        total_model_bytes=file_size_bytes or total_param_bytes,
        num_layers=layers or 1,
        ram_mb=ram_mb,
        vram_mb=vram_mb,
    )

    report: dict[str, Any] = {
        "version": _NEXUS_VERSION,
        "codename": _NEXUS_CODENAME,
        "anonymized": bool(anonymize),
        "manifest": manifest,
        "tier_plan": tier_plan,
        "peak_rss_mb": round(get_peak_rss_mb(), 2),
    }
    if not anonymize:
        report["model_path"] = str(raw_path)

    if fmt.startswith("gguf"):
        nexus_res = _run_gguf_native(
            primary_file,
            info,
            ram_mb=ram_mb,
            vram_mb=vram_mb,
            stream_vram_mb=stream_vram_mb,
            gpu_mode=gpu,
            max_tokens=max_tokens,
            prompt=prompt,
            anonymize=anonymize,
            prefill_sweep=prefill_sweep,
        )
        if anonymize and "detail" in nexus_res:
            nexus_res["detail"] = _scrub_sensitive(str(nexus_res["detail"]))
        report["nexus"] = nexus_res
        if baseline_bench:
            b_res = _run_baseline_bench(
                baseline_bench,
                primary_file,
                max_tokens=max_tokens,
                n_threads=n_threads,
                anonymize=anonymize,
            )
            if anonymize and "detail" in b_res:
                b_res["detail"] = _scrub_sensitive(str(b_res["detail"]))
            report["baseline_bench"] = b_res
        if baseline_cli:
            c_res = _run_baseline_cli(baseline_cli, primary_file, prompt=prompt, max_tokens=max_tokens, n_threads=n_threads, anonymize=anonymize)
            if anonymize and "detail" in c_res:
                c_res["detail"] = _scrub_sensitive(str(c_res["detail"]))
            report["baseline_cli"] = c_res
    elif fmt.startswith("safetensors") or fmt == "hf_dir":
        st_dir = raw_path if raw_path.is_dir() else raw_path.parent
        native_st = _run_safetensors_native(
            raw_path,
            st_dir,
            info,
            ram_mb=ram_mb,
            vram_mb=vram_mb,
            stream_vram_mb=stream_vram_mb,
            gpu_mode=gpu,
            max_tokens=max_tokens,
            prompt=prompt,
            anonymize=anonymize,
            prefill_sweep=prefill_sweep,
        )
        if native_st is not None:
            if anonymize and "detail" in native_st:
                native_st["detail"] = _scrub_sensitive(str(native_st["detail"]))
            report["nexus"] = native_st
        else:
            if not probe_spans:
                probe_spans = [(sp, 0, min(sp.stat().st_size, 16 * 1024 * 1024), "raw") for sp in shards[:4]]
            probe_res = _probe_positional_reads(probe_spans, max_total_bytes=64 * 1024 * 1024, ram_cap_bytes=_SAFE_READ_CHUNK)
            cfg_file = st_dir / "config.json"
            if cfg_file.is_file():
                from nexus.core.universal_loader import SafetensorsStreamingRunner
                from nexus.guard import DegenerationGuard

                eff_ram_b = (int(ram_mb) if int(ram_mb) > 0 else 512) * 1024 * 1024
                runner = None
                try:
                    t_ld0 = time.perf_counter()
                    runner = SafetensorsStreamingRunner(raw_path if raw_path.is_dir() else st_dir, ram_budget_bytes=eff_ram_b)
                    open_ms = (time.perf_counter() - t_ld0) * 1e3
                    empty_k = np.empty((runner.num_kv_heads, 0, runner.head_dim), dtype=np.float32)
                    kv = [(empty_k, empty_k) for _ in range(runner.num_layers)]
                    prompt_toks = [1, 2, 3, 4]
                    t_pf0 = time.perf_counter()
                    logits = runner.forward_f32(prompt_toks, pos_offset=0, kv_cache=kv, return_all_logits=False)
                    ttft_ms = (time.perf_counter() - t_pf0) * 1e3
                    finite_logits = bool(np.all(np.isfinite(logits)))
                    g_verdict = DegenerationGuard().check_logits(logits[-1])
                    nxt = int(np.argmax(logits[-1]))
                    t_dc0 = time.perf_counter()
                    gen_out = [nxt]
                    for step in range(2):
                        l2 = runner.forward_f32([nxt], pos_offset=len(prompt_toks) + step, kv_cache=kv, return_all_logits=False)
                        if not bool(np.all(np.isfinite(l2))):
                            finite_logits = False
                        nxt = int(np.argmax(l2[-1]))
                        gen_out.append(nxt)
                    decode_ms = (time.perf_counter() - t_dc0) * 1e3
                    rstats = runner.stats()
                    report["nexus"] = {
                        "status": "ok",
                        "mode": "safetensors_streaming",
                        "backend_mode": "python_safetensors_streaming_fallback",
                        "open_ms": round(open_ms, 3),
                        "load_ms": round(open_ms, 3),
                        "attach_gpu_ms": 0.0,
                        "prompt_tokens": len(prompt_toks),
                        "tokens_generated": len(gen_out),
                        "ttft_ms": round(ttft_ms, 3),
                        "prefill_tok_s": round(float(len(prompt_toks)) / max(ttft_ms * 1e-3, 1e-6), 3),
                        "decode_ms": round(decode_ms, 3),
                        "decode_tok_s": round(2.0 / max(decode_ms * 1e-3, 1e-6), 3),
                        "ram_peak_mb": round(float(rstats["ram_bytes_peak"]) / (1024.0 * 1024.0), 3),
                        "ram_budget_mb": round(float(rstats["ram_budget_bytes"]) / (1024.0 * 1024.0), 3),
                        "ram_budget_bytes": int(rstats["ram_budget_bytes"]),
                        "ram_bytes_peak": int(rstats["ram_bytes_peak"]),
                        "vram_layers": 0,
                        "vram_mb": 0.0,
                        "gpu_calls": 0,
                        "cpu_calls": 0,
                        "streamed_layers": int(runner.num_layers),
                        "pinned_layers": 0,
                        "disk_bytes_read": int(rstats["disk_bytes_read"]),
                        "disk_reads": int(rstats["disk_reads"]),
                        "lm_head_tiled": int(rstats["lm_head_tiled"]),
                        "finite_logits": finite_logits,
                        "guard_ok": bool(finite_logits and g_verdict.ok),
                        "positional_probe": probe_res,
                    }
                except Exception as exc:
                    msg = _scrub_sensitive(str(exc)) if anonymize else str(exc)
                    report["nexus"] = {
                        "status": "error",
                        "mode": "safetensors_streaming",
                        "backend_mode": "python_safetensors_streaming_fallback",
                        "detail": msg,
                        "positional_probe": probe_res,
                    }
                finally:
                    if runner is not None:
                        runner.close()
            else:
                report["nexus"] = {
                    "status": "ok",
                    "backend_mode": "bounded_positional_stream_probe",
                    **probe_res,
                }
    else:
        max_probe = 16 * 1024 * 1024
        spans = [(primary_file, 0, min(primary_file.stat().st_size, max_probe), "header_probe")]
        report["nexus"] = {
            "status": "ok",
            "backend_mode": "bounded_positional_stream_probe",
            **_probe_positional_reads(spans, max_total_bytes=max_probe, ram_cap_bytes=_SAFE_READ_CHUNK),
        }

    report["peak_rss_mb"] = round(get_peak_rss_mb(), 2)
    nx_res = report.get("nexus") if isinstance(report.get("nexus"), dict) else {}
    report["hardware"] = {
        "mt_ram_ro_bw_gbps": nx_res.get("mt_ram_ro_bw_gbps"),
    }
    res_dir = _ROOT / "bench" / "results"
    v61_d = _compute_baseline_delta(res_dir / "v61_real_models.json", structural_label, nx_res, "v61")
    if v61_d is not None:
        report["v61_delta"] = v61_d
    v60_d = _compute_baseline_delta(res_dir / "v60_real_models.json", structural_label, nx_res, "v60")
    if v60_d is not None:
        report["v60_delta"] = v60_d
    v59_d = _compute_baseline_delta(res_dir / "v59_real_models.json", structural_label, nx_res, "v59")
    if v59_d is not None:
        report["v59_delta"] = v59_d
    v58_d = _compute_baseline_delta(res_dir / "v58_real_models.json", structural_label, nx_res, "v58")
    if v58_d is not None:
        report["v58_delta"] = v58_d
    v57_d = _compute_baseline_delta(res_dir / "v57_real_models.json", structural_label, nx_res, "v57")
    if v57_d is not None:
        report["v57_delta"] = v57_d
    v56_d = _compute_baseline_delta(res_dir / "v56_real_models.json", structural_label, nx_res, "v56")
    if v56_d is not None:
        report["v56_delta"] = v56_d
    v55_d = _compute_baseline_delta(res_dir / "v55_real_models.json", structural_label, nx_res, "v55")
    if v55_d is not None:
        report["v55_delta"] = v55_d
    return report


def _run_batch_sweep(
    model_path: str,
    *,
    ram_mb: int,
    vram_mb: int,
    gpu_mode: str,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    steps: int = 8,
    warmup_steps: int = 1,
) -> dict[str, Any]:
    """Measure steady-state native `step_batch` throughput vs sequential B=1 across B=1,4,8.

    Supports both dense and hybrid (PLE/Shared-KV/SSM/MLA) architectures when
    advertised by `get_batch_caps()`. Executes `warmup_steps` unmeasured step(s)
    on BOTH `step_batch` and sequential paths before timing so B=1 compares
    steady-state vs steady-state honestly without cold-warmup skew.
    """
    from nexus.core.native_backend import NativeStreamingBackend

    be = None
    try:
        be = NativeStreamingBackend(
            model_path,
            ram_budget_mb=ram_mb,
            vram_budget_mb=vram_mb,
            use_gpu=gpu_mode,
        )
        st = be.stats()
        vocab = int(st.get("vocab_size") or 0)
        rt = getattr(be, "_rt", None)
        if vocab <= 0 or getattr(rt, "_fn_step_batch", None) is None:
            return {
                "status": "unavailable",
                "reason": "native step_batch export unavailable or vocab_size unknown",
                "results": {},
            }
        batch_caps: dict[str, Any] = {}
        if callable(getattr(be, "get_batch_caps", None)):
            try:
                raw_caps = be.get_batch_caps()
                if isinstance(raw_caps, Mapping):
                    batch_caps = dict(raw_caps)
            except Exception:
                batch_caps = {}
        elif callable(getattr(rt, "get_batch_caps", None)):
            try:
                raw_caps = rt.get_batch_caps()
                if isinstance(raw_caps, Mapping):
                    batch_caps = dict(raw_caps)
            except Exception:
                batch_caps = {}
        max_slots = int(batch_caps.get("max_slots", 32) or 32)
        out_seq = np.empty((1, vocab), dtype=np.float32)
        n_warm = max(0, int(warmup_steps))
        results: dict[str, Any] = {}
        for b in batch_sizes:
            if b > max_slots:
                results[f"B={b}"] = {"status": "skipped_exceeds_max_slots", "max_slots": max_slots}
                continue
            slots = np.arange(b, dtype=np.uint32)
            toks = np.ones(b, dtype=np.int32)
            out_b = np.empty((b, vocab), dtype=np.float32)
            # Reset and run unmeasured warmup on step_batch path before timing.
            for sid in range(b):
                be.reset_slot(sid)
            warm_ok = True
            for _ in range(n_warm):
                rc_w = be.step_batch(slots, toks, out_b)
                if rc_w != 0:
                    warm_ok = False
                    break
            if not warm_ok:
                results[f"B={b}"] = {"status": "failed"}
                continue
            for sid in range(b):
                be.reset_slot(sid)
            t0 = time.perf_counter()
            ok = True
            for _ in range(steps):
                rc = be.step_batch(slots, toks, out_b)
                if rc != 0:
                    ok = False
                    break
            batch_s = max(1e-9, time.perf_counter() - t0)
            if not ok:
                results[f"B={b}"] = {"status": "failed"}
                continue
            # Reset and run unmeasured warmup on sequential path before timing.
            for sid in range(b):
                be.reset_slot(sid)
            seq_ok = True
            for _ in range(n_warm):
                for sid in range(b):
                    rc_sw = be.step_batch(np.asarray([sid], dtype=np.uint32), np.asarray([1], dtype=np.int32), out_seq)
                    if rc_sw != 0:
                        seq_ok = False
                        break
                if not seq_ok:
                    break
            if not seq_ok:
                results[f"B={b}"] = {"status": "failed"}
                continue
            for sid in range(b):
                be.reset_slot(sid)
            t1 = time.perf_counter()
            for _ in range(steps):
                for sid in range(b):
                    rc_s = be.step_batch(np.asarray([sid], dtype=np.uint32), np.asarray([1], dtype=np.int32), out_seq)
                    if rc_s != 0:
                        seq_ok = False
                        break
                if not seq_ok:
                    break
            seq_s = max(1e-9, time.perf_counter() - t1)
            if not seq_ok:
                results[f"B={b}"] = {"status": "failed"}
                continue
            tok_total = b * steps
            results[f"B={b}"] = {
                "status": "ok",
                "warmup_steps": n_warm,
                "batch_tok_s": round(tok_total / batch_s, 3),
                "seq_tok_s": round(tok_total / seq_s, 3),
                "speedup_vs_seq_x": round(seq_s / batch_s, 3),
                "weight_reads_saved": int((b - 1) * steps),
            }
        return {
            "status": "ok",
            "steps": int(steps),
            "warmup_steps": n_warm,
            "batch_caps": batch_caps,
            "results": results,
        }
    except Exception as exc:
        return {"status": "error", "detail": str(exc), "results": {}}
    finally:
        if be is not None:
            be.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEXUS v62.0 SOVEREIGNTY Real-Model Benchmark Harness")
    parser.add_argument("--model", required=True, type=str, help="Path to model file or HF directory")
    parser.add_argument("--baseline-bench", default="", type=str, help="Optional external benchmark CLI executable")
    parser.add_argument("--baseline-cli", default="", type=str, help="Optional external generation CLI executable")
    parser.add_argument("--ram-mb", "--ram-budget-mb", dest="ram_mb", default=0, type=int, help="RAM cap in MiB (0 = auto)")
    parser.add_argument("--vram-mb", default=0, type=int, help="VRAM cap in MiB (0 = auto)")
    parser.add_argument("--stream-vram-mb", default=256, type=int, help="Per-call streamed GPU VRAM cap in MiB")
    parser.add_argument("--gpu", choices=("off", "auto", "on"), default="off", help="Optional OpenCL GPU offload mode")
    parser.add_argument("--max-tokens", default=32, type=int, help="Max new tokens to generate")
    parser.add_argument("--prompt", default=_DEFAULT_PROMPT, type=str, help="Prompt text for TTFT/sanity check")
    parser.add_argument("--n-threads", default=6, type=int, help="Thread count for optional baseline CLI")
    parser.add_argument("--prefill-sweep", dest="prefill_sweep", action="store_true", default=True, help="Run M=64 prefill sweep when streamed_layers == 0 (default: on)")
    parser.add_argument("--no-prefill-sweep", dest="prefill_sweep", action="store_false", help="Disable M=64 prefill sweep")
    parser.add_argument("--batch-sweep", action="store_true", default=False, help="Run native step_batch B=1,4,8 sweep vs sequential")
    parser.add_argument("--anonymize", action="store_true", help="Strip paths, filenames, hostnames, URLs, and model brand strings from JSON output")
    parser.add_argument("--out", default="", type=str, help="Optional JSON output path")
    args = parser.parse_args(argv)

    report = benchmark_model(
        args.model,
        baseline_bench=args.baseline_bench,
        baseline_cli=args.baseline_cli,
        ram_mb=args.ram_mb,
        vram_mb=args.vram_mb,
        stream_vram_mb=args.stream_vram_mb,
        gpu=args.gpu,
        max_tokens=args.max_tokens,
        prompt=args.prompt,
        n_threads=args.n_threads,
        anonymize=args.anonymize,
        prefill_sweep=args.prefill_sweep,
    )
    if args.batch_sweep:
        report["batch_sweep"] = _run_batch_sweep(
            args.model,
            ram_mb=args.ram_mb,
            vram_mb=args.vram_mb,
            gpu_mode=args.gpu,
        )
    payload = json.dumps(report, indent=2)
    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes((payload + "\n").encode("utf-8"))
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
