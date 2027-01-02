"""NEXUS v62.0 SOVEREIGNTY Command-Line Interface.

Subcommands:
  info                  Print runtime, ISA, and native library status.
  bus-probe             Probe RAM, sequential disk, and optional GPU bandwidth.
  auto-profile <model>  Compute SupernovaAutoProfile / FrontierAutoProfile.
  frontier-profile <m>  Compute FrontierAutoProfile (1M-ctx MLA KV, Engram, vision, draft).
  sovereignty-profile   Compute SovereigntyAutoProfile (hybrid B=1..32, JSON/GBNF, ShmRing PD, prefill v4).
  launch <model>        Apply FrontierAutoProfile env overrides & summarize or serve.
  inspect <path>        Safely inspect a GGUF, Safetensors, ONNX, or PT checkpoint.
  run <model_path>      Run standalone native C++20 inference (GGUF, safetensors, HF dir).
  embed <model_path>    Compute embeddings using NativeStreamingBackend.embed().
  bench                 Run synthetic native/KV/speculative micro-benchmarks.
  plan [model_path]     Auto-plan multi-format VRAM/RAM/disk tiering and structural family.
  pack                  Pack safetensors/random weights into a GGUF v3 file.
  serve [--model <p>]   Launch HTTP/OpenAI-compatible server (via nexus.api).
  studio [--model <p>]  Launch server with embedded Studio UI (optional browser/preset).
  quant-compare         Run live 9-format NXQ/GGML/BF16 quantization benchmark.
  refutation            Run live 25-proof Ceiling-Breaker refutation suite.
  worker [args...]      Launch cloud fabric worker node (via nexus.cloud).
  cloud-demo            Run local multi-tier coordinator/fabric demo.
  nexter-audit          Audit optional `nexus.nexter` control-plane & vault state.
  disk-context [args..] Forward arguments to `disk_context.cli:main`.
  certify               Verify runtime bijection and emit FidelityCertificate JSON.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np

from ._version import CODENAME, VERSION_LABEL, __version__
from .core.planner import HardwareProfile, ModelProfile, OmniPlanner
from .engine import NexusEngine
from .gguf_loader import GGMLType, write_gguf_v3
from .kv_turbo import NexusKvTurbo
from .mobile_sparse import DeviceProfile, MobileSparseEngine
from .native_ffi import (
    NEXUS_MODE_X12,
    NEXUS_QTYPE_Q4_0,
    NEXUS_QTYPE_Q8_0,
    QuantMatrix,
    cloud_available,
    cloud_lib_path,
    core_lib_path,
    get_num_threads,
    has_avx2,
    has_dotprod,
    has_neon,
    isa_name,
    native_available,
)
from .spec_engine import NexusSpecEngine
from .universal_adapter import inspect_model_file

__CLI_VERSION__ = __version__


def _cmd_bus_probe(args: argparse.Namespace) -> None:
    from .core.bus_probe import _probe_buses_both
    from .native_ffi import NexusCloudHandle, cloud_available, load_cloud_lib

    probe_dir = str(getattr(args, "probe_dir", "") or "").strip() or None
    want_gpu = bool(getattr(args, "gpu", False))
    cloud_h = None
    try:
        if want_gpu and (cloud_available or load_cloud_lib() is not None):
            try:
                cloud_h = NexusCloudHandle()
            except Exception:
                cloud_h = None
        prof, agg = _probe_buses_both(
            probe_dir=probe_dir,
            include_gpu=want_gpu,
            cloud_handle=cloud_h,
        )
    finally:
        if cloud_h is not None:
            try:
                cloud_h.close()
            except Exception:
                pass
    payload = {
        "version": __version__,
        "codename": CODENAME,
        **prof.to_dict(),
        **agg.to_dict(),
    }
    print(json.dumps(payload, indent=2))


def _format_auto_profile_table(profile_dict: dict[str, Any], target_label: str) -> str:
    spec_rng = profile_dict.get("projected_spec_tok_s_range") or [0.0, 0.0]
    rows = [
        ("Model", target_label),
        ("Version", f"{profile_dict.get('version', __version__)} {profile_dict.get('codename', CODENAME)}"),
        ("Format", str(profile_dict.get("format", "unknown"))),
        ("Structural Kind", str(profile_dict.get("structural_kind", "--"))),
        ("Model Bytes", str(profile_dict.get("total_model_bytes", 0))),
        ("Layers / Hidden / Vocab", f"{profile_dict.get('num_layers', 0)} / {profile_dict.get('hidden_dim', 0)} / {profile_dict.get('vocab_size', 0)}"),
        ("Context Tokens", str(profile_dict.get("context_tokens", 4096))),
        ("4-Lane Layers (VRAM/RAM/Disk)", f"{profile_dict.get('vram_layers', 0)} / {profile_dict.get('ram_layers', 0)} / {profile_dict.get('disk_layers', 0)}"),
        ("KV Mode / Window", f"{profile_dict.get('kv_mode', 'fp32')} / {profile_dict.get('kv_stream_window_tokens', 4096)}"),
        ("KV Saved Bytes (est)", str(profile_dict.get("kv_estimated_saved_bytes", 0))),
        ("MoE VRAM Pool (MiB)", str(profile_dict.get("moe_vram_pool_mb", 0))),
        ("MTP Chain (max_k / min_p)", f"{profile_dict.get('mtp_max_k', 0)} / {profile_dict.get('mtp_min_p', 0.5)}"),
        ("Single-Tok Ceiling (tok/s)", str(profile_dict.get("honest_single_tok_ceiling_tok_s", 0.0))),
        ("Spec Est Range (tok/s)*", f"{spec_rng[0]} - {spec_rng[1]}"),
        ("Recommended Env", json.dumps(profile_dict.get("recommended_env", {}), sort_keys=True)),
    ]
    w_k = max(len(k) for k, _ in rows)
    sep = "-" * (w_k + 46)
    lines = [f"{VERSION_LABEL} Auto-Profile", sep]
    for k, v in rows:
        lines.append(f"{k:<{w_k}} | {v}")
    lines.append(sep)
    lines.append(f"* {profile_dict.get('honest_note', '')}")
    return "\n".join(lines)


def _add_frontier_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--engram", default="", help="Optional direct-IO Engram lookup shard path")
    p.add_argument("--mmproj", default="", help="Optional multimodal vision projector (mmproj) path")
    p.add_argument("--vision-mode", default="cpu", choices=["cpu", "gpu", "auto"], help="Vision projector placement (cpu keeps 0 MiB VRAM)")
    p.add_argument("--draft-gguf", default="", help="Optional companion draft GGUF model path")
    p.add_argument("--expert-profile", default="", help="Optional hot-MoE expert routing profile path")
    p.add_argument("--mla-kv-mode", default="auto", choices=["auto", "fp4", "q8", "fp32"], help="Compressed MLA KV cache mode")
    p.add_argument("--slots-dir", default="", help="Optional disk KV slot vault directory")
    p.add_argument("--max-context", type=int, default=0, help="Target max context length in tokens (0 = use --ctx/--max-seq-len)")
    p.add_argument(
        "--reasoning-loop-recovery",
        default="recover",
        choices=["recover", "stop", "raise"],
        help="DegenerationGuard policy for reasoning loops",
    )
    # v60.0 ABSOLUTE flags
    p.add_argument("--lora", default="", help="Optional hot-swap LoRA adapter path or descriptor")
    p.add_argument("--tree-spec", action="store_true", default=False, help="Enable adaptive MTP tree-speculative verification (K=2..6)")
    p.add_argument("--continuous-batch", action="store_true", default=False, help="Enable ContinuousBatchScheduler (max_batch_size=32)")
    p.add_argument("--prefill-checkpoint-interval", type=int, default=4096, help="Token interval for resumable atomic prefill checkpoints (default 4096)")
    p.add_argument("--metal", action="store_true", default=False, help="Prefer Apple Silicon Metal GPU backend plugin when available")
    # v61.0 OMNIPOTENCE flags
    p.add_argument("--step-batch", type=int, default=0, help="Enable native continuous step_batch size (1..32, 0=auto)")
    p.add_argument("--quest-kv", action="store_true", default=False, help="Enable Quest min/max page-bound sparse KV selection")
    p.add_argument("--json-schema", default="", help="Optional JSON schema string or file path for FSM constrained decoding")
    p.add_argument("--eagle-head", action="store_true", default=False, help="Enable native EAGLE feature-conditioned micro-drafter")
    p.add_argument("--convert-format", default="", choices=["", "f32", "f16", "bf16", "i2_s", "nvfp4", "fp8_e4m3"], help="Optional target format for AWQ/GPTQ/FP8/I2_S/NVFP4 format bridge conversion")
    # v62.0 SOVEREIGNTY flags
    p.add_argument("--gbnf", default="", help="Optional GBNF grammar string or file path for incremental constrained decoding")


def _cmd_sovereignty_profile(args: argparse.Namespace) -> None:
    from .core.native_backend import compute_sovereignty_launch_profile

    target = Path(args.model).expanduser().resolve(strict=False)
    if not target.exists():
        print(json.dumps({"ok": False, "error": f"Model path not found: {target}"}, indent=2))
        sys.exit(1)
    ram_mb = int(getattr(args, "ram_mb", 0) or 0)
    vram_mb = int(getattr(args, "vram_mb", 0) or 0)
    max_ctx = int(getattr(args, "max_context", 0) or 0)
    ctx = max(128, max_ctx if max_ctx > 0 else int(getattr(args, "ctx", 300000) or 300000))
    step_b = int(getattr(args, "step_batch", 0) or 0)
    prof = compute_sovereignty_launch_profile(
        target,
        ram_budget_bytes=(ram_mb * 1024 * 1024 if ram_mb > 0 else None),
        vram_budget_bytes=(vram_mb * 1024 * 1024 if vram_mb > 0 else None),
        context_tokens=ctx,
        prefer_metal=bool(getattr(args, "metal", False)),
        mla_kv_mode=str(getattr(args, "mla_kv_mode", "auto") or "auto"),
        quest_kv=True if bool(getattr(args, "quest_kv", False)) else None,
        eagle_head=True if bool(getattr(args, "eagle_head", False)) else None,
        step_batch_size=step_b,
        max_batch_size=32,
        grammar_fsm=True,
        gbnf_enabled=True,
        lora_path=str(getattr(args, "lora", "") or "").strip() or None,
        prefill_checkpoint_interval=max(256, int(getattr(args, "prefill_checkpoint_interval", 4096) or 4096)),
    )
    d = prof.to_dict()
    conv_tgt = str(getattr(args, "convert_format", "") or "").strip()
    if conv_tgt:
        d["convert_format_target"] = conv_tgt
    if bool(getattr(args, "json_schema", "")):
        d["json_schema_configured"] = True
    gbnf_arg = str(getattr(args, "gbnf", "") or "").strip()
    if gbnf_arg:
        from .core.grammar_compiler import GbnfGrammarCompiler, GrammarCompilationError

        gbnf_text = Path(gbnf_arg).read_text(encoding="utf-8") if Path(gbnf_arg).is_file() else gbnf_arg
        try:
            g_prog = GbnfGrammarCompiler().compile(gbnf_text)
        except GrammarCompilationError as exc:
            print(json.dumps({"ok": False, "error": f"Invalid --gbnf grammar: {exc}"}, indent=2))
            sys.exit(1)
        d["gbnf_configured"] = True
        d["gbnf_schema_hash"] = str(g_prog.schema_hash)
        d["gbnf_rules"] = list(g_prog.properties)
    if bool(getattr(args, "as_json", False)):
        print(json.dumps({"ok": True, "model_path": str(target), **d}, indent=2))
    else:
        rows = [
            ("Model", str(target)),
            ("Version", f"{d['version']} {d['codename']}"),
            ("Backend / Hook Tier", f"{d['backend']} (target={d['hook_tier_target']})"),
            ("Hybrid Step Batch", f"{d['step_batch_size']} / max {d['max_batch_size']} (hybrid={d['hybrid_batch_enabled']}, mask={d['batch_caps_feature_mask']})"),
            ("Grammar Engines", f"recursive_json={d['recursive_grammar_enabled']}, gbnf={d['gbnf_grammar_enabled']}"),
            ("OpenCL Prefill v4 Gate", str(d["opencl_prefill_v4_gate"])),
            ("ShmRing PD / Conns", f"shm_ring={d['shm_ring_pd_enabled']}, max_conns={d['pd_max_concurrent_connections']}, rdma={d['rdma_available']}"),
            ("CI Shader Audit", f"vulkan={d['vulkan_shader_count']}, metal={d['metal_shader_count']}"),
            ("Honest Ceiling", f"{d['honest_single_tok_ceiling_tok_s']} tok/s"),
        ]
        w_k = max(len(k) for k, _ in rows)
        sep = "-" * (w_k + 46)
        lines = [f"{VERSION_LABEL} Sovereignty Profile", sep]
        for k, v in rows:
            lines.append(f"{k:<{w_k}} | {v}")
        lines.append(sep)
        lines.append(f"* {d.get('honest_note', '')}")
        print("\n".join(lines))


def _cmd_omnipotence_profile(args: argparse.Namespace) -> None:
    from .core.bus_probe import compute_omnipotence_launch_profile

    target = Path(args.model).expanduser().resolve(strict=False)
    if not target.exists():
        print(json.dumps({"ok": False, "error": f"Model path not found: {target}"}, indent=2))
        sys.exit(1)
    ram_mb = int(getattr(args, "ram_mb", 0) or 0)
    vram_mb = int(getattr(args, "vram_mb", 0) or 0)
    max_ctx = int(getattr(args, "max_context", 0) or 0)
    ctx = max(128, max_ctx if max_ctx > 0 else int(getattr(args, "ctx", 300000) or 300000))
    step_b = int(getattr(args, "step_batch", 0) or 0)
    prof = compute_omnipotence_launch_profile(
        target,
        ram_budget_bytes=(ram_mb * 1024 * 1024 if ram_mb > 0 else None),
        vram_budget_bytes=(vram_mb * 1024 * 1024 if vram_mb > 0 else None),
        context_tokens=ctx,
        prefer_metal=bool(getattr(args, "metal", False)),
        mla_kv_mode=str(getattr(args, "mla_kv_mode", "auto") or "auto"),
        quest_kv=True if bool(getattr(args, "quest_kv", False)) else None,
        eagle_head=True if bool(getattr(args, "eagle_head", False)) else None,
        step_batch_size=step_b,
        grammar_fsm=True,
        lora_path=str(getattr(args, "lora", "") or "").strip() or None,
        prefill_checkpoint_interval=max(256, int(getattr(args, "prefill_checkpoint_interval", 4096) or 4096)),
    )
    d = prof.to_dict()
    conv_tgt = str(getattr(args, "convert_format", "") or "").strip()
    if conv_tgt:
        d["convert_format_target"] = conv_tgt
    if bool(getattr(args, "json_schema", "")):
        d["json_schema_configured"] = True
    if bool(getattr(args, "as_json", False)):
        print(json.dumps({"ok": True, "model_path": str(target), **d}, indent=2))
    else:
        rows = [
            ("Model", str(target)),
            ("Version", f"{d['version']} {d['codename']}"),
            ("Backend / Hook Tier", f"{d['backend']} (target={d['hook_tier_target']})"),
            ("Step Batch", f"{d['step_batch_size']} / max {d['max_batch_size']}"),
            ("Quest / ShadowKV", f"quest={d['quest_kv_enabled']} (p={d['quest_page_size']}, b={d['quest_budget_pages']}), shadow={d['shadow_kv_enabled']}"),
            ("EAGLE / Grammar FSM", f"eagle={d['eagle_draft_enabled']}, fsm={d['grammar_fsm_enabled']}"),
            ("Quant Formats", f"i2_s={d['i2s_enabled']}, nvfp4={d['nvfp4_enabled']}, fp8_block={d['fp8_block_gemm_enabled']}"),
            ("NUMA MoE / PD Ready", f"numa_moe={d['numa_moe_enabled']}, pd={d['disaggregated_pd_ready']}"),
            ("Honest Ceiling", f"{d['honest_single_tok_ceiling_tok_s']} tok/s"),
        ]
        w_k = max(len(k) for k, _ in rows)
        sep = "-" * (w_k + 46)
        lines = [f"{VERSION_LABEL} Omnipotence Profile", sep]
        for k, v in rows:
            lines.append(f"{k:<{w_k}} | {v}")
        lines.append(sep)
        lines.append(f"* {d.get('honest_note', '')}")
        print("\n".join(lines))


def _cmd_absolute_profile(args: argparse.Namespace) -> None:
    from .core.bus_probe import compute_absolute_launch_profile

    target = Path(args.model).expanduser().resolve(strict=False)
    if not target.exists():
        print(json.dumps({"ok": False, "error": f"Model path not found: {target}"}, indent=2))
        sys.exit(1)
    ram_mb = int(getattr(args, "ram_mb", 0) or 0)
    vram_mb = int(getattr(args, "vram_mb", 0) or 0)
    max_ctx = int(getattr(args, "max_context", 0) or 0)
    ctx = max(128, max_ctx if max_ctx > 0 else int(getattr(args, "ctx", 300000) or 300000))
    prof = compute_absolute_launch_profile(
        target,
        ram_budget_bytes=(ram_mb * 1024 * 1024 if ram_mb > 0 else None),
        vram_budget_bytes=(vram_mb * 1024 * 1024 if vram_mb > 0 else None),
        context_tokens=ctx,
        prefer_metal=bool(getattr(args, "metal", False)),
        mla_kv_mode=str(getattr(args, "mla_kv_mode", "auto") or "auto"),
        mmproj_path=str(getattr(args, "mmproj", "") or "").strip() or None,
        vision_mode=str(getattr(args, "vision_mode", "cpu") or "cpu"),
        draft_path=str(getattr(args, "draft_gguf", "") or "").strip() or None,
        expert_profile_path=str(getattr(args, "expert_profile", "") or "").strip() or None,
        lora_path=str(getattr(args, "lora", "") or "").strip() or None,
        tree_spec=bool(getattr(args, "tree_spec", False) or True),
        continuous_batch=bool(getattr(args, "continuous_batch", False) or True),
        prefill_checkpoint_interval=max(256, int(getattr(args, "prefill_checkpoint_interval", 4096) or 4096)),
    )
    d = prof.to_dict()
    if bool(getattr(args, "as_json", False)):
        print(json.dumps({"ok": True, "model_path": str(target), **d}, indent=2))
    else:
        rows = [
            ("Model", str(target)),
            ("Version", f"{d['version']} {d['codename']}"),
            ("Backend / Metal", f"{d['backend']} (metal={d['metal_enabled']})"),
            ("Adaptive MTP K", f"{d['adaptive_mtp_k']} (range {d['mtp_k_min']}..{d['mtp_k_max']}, tree_spec={d['tree_spec_enabled']})"),
            ("Q8_K CPU Prefill", f"{d['q8k_cpu_prefill']} (min_m={d['q8k_prefill_min_m']})"),
            ("MXFP4", f"{d['mxfp4_enabled']} (qtype={d['mxfp4_qtype']})"),
            ("Continuous Batching", f"{d['continuous_batching']} (max_batch_size={d['max_batch_size']})"),
            ("Prefill Checkpoint", f"every {d['prefill_checkpoint_interval']} tok (est {d['estimated_checkpoints_300k']} @ {d['resumable_context_tokens']} tok)"),
            ("LoRA", str(d["lora_path"] or "none")),
            ("Honest Ceiling", f"{d['honest_single_tok_ceiling_tok_s']} tok/s"),
        ]
        w_k = max(len(k) for k, _ in rows)
        sep = "-" * (w_k + 46)
        lines = [f"{VERSION_LABEL} Absolute Profile", sep]
        for k, v in rows:
            lines.append(f"{k:<{w_k}} | {v}")
        lines.append(sep)
        lines.append(f"* {d.get('honest_note', '')}")
        print("\n".join(lines))


def _cmd_frontier_profile(args: argparse.Namespace) -> None:
    from .core.bus_probe import compute_frontier_launch_profile

    target = Path(args.model).expanduser().resolve(strict=False)
    if not target.exists():
        print(json.dumps({"ok": False, "error": f"Model path not found: {target}"}, indent=2))
        sys.exit(1)
    ram_mb = int(getattr(args, "ram_mb", 0) or 0)
    vram_mb = int(getattr(args, "vram_mb", 0) or 0)
    max_ctx = int(getattr(args, "max_context", 0) or 0)
    ctx = max(128, max_ctx if max_ctx > 0 else int(getattr(args, "ctx", 1048576) or 1048576))
    prof = compute_frontier_launch_profile(
        target,
        ram_budget_bytes=(ram_mb * 1024 * 1024 if ram_mb > 0 else None),
        vram_budget_bytes=(vram_mb * 1024 * 1024 if vram_mb > 0 else None),
        context_tokens=ctx,
        mla_kv_mode=str(getattr(args, "mla_kv_mode", "auto") or "auto"),
        mmproj_path=str(getattr(args, "mmproj", "") or "").strip() or None,
        vision_mode=str(getattr(args, "vision_mode", "cpu") or "cpu"),
        draft_path=str(getattr(args, "draft_gguf", "") or "").strip() or None,
        expert_profile_path=str(getattr(args, "expert_profile", "") or "").strip() or None,
    )
    d = prof.to_dict()
    if bool(getattr(args, "as_json", False)):
        print(json.dumps({"ok": True, "model_path": str(target), **d}, indent=2))
    else:
        rows = [
            ("Model", str(target)),
            ("Version", f"{d['version']} {d['codename']}"),
            ("Backbone / Engram NVMe", f"{d['backbone_bytes']} / {d['engram_nvme_bytes']} B (RAM Engram=0)"),
            ("Context Tokens", str(d["context_tokens"])),
            ("MLA KV Mode / Bytes", f"{d['mla_kv_mode']} / {d['mla_kv_bytes_selected']} B (saved {d['mla_kv_bytes_saved_vs_fp32']} B)"),
            ("Dense Trunk VRAM", f"{d['dense_trunk_vram_bytes']} B"),
            ("Hot MoE Expert Slots", str(d["hot_moe_expert_slots"])),
            ("Companion Draft", f"{d['companion_draft_placement']} ({d['companion_draft_path'] or 'none'})"),
            ("Vision Mode / VRAM", f"{d['vision_mode']} / {d['vision_vram_bytes']} B"),
            ("Disk Slot Min", str(d["disk_slot_min"])),
            ("Loop Recovery", str(d["reasoning_loop_recovery"])),
            ("OOM Warnings", json.dumps(d["oom_warnings"])),
        ]
        w_k = max(len(k) for k, _ in rows)
        sep = "-" * (w_k + 46)
        lines = [f"{VERSION_LABEL} Frontier Profile", sep]
        for k, v in rows:
            lines.append(f"{k:<{w_k}} | {v}")
        lines.append(sep)
        print("\n".join(lines))


def _cmd_auto_profile(args: argparse.Namespace) -> None:
    from .core.bus_probe import compute_auto_launch_profile

    target = Path(args.model).expanduser().resolve(strict=False)
    if not target.exists():
        print(json.dumps({"ok": False, "error": f"Model path not found: {target}"}, indent=2))
        sys.exit(1)
    ram_mb = int(getattr(args, "ram_mb", 0) or 0)
    vram_mb = int(getattr(args, "vram_mb", 0) or 0)
    max_ctx = int(getattr(args, "max_context", 0) or 0)
    ctx = max(128, max_ctx if max_ctx > 0 else int(getattr(args, "ctx", 4096) or 4096))
    prof = compute_auto_launch_profile(
        target,
        ram_budget_bytes=(ram_mb * 1024 * 1024 if ram_mb > 0 else None),
        vram_budget_bytes=(vram_mb * 1024 * 1024 if vram_mb > 0 else None),
        context_tokens=ctx,
    )
    d = prof.to_dict()
    if bool(getattr(args, "as_json", False)):
        print(json.dumps({"ok": True, "model_path": str(target), **d}, indent=2))
    else:
        print(_format_auto_profile_table(d, str(target)))


def _cmd_launch(args: argparse.Namespace) -> None:
    from .core.bus_probe import compute_auto_launch_profile

    target = Path(args.model).expanduser().resolve(strict=False)
    if not target.exists():
        print(json.dumps({"ok": False, "error": f"Model path not found: {target}"}, indent=2))
        sys.exit(1)
    ram_mb = int(getattr(args, "ram_mb", 0) or 0)
    vram_mb = int(getattr(args, "vram_mb", 0) or 0)
    max_ctx = int(getattr(args, "max_context", 0) or 0)
    ctx = max(128, max_ctx if max_ctx > 0 else int(getattr(args, "ctx", 4096) or 4096))
    prof = compute_auto_launch_profile(
        target,
        ram_budget_bytes=(ram_mb * 1024 * 1024 if ram_mb > 0 else None),
        vram_budget_bytes=(vram_mb * 1024 * 1024 if vram_mb > 0 else None),
        context_tokens=ctx,
    )
    d = prof.to_dict()
    applied_env = dict(d.get("recommended_env", {}))
    kv_override = str(getattr(args, "kv", "") or "").strip().lower()
    mtp_k_override = getattr(args, "mtp_k", None)
    if kv_override:
        d["kv_mode"] = kv_override
        applied_env["NEXUS_GPU_KV_MODE"] = kv_override
    if mtp_k_override is not None:
        mtp_k_val = max(0, int(mtp_k_override))
        d["mtp_max_k"] = mtp_k_val
        applied_env["NEXUS_MTP_MAX_K"] = str(mtp_k_val)
    d["recommended_env"] = applied_env
    if bool(getattr(args, "auto", True)):
        for k, v in applied_env.items():
            os.environ[str(k)] = str(v)

    if bool(getattr(args, "serve", False)):
        kv_serve_map = {
            "fp32": "fp32",
            "q8": "nxq4_parseval",
            "k8v4": "nxq2_e8_parseval",
            "stream": "disk_paged",
        }
        draft_path = str(getattr(args, "draft_gguf", "") or "").strip() or str(getattr(args, "draft_model", "") or "").strip()
        slots_dir_arg = str(getattr(args, "slots_dir", "") or "").strip()
        max_ctx_arg = int(getattr(args, "max_context", 0) or 0)
        eff_max_seq = max_ctx_arg if max_ctx_arg > 0 else int(getattr(args, "max_seq_len", 4096) or 4096)
        serve_ns = argparse.Namespace(
            host=str(getattr(args, "host", "127.0.0.1")),
            port=int(getattr(args, "port", 8080)),
            model=str(target),
            models=[],
            pool_config="",
            max_ram_mb=0.0,
            max_vram_mb=0.0,
            max_loaded=0,
            eviction_policy="lru",
            preload="",
            api_key=None,
            device="auto",
            quality="auto",
            disk_context=slots_dir_arg,
            ram_pages=0,
            precision="auto",
            kv_mode=kv_serve_map.get(str(d["kv_mode"]), "fp32"),
            gpu="auto",
            ram_mb=ram_mb,
            vram_mb=vram_mb,
            stream_vram_mb=0,
            draft_model=draft_path,
            max_seq_len=eff_max_seq,
            engram=str(getattr(args, "engram", "") or ""),
            mmproj=str(getattr(args, "mmproj", "") or ""),
            vision_mode=str(getattr(args, "vision_mode", "cpu") or "cpu"),
            draft_gguf=str(getattr(args, "draft_gguf", "") or ""),
            expert_profile=str(getattr(args, "expert_profile", "") or ""),
            mla_kv_mode=str(getattr(args, "mla_kv_mode", "auto") or "auto"),
            slots_dir=slots_dir_arg,
            max_context=max_ctx_arg,
            reasoning_loop_recovery=str(getattr(args, "reasoning_loop_recovery", "recover") or "recover"),
        )
        _cmd_serve(serve_ns)
        return

    payload = {
        "ok": True,
        "mode": "dry_run_summary",
        "model_path": str(target),
        "host": str(getattr(args, "host", "127.0.0.1")),
        "port": int(getattr(args, "port", 8080)),
        "applied_env": applied_env,
        "auto_profile": d,
    }
    if bool(getattr(args, "as_json", False)):
        print(json.dumps(payload, indent=2))
    else:
        print(_format_auto_profile_table(d, str(target)))
        print(f"Applied env for launch (pass --serve to start API at http://{payload['host']}:{payload['port']})")


def _cmd_info() -> None:
    bus_probe_summary: dict[str, Any]
    try:
        from .core.bus_probe import probe_hardware_buses

        bus_probe_summary = probe_hardware_buses(include_gpu=False).to_dict()
    except Exception as exc:
        bus_probe_summary = {"probe_source": "unavailable", "error": str(exc)}
    payload = {
        "version": __version__,
        "codename": CODENAME,
        "native_available": native_available,
        "core_lib_path": core_lib_path(),
        "cloud_available": cloud_available,
        "cloud_lib_path": cloud_lib_path(),
        "isa": isa_name(),
        "has_avx2": has_avx2(),
        "has_neon": has_neon(),
        "has_dotprod": has_dotprod(),
        "threads": get_num_threads(),
        "device_profile": DeviceProfile.auto().to_dict(),
        "bus_probe": bus_probe_summary,
    }
    print(json.dumps(payload, indent=2))


def _cmd_inspect(path: str) -> None:
    print(json.dumps(inspect_model_file(path), indent=2))


def _cmd_bench(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(42)
    rows, cols = int(args.rows), int(args.cols)
    w = rng.standard_normal((rows, cols)).astype(np.float32) * 0.05
    x = rng.standard_normal((1, cols)).astype(np.float32)

    q4 = QuantMatrix.from_f32(w, qtype=NEXUS_QTYPE_Q4_0)
    q8 = QuantMatrix.from_f32(w, qtype=NEXUS_QTYPE_Q8_0)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        y4 = q4.gemm(x)
    q4_ms = (time.perf_counter() - t0) * 1e3 / max(1, args.iters)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        y8 = q8.gemm(x)
    q8_ms = (time.perf_counter() - t0) * 1e3 / max(1, args.iters)
    ref = x @ w.T

    kv = NexusKvTurbo(num_kv_heads=2, head_dim=64, page_size=32, mode="fwht_q4")
    k_data = rng.standard_normal((2, 256, 64)).astype(np.float32)
    v_data = rng.standard_normal((2, 256, 64)).astype(np.float32)
    kv.append(k_data, v_data)
    q_vec = rng.standard_normal((2, 64)).astype(np.float32)
    _, kv_stats = kv.attend(q_vec, eps_mass=1e-3, use_cert_prune=True)

    pattern = [10, 20, 30, 40, 50, 60, 70, 80]

    def _periodic_logits(prefix: list[int], draft: list[int]) -> np.ndarray:
        seq = prefix + draft
        out = np.full((len(draft) + 1, 128), -5.0, dtype=np.float32)
        for i in range(len(draft) + 1):
            last = seq[len(prefix) - 1 + i]
            nxt = pattern[(pattern.index(last) + 1) % len(pattern)] if last in pattern else pattern[0]
            out[i, nxt] = 5.0
        return out

    spec = NexusSpecEngine(max_draft=8)
    spec_stats = spec.benchmark_acceptance(_periodic_logits, pattern[:4], max_new_tokens=32, max_draft=6)

    print(
        json.dumps(
            {
                "version": __version__,
                "codename": CODENAME,
                "isa": isa_name(),
                "native_available": native_available,
                "gemm_q4_0_ms": round(q4_ms, 3),
                "gemm_q4_0_max_abs_err": round(float(np.max(np.abs(y4 - ref))), 5),
                "gemm_q8_0_ms": round(q8_ms, 3),
                "gemm_q8_0_max_abs_err": round(float(np.max(np.abs(y8 - ref))), 5),
                "kv_turbo": kv_stats,
                "spec_engine": spec_stats,
            },
            indent=2,
        )
    )


def _invoke_auto_tuner_plan(
    model_path: str | Path,
    *,
    ram_mb: int = 0,
    vram_mb: int = 0,
    disk_dir: str = "",
) -> dict[str, Any]:
    """Lazily run `UniversalHardwareAutoTuner.plan(...)` with exact HardwareBudget."""
    import dataclasses

    from .core.auto_tuner import HardwareBudget, UniversalHardwareAutoTuner  # type: ignore[import-not-found]

    ram_opt = float(ram_mb) if int(ram_mb) > 0 else None
    vram_opt = float(vram_mb) if int(vram_mb) > 0 else None
    disk_opt = str(disk_dir).strip() or None
    budget = HardwareBudget.detect(ram_mb=ram_opt, vram_mb=vram_opt, disk_dir=disk_opt)
    res = UniversalHardwareAutoTuner.plan(str(model_path), budget=budget)
    if hasattr(res, "to_dict") and callable(res.to_dict):
        out = dict(res.to_dict())
    elif dataclasses.is_dataclass(res):
        out = dict(dataclasses.asdict(res))
    elif isinstance(res, dict):
        out = dict(res)
    else:
        out = {"plan": res}
    out["budget"] = budget.to_dict() if hasattr(budget, "to_dict") else {"ram_mb": budget.ram_mb, "vram_mb": budget.vram_mb, "disk_dir": budget.disk_dir}
    return out


def _classify_model_path_safe(target: Path) -> dict[str, Any] | None:
    """Classify a model path into a brand-free structural family without loading weights."""
    try:
        from .core.universal_loader import (
            UniversalLazyReader,
            classify_model_family,
            inspect_model_any_format,
        )
    except Exception:
        return None
    try:
        with UniversalLazyReader(str(target)) as reader:
            return classify_model_family(reader)
    except Exception:
        pass
    try:
        manifest = inspect_model_any_format(str(target))
        return classify_model_family(manifest)
    except Exception:
        return None


def _cmd_plan(args: argparse.Namespace) -> None:
    model_arg = str(getattr(args, "model_path", "") or "").strip()
    out_fmt = str(getattr(args, "format", "json")).lower()
    if model_arg:
        target = Path(model_arg).expanduser().resolve(strict=False)
        if not target.exists():
            print(json.dumps({"ok": False, "error": f"Model path not found: {target}"}, indent=2))
            sys.exit(1)
        family_info = _classify_model_path_safe(target)
        try:
            plan = _invoke_auto_tuner_plan(
                target,
                ram_mb=int(getattr(args, "ram_mb", 0) or 0),
                vram_mb=int(getattr(args, "vram_mb", 0) or 0),
                disk_dir=str(getattr(args, "disk_dir", "") or ""),
            )
        except Exception as exc:
            # Graceful fallback via universal inspection when auto_tuner isn't available yet
            try:
                from .core.universal_loader import inspect_model_any_format  # type: ignore[import-not-found]

                info = inspect_model_any_format(str(target))
            except Exception:
                info = inspect_model_file(str(target)) if target.is_file() else {"path": str(target), "is_dir": True}
            err_payload: dict[str, Any] = {
                "ok": False,
                "error": f"UniversalHardwareAutoTuner unavailable: {exc}",
                "model_info": info,
            }
            if family_info is not None:
                err_payload["model_family"] = family_info
                err_payload["family"] = family_info.get("family")
                err_payload["subfeatures"] = family_info.get("subfeatures", [])
                err_payload["recommended_route"] = family_info.get("recommended_route")
                err_payload["dtype_routing"] = family_info.get("dtype_summary", {})
            print(json.dumps(err_payload, indent=2))
            sys.exit(1)

        payload: dict[str, Any] = {"ok": True, "model_path": str(target), **plan}
        if family_info is not None:
            payload["model_family"] = family_info
            payload["family"] = family_info.get("family")
            payload["subfeatures"] = family_info.get("subfeatures", [])
            payload["recommended_route"] = family_info.get("recommended_route")
            payload["dtype_routing"] = family_info.get("dtype_summary", {})
        if out_fmt == "table":
            dt_info = payload.get("dtype_routing") if isinstance(payload.get("dtype_routing"), dict) else {}
            dt_seen = ", ".join(str(x) for x in dt_info.get("direct_native_dtypes") or dt_info.get("dtypes_seen") or []) or "--"
            subf = ", ".join(str(x) for x in (payload.get("subfeatures") or [])) or "--"
            rows = [
                ("Model Path", str(target)),
                ("Format", str(payload.get("format", "--"))),
                ("Model Family", str(payload.get("family", "--"))),
                ("Subfeatures", subf),
                ("Recommended Route", str(payload.get("recommended_route", "--"))),
                ("Native DType Route", dt_seen),
                ("Total Bytes", str(payload.get("total_model_bytes", "--"))),
                ("Use Streaming", str(payload.get("use_streaming", "--"))),
                ("KV Mode", str(payload.get("kv_mode", "--"))),
                ("VRAM Layers", str(payload.get("vram_layers", "--"))),
                ("RAM Layers", str(payload.get("ram_layers", "--"))),
                ("Disk Layers", str(payload.get("disk_layers", "--"))),
                ("Staging Bytes", str(payload.get("staging_bytes", "--"))),
                ("MoE Demand-Paged", f"{payload.get('moe_demand_paged', False)} ({payload.get('moe_expert_cache_mb', 0.0)} MiB)"),
                ("Ring Slots", str(payload.get("recommended_ring_slots", "--"))),
                ("Head Tile Rows", str(payload.get("recommended_head_tile_rows", "--"))),
                ("Est Peak RAM MiB", str(payload.get("estimated_peak_ram_mb", "--"))),
                ("Est Peak VRAM MiB", str(payload.get("estimated_peak_vram_mb", "--"))),
                ("Strategy", str(payload.get("strategy_summary", "--"))),
            ]
            w_k = max(len(k) for k, _ in rows)
            sep = "-" * (w_k + 46)
            lines = [f"{VERSION_LABEL} Universal Auto-Tuner Plan", sep]
            for k, v in rows:
                lines.append(f"{k:<{w_k}} | {v}")
            print("\n".join(lines))
        else:
            print(json.dumps(payload, indent=2))
        return

    prof = DeviceProfile.resolve(args.profile)
    hw = HardwareProfile(
        tier_id=prof.name,
        vram_gib=float(prof.vram_gb),
        ram_gib=float(prof.ram_gb),
        ram_bw_gb_s=float(prof.ram_bw_gbs),
        flash_bw_gb_s=float(prof.flash_bw_gbs),
    )
    model = ModelProfile(
        total_params_b=float(args.params_b),
        active_params_b=float(args.active_b) if args.active_b > 0 else None,
        bpw=float(args.bpw),
        is_moe=bool(args.moe),
    )
    planner = OmniPlanner(hardware=hw)
    plan = planner.plan(model, hardware=hw, nodes=int(args.nodes), link=str(args.link))
    plan["mobile_layout"] = MobileSparseEngine.plan_mobile_layout(
        model_params=int(float(args.params_b) * 1e9),
        profile=prof,
        activation_sparsity=float(args.sparsity),
    )
    print(json.dumps(plan, indent=2))


def _cmd_pack(args: argparse.Namespace) -> None:
    out_path = Path(args.output)
    rng = np.random.default_rng(0)
    if args.input and Path(args.input).suffix.lower() == ".safetensors":
        from safetensors import safe_open  # type: ignore[import-not-found]

        tensors = []
        with safe_open(args.input, framework="numpy") as f:
            for k in f.keys():
                arr = np.ascontiguousarray(f.get_tensor(k), dtype=np.float32)
                if arr.ndim == 2 and (arr.shape[1] % 32) == 0 and args.qtype == "q4_0":
                    qm = QuantMatrix.from_f32(arr, qtype=NEXUS_QTYPE_Q4_0)
                    tensors.append((k, (arr.shape[1], arr.shape[0]), GGMLType.Q4_0, qm.data))
                else:
                    tensors.append((k, tuple(reversed(arr.shape)), GGMLType.F32, arr.tobytes()))
        write_gguf_v3(out_path, {"general.architecture": "generic", "general.name": out_path.stem}, tensors)
        print(json.dumps({"ok": True, "output": str(out_path), "tensor_count": len(tensors)}, indent=2))
        return

    w = rng.standard_normal((128, 128)).astype(np.float32) * 0.02
    qm = QuantMatrix.from_f32(w, qtype=NEXUS_QTYPE_Q4_0)
    write_gguf_v3(
        out_path,
        {"general.architecture": "generic", "general.name": out_path.stem, "nexus.mode": int(NEXUS_MODE_X12)},
        [("blk.0.attn_q.weight", (128, 128), GGMLType.Q4_0, qm.data)],
    )
    print(json.dumps({"ok": True, "output": str(out_path), "tensor_count": 1}, indent=2))


def _parse_model_spec_flag(raw: str, *, default_precision: str, default_kv: str, default_quality: str, default_dc: Any, default_ram_pages: int) -> dict[str, Any]:
    """Parse `--models id=path[:modality][:precision]` flag safely (handles Windows drive letters)."""
    if "=" not in raw:
        raise ValueError(f"Expected --models entry 'id=path[:modality][:precision]', got {raw!r}")
    model_id, rest = raw.split("=", 1)
    model_id = model_id.strip()
    if not model_id:
        raise ValueError(f"Empty model id in --models entry {raw!r}")
    modality = "llm"
    precision = default_precision
    # Preserve Windows drive letter prefix like C:\...
    prefix = ""
    body = rest
    if len(rest) >= 2 and rest[1] == ":" and rest[0].isalpha():
        prefix = rest[:2]
        body = rest[2:]
    parts = body.split(":")
    source = prefix + parts[0]
    if len(parts) >= 2 and parts[1].strip():
        modality = parts[1].strip().lower()
    if len(parts) >= 3 and parts[2].strip():
        precision = parts[2].strip().lower()
    est_ram = 0
    try:
        p = Path(source)
        if p.is_file():
            est_ram = int(p.stat().st_size)
    except OSError:
        pass
    return {
        "id": model_id,
        "source": source,
        "modality": modality,
        "precision": precision,
        "kv_mode": default_kv,
        "quality": default_quality,
        "est_ram_bytes": est_ram,
        "disk_context": default_dc,
        "ram_pages": default_ram_pages,
    }


def _is_native_streaming_target(model_path: str | Path) -> bool:
    """Return True if path is any natively supported or bridgeable model checkpoint."""
    p = Path(model_path).expanduser().resolve(strict=False)
    low_name = p.name.lower()
    if p.is_file():
        if low_name.endswith(".safetensors.index.json") or low_name == "pytorch_model.bin.index.json":
            return True
        return p.suffix.lower() in (".gguf", ".safetensors", ".pt", ".pth", ".bin", ".onnx", ".npz")
    if p.is_dir():
        if (p / "config.json").is_file() or (p / "pytorch_model.bin.index.json").is_file():
            return True
        for pattern in ("*.safetensors", "*.safetensors.index.json", "*.gguf", "*.pt", "*.pth", "*.bin", "*.onnx", "*.npz"):
            if any(p.glob(pattern)):
                return True
    return False


def _build_server_app(args: argparse.Namespace) -> Any:
    """Build the FastAPI application shared by `_cmd_serve` and `_cmd_studio`."""
    from .api.server import ModelSpec, NexusModelPool, create_app  # type: ignore[import-not-found]

    api_key = args.api_key if args.api_key is not None else os.environ.get("NEXUS_API_KEY", "")
    disk_ctx: Any = None
    if args.disk_context:
        disk_ctx = True if args.disk_context == "auto" else args.disk_context
    raw_specs: list[ModelSpec] = []
    if args.pool_config:
        cfg = json.loads(Path(args.pool_config).read_text(encoding="utf-8"))
        items = cfg.get("models", cfg) if isinstance(cfg, dict) else cfg
        for entry in items:
            if isinstance(entry, dict):
                entry.setdefault("precision", str(args.precision))
                entry.setdefault("kv_mode", str(args.kv_mode))
                entry.setdefault("quality", str(args.quality))
                if disk_ctx is not None:
                    entry.setdefault("disk_context", disk_ctx)
                if args.ram_pages:
                    entry.setdefault("ram_pages", int(args.ram_pages))
                raw_specs.append(ModelSpec(**entry))
    for m_raw in (args.models or []):
        d = _parse_model_spec_flag(
            m_raw,
            default_precision=str(args.precision),
            default_kv=str(args.kv_mode),
            default_quality=str(args.quality),
            default_dc=disk_ctx,
            default_ram_pages=int(args.ram_pages or 0),
        )
        raw_specs.append(ModelSpec(**d))

    pool: NexusModelPool | None = None
    backend: Any = None
    model_name = "nexus-universal"
    if raw_specs:
        max_ram_mb = float(args.max_ram_mb) if args.max_ram_mb > 0 else float(os.environ.get("NEXUS_RAM_MB", "0") or 0)
        max_vram_mb = float(args.max_vram_mb) if args.max_vram_mb > 0 else float(os.environ.get("NEXUS_VRAM_MB", "0") or 0)
        preload_set = set()
        if args.preload:
            preload_set = {s.strip() for s in str(args.preload).split(",") if s.strip()}
            if "all" in preload_set:
                for sp in raw_specs:
                    sp.lazy_load = False
            else:
                for sp in raw_specs:
                    if sp.id in preload_set:
                        sp.lazy_load = False
        pool = NexusModelPool(
            raw_specs,
            max_ram_bytes=int(max(0.0, max_ram_mb) * 1024 * 1024),
            max_vram_bytes=int(max(0.0, max_vram_mb) * 1024 * 1024),
            max_loaded=int(args.max_loaded or 0),
            default_model=raw_specs[0].id,
            eviction_policy=str(args.eviction_policy),
        )
        model_name = raw_specs[0].id
    elif args.model:
        gpu_flag = str(getattr(args, "gpu", "auto") or "auto").lower()
        ram_mb_arg = int(getattr(args, "ram_mb", 0) or 0)
        vram_mb_arg = int(getattr(args, "vram_mb", 0) or 0)
        stream_vram_mb_arg = int(getattr(args, "stream_vram_mb", 0) or 0)
        kv_disk_str = str(disk_ctx) if isinstance(disk_ctx, str) else None
        if _is_native_streaming_target(args.model):
            try:
                from .core.native_backend import NativeStreamingBackend  # type: ignore[import-not-found]

                use_gpu_arg: Any = (
                    True if gpu_flag == "on" else (False if gpu_flag == "off" else "auto")
                )
                kv_str = str(args.kv_mode).lower()
                kv_mode_int_map = {
                    "fp32": 0,
                    "fp32_exact": 0,
                    "nxq4_parseval": 1,
                    "fwht_q4": 1,
                    "nxq2_e8_parseval": 2,
                    "disk_paged": 3,
                }
                kv_mode_int = (
                    kv_mode_int_map[kv_str]
                    if kv_str in kv_mode_int_map
                    else (3 if kv_disk_str else 0)
                )
                max_ctx_arg = int(getattr(args, "max_context", 0) or 0)
                eff_max_seq = max_ctx_arg if max_ctx_arg > 0 else int(getattr(args, "max_seq_len", 4096) or 4096)
                slots_dir_arg = str(getattr(args, "slots_dir", "") or "").strip()
                backend_kw: dict[str, Any] = {
                    "ram_budget_mb": ram_mb_arg,
                    "vram_budget_mb": vram_mb_arg,
                    "stream_vram_cap_mb": (stream_vram_mb_arg if stream_vram_mb_arg > 0 else 256),
                    "use_gpu": use_gpu_arg,
                    "max_seq_len": eff_max_seq,
                    "prefill_chunk_size": int(os.environ.get("NEXUS_PREFILL_CHUNK_SIZE", "512") or "512"),
                    "snapshot_dir": (slots_dir_arg or None),
                    "kv_mode": kv_mode_int,
                    "kv_disk_dir": (slots_dir_arg or kv_disk_str),
                }
                draft_model_arg = (
                    str(getattr(args, "draft_gguf", "") or "").strip()
                    or str(getattr(args, "draft_model", "") or "").strip()
                    or None
                )
                try:
                    nb_params = inspect.signature(NativeStreamingBackend.__init__).parameters
                    has_vkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in nb_params.values())
                    optional_pairs = {
                        "draft_model_path": draft_model_arg,
                        "engram_path": str(getattr(args, "engram", "") or "").strip() or None,
                        "mmproj_path": str(getattr(args, "mmproj", "") or "").strip() or None,
                        "vision_mode": str(getattr(args, "vision_mode", "cpu") or "cpu"),
                        "expert_profile_path": str(getattr(args, "expert_profile", "") or "").strip() or None,
                        "mla_kv_mode": str(getattr(args, "mla_kv_mode", "auto") or "auto"),
                        "reasoning_loop_recovery": str(getattr(args, "reasoning_loop_recovery", "recover") or "recover"),
                    }
                    for k_opt, v_opt in optional_pairs.items():
                        if v_opt is not None and (k_opt in nb_params or has_vkw):
                            backend_kw[k_opt] = v_opt
                except (TypeError, ValueError):
                    if draft_model_arg is not None:
                        backend_kw["draft_model_path"] = draft_model_arg
                backend = NativeStreamingBackend(args.model, **backend_kw)
                model_name = str(getattr(backend, "model_name", "") or Path(args.model).name)
            except Exception as exc:
                sys.stderr.write(
                    f"[{VERSION_LABEL}] NativeStreamingBackend unavailable/unsupported ({exc}); "
                    "falling back to NexusEngine.from_path\n"
                )
                backend = None
        if backend is None:
            backend = NexusEngine.from_path(
                args.model,
                precision=str(args.precision),
                kv_mode=str(args.kv_mode),
                quality=str(args.quality),
                disk_context=disk_ctx,
                ram_pages=int(args.ram_pages or 0),
            )
            model_name = backend.model_name

    @asynccontextmanager
    async def _lifespan(_app: Any):
        if pool is not None:
            for sp in pool.specs():
                if not sp.lazy_load:
                    try:
                        await pool.load_model(sp.id)
                    except Exception:
                        pass
        try:
            yield
        finally:
            if pool is not None:
                await pool.close()
            elif backend is not None and hasattr(backend, "close"):
                backend.close()
                _app.state.backend = None

    return create_app(
        backend=backend,
        model_name=model_name,
        api_key=api_key,
        pool=pool,
        lifespan=_lifespan,
    )


def _cmd_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn  # type: ignore[import-not-found]

        app = _build_server_app(args)
        uvicorn.run(app, host=args.host, port=int(args.port))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"API server unavailable: {exc}"}, indent=2))
        sys.exit(1)


def _cmd_studio(args: argparse.Namespace) -> None:
    try:
        import threading
        import webbrowser

        import uvicorn  # type: ignore[import-not-found]

        app = _build_server_app(args)
        if getattr(args, "preset", None):
            from .ui.resources import apply_resource_preset

            apply_resource_preset(
                preset=str(args.preset),
                dry_run=False,
                apply_os_limits=False,
                app_state=app.state,
            )
        if getattr(args, "open_browser", False):
            target_host = "localhost" if args.host in ("0.0.0.0", "::", "") else args.host
            url = f"http://{target_host}:{int(args.port)}/ui"
            timer = threading.Timer(0.8, lambda: webbrowser.open(url))
            timer.daemon = True
            timer.start()
        uvicorn.run(app, host=args.host, port=int(args.port))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"Studio server unavailable: {exc}"}, indent=2))
        sys.exit(1)


def _cmd_quant_compare(args: argparse.Namespace) -> None:
    from .ui.quant_lab import run_quant_comparison

    formats = None
    if args.formats:
        formats = [tok.strip() for tok in str(args.formats).split(",") if tok.strip()]
    try:
        result = run_quant_comparison(
            rows=int(args.rows),
            cols=int(args.cols),
            seed=int(args.seed),
            outlier_frac=float(args.outlier_frac),
            outlier_scale=float(args.outlier_scale),
            gemm_iters=int(args.iters),
            formats=formats,
        )
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        sys.exit(1)

    if str(args.format) == "table":
        hdr = (
            f"{'Format':28s} | {'SQNR(dB)':>8s} | {'dQ4_0':>7s} | {'Cosine':>8s} | "
            f"{'MaxErr':>8s} | {'BPW':>6s} | {'Total ms':>8s} | {'Kernel':>6s}"
        )
        sep = "-" * len(hdr)
        lines = [
            f"{VERSION_LABEL} Quant Compare ({result['rows']}x{result['cols']}, "
            f"outliers={result['injected_outliers']}, scale={result['outlier_scale']}, isa={result['isa']})",
            sep,
            hdr,
            sep,
        ]
        for row in result["formats"]:
            kern = "native" if row["native_accel"] else "numpy"
            lines.append(
                f"{row['label']:28s} | {row['sqnr_db']:8.2f} | {row['delta_sqnr_vs_q4_0_db']:+7.2f} | "
                f"{row['cosine']:8.5f} | {row['max_abs_error']:8.5f} | {row['bpw']:6.3f} | "
                f"{row['total_ms']:8.2f} | {kern:>6s}"
            )
        print("\n".join(lines))
    else:
        print(json.dumps(result, indent=2))


def _cmd_refutation(args: argparse.Namespace) -> None:
    from .ui.refutation import run_refutation_suite

    proofs = None
    if getattr(args, "proofs", ""):
        proofs = [tok.strip() for tok in str(args.proofs).split(",") if tok.strip()]
    try:
        result = run_refutation_suite(seed=int(args.seed), quick=not bool(args.full), proofs=proofs)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        sys.exit(1)
    if str(args.format) == "table":
        verdict = "ALL PASSED" if result["all_passed"] else "FAILED"
        hdr = f"{'Proof':24s} | {'Status':>6s} | {'Time ms':>8s} | {'Headline'}"
        sep = "-" * (len(hdr) + 46)
        lines = [
            f"{VERSION_LABEL} Refutation Suite (seed={result['seed']}, quick={result['quick']}, proofs={len(result['proofs'])}, total={result['total_ms']:.1f}ms) -> {verdict}",
            sep,
            hdr,
            sep,
        ]
        for key, p in result["proofs"].items():
            st = "PASS" if p.get("passed") else "FAIL"
            ms = float(p.get("elapsed_ms", 0.0))
            if key == "e8_vs_panter_dite":
                hl = f"E8={p['nxq2_e8_db']:.2f}dB vs LM={p['lloyd_max_db']:.2f}dB ({p['delta_vs_lloyd_max_db']:+.2f}), H={p['nxq2_h_db']:.2f}dB"
            elif key == "parseval_nxq_kv":
                hl = (
                    f"bw={p['bandwidth_reduction_x']:.2f}x, cos={p['attn_cosine']:.5f}, "
                    f"err={p['parseval_inner_product_max_err']:.2e}"
                )
                if "nxq2_e8_bw_reduction_x" in p:
                    hl += (
                        f", e8={p['nxq2_e8_bw_reduction_x']:.2f}x/{p.get('nxq2_e8_attn_cosine', 0.0):.5f}"
                        f" vs h={p.get('nxq2_h_attn_cosine', 0.0):.5f}"
                    )
                if "disk_ctx_causal_cosine" in p:
                    hl += (
                        f", disk_cos={p['disk_ctx_causal_cosine']:.4f}"
                        f"(hits={p.get('disk_ctx_native_attn_hits', 0)})"
                    )
            elif key == "fused_nxq_speedup":
                hl = (
                    f"4H={p['speedup_x']:.2f}x(sp={p['fused_sparse_ms']:.3f}/{p['fused_ms']:.3f}ms)"
                )
                if "nxq2_e8_speedup_x" in p:
                    hl += (
                        f", E8={p['nxq2_e8_speedup_x']:.2f}x"
                        f"(sp={p['nxq2_e8_fused_sparse_ms']:.3f}/{p['nxq2_e8_fused_ms']:.3f}ms)"
                    )
                hl += f", err={p['max_abs_err']:.2e}, sparse={p['sparse_active_ratio'] * 100.0:.1f}%"
            elif key == "tree_spec_kl0":
                ssm = p.get("ring_slot_ssm") or {}
                hl = (
                    f"KL={p['kl_divergence']:.1f}, match={p['exact_match_rate']:.3f}, "
                    f"shadow={p.get('shadow_speedup_x', 0.0):.2f}x, "
                    f"acc={p.get('acceptance_rate', 0.0) * 100.0:.1f}%, "
                    f"ring_rc={ssm.get('ring_mode_rc', '--')}/{ssm.get('commit_us', 0.0):.1f}us"
                )
            elif key == "supercluster_fwht_e8":
                modes = p["modes"]
                e8m = modes["fwht_e8"]
                hl = f"e8={e8m['wire_ratio']:.2f}x/{e8m['cosine']:.4f}({p.get('fwht_e8_speedup_x', 0.0):.1f}x)"
                if "fwht_e8_delta" in modes:
                    e8dm = modes["fwht_e8_delta"]
                    hl += f", e8d={e8dm['wire_ratio']:.2f}x/{e8dm['cosine']:.4f}({p.get('fwht_e8_delta_speedup_x', 0.0):.1f}x)"
                hl += f", mac_rej={p['tamper_rejected']}"
            elif key == "nxar_q_lossless_quant":
                fmts = p.get("formats") or {}
                parts = [f"{fn}={fv['ratio']:.3f}x/f{fv['bit_flips']}" for fn, fv in fmts.items()]
                parts.append(f"noise_rc={p.get('noise_encode_rc', -1)}")
                hl = ", ".join(parts)
            elif key == "hybrid_engine_sub1ms":
                hl = (
                    f"fwd={p['hybrid_forward_ms']:.2f}ms, "
                    f"HC={p['hc_native_ms']:.3f}ms({p['hc_speedup_x']:.1f}x), "
                    f"DN={p['deltanet_native_ms']:.3f}ms({p['deltanet_speedup_x']:.1f}x), "
                    f"MoE={p['moe_native_ms']:.3f}ms({p['moe_speedup_x']:.1f}x)"
                )
            elif key == "multimodal_simd_accel":
                ks = p.get("kernels") or {}
                hl = f"geomean={p.get('geomean_speedup_x', 0.0):.2f}x (" + ", ".join(
                    f"{k.split('_')[0]}={v['speedup_x']:.1f}x" for k, v in ks.items()
                ) + ")"
            elif key == "sovereign_native_runtime":
                hl = (
                    f"{p.get('speedup_x', 0.0):.2f}x ({p.get('native_ms', 0.0):.2f} vs "
                    f"{p.get('python_ms', 0.0):.2f}ms), err={p.get('max_abs_err', 0.0):.2e}, "
                    f"hyb={p.get('hybrid_max_abs_err', 0.0):.2e}, tok={p.get('tokenizer_roundtrip_ok')}, "
                    f"KL={p.get('kl_divergence', 0.0):.1f}, legacy_abs={p.get('legacy_wrapper_absent')}"
                )
            elif key == "gpu_resident_zero_pcie":
                hl = (
                    f"mode={p.get('mode', '--')}, match={p.get('exact_match_rate', 0.0):.3f}, "
                    f"spill={p.get('max_spill', -1)}, vram_after={p.get('vram_after_mb', -1)}MB"
                )
                if p.get("speedup_x") is not None:
                    hl += f", {p.get('speedup_x', 0.0):.2f}x"
            elif key == "universal_hybrid_q5k_iq2s_3dmoe_ple":
                hl = (
                    f"HC_sk={p.get('hc_sinkhorn_err', 0.0):.1e}, "
                    f"MoE_det={p.get('moe_det_err', 0.0):.1e}, "
                    f"PLE={p.get('ple_ram_bytes', -1)}/{p.get('ple_ram_budget_bytes', -1)}B, "
                    f"VL={p.get('vl_tokens_before', 0)}->{p.get('vl_tokens_after', 0)} "
                    f"({p.get('vl_vit_speedup_x', 0.0):.2f}x)"
                )
            elif key == "disk_kv_1m_and_zero_oom_gpu_stream":
                hl = (
                    f"mode={p.get('mode', '--')}, dkv_err={p.get('disk_kv_max_abs_diff', 0.0):.1e}, "
                    f"router={p.get('router_before', '--')}->{p.get('router_after', '--')}, "
                    f"spill={p.get('max_spill', -1)}, vram_after={p.get('vram_after_mb', -1)}MB"
                )
            elif key == "oversize_direct_gguf_streaming_wave_kl0":
                hl = (
                    f"io={p.get('io_reduction_x', 0.0):.2f}x, "
                    f"ram={p.get('ram_budget_ratio', 0.0) * 100.0:.1f}%, "
                    f"match={p.get('exact_match_rate', 0.0):.3f}, "
                    f"flips={p.get('bit_flips', -1)}, "
                    f"acc={p.get('draft_accepted', 0)}/{p.get('draft_proposed', 0)}"
                )
            elif key == "demand_paged_3d_moe_and_opencl_part41_zero_oom":
                hl = (
                    f"mode={p.get('mode', '--')}, "
                    f"moe_bw={p.get('moe_bw_reduction_x', 0.0):.2f}x/err={p.get('moe_max_abs_err', 0.0):.1e}, "
                    f"iq4_err={p.get('iq4_nl_lin_max_err', 0.0):.1e}, "
                    f"ffn_err={p.get('ffn_swiglu_max_err', 0.0):.1e}, "
                    f"spill={p.get('gpu_max_spill', -1)}"
                )
            elif key == "omniversal_native_st_gpu_kquants":
                kq = p.get("kquants_results") or {}
                q2s = f"{kq['Q2_K']['sqnr_db']:.2f}dB" if "Q2_K" in kq else "--"
                q3s = f"{kq['Q3_K']['sqnr_db']:.2f}dB" if "Q3_K" in kq else "--"
                hl = (
                    f"mode={p.get('mode', '--')}, "
                    f"st={p.get('st_streamed_layers', 0)}/{p.get('st_num_layers', 0)}, "
                    f"tok={p.get('tokenizer_roundtrip_ok', False)}, "
                    f"Q2_K={q2s}, Q3_K={q3s}, gpu_calls={p.get('gpu_calls', 0)}"
                )
            elif key == "hyperion_coalesced_fused_gpu_and_native_server":
                hl = (
                    f"mode={p.get('mode', '--')}, parts={p.get('kernel_parts_count', 0)}, "
                    f"err={p.get('bridge_max_abs_err', 0.0):.1e}, "
                    f"uma={p.get('uma_routing_ok', False)}, "
                    f"nxss={p.get('snapshot_nxss_ok', False)}, "
                    f"srv={p.get('native_backend_ok', False)}"
                )
            else:
                hl = ""
            lines.append(f"{key:24s} | {st:>6s} | {ms:8.2f} | {hl}")
        print("\n".join(lines))
    else:
        print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        sys.exit(1)


def _resolve_hf_tokenizer_path(model_path: Path) -> Path | None:
    """Locate `tokenizer.json` for a safetensors file or HF model directory."""
    if model_path.is_dir():
        cand = model_path / "tokenizer.json"
        return cand if cand.is_file() else None
    cand = model_path.parent / "tokenizer.json"
    return cand if cand.is_file() else None


def _cmd_run(args: argparse.Namespace) -> None:
    """Standalone native C++20 inference (`nexus run`) across GGUF, safetensors, PT, ONNX, and NPZ."""
    import ctypes
    from . import native_ffi as _ffi
    from .core.format_bridge import resolve_native_model_source

    draft_model_arg = str(getattr(args, "draft_model", "") or "").strip() or None
    source_model_path = Path(args.model_path).expanduser().resolve(strict=False)
    if not source_model_path.exists():
        print(json.dumps({"ok": False, "error": f"Model path not found: {source_model_path}"}, indent=2))
        sys.exit(1)

    try:
        resolved = resolve_native_model_source(source_model_path)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        sys.exit(1)

    model_path = resolved.native_path
    is_safetensors = bool(resolved.native_format == "safetensors")
    if not is_safetensors and not model_path.is_file():
        print(json.dumps({"ok": False, "error": f"Unsupported model path: {source_model_path}"}, indent=2))
        sys.exit(1)

    kv_mode_map = {"fp32": 0, "nxq4_parseval": 1, "nxq2_e8_parseval": 2, "disk_paged": 3}
    kv_mode_req = str(args.kv_mode).lower()
    stream_mode = str(getattr(args, "stream", "auto")).lower()
    gpu_mode = str(getattr(args, "gpu", "auto")).lower()
    ram_mb_cap = max(0, int(getattr(args, "ram_mb", 0) or 0))
    vram_mb_cap = max(0, int(getattr(args, "vram_mb", 0) or 0))
    stream_vram_mb_cap = max(0, int(getattr(args, "stream_vram_mb", 0) or 0))
    kv_disk_dir = str(getattr(args, "kv_disk_dir", "") or "").strip()

    if gpu_mode == "on" and stream_mode == "off":
        print(json.dumps({"ok": False, "error": "--gpu on requires streaming runtime (remove --stream off)"}, indent=2))
        sys.exit(1)

    auto_plan: dict[str, Any] = {}
    if stream_mode == "auto" or kv_mode_req == "auto" or ram_mb_cap > 0 or vram_mb_cap > 0 or gpu_mode != "off":
        try:
            auto_plan = _invoke_auto_tuner_plan(
                model_path,
                ram_mb=ram_mb_cap,
                vram_mb=vram_mb_cap,
                disk_dir=kv_disk_dir,
            )
        except Exception:
            auto_plan = {}

    if is_safetensors:
        use_streaming = bool(stream_mode != "off")
    else:
        use_streaming = bool(
            stream_mode == "on"
            or gpu_mode == "on"
            or (stream_mode == "auto" and bool(auto_plan.get("use_streaming", auto_plan.get("streaming", False))))
        )

    if kv_mode_req == "auto":
        plan_kv = str(auto_plan.get("kv_mode", "") or "").lower()
        if plan_kv == "fp32_exact":
            plan_kv = "fp32"
        kv_mode_str = plan_kv if plan_kv in kv_mode_map else ("disk_paged" if use_streaming else "fp32")
    else:
        kv_mode_str = kv_mode_req
    kv_mode_id = kv_mode_map[kv_mode_str]
    max_seq_len = max(16, int(args.max_seq_len))
    max_new = max(1, int(args.max_tokens))
    prompt = str(args.prompt)
    temperature = float(args.temperature)
    spec_ngram = bool(args.spec_ngram)
    max_draft_len = max(1, min(8, int(args.max_draft_len)))
    enable_guard = not bool(args.no_guard)

    rt_cls = getattr(_ffi, "NativeDenseRuntime", None)
    sr_cls = getattr(_ffi, "NativeStreamingRuntime", None)
    tok_cls = getattr(_ffi, "NativeTokenizer", None)

    class _StreamGpuHooksC(ctypes.Structure):
        _fields_ = [
            ("user_ctx", ctypes.c_void_p),
            ("put_tensor", ctypes.c_void_p),
            ("linear_f32", ctypes.c_void_p),
            ("stream_linear_f32", ctypes.c_void_p),
            ("remove_tensor", ctypes.c_void_p),
            ("vram_budget_bytes", ctypes.c_uint64),
            ("stream_vram_cap_bytes", ctypes.c_uint64),
        ]

    class _StreamGpuHooksV2C(ctypes.Structure):
        _fields_ = [
            ("base", _StreamGpuHooksC),
            ("multi_linear_shared_x_f32", ctypes.c_void_p),
            ("ffn_act_down_f32", ctypes.c_void_p),
            ("argmax_linear_f32", ctypes.c_void_p),
            ("flags", ctypes.c_uint32),
            ("min_gpu_m", ctypes.c_uint32),
            ("put_tensor_zerocopy", ctypes.c_void_p),
        ]

    class _StreamGpuStatsV2C(ctypes.Structure):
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

    def _finish(
        text_out: str,
        gen_ids: list[int],
        prompt_count: int,
        prefill_ms: float,
        decode_ms: float,
        verify_calls: int,
        accepted_draft: int,
        guard_stopped: int,
        backend_label: str,
        extra_stats: dict[str, Any] | None = None,
    ) -> None:
        tok_s = (float(len(gen_ids)) * 1000.0 / decode_ms) if decode_ms > 0.0 else 0.0
        payload = {
            "ok": True,
            "version": __version__,
            "codename": CODENAME,
            "backend": backend_label,
            "model": str(source_model_path),
            "source_format": resolved.source_format,
            "native_format": resolved.native_format,
            "format_from_cache": bool(resolved.from_cache),
            "kv_mode": kv_mode_str,
            "streaming": use_streaming,
            "gpu_mode": gpu_mode,
            "prompt_tokens": int(prompt_count),
            "generated_tokens": int(len(gen_ids)),
            "text": text_out,
            "token_ids": gen_ids,
            "prefill_ms": round(prefill_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "tok_per_s": round(tok_s, 2),
            "verify_calls": int(verify_calls),
            "accepted_draft_tokens": int(accepted_draft),
            "guard_stopped": int(guard_stopped),
            "spec_ngram": spec_ngram,
        }
        if draft_model_arg is not None:
            payload["draft_model"] = draft_model_arg
        if extra_stats:
            payload.update(extra_stats)
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            sys.stdout.write(text_out)
            if not text_out.endswith("\n"):
                sys.stdout.write("\n")
            gpu_note = ""
            if extra_stats and extra_stats.get("gpu_attached"):
                gpu_note = (
                    f" gpu_calls={extra_stats.get('gpu_calls', 0)}"
                    f" cpu_calls={extra_stats.get('cpu_calls', 0)}"
                    f" vram_layers={extra_stats.get('vram_layers', 0)}"
                )
            sys.stderr.write(
                f"[{VERSION_LABEL}] backend={backend_label} kv={kv_mode_str} stream={use_streaming} "
                f"gpu={gpu_mode}{gpu_note} prompt={prompt_count} gen={len(gen_ids)} prefill={prefill_ms:.2f}ms "
                f"decode={decode_ms:.2f}ms ({tok_s:.2f} tok/s) verify={verify_calls} "
                f"accepted={accepted_draft} guard_stopped={guard_stopped}\n"
            )

    def _attach_stream_gpu_hooks(s_lib: ctypes.CDLL, rt_handle: Any) -> tuple[Any, bool, int, dict[str, Any]]:
        if gpu_mode == "off":
            return None, False, 0, {"gpu_attached": False}
        has_v2_core = hasattr(s_lib, "nexus_streaming_runtime_attach_gpu_v2")
        has_v1_core = hasattr(s_lib, "nexus_streaming_runtime_attach_gpu")
        if not has_v2_core and not has_v1_core:
            if gpu_mode == "on":
                raise RuntimeError("Loaded nexus_core lacks nexus_streaming_runtime_attach_gpu[_v2]")
            return None, False, 0, {"gpu_attached": False, "gpu_note": "core_missing_attach_gpu"}
        c_path = cloud_lib_path()
        cloud_cls = getattr(_ffi, "NexusCloudHandle", None)
        if not c_path or cloud_cls is None:
            if gpu_mode == "on":
                raise RuntimeError("nexus_cloud GPU plugin unavailable for --gpu on")
            return None, False, 0, {"gpu_attached": False, "gpu_note": "cloud_unavailable"}
        try:
            c_lib = ctypes.CDLL(str(c_path))
        except OSError as exc:
            if gpu_mode == "on":
                raise RuntimeError(f"Failed to load nexus_cloud: {exc}") from exc
            return None, False, 0, {"gpu_attached": False, "gpu_note": f"cloud_load_failed: {exc}"}
        has_v2_cloud = hasattr(c_lib, "nexus_cloud_fill_stream_gpu_hooks_v2")
        has_v1_cloud = hasattr(c_lib, "nexus_cloud_fill_stream_gpu_hooks")
        if not (has_v2_core and has_v2_cloud) and not (has_v1_core and has_v1_cloud):
            if gpu_mode == "on":
                raise RuntimeError("Loaded nexus_cloud lacks nexus_cloud_fill_stream_gpu_hooks[_v2]")
            return None, False, 0, {"gpu_attached": False, "gpu_note": "cloud_missing_fill_stream_gpu_hooks"}

        ch = None
        try:
            ch = cloud_cls(endpoints="gpu://opencl:0")
            g_cnt = int(ch.get_device_count()) if hasattr(ch, "get_device_count") else 0
            g_info = ch.gpu_info() if (g_cnt > 0 and hasattr(ch, "gpu_info")) else {}
            if g_cnt <= 0 or not bool(g_info.get("available", False)):
                ch.close()
                ch = None
                if gpu_mode == "on":
                    raise RuntimeError("No OpenCL GPU device available for --gpu on")
                return None, False, 0, {"gpu_attached": False, "gpu_note": "no_opencl_gpu"}
            auto_vram_mb = float(auto_plan.get("estimated_peak_vram_mb", 0.0) or 0.0)
            vram_budget_b = (
                vram_mb_cap * 1024 * 1024
                if vram_mb_cap > 0
                else (int(auto_vram_mb * 1024 * 1024) if auto_vram_mb > 0 else 512 * 1024 * 1024)
            )
            stream_vram_b = (
                stream_vram_mb_cap * 1024 * 1024
                if stream_vram_mb_cap > 0
                else min(vram_budget_b, 256 * 1024 * 1024)
            )

            # Prefer v53.0 HYPERION V2 fused hooks (falls back cleanly to v52 V1 hooks).
            if has_v2_core and has_v2_cloud:
                c_fill_v2 = ctypes.CFUNCTYPE(
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(_StreamGpuHooksV2C),
                )(("nexus_cloud_fill_stream_gpu_hooks_v2", c_lib))
                c_att_v2 = ctypes.CFUNCTYPE(
                    ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(_StreamGpuHooksV2C)
                )(("nexus_streaming_runtime_attach_gpu_v2", s_lib))
                hooks_v2 = _StreamGpuHooksV2C()
                if int(c_fill_v2(ch._handle, vram_budget_b, stream_vram_b, ctypes.byref(hooks_v2))) == 1:
                    rc_att_v2 = int(c_att_v2(rt_handle, ctypes.byref(hooks_v2)))
                    if rc_att_v2 == 0:
                        return ch, True, 2, {
                            "gpu_attached": True,
                            "gpu_hooks_version": 2,
                            "gpu_flags": int(hooks_v2.flags),
                            "gpu_min_m": int(hooks_v2.min_gpu_m),
                            "vram_budget_bytes": int(vram_budget_b),
                            "stream_vram_cap_bytes": int(stream_vram_b),
                        }

            if has_v1_core and has_v1_cloud:
                c_fill = ctypes.CFUNCTYPE(
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(_StreamGpuHooksC),
                )(("nexus_cloud_fill_stream_gpu_hooks", c_lib))
                c_att = ctypes.CFUNCTYPE(
                    ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(_StreamGpuHooksC)
                )(("nexus_streaming_runtime_attach_gpu", s_lib))
                hooks = _StreamGpuHooksC()
                if int(c_fill(ch._handle, vram_budget_b, stream_vram_b, ctypes.byref(hooks))) == 1:
                    rc_att = int(c_att(rt_handle, ctypes.byref(hooks)))
                    if rc_att == 0:
                        return ch, True, 1, {
                            "gpu_attached": True,
                            "gpu_hooks_version": 1,
                            "vram_budget_bytes": int(vram_budget_b),
                            "stream_vram_cap_bytes": int(stream_vram_b),
                        }
                    if gpu_mode == "on":
                        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu failed rc={rc_att}")
                    ch.close()
                    return None, False, 0, {"gpu_attached": False, "gpu_note": f"attach_rc={rc_att}"}

            ch.close()
            ch = None
            if gpu_mode == "on":
                raise RuntimeError("nexus_cloud_fill_stream_gpu_hooks[_v2] returned 0")
            return None, False, 0, {"gpu_attached": False, "gpu_note": "fill_hooks_failed"}
        except Exception as exc:
            if ch is not None:
                try:
                    ch.close()
                except Exception:
                    pass
            if gpu_mode == "on":
                raise
            return None, False, 0, {"gpu_attached": False, "gpu_note": str(exc)}

    def _run_python_fallback(reason: str) -> None:
        eng = None
        try:
            eng = NexusEngine.from_path(
                str(model_path),
                kv_mode=("fp32_exact" if kv_mode_str == "fp32" else kv_mode_str),
            )
            tw0 = time.perf_counter()
            if hasattr(eng, "generate"):
                gen_out = eng.generate(prompt, max_new_tokens=max_new, temperature=temperature)
                if isinstance(gen_out, tuple):
                    text_out = str(gen_out[0])
                    gen_ids = [int(t) for t in gen_out[1]] if len(gen_out) > 1 and isinstance(gen_out[1], (list, tuple)) else []
                elif isinstance(gen_out, dict):
                    text_out = str(gen_out.get("text", ""))
                    gen_ids = [int(t) for t in gen_out.get("token_ids", [])]
                else:
                    text_out = str(gen_out)
                    gen_ids = []
            else:
                raise RuntimeError("NexusEngine fallback lacks generate()")
            dec_ms = (time.perf_counter() - tw0) * 1e3
            _finish(
                text_out,
                gen_ids,
                0,
                0.0,
                dec_ms,
                0,
                0,
                0,
                "python_fallback",
                extra_stats={"fallback_reason": reason},
            )
        except Exception as exc:
            print(
                json.dumps(
                    {"ok": False, "error": f"{reason}; Python fallback failed: {exc}"},
                    indent=2,
                )
            )
            sys.exit(1)
        finally:
            if eng is not None and hasattr(eng, "close"):
                try:
                    eng.close()
                except Exception:
                    pass

    # Prefer high-level native_ffi wrappers when available for resident CPU-only GGUF
    if (
        not is_safetensors
        and not use_streaming
        and gpu_mode != "on"
        and bool(getattr(_ffi, "native_available", False))
        and rt_cls is not None
        and tok_cls is not None
        and hasattr(rt_cls, "from_gguf")
        and hasattr(tok_cls, "from_gguf")
    ):
        tok_obj: Any = None
        rt_obj: Any = None
        try:
            tok_obj = tok_cls.from_gguf(str(model_path))
            rt_load_kv = 0 if kv_mode_id == 3 else kv_mode_id
            rt_obj = rt_cls.from_gguf(str(model_path), max_seq_len=max_seq_len, kv_mode=rt_load_kv)
            if kv_mode_id == 3 and hasattr(rt_obj, "attach_disk_kv"):
                rt_obj.attach_disk_kv(kv_disk_dir or str(model_path.parent / "nexus_kv_slab"))
            if hasattr(tok_obj, "encode") and hasattr(tok_obj, "decode") and hasattr(rt_obj, "generate"):
                p_ids = list(tok_obj.encode(prompt, add_bos=True, add_eos=False))
                eos_id = int(getattr(tok_obj, "eos_id", -1))
                out_res = rt_obj.generate(
                    p_ids,
                    max_new_tokens=max_new,
                    temperature=temperature,
                    top_k=int(args.top_k),
                    top_p=float(args.top_p),
                    min_p=float(args.min_p),
                    repetition_penalty=float(args.repetition_penalty),
                    eos_token_id=eos_id,
                    seed=int(args.seed),
                    enable_guard=enable_guard,
                    enable_spec_ngram=spec_ngram,
                    max_draft_len=max_draft_len,
                )
                if isinstance(out_res, tuple) and len(out_res) == 2:
                    gen_ids_raw, st_obj = out_res
                    st = st_obj if isinstance(st_obj, dict) else getattr(st_obj, "__dict__", {})
                elif isinstance(out_res, dict):
                    gen_ids_raw = out_res.get("tokens", out_res.get("token_ids", []))
                    st = out_res.get("stats", out_res)
                else:
                    gen_ids_raw = list(out_res)
                    st = {}
                gen_ids = [int(t) for t in gen_ids_raw]
                text_out = str(tok_obj.decode(gen_ids, skip_special=True))
                _finish(
                    text_out,
                    gen_ids,
                    len(p_ids),
                    float(st.get("prefill_ms", 0.0)),
                    float(st.get("decode_ms", 0.0)),
                    int(st.get("verify_calls", 0)),
                    int(st.get("accepted_draft_tokens", 0)),
                    int(st.get("guard_stopped", 0)),
                    "NativeDenseRuntime",
                )
                return
        except (TypeError, AttributeError):
            pass
        finally:
            if rt_obj is not None and hasattr(rt_obj, "close"):
                rt_obj.close()
            if tok_obj is not None and hasattr(tok_obj, "close"):
                tok_obj.close()

    # Direct C-ABI streaming path for `.safetensors`/HF dirs AND streaming `.gguf`
    if use_streaming:
        if (
            not is_safetensors
            and gpu_mode == "off"
            and bool(getattr(_ffi, "native_available", False))
            and sr_cls is not None
            and tok_cls is not None
            and hasattr(sr_cls, "from_gguf")
            and hasattr(tok_cls, "from_gguf")
        ):
            tok_obj = None
            sr_obj = None
            try:
                tok_obj = tok_cls.from_gguf(str(model_path))
                ram_b = (
                    ram_mb_cap * 1024 * 1024
                    if ram_mb_cap > 0
                    else int(float(auto_plan.get("estimated_peak_ram_mb", 0.0) or 0.0) * 1024 * 1024)
                )
                sr_obj = sr_cls.from_gguf(
                    str(model_path),
                    max_seq_len=max_seq_len,
                    ram_budget_bytes=ram_b,
                    kv_mode=kv_mode_id,
                    kv_disk_dir=kv_disk_dir or None,
                    enable_ngram_draft=spec_ngram,
                )
                p_ids = list(tok_obj.encode(prompt, add_bos=True, add_eos=False))
                eos_id = int(getattr(tok_obj, "eos_id", -1))
                tw0 = time.perf_counter()
                out_res = sr_obj.generate_wave(
                    p_ids,
                    max_new_tokens=max_new,
                    max_draft_len=(max_draft_len if spec_ngram else 0),
                    temperature=temperature,
                    eos_token_id=eos_id,
                    seed=int(args.seed),
                    enable_guard=enable_guard,
                )
                dec_ms = (time.perf_counter() - tw0) * 1e3
                if isinstance(out_res, tuple) and len(out_res) == 2:
                    gen_ids_raw, st_obj = out_res
                    st = st_obj if isinstance(st_obj, dict) else getattr(st_obj, "__dict__", {})
                elif isinstance(out_res, dict):
                    gen_ids_raw = out_res.get("tokens", out_res.get("token_ids", []))
                    st = out_res.get("stats", out_res)
                else:
                    gen_ids_raw = list(out_res)
                    st = sr_obj.stats() if hasattr(sr_obj, "stats") else {}
                gen_ids = [int(t) for t in gen_ids_raw]
                text_out = str(tok_obj.decode(gen_ids, skip_special=True))
                _finish(
                    text_out,
                    gen_ids,
                    len(p_ids),
                    0.0,
                    dec_ms,
                    int(st.get("verify_waves", 0)),
                    int(st.get("draft_accepted", 0)),
                    0,
                    "NativeStreamingRuntime",
                    extra_stats={
                        "ram_bytes_peak": int(st.get("ram_bytes_peak", 0)),
                        "disk_bytes_read": int(st.get("disk_bytes_read", 0)),
                        "streamed_layers": int(st.get("streamed_layers", 0)),
                    },
                )
                return
            except (TypeError, AttributeError):
                pass
            finally:
                if sr_obj is not None and hasattr(sr_obj, "close"):
                    sr_obj.close()
                if tok_obj is not None and hasattr(tok_obj, "close"):
                    tok_obj.close()

        core_path_s = core_lib_path()
        if not core_path_s:
            _run_python_fallback("Native nexus_core library unavailable for streaming")
            return

        class _StreamCfgC(ctypes.Structure):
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

        class _StreamStatsC(ctypes.Structure):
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

        class _StreamGenParamsC(ctypes.Structure):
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

        try:
            s_lib = ctypes.CDLL(str(core_path_s))
        except OSError as exc:
            _run_python_fallback(f"Failed to load nexus_core: {exc}")
            return

        open_sym = "nexus_streaming_runtime_open_safetensors" if is_safetensors else "nexus_streaming_runtime_open_gguf"
        tok_sym = "nexus_tokenizer_load_hf_json" if is_safetensors else "nexus_tokenizer_load_gguf"
        s_req = (
            tok_sym,
            "nexus_tokenizer_destroy",
            "nexus_tokenizer_special_ids",
            "nexus_tokenizer_encode",
            "nexus_tokenizer_decode",
            open_sym,
            "nexus_streaming_runtime_destroy",
            "nexus_streaming_runtime_generate_wave",
            "nexus_streaming_runtime_get_stats",
        )
        if any(not hasattr(s_lib, sym) for sym in s_req):
            _run_python_fallback(f"Loaded nexus_core lacks required streaming runtime symbols ({open_sym}/{tok_sym})")
            return

        cs_tok_load = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p)((tok_sym, s_lib))
        cs_tok_free = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(("nexus_tokenizer_destroy", s_lib))
        cs_tok_sp = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        )(("nexus_tokenizer_special_ids", s_lib))
        cs_tok_enc = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
        )(("nexus_tokenizer_encode", s_lib))
        cs_tok_dec = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p,
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
        )(("nexus_tokenizer_decode", s_lib))
        cs_sr_open = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(_StreamCfgC)
        )((open_sym, s_lib))
        cs_sr_free = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(("nexus_streaming_runtime_destroy", s_lib))
        cs_sr_wave = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_StreamGenParamsC),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
        )(("nexus_streaming_runtime_generate_wave", s_lib))
        cs_sr_stats = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(_StreamStatsC)
        )(("nexus_streaming_runtime_get_stats", s_lib))
        cs_sr_attach_gpu = (
            ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(_StreamGpuHooksC))(
                ("nexus_streaming_runtime_attach_gpu", s_lib)
            )
            if hasattr(s_lib, "nexus_streaming_runtime_attach_gpu")
            else None
        )
        cs_sr_attach_gpu_v2 = (
            ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(_StreamGpuHooksV2C))(
                ("nexus_streaming_runtime_attach_gpu_v2", s_lib)
            )
            if hasattr(s_lib, "nexus_streaming_runtime_attach_gpu_v2")
            else None
        )
        cs_sr_gpu_stats = (
            ctypes.CFUNCTYPE(
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            )(("nexus_streaming_runtime_get_gpu_stats", s_lib))
            if hasattr(s_lib, "nexus_streaming_runtime_get_gpu_stats")
            else None
        )
        cs_sr_gpu_stats_v2 = (
            ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(_StreamGpuStatsV2C))(
                ("nexus_streaming_runtime_get_gpu_stats_v2", s_lib)
            )
            if hasattr(s_lib, "nexus_streaming_runtime_get_gpu_stats_v2")
            else None
        )
        cs_sr_prefill_chunk = (
            ctypes.CFUNCTYPE(
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_void_p,
            )(("nexus_streaming_runtime_prefill_chunk_f32", s_lib))
            if hasattr(s_lib, "nexus_streaming_runtime_prefill_chunk_f32")
            else None
        )
        cs_sr_fwd_last = (
            ctypes.CFUNCTYPE(
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            )(("nexus_streaming_runtime_forward_last_f32", s_lib))
            if hasattr(s_lib, "nexus_streaming_runtime_forward_last_f32")
            else None
        )
        cs_sr_fwd = (
            ctypes.CFUNCTYPE(
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_void_p,
            )(("nexus_streaming_runtime_forward_f32", s_lib))
            if hasattr(s_lib, "nexus_streaming_runtime_forward_f32")
            else None
        )

        s_path_b = str(model_path).encode("utf-8")
        if is_safetensors:
            tok_path = (
                resolved.tokenizer_path
                or _resolve_hf_tokenizer_path(model_path)
                or _resolve_hf_tokenizer_path(source_model_path)
            )
            if tok_path is None:
                _run_python_fallback(f"tokenizer.json not found near {source_model_path}")
                return
            s_tok_b = str(tok_path).encode("utf-8")
        else:
            s_tok_b = s_path_b
        s_tok_h = cs_tok_load(s_tok_b)
        if not s_tok_h:
            if is_safetensors:
                _run_python_fallback(f"{tok_sym} failed for {s_tok_b.decode('utf-8', errors='replace')}")
                return
            print(json.dumps({"ok": False, "error": f"{tok_sym} failed for {model_path}"}, indent=2))
            sys.exit(1)
        s_rt_h = None
        s_cloud_h = None
        s_gpu_attached = False
        s_gpu_hooks_ver = 0
        try:
            bos_id, eos_id, unk_id, pad_id = (
                ctypes.c_int32(-1), ctypes.c_int32(-1), ctypes.c_int32(-1), ctypes.c_int32(-1)
            )
            cs_tok_sp(s_tok_h, ctypes.byref(bos_id), ctypes.byref(eos_id), ctypes.byref(unk_id), ctypes.byref(pad_id))
            ram_budget_b = (
                ram_mb_cap * 1024 * 1024
                if ram_mb_cap > 0
                else int(float(auto_plan.get("estimated_peak_ram_mb", 0.0) or 0.0) * 1024 * 1024)
            )
            kv_codec = 1 if kv_mode_id == 1 else (2 if kv_mode_id == 2 else 0)
            s_cfg = _StreamCfgC(
                max_seq_len=max_seq_len,
                ring_slots=max(2, min(4, int(auto_plan.get("recommended_ring_slots", 2) or 2))),
                kv_mode=(3 if kv_mode_id == 3 else kv_mode_id),
                kv_codec_mode=kv_codec,
                ram_budget_bytes=ram_budget_b,
                kv_ram_cache_bytes=0,
                kv_disk_dir_utf8=(kv_disk_dir.encode("utf-8") if kv_disk_dir else None),
                pinned_hot_layers=0,
                head_tile_rows=max(0, int(auto_plan.get("recommended_head_tile_rows", 0) or 0)),
                enable_ngram_draft=(1 if spec_ngram else 0),
                reserved=0,
            )
            s_rt_h = cs_sr_open(s_path_b, ctypes.byref(s_cfg))
            if not s_rt_h:
                print(json.dumps({"ok": False, "error": f"{open_sym} failed for {model_path}"}, indent=2))
                sys.exit(1)

            try:
                s_cloud_h, s_gpu_attached, s_gpu_hooks_ver, gpu_meta = _attach_stream_gpu_hooks(s_lib, s_rt_h)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                sys.exit(1)

            s_prompt_b = prompt.encode("utf-8")
            s_need_p = ctypes.c_uint32(0)
            if int(cs_tok_enc(s_tok_h, s_prompt_b, len(s_prompt_b), 1 if bos_id.value >= 0 else 0, 0, None, 0, ctypes.byref(s_need_p))) != 0 or s_need_p.value == 0:
                print(json.dumps({"ok": False, "error": "Prompt encoding failed"}, indent=2))
                sys.exit(1)
            s_p_buf = (ctypes.c_int32 * int(s_need_p.value))()
            s_got_p = ctypes.c_uint32(0)
            if int(cs_tok_enc(s_tok_h, s_prompt_b, len(s_prompt_b), 1 if bos_id.value >= 0 else 0, 0, s_p_buf, s_need_p.value, ctypes.byref(s_got_p))) != 0:
                print(json.dumps({"ok": False, "error": "Prompt encoding failed"}, indent=2))
                sys.exit(1)

            s_stats_init = _StreamStatsC()
            cs_sr_stats(s_rt_h, ctypes.byref(s_stats_init))
            s_vocab = int(s_stats_init.vocab_size)
            s_prefill_ms = 0.0
            s_dec_ms = 0.0
            s_guard_stopped = 0
            gen_ids: list[int] = []
            used_v2_prefill = False

            if (
                not spec_ngram
                and temperature == 0.0
                and int(args.top_k) == 0
                and max_new >= 1
                and int(s_got_p.value) > 0
                and s_vocab > 0
                and (cs_sr_prefill_chunk is not None or cs_sr_fwd_last is not None)
            ):
                used_v2_prefill = True
                logits_buf = np.empty(s_vocab, dtype=np.float32)
                p_len = int(s_got_p.value)
                chunk_sz = 512
                tp0 = time.perf_counter()
                if cs_sr_prefill_chunk is not None:
                    pos = 0
                    while pos < p_len:
                        take = min(chunk_sz, p_len - pos)
                        is_last = (pos + take) >= p_len
                        c_arr = (ctypes.c_int32 * take)(*(int(s_p_buf[pos + j]) for j in range(take)))
                        out_ptr = logits_buf.ctypes.data if is_last else None
                        rc_pf = int(cs_sr_prefill_chunk(s_rt_h, c_arr, take, pos, 1, out_ptr))
                        if rc_pf != 0:
                            print(json.dumps({"ok": False, "error": f"nexus_streaming_runtime_prefill_chunk_f32 failed rc={rc_pf}"}, indent=2))
                            sys.exit(1)
                        pos += take
                else:
                    rc_pf = int(cs_sr_fwd_last(s_rt_h, s_p_buf, p_len, 0, logits_buf.ctypes.data))
                    if rc_pf != 0:
                        print(json.dumps({"ok": False, "error": f"nexus_streaming_runtime_forward_last_f32 failed rc={rc_pf}"}, indent=2))
                        sys.exit(1)
                s_prefill_ms = (time.perf_counter() - tp0) * 1e3

                guard_obj = None
                if enable_guard:
                    try:
                        from .guard import DegenerationGuard

                        guard_obj = DegenerationGuard(recovery="stop")
                    except Exception:
                        guard_obj = None
                rep_pen = float(args.repetition_penalty)
                seen_toks: set[int] = {int(s_p_buf[i]) for i in range(p_len)}
                cur_pos = p_len
                one_buf = (ctypes.c_int32 * 1)()
                td0 = time.perf_counter()
                for step_i in range(max_new):
                    if rep_pen != 1.0 and seen_toks:
                        scores = logits_buf.copy()
                        for tid in seen_toks:
                            if 0 <= tid < s_vocab:
                                scores[tid] = scores[tid] / rep_pen if scores[tid] > 0.0 else scores[tid] * rep_pen
                        nxt = int(np.argmax(scores))
                    else:
                        nxt = int(np.argmax(logits_buf))
                    if eos_id.value >= 0 and nxt == int(eos_id.value):
                        break
                    gen_ids.append(nxt)
                    seen_toks.add(nxt)
                    if guard_obj is not None:
                        v = guard_obj.observe(nxt, "")
                        if v is not None and not getattr(v, "ok", True):
                            s_guard_stopped = 1
                            break
                    if step_i + 1 >= max_new or cur_pos >= max_seq_len:
                        break
                    one_buf[0] = nxt
                    if cs_sr_fwd_last is not None:
                        rc_dk = int(cs_sr_fwd_last(s_rt_h, one_buf, 1, cur_pos, logits_buf.ctypes.data))
                    elif cs_sr_fwd is not None:
                        rc_dk = int(cs_sr_fwd(s_rt_h, one_buf, 1, 1, logits_buf.ctypes.data))
                    else:
                        break
                    if rc_dk != 0:
                        print(json.dumps({"ok": False, "error": f"Streaming decode step failed rc={rc_dk}"}, indent=2))
                        sys.exit(1)
                    cur_pos += 1
                s_dec_ms = (time.perf_counter() - td0) * 1e3
                s_out_buf = (ctypes.c_int32 * max(1, len(gen_ids)))(*gen_ids) if gen_ids else (ctypes.c_int32 * 1)()
                n_emit = len(gen_ids)
            else:
                s_params = _StreamGenParamsC(
                    max_new_tokens=max_new,
                    temperature=temperature,
                    top_k=max(0, int(args.top_k)),
                    top_p=float(args.top_p),
                    min_p=float(args.min_p),
                    repetition_penalty=float(args.repetition_penalty),
                    eos_token_id=int(eos_id.value),
                    seed=int(args.seed) & 0xFFFFFFFFFFFFFFFF,
                    enable_guard=1 if enable_guard else 0,
                    enable_spec_ngram=1 if spec_ngram else 0,
                    max_draft_len=max_draft_len,
                )
                s_out_buf = (ctypes.c_int32 * max_new)()
                s_n_gen = ctypes.c_uint32(0)
                ts0 = time.perf_counter()
                rc_w = int(cs_sr_wave(
                    s_rt_h, s_p_buf, s_got_p.value, max_new, ctypes.byref(s_params),
                    (max_draft_len if spec_ngram else 0), s_out_buf, ctypes.byref(s_n_gen),
                ))
                s_dec_ms = (time.perf_counter() - ts0) * 1e3
                if rc_w != 0:
                    print(json.dumps({"ok": False, "error": f"nexus_streaming_runtime_generate_wave failed rc={rc_w}"}, indent=2))
                    sys.exit(1)
                n_emit = int(s_n_gen.value)
                gen_ids = [int(s_out_buf[i]) for i in range(n_emit)]

            s_stats = _StreamStatsC()
            cs_sr_stats(s_rt_h, ctypes.byref(s_stats))
            extra_s: dict[str, Any] = {
                "ram_budget_bytes": int(s_stats.ram_budget_bytes),
                "ram_bytes_peak": int(s_stats.ram_bytes_peak),
                "disk_bytes_read": int(s_stats.disk_bytes_read),
                "streamed_layers": int(s_stats.streamed_layers),
                "pinned_layers": int(s_stats.pinned_layers),
                "prefetch_hits": int(s_stats.prefetch_hits),
                "used_v2_prefill_chunk": used_v2_prefill,
                **gpu_meta,
            }
            if s_gpu_attached and cs_sr_gpu_stats_v2 is not None:
                gs2 = _StreamGpuStatsV2C()
                if int(cs_sr_gpu_stats_v2(s_rt_h, ctypes.byref(gs2))) == 0:
                    extra_s.update({
                        "vram_layers": int(gs2.vram_layers),
                        "vram_bytes_used": int(gs2.vram_bytes_used),
                        "gpu_calls": int(gs2.gpu_calls),
                        "cpu_calls": int(gs2.cpu_calls),
                        "fused_gpu_calls": int(gs2.fused_gpu_calls),
                        "fused_projections_saved": int(gs2.fused_projections_saved),
                        "ram_reclaimed_bytes": int(gs2.ram_reclaimed_bytes),
                        "ple_cached_bytes": int(gs2.ple_cached_bytes),
                        "promoted_layers": int(gs2.promoted_layers),
                        "gpu_argmax_calls": int(gs2.gpu_argmax_calls),
                        "zero_copy_bytes": int(gs2.zero_copy_bytes),
                        "uma_cpu_routed_calls": int(gs2.uma_cpu_routed_calls),
                        "moe_hot_cache_hits": int(gs2.moe_hot_cache_hits),
                        "moe_prefetch_calls": int(gs2.moe_prefetch_calls),
                    })
            elif s_gpu_attached and cs_sr_gpu_stats is not None:
                vl = ctypes.c_uint64(0)
                vb = ctypes.c_uint64(0)
                gc = ctypes.c_uint64(0)
                cc = ctypes.c_uint64(0)
                if int(cs_sr_gpu_stats(s_rt_h, ctypes.byref(vl), ctypes.byref(vb), ctypes.byref(gc), ctypes.byref(cc))) == 0:
                    extra_s["vram_layers"] = int(vl.value)
                    extra_s["vram_bytes_used"] = int(vb.value)
                    extra_s["gpu_calls"] = int(gc.value)
                    extra_s["cpu_calls"] = int(cc.value)
            text_out = ""
            if n_emit > 0:
                need_txt = ctypes.c_uint32(0)
                cs_tok_dec(s_tok_h, s_out_buf, n_emit, 1, None, 0, ctypes.byref(need_txt))
                if need_txt.value > 0:
                    txt_buf = ctypes.create_string_buffer(int(need_txt.value) + 1)
                    got_txt = ctypes.c_uint32(0)
                    if int(cs_tok_dec(s_tok_h, s_out_buf, n_emit, 1, txt_buf, need_txt.value, ctypes.byref(got_txt))) == 0:
                        text_out = txt_buf.raw[: int(got_txt.value)].decode("utf-8", errors="replace")
            _finish(
                text_out,
                gen_ids,
                int(s_got_p.value),
                s_prefill_ms,
                s_dec_ms,
                int(s_stats.verify_waves),
                int(s_stats.draft_accepted),
                s_guard_stopped,
                ("nexus_streaming_safetensors_c_abi" if is_safetensors else "nexus_streaming_c_abi"),
                extra_stats=extra_s,
            )
            return
        finally:
            if s_rt_h and s_gpu_attached:
                try:
                    if s_gpu_hooks_ver == 2 and cs_sr_attach_gpu_v2 is not None:
                        cs_sr_attach_gpu_v2(s_rt_h, None)
                    elif cs_sr_attach_gpu is not None:
                        cs_sr_attach_gpu(s_rt_h, None)
                except Exception:
                    pass
            if s_rt_h:
                cs_sr_free(s_rt_h)
            if s_cloud_h is not None:
                try:
                    s_cloud_h.close()
                except Exception:
                    pass
            cs_tok_free(s_tok_h)

    if is_safetensors:
        _run_python_fallback("Streaming disabled (--stream off) for safetensors checkpoint")
        return

    # Direct C-ABI fallback via nexus_core shared library
    core_path = core_lib_path()
    if not core_path:
        print(json.dumps({"ok": False, "error": "Native nexus_core library unavailable"}, indent=2))
        sys.exit(1)

    class _GenParamsC(ctypes.Structure):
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

    class _GenStatsC(ctypes.Structure):
        _fields_ = [
            ("prompt_tokens", ctypes.c_uint32),
            ("generated_tokens", ctypes.c_uint32),
            ("verify_calls", ctypes.c_uint32),
            ("accepted_draft_tokens", ctypes.c_uint32),
            ("guard_stopped", ctypes.c_uint32),
            ("prefill_ms", ctypes.c_double),
            ("decode_ms", ctypes.c_double),
        ]

    try:
        lib = ctypes.CDLL(str(core_path))
    except OSError as exc:
        print(json.dumps({"ok": False, "error": f"Failed to load nexus_core: {exc}"}, indent=2))
        sys.exit(1)

    req_syms = (
        "nexus_tokenizer_load_gguf",
        "nexus_tokenizer_destroy",
        "nexus_tokenizer_special_ids",
        "nexus_tokenizer_encode",
        "nexus_tokenizer_decode",
        "nexus_runtime_load_gguf",
        "nexus_runtime_destroy",
        "nexus_runtime_generate_tokens",
    )
    if any(not hasattr(lib, s) for s in req_syms):
        print(json.dumps({"ok": False, "error": "Loaded nexus_core lacks v49 runtime/tokenizer symbols"}, indent=2))
        sys.exit(1)

    c_tok_load = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p)(("nexus_tokenizer_load_gguf", lib))
    c_tok_free = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(("nexus_tokenizer_destroy", lib))
    c_tok_sp = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    )(("nexus_tokenizer_special_ids", lib))
    c_tok_enc = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    )(("nexus_tokenizer_encode", lib))
    c_tok_dec = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    )(("nexus_tokenizer_decode", lib))
    c_rt_load = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32)(
        ("nexus_runtime_load_gguf", lib)
    )
    c_rt_free = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(("nexus_runtime_destroy", lib))
    c_rt_gen = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(_GenParamsC),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(_GenStatsC),
    )(("nexus_runtime_generate_tokens", lib))

    path_b = str(model_path).encode("utf-8")
    tok_h = c_tok_load(path_b)
    if not tok_h:
        print(json.dumps({"ok": False, "error": f"nexus_tokenizer_load_gguf failed for {model_path}"}, indent=2))
        sys.exit(1)
    rt_h = None
    try:
        bos_id, eos_id, unk_id, pad_id = (
            ctypes.c_int32(-1),
            ctypes.c_int32(-1),
            ctypes.c_int32(-1),
            ctypes.c_int32(-1),
        )
        c_tok_sp(tok_h, ctypes.byref(bos_id), ctypes.byref(eos_id), ctypes.byref(unk_id), ctypes.byref(pad_id))
        rt_load_kv = 0 if kv_mode_id == 3 else kv_mode_id
        rt_h = c_rt_load(path_b, max_seq_len, rt_load_kv)
        if not rt_h:
            print(json.dumps({"ok": False, "error": f"nexus_runtime_load_gguf failed for {model_path}"}, indent=2))
            sys.exit(1)
        if kv_mode_id == 3:
            if not hasattr(lib, "nexus_runtime_attach_disk_kv"):
                print(json.dumps({"ok": False, "error": "Loaded nexus_core lacks nexus_runtime_attach_disk_kv"}, indent=2))
                sys.exit(1)
            c_attach = ctypes.CFUNCTYPE(
                ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64
            )(("nexus_runtime_attach_disk_kv", lib))
            slab_dir = kv_disk_dir or str(model_path.parent / "nexus_kv_slab")
            rc_att = int(c_attach(rt_h, slab_dir.encode("utf-8"), 64, 0, 0))
            if rc_att != 0:
                print(json.dumps({"ok": False, "error": f"nexus_runtime_attach_disk_kv failed rc={rc_att}"}, indent=2))
                sys.exit(1)

        prompt_b = prompt.encode("utf-8")
        need_p = ctypes.c_uint32(0)
        rc_enc_sz = int(c_tok_enc(tok_h, prompt_b, len(prompt_b), 1 if bos_id.value >= 0 else 0, 0, None, 0, ctypes.byref(need_p)))
        if rc_enc_sz != 0 or need_p.value == 0:
            print(json.dumps({"ok": False, "error": f"Prompt encoding failed (rc={rc_enc_sz}, len={need_p.value})"}, indent=2))
            sys.exit(1)
        p_buf = (ctypes.c_int32 * int(need_p.value))()
        got_p = ctypes.c_uint32(0)
        if int(c_tok_enc(tok_h, prompt_b, len(prompt_b), 1 if bos_id.value >= 0 else 0, 0, p_buf, need_p.value, ctypes.byref(got_p))) != 0:
            print(json.dumps({"ok": False, "error": "Prompt encoding failed"}, indent=2))
            sys.exit(1)

        params = _GenParamsC(
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=max(0, int(args.top_k)),
            top_p=float(args.top_p),
            min_p=float(args.min_p),
            repetition_penalty=float(args.repetition_penalty),
            eos_token_id=int(eos_id.value),
            seed=int(args.seed) & 0xFFFFFFFFFFFFFFFF,
            enable_guard=1 if enable_guard else 0,
            enable_spec_ngram=1 if spec_ngram else 0,
            max_draft_len=max_draft_len,
        )
        out_buf = (ctypes.c_int32 * max_new)()
        stats = _GenStatsC()
        n_gen = int(c_rt_gen(rt_h, p_buf, got_p.value, ctypes.byref(params), out_buf, max_new, ctypes.byref(stats)))
        if n_gen < 0:
            print(json.dumps({"ok": False, "error": f"nexus_runtime_generate_tokens failed rc={n_gen}"}, indent=2))
            sys.exit(1)

        gen_ids = [int(out_buf[i]) for i in range(n_gen)]
        text_out = ""
        if n_gen > 0:
            need_txt = ctypes.c_uint32(0)
            c_tok_dec(tok_h, out_buf, n_gen, 1, None, 0, ctypes.byref(need_txt))
            if need_txt.value > 0:
                txt_buf = ctypes.create_string_buffer(int(need_txt.value) + 1)
                got_txt = ctypes.c_uint32(0)
                if int(c_tok_dec(tok_h, out_buf, n_gen, 1, txt_buf, need_txt.value, ctypes.byref(got_txt))) == 0:
                    text_out = txt_buf.raw[: int(got_txt.value)].decode("utf-8", errors="replace")

        _finish(
            text_out,
            gen_ids,
            int(stats.prompt_tokens or got_p.value),
            float(stats.prefill_ms),
            float(stats.decode_ms),
            int(stats.verify_calls),
            int(stats.accepted_draft_tokens),
            int(stats.guard_stopped),
            "nexus_core_c_abi",
        )
    finally:
        if rt_h:
            c_rt_free(rt_h)
        c_tok_free(tok_h)


def _cmd_embed(args: argparse.Namespace) -> None:
    """Compute embeddings using NativeStreamingBackend.embed() (no fake fallback)."""
    as_json = bool(getattr(args, "as_json", False))
    target = Path(args.model_path).expanduser().resolve(strict=False)
    pooling = str(getattr(args, "pooling", "mean") or "mean").strip().lower()
    normalize = not bool(getattr(args, "no_normalize", False))
    text = str(getattr(args, "text", ""))

    def _fail(msg: str) -> None:
        if as_json:
            print(json.dumps({"ok": False, "error": msg, "model": str(target)}, indent=2))
        else:
            sys.stderr.write(f"[{VERSION_LABEL}] embed error: {msg}\n")
        sys.exit(1)

    if not target.exists():
        _fail(f"Model path not found: {target}")

    be: Any = None
    try:
        from .core.native_backend import NativeStreamingBackend  # type: ignore[import-not-found]

        be = NativeStreamingBackend(str(target))
        embed_fn = getattr(be, "embed", None)
        if not callable(embed_fn):
            _fail("NativeStreamingBackend does not expose embed() in this build.")
        kw: dict[str, Any] = {}
        try:
            ep = inspect.signature(embed_fn).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ep.values())
            if has_var_kw or "pooling" in ep:
                kw["pooling"] = pooling
            if has_var_kw or "normalize" in ep:
                kw["normalize"] = normalize
        except (TypeError, ValueError):
            kw = {"pooling": pooling, "normalize": normalize}
        raw = embed_fn([text], **kw)
        if inspect.isawaitable(raw):
            import asyncio

            raw = asyncio.run(raw)
        if isinstance(raw, dict) and "embeddings" in raw:
            raw = raw["embeddings"]
        if hasattr(raw, "tolist") and callable(raw.tolist):
            raw = raw.tolist()
        vec = raw[0] if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple)) else raw
        vec_list = [float(x) for x in vec]
    except SystemExit:
        raise
    except Exception as exc:
        _fail(f"Native embedding backend unavailable: {exc}")
        return
    finally:
        if be is not None and callable(getattr(be, "close", None)):
            try:
                be.close()
            except Exception:
                pass

    if as_json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "version": __version__,
                    "codename": CODENAME,
                    "model": str(target),
                    "pooling": pooling,
                    "normalize": normalize,
                    "dim": len(vec_list),
                    "embedding": vec_list,
                },
                indent=2,
            )
        )
    else:
        preview = ", ".join(f"{x:.6f}" for x in vec_list[:8])
        suffix = ", ..." if len(vec_list) > 8 else ""
        print(f"dim={len(vec_list)} pooling={pooling} normalize={normalize} [{preview}{suffix}]")


def _add_server_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--model", default="", help="Optional .gguf or .safetensors model path")
    p.add_argument("--models", action="append", default=[], help="Repeatable id=path[:modality][:precision]")
    p.add_argument("--pool-config", default="", help="Optional JSON pool configuration path")
    p.add_argument("--max-ram-mb", type=float, default=0.0)
    p.add_argument("--max-vram-mb", type=float, default=0.0)
    p.add_argument("--max-loaded", type=int, default=0)
    p.add_argument("--eviction-policy", default="lru", choices=["lru"])
    p.add_argument("--preload", default="", help="Comma-separated model IDs or 'all' to preload")
    p.add_argument("--api-key", default=None, help="Bearer token (defaults to NEXUS_API_KEY env)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps", "rocm", "opencl"])
    p.add_argument("--quality", default="auto", choices=["auto", "lossless", "certified", "balanced", "fast"])
    p.add_argument("--disk-context", default="", help="Optional disk_context vault dir or 'auto'")
    p.add_argument("--ram-pages", type=int, default=0)
    p.add_argument("--precision", default="auto")
    p.add_argument("--kv-mode", default="fwht_q4")
    p.add_argument("--gpu", default="auto", choices=["auto", "on", "off"], help="OpenCL GPU offload mode for native streaming backend")
    p.add_argument("--ram-mb", type=int, default=0, help="Host RAM budget cap in MiB (0 means auto)")
    p.add_argument("--vram-mb", type=int, default=0, help="Device VRAM budget cap in MiB (0 means auto)")
    p.add_argument("--stream-vram-mb", type=int, default=0, help="Per-tensor streaming VRAM scratch cap in MiB (0 means auto)")
    p.add_argument("--draft-model", default="", help="Optional paired draft model path for SpeculativePairRunner")
    _add_frontier_args(p)


def _cmd_worker(extra_argv: list[str]) -> None:
    try:
        from .cloud.worker import main as worker_main  # type: ignore[import-not-found]

        # Strip leading "worker" token if caller passed it verbatim.
        stripped = list(extra_argv)
        if stripped and stripped[0] == "worker":
            stripped = stripped[1:]

        sig = inspect.signature(worker_main)
        if len(sig.parameters) >= 1:
            worker_main(stripped)
        else:
            prev_argv = sys.argv
            try:
                sys.argv = [prev_argv[0], *stripped]
                worker_main()
            finally:
                sys.argv = prev_argv
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"Cloud worker unavailable: {exc}"}, indent=2))
        sys.exit(1)


def _cmd_cloud_demo() -> None:
    try:
        from .cloud.coordinator import NexusCloudCoordinator  # type: ignore[import-not-found]

        coord = NexusCloudCoordinator()
        print(json.dumps({"ok": True, "coordinator": str(type(coord).__name__)}, indent=2))
    except Exception as exc:
        layout = MobileSparseEngine.plan_mobile_layout(model_params=7_000_000_000, profile="auto")
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "local_plan_fallback",
                    "note": str(exc),
                    "layout": layout,
                },
                indent=2,
            )
        )


def _cmd_nexter_audit(args: argparse.Namespace) -> None:
    symbols = (
        "NexterControlPlane",
        "NxarVault",
        "EntropyGate",
        "QualityBudget",
        "NodeIdentity",
        "CapabilityToken",
        "MeshStateCRDT",
        "NexterVector",
        "NexterBlockDescriptor",
        "NexusRuntime",
    )
    status: dict[str, Any] = {
        "version": __version__,
        "codename": CODENAME,
        "native_available": native_available,
        "isa": isa_name(),
        "nexter_package_present": False,
        "exports": {},
    }
    try:
        from . import nexter as nexter_mod  # type: ignore[import-not-found]

        status["nexter_package_present"] = True
        for sym in symbols:
            status["exports"][sym] = hasattr(nexter_mod, sym)
        if hasattr(nexter_mod, "NexterControlPlane"):
            cp = nexter_mod.NexterControlPlane()
            if hasattr(cp, "audit"):
                status["control_plane_audit"] = cp.audit()
    except Exception as exc:
        status["nexter_note"] = f"Optional nexus.nexter package unavailable: {exc}"
        for sym in symbols:
            status["exports"][sym] = False

    if args.path:
        status["model_audit"] = inspect_model_file(args.path)
    print(json.dumps(status, indent=2))


def _cmd_disk_context(extra_argv: list[str]) -> None:
    try:
        from disk_context.cli import main as disk_context_main  # type: ignore[import-not-found]

        stripped = list(extra_argv)
        if stripped and stripped[0] == "disk-context":
            stripped = stripped[1:]

        sig = inspect.signature(disk_context_main)
        if len(sig.parameters) >= 1:
            disk_context_main(stripped)
        else:
            prev_argv = sys.argv
            try:
                sys.argv = [prev_argv[0], *stripped]
                disk_context_main()
            finally:
                sys.argv = prev_argv
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"disk-context CLI unavailable: {exc}"}, indent=2))
        sys.exit(1)


def _cmd_certify(args: argparse.Namespace) -> None:
    import importlib

    fidelity_cls: Any = None
    verify_fn: Any = None
    last_err: Exception | None = None
    for mod_path in (".fidelity", ".core.fidelity", ".guard"):
        try:
            mod = importlib.import_module(mod_path, package=__package__)
        except Exception as exc:
            last_err = exc
            continue
        if fidelity_cls is None:
            fidelity_cls = getattr(mod, "FidelityCertificate", None)
        if verify_fn is None:
            verify_fn = getattr(mod, "verify_runtime_bijection", None)
        if fidelity_cls is not None and verify_fn is not None:
            break

    if fidelity_cls is None or verify_fn is None:
        print(
            json.dumps(
                {
                    "ok": False,
                    "quality": str(args.quality),
                    "error": f"Certification module unavailable: {last_err or 'missing exports'}",
                },
                indent=2,
            )
        )
        sys.exit(1)

    try:
        bit_flips = int(verify_fn())
        source_dtype = ""
        if getattr(args, "model", ""):
            try:
                finfo = inspect_model_file(args.model)
                bd = finfo.get("dtype_breakdown") or finfo.get("quant_breakdown") or {}
                if isinstance(bd, dict):
                    keys = {str(k).upper() for k in bd.keys()}
                    if "F32" in keys or "FLOAT32" in keys:
                        source_dtype = "float32"
                    elif "BF16" in keys or "BFLOAT16" in keys:
                        source_dtype = "bfloat16"
                    elif "F16" in keys or "FLOAT16" in keys:
                        source_dtype = "float16"
            except Exception:
                source_dtype = ""
        exact_prec = (
            "lossless_bf16"
            if "bfloat16" in source_dtype
            else ("fp16" if "float16" in source_dtype else ("fp32" if "float32" in source_dtype else "bf16_x12"))
        )
        exact_kv = "bf16_exact" if "bfloat16" in source_dtype else ("fp32_exact" if source_dtype else "bf16_exact")
        quality_profiles: dict[str, dict[str, Any]] = {
            "lossless": {
                "weight_precision": exact_prec,
                "kv_mode": exact_kv,
                "kv_eps_mass": 0.0,
                "sparse_tau": 0.0,
            },
            "certified": {
                "weight_precision": exact_prec,
                "kv_mode": exact_kv,
                "kv_eps_mass": 1e-4,
                "sparse_tau": 0.0,
            },
            "balanced": {
                "weight_precision": "bf16_x12",
                "kv_mode": "fwht_q4",
                "kv_eps_mass": 1e-3,
                "sparse_tau": 0.0,
            },
            "fast": {
                "weight_precision": "q4_0",
                "kv_mode": "fwht_q4",
                "kv_eps_mass": 5e-3,
                "sparse_tau": 0.8,
            },
        }
        profile = quality_profiles[str(args.quality)]
        cert_fn = fidelity_cls.certify
        sig = inspect.signature(cert_fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        cert_kwargs: dict[str, Any] = dict(profile)
        cert_kwargs["bit_flips"] = bit_flips
        if source_dtype:
            cert_kwargs["source_dtype"] = source_dtype
        if not has_var_kw:
            cert_kwargs = {k: v for k, v in cert_kwargs.items() if k in sig.parameters}
        cert = cert_fn(**cert_kwargs)
        payload = cert.to_dict() if hasattr(cert, "to_dict") else dict(cert)
        print(json.dumps(payload, indent=2))
        if bit_flips != 0:
            sys.exit(1)
    except Exception as exc:
        print(json.dumps({"ok": False, "quality": str(args.quality), "error": str(exc)}, indent=2))
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "worker":
        _cmd_worker(raw_argv[1:])
        return
    if raw_argv and raw_argv[0] == "disk-context":
        _cmd_disk_context(raw_argv[1:])
        return

    ap = argparse.ArgumentParser(prog="nexus", description=f"{VERSION_LABEL} CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show native library, ISA, and device info")

    p_bp = sub.add_parser("bus-probe", help="Probe host RAM, disk, and optional GPU bandwidth")
    p_bp.add_argument("--probe-dir", default="", help="Optional directory for sequential disk probe")
    p_bp.add_argument("--gpu", action="store_true", help="Also probe OpenCL GPU VRAM/PCIe bandwidth")

    p_ap = sub.add_parser("auto-profile", help="Compute SupernovaAutoProfile / FrontierAutoProfile for any model format")
    p_ap.add_argument("model", help="Path to local model file or directory")
    p_ap.add_argument("--ram-mb", type=int, default=0, help="Override host RAM budget in MiB (0 = auto)")
    p_ap.add_argument("--vram-mb", type=int, default=0, help="Override device VRAM budget in MiB (0 = auto)")
    p_ap.add_argument("--ctx", type=int, default=4096, help="Target context window tokens")
    _add_frontier_args(p_ap)
    p_ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_fp = sub.add_parser("frontier-profile", help="Compute NEXUS v59.0 FRONTIER launch profile (1M-ctx MLA KV, Engram, vision)")
    p_fp.add_argument("model", help="Path to local model file or directory")
    p_fp.add_argument("--ram-mb", type=int, default=0, help="Override host RAM budget in MiB (0 = auto)")
    p_fp.add_argument("--vram-mb", type=int, default=0, help="Override device VRAM budget in MiB (0 = auto)")
    p_fp.add_argument("--ctx", type=int, default=1048576, help="Target context window tokens")
    _add_frontier_args(p_fp)
    p_fp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_abp = sub.add_parser("absolute-profile", help="Compute NEXUS v60.0 ABSOLUTE launch profile (multi-backend GPU, adaptive MTP, Q8_K, MXFP4, batching)")
    p_abp.add_argument("model", help="Path to local model file or directory")
    p_abp.add_argument("--ram-mb", type=int, default=0, help="Override host RAM budget in MiB (0 = auto)")
    p_abp.add_argument("--vram-mb", type=int, default=0, help="Override device VRAM budget in MiB (0 = auto)")
    p_abp.add_argument("--ctx", type=int, default=300000, help="Target context window tokens")
    _add_frontier_args(p_abp)
    p_abp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_omp = sub.add_parser("omnipotence-profile", help="Compute NEXUS v61.0 OMNIPOTENCE launch profile (V8, Quest/ShadowKV, EAGLE, I2_S/NVFP4/FP8, step_batch)")
    p_omp.add_argument("model", help="Path to local model file or directory")
    p_omp.add_argument("--ram-mb", type=int, default=0, help="Override host RAM budget in MiB (0 = auto)")
    p_omp.add_argument("--vram-mb", type=int, default=0, help="Override device VRAM budget in MiB (0 = auto)")
    p_omp.add_argument("--ctx", type=int, default=300000, help="Target context window tokens")
    _add_frontier_args(p_omp)
    p_omp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_sov = sub.add_parser("sovereignty-profile", help="Compute NEXUS v62.0 SOVEREIGNTY launch profile (hybrid B=1..32, JSON/GBNF, ShmRing PD, prefill v4)")
    p_sov.add_argument("model", help="Path to local model file or directory")
    p_sov.add_argument("--ram-mb", type=int, default=0, help="Override host RAM budget in MiB (0 = auto)")
    p_sov.add_argument("--vram-mb", type=int, default=0, help="Override device VRAM budget in MiB (0 = auto)")
    p_sov.add_argument("--ctx", type=int, default=300000, help="Target context window tokens")
    _add_frontier_args(p_sov)
    p_sov.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_ln = sub.add_parser("launch", help="Auto-configure NEXUS v62.0 environment and summarize or serve")
    p_ln.add_argument("model", help="Path to local model file or directory")
    p_ln.add_argument("--auto", action="store_true", default=True, help="Apply FrontierAutoProfile recommended env vars")
    p_ln.add_argument("--kv", default="", choices=["", "fp32", "q8", "k8v4", "stream"], help="Override KV mode")
    p_ln.add_argument("--mtp-k", type=int, default=None, help="Override MTP chain max draft length K")
    p_ln.add_argument("--ram-mb", type=int, default=0, help="Override host RAM budget in MiB (0 = auto)")
    p_ln.add_argument("--vram-mb", type=int, default=0, help="Override device VRAM budget in MiB (0 = auto)")
    p_ln.add_argument("--ctx", type=int, default=4096, help="Target context window tokens")
    p_ln.add_argument("--host", default="127.0.0.1", help="API server bind host (used with --serve)")
    p_ln.add_argument("--port", type=int, default=8080, help="API server bind port (used with --serve)")
    p_ln.add_argument("--serve", action="store_true", help="Launch HTTP API server after applying auto-profile")
    _add_frontier_args(p_ln)
    p_ln.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary when not serving")

    p_ins = sub.add_parser("inspect", help="Inspect model checkpoint without full RAM load")
    p_ins.add_argument("path")

    p_run = sub.add_parser("run", help="Run standalone native C++20 inference on GGUF, safetensors, or HF dir")
    p_run.add_argument("model_path", help="Path to local .gguf, .safetensors file, or HF model directory")
    p_run.add_argument("--prompt", default="", help="Prompt text")
    p_run.add_argument("--max-tokens", type=int, default=64)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--top-k", type=int, default=0)
    p_run.add_argument("--top-p", type=float, default=1.0)
    p_run.add_argument("--min-p", type=float, default=0.0)
    p_run.add_argument("--repetition-penalty", type=float, default=1.0)
    p_run.add_argument("--max-seq-len", type=int, default=2048)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--spec-ngram", action="store_true", help="Enable exact KL=0 inline N-gram speculative decode")
    p_run.add_argument("--draft-model", default="", help="Optional paired draft model path for SpeculativePairRunner")
    p_run.add_argument("--max-draft-len", type=int, default=4)
    p_run.add_argument("--no-guard", action="store_true", help="Disable DegenerationGuard")
    p_run.add_argument(
        "--kv-mode",
        default="auto",
        choices=["auto", "fp32", "disk_paged", "nxq4_parseval", "nxq2_e8_parseval"],
        help="KV cache mode for standalone native runtime",
    )
    p_run.add_argument(
        "--stream",
        default="auto",
        choices=["auto", "on", "off"],
        help="Enable oversize direct GGUF/safetensors layer streaming (auto uses UniversalHardwareAutoTuner)",
    )
    p_run.add_argument(
        "--gpu",
        default="auto",
        choices=["off", "auto", "on"],
        help="Attach OpenCL GPU offload hooks for streaming runtime (off|auto|on)",
    )
    p_run.add_argument("--ram-mb", type=int, default=0, help="Strict host RAM budget cap in MiB (0 means auto)")
    p_run.add_argument("--vram-mb", type=int, default=0, help="Strict device VRAM budget cap in MiB (0 means auto)")
    p_run.add_argument(
        "--stream-vram-mb",
        type=int,
        default=0,
        help="Per-tensor streaming VRAM scratch cap in MiB (0 means auto)",
    )
    p_run.add_argument(
        "--kv-disk-dir",
        default="",
        help="Optional directory for cross-platform disk-paged KV slab files",
    )
    _add_frontier_args(p_run)
    p_run.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output with stats")

    p_em = sub.add_parser("embed", help="Compute embeddings via NativeStreamingBackend")
    p_em.add_argument("model_path", help="Path to local model file or directory")
    p_em.add_argument("--text", required=True, help="Input text to embed")
    p_em.add_argument("--pooling", default="mean", choices=["mean", "last", "cls"], help="Pooling mode")
    p_em.add_argument("--no-normalize", action="store_true", help="Disable L2 normalization")
    p_em.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_b = sub.add_parser("bench", help="Run micro-benchmarks")
    p_b.add_argument("--rows", type=int, default=256)
    p_b.add_argument("--cols", type=int, default=256)
    p_b.add_argument("--iters", type=int, default=10)

    p_pl = sub.add_parser("plan", help="Auto-plan multi-format VRAM/RAM/disk tiering via UniversalHardwareAutoTuner")
    p_pl.add_argument("model_path", nargs="?", default="", help="Path to model file or directory (gguf, safetensors, HF dir, onnx, pt, nxls, nxar)")
    p_pl.add_argument("--ram-mb", type=int, default=0, help="Override host RAM budget in MiB (0 means auto)")
    p_pl.add_argument("--vram-mb", type=int, default=0, help="Override device VRAM budget in MiB (0 means auto)")
    p_pl.add_argument("--disk-dir", default="", help="Optional directory for disk-paged KV and streaming slabs")
    p_pl.add_argument("--format", default="json", choices=["table", "json"], help="Output format")
    p_pl.add_argument("--params-b", type=float, default=7.0)
    p_pl.add_argument("--active-b", type=float, default=0.0)
    p_pl.add_argument("--bpw", type=float, default=12.0)
    p_pl.add_argument("--moe", action="store_true")
    p_pl.add_argument("--nodes", type=int, default=1)
    p_pl.add_argument("--link", default="10G_ETH")
    p_pl.add_argument("--profile", default="auto")
    p_pl.add_argument("--sparsity", type=float, default=0.80)

    p_pk = sub.add_parser("pack", help="Pack model weights into GGUF v3")
    p_pk.add_argument("--input", default="")
    p_pk.add_argument("--output", required=True)
    p_pk.add_argument("--qtype", default="q4_0", choices=["q4_0", "f32"])

    p_sv = sub.add_parser("serve", help="Launch OpenAI-compatible HTTP server")
    _add_server_args(p_sv)

    p_st = sub.add_parser("studio", help="Launch NEXUS server with embedded Studio UI")
    _add_server_args(p_st)
    p_st.add_argument("--open-browser", action="store_true", help="Open /ui in default browser after launch")
    p_st.add_argument(
        "--preset",
        default=None,
        choices=["ultra_low", "background", "gaming_safe", "balanced", "max"],
        help="Optional initial resource limiter preset (non-OS-throttling state)",
    )

    p_qc = sub.add_parser("quant-compare", help="Run live quantization comparison benchmark")
    p_qc.add_argument("--rows", type=int, default=128)
    p_qc.add_argument("--cols", type=int, default=512)
    p_qc.add_argument("--seed", type=int, default=42)
    p_qc.add_argument("--outlier-frac", type=float, default=0.01)
    p_qc.add_argument("--outlier-scale", type=float, default=15.0)
    p_qc.add_argument("--formats", default="", help="Comma-separated format IDs (default: all 9)")
    p_qc.add_argument("--iters", type=int, default=3)
    p_qc.add_argument("--format", default="json", choices=["json", "table"])

    p_rf = sub.add_parser("refutation", help="Run live 25-proof Ceiling-Breaker refutation suite")
    p_rf.add_argument("--seed", type=int, default=46)
    p_rf.add_argument("--full", action="store_true", help="Run full-size proofs instead of quick mode")
    p_rf.add_argument("--proofs", default="", help="Comma-separated proof IDs (default: all 25)")
    p_rf.add_argument("--format", default="json", choices=["json", "table"])

    sub.add_parser("worker", help="Launch cloud fabric worker")
    sub.add_parser("cloud-demo", help="Run local multi-tier cloud demo")

    p_na = sub.add_parser("nexter-audit", help="Audit NEXUS-NEXTER control plane & optional model")
    p_na.add_argument("--path", default="", help="Optional model file path to inspect")

    sub.add_parser("disk-context", help="Forward remaining arguments to disk_context.cli:main")

    p_ct = sub.add_parser("certify", help="Verify runtime bijection and emit FidelityCertificate JSON")
    p_ct.add_argument(
        "--quality",
        default="certified",
        choices=["lossless", "certified", "balanced", "fast"],
        help="Target fidelity certification quality tier",
    )
    p_ct.add_argument("--model", default="", help="Optional checkpoint path to preserve source precision (e.g. fp32)")

    args = ap.parse_args(raw_argv)
    if args.cmd == "info":
        _cmd_info()
    elif args.cmd == "bus-probe":
        _cmd_bus_probe(args)
    elif args.cmd == "auto-profile":
        _cmd_auto_profile(args)
    elif args.cmd == "frontier-profile":
        _cmd_frontier_profile(args)
    elif args.cmd == "absolute-profile":
        _cmd_absolute_profile(args)
    elif args.cmd == "omnipotence-profile":
        _cmd_omnipotence_profile(args)
    elif args.cmd == "sovereignty-profile":
        _cmd_sovereignty_profile(args)
    elif args.cmd == "launch":
        _cmd_launch(args)
    elif args.cmd == "inspect":
        _cmd_inspect(args.path)
    elif args.cmd == "run":
        _cmd_run(args)
    elif args.cmd == "embed":
        _cmd_embed(args)
    elif args.cmd == "bench":
        _cmd_bench(args)
    elif args.cmd == "plan":
        _cmd_plan(args)
    elif args.cmd == "pack":
        _cmd_pack(args)
    elif args.cmd == "serve":
        _cmd_serve(args)
    elif args.cmd == "studio":
        _cmd_studio(args)
    elif args.cmd == "quant-compare":
        _cmd_quant_compare(args)
    elif args.cmd == "refutation":
        _cmd_refutation(args)
    elif args.cmd == "worker":
        _cmd_worker([])
    elif args.cmd == "cloud-demo":
        _cmd_cloud_demo()
    elif args.cmd == "nexter-audit":
        _cmd_nexter_audit(args)
    elif args.cmd == "disk-context":
        _cmd_disk_context([])
    elif args.cmd == "certify":
        _cmd_certify(args)


if __name__ == "__main__":
    main()
