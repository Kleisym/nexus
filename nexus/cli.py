"""NEXUS v50.0 APEX Command-Line Interface.

Subcommands:
  info                  Print runtime, ISA, and native library status.
  inspect <path>        Safely inspect a GGUF, Safetensors, ONNX, or PT checkpoint.
  run <model_path>      Run standalone native C++20 inference (zero external engine).
  bench                 Run synthetic native/KV/speculative micro-benchmarks.
  plan                  Estimate multi-tier placement via OmniPlanner.
  pack                  Pack safetensors/random weights into a GGUF v3 file.
  serve [--model <p>]   Launch HTTP/OpenAI-compatible server (via nexus.api).
  studio [--model <p>]  Launch server with embedded Studio UI (optional browser/preset).
  quant-compare         Run live 9-format NXQ/GGML/BF16 quantization benchmark.
  refutation            Run live 12-proof Ceiling-Breaker refutation suite.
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


def _cmd_info() -> None:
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


def _cmd_plan(args: argparse.Namespace) -> None:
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
            else:
                hl = ""
            lines.append(f"{key:24s} | {st:>6s} | {ms:8.2f} | {hl}")
        print("\n".join(lines))
    else:
        print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        sys.exit(1)


def _cmd_run(args: argparse.Namespace) -> None:
    """Standalone native C++20 inference (`nexus run`), zero external engine."""
    import ctypes
    from . import native_ffi as _ffi

    model_path = Path(args.model_path).expanduser().resolve(strict=False)
    if not model_path.is_file():
        print(json.dumps({"ok": False, "error": f"Model file not found: {model_path}"}, indent=2))
        sys.exit(1)

    kv_mode_map = {"fp32": 0, "nxq4_parseval": 1, "nxq2_e8_parseval": 2, "disk_paged": 3}
    kv_mode_str = str(args.kv_mode).lower()
    kv_mode_id = kv_mode_map[kv_mode_str]
    kv_disk_dir = str(getattr(args, "kv_disk_dir", "") or "").strip()
    max_seq_len = max(16, int(args.max_seq_len))
    max_new = max(1, int(args.max_tokens))
    prompt = str(args.prompt)
    temperature = float(args.temperature)
    spec_ngram = bool(args.spec_ngram)
    max_draft_len = max(1, min(8, int(args.max_draft_len)))
    enable_guard = not bool(args.no_guard)

    rt_cls = getattr(_ffi, "NativeDenseRuntime", None)
    tok_cls = getattr(_ffi, "NativeTokenizer", None)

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
    ) -> None:
        tok_s = (float(len(gen_ids)) * 1000.0 / decode_ms) if decode_ms > 0.0 else 0.0
        payload = {
            "ok": True,
            "version": __version__,
            "codename": CODENAME,
            "backend": backend_label,
            "model": str(model_path),
            "kv_mode": kv_mode_str,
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
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            sys.stdout.write(text_out)
            if not text_out.endswith("\n"):
                sys.stdout.write("\n")
            sys.stderr.write(
                f"[{VERSION_LABEL}] backend={backend_label} kv={kv_mode_str} "
                f"prompt={prompt_count} gen={len(gen_ids)} prefill={prefill_ms:.2f}ms "
                f"decode={decode_ms:.2f}ms ({tok_s:.2f} tok/s) verify={verify_calls} "
                f"accepted={accepted_draft} guard_stopped={guard_stopped}\n"
            )

    # Prefer high-level native_ffi wrappers when available
    if (
        bool(getattr(_ffi, "native_available", False))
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

    p_ins = sub.add_parser("inspect", help="Inspect model checkpoint without full RAM load")
    p_ins.add_argument("path")

    p_run = sub.add_parser("run", help="Run standalone native C++20 inference on a GGUF model")
    p_run.add_argument("model_path", help="Path to local .gguf model file")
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
    p_run.add_argument("--max-draft-len", type=int, default=4)
    p_run.add_argument("--no-guard", action="store_true", help="Disable DegenerationGuard")
    p_run.add_argument(
        "--kv-mode",
        default="fp32",
        choices=["fp32", "nxq4_parseval", "nxq2_e8_parseval", "disk_paged"],
        help="KV cache mode for standalone native runtime",
    )
    p_run.add_argument(
        "--kv-disk-dir",
        default="",
        help="Optional directory for cross-platform disk-paged KV slab files",
    )
    p_run.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output with stats")

    p_b = sub.add_parser("bench", help="Run micro-benchmarks")
    p_b.add_argument("--rows", type=int, default=256)
    p_b.add_argument("--cols", type=int, default=256)
    p_b.add_argument("--iters", type=int, default=10)

    p_pl = sub.add_parser("plan", help="Plan multi-tier placement via OmniPlanner")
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

    p_rf = sub.add_parser("refutation", help="Run live 12-proof Ceiling-Breaker refutation suite")
    p_rf.add_argument("--seed", type=int, default=46)
    p_rf.add_argument("--full", action="store_true", help="Run full-size proofs instead of quick mode")
    p_rf.add_argument("--proofs", default="", help="Comma-separated proof IDs (default: all 12)")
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
    elif args.cmd == "inspect":
        _cmd_inspect(args.path)
    elif args.cmd == "run":
        _cmd_run(args)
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
