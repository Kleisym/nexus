"""NEXUS v25.0 OMNI-CORE Command-Line Interface.

Subcommands:
  info                  Print runtime, ISA, and native library status.
  inspect <path>        Safely inspect a GGUF, Safetensors, ONNX, or PT checkpoint.
  bench                 Run synthetic native/KV/speculative micro-benchmarks.
  plan                  Estimate multi-tier / mobile sparse residency layout.
  pack                  Pack safetensors/random weights into a GGUF v3 file.
  serve                 Launch HTTP/OpenAI-compatible server (via nexus.api).
  worker                Launch cloud fabric worker node (via nexus.cloud).
  cloud-demo            Run local multi-tier coordinator/fabric demo.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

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


def _cmd_info() -> None:
    payload = {
        "version": "25.0.0",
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

    # KV Turbo bench
    kv = NexusKvTurbo(num_kv_heads=2, head_dim=64, page_size=32, mode="fwht_q4")
    k_data = rng.standard_normal((2, 256, 64)).astype(np.float32)
    v_data = rng.standard_normal((2, 256, 64)).astype(np.float32)
    kv.append(k_data, v_data)
    q_vec = rng.standard_normal((2, 64)).astype(np.float32)
    _, kv_stats = kv.attend(q_vec, eps_mass=1e-3, use_cert_prune=True)

    # Spec Engine KL == 0 bench on repetitive token sequence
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
    params = int(float(args.params_b) * 1e9)
    try:
        from .cloud.omni_planner import OmniPlanner  # type: ignore[import-not-found]

        planner = OmniPlanner()
        if hasattr(planner, "plan"):
            print(json.dumps(planner.plan(model_params=params, profile=args.profile), indent=2))
            return
    except Exception:
        pass
    layout = MobileSparseEngine.plan_mobile_layout(
        model_params=params,
        profile=args.profile,
        activation_sparsity=float(args.sparsity),
    )
    print(json.dumps(layout, indent=2))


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


def _cmd_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn  # type: ignore[import-not-found]
        from .api.server import create_app  # type: ignore[import-not-found]

        app = create_app()
        uvicorn.run(app, host=args.host, port=int(args.port))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"API server unavailable: {exc}"}, indent=2))
        sys.exit(1)


def _cmd_worker(args: argparse.Namespace) -> None:
    try:
        from .cloud.worker import main as worker_main  # type: ignore[import-not-found]

        worker_main()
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nexus", description="NEXUS v25.0 OMNI-CORE CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show native library, ISA, and device info")

    p_ins = sub.add_parser("inspect", help="Inspect model checkpoint without full RAM load")
    p_ins.add_argument("path")

    p_b = sub.add_parser("bench", help="Run micro-benchmarks")
    p_b.add_argument("--rows", type=int, default=256)
    p_b.add_argument("--cols", type=int, default=256)
    p_b.add_argument("--iters", type=int, default=10)

    p_pl = sub.add_parser("plan", help="Plan multi-tier / mobile sparse memory layout")
    p_pl.add_argument("--params-b", type=float, default=7.0)
    p_pl.add_argument("--profile", default="auto")
    p_pl.add_argument("--sparsity", type=float, default=0.80)

    p_pk = sub.add_parser("pack", help="Pack model weights into GGUF v3")
    p_pk.add_argument("--input", default="")
    p_pk.add_argument("--output", required=True)
    p_pk.add_argument("--qtype", default="q4_0", choices=["q4_0", "f32"])

    p_sv = sub.add_parser("serve", help="Launch OpenAI-compatible HTTP server")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8080)

    sub.add_parser("worker", help="Launch cloud fabric worker")
    sub.add_parser("cloud-demo", help="Run local multi-tier cloud demo")

    args = ap.parse_args(argv)
    if args.cmd == "info":
        _cmd_info()
    elif args.cmd == "inspect":
        _cmd_inspect(args.path)
    elif args.cmd == "bench":
        _cmd_bench(args)
    elif args.cmd == "plan":
        _cmd_plan(args)
    elif args.cmd == "pack":
        _cmd_pack(args)
    elif args.cmd == "serve":
        _cmd_serve(args)
    elif args.cmd == "worker":
        _cmd_worker(args)
    elif args.cmd == "cloud-demo":
        _cmd_cloud_demo()


if __name__ == "__main__":
    main()
