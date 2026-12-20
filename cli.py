"""KOLITI-NEXUS CLI — Pack, Inspect, Verify, Run Virtual Cloud Vault, Launch Workers, & Roofline.

Usage:
  python -m koliti_nexus.cli info
  python -m koliti_nexus.cli roofline [--hot-bpw 12.02] [--cold-bpw 10.90]
  python -m koliti_nexus.cli pack --safetensors <path> --vault-dir <dir> [--mode 12]
  python -m koliti_nexus.cli worker --port 9101 --ram-mb 512 --vault-dir <dir>
  python -m koliti_nexus.cli bench
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .cloud.roofline_1t import analyze_1t_scaling
from .cloud.vault_hypervisor import NexusVaultHypervisor
from .cloud.worker import main as worker_main
from .core.native_ffi import (
    NEXUS_MODE_X4,
    NEXUS_MODE_X6,
    NEXUS_MODE_X8,
    NEXUS_MODE_X12,
    load_nexus_dll,
)


def cmd_info() -> None:
    lib = load_nexus_dll()
    print(f"KOLITI-NEXUS Native Engine: AVX2+FMA={bool(lib.nexus_has_avx2())}, threads={lib.nexus_get_num_threads()}")
    print("Supported bit-exact BF16 modes (memcmp == 0 over all 65,536 IEEE-754 BF16 patterns):")
    print("  -mode 12 (BF16-X12): 8.00 bpw Core + 4.00 bpw Plane B + 0.01 bpw LUT esc = ~12.02 bpw (FASTEST AVX2 Exact!)")
    print("  -mode  8 (BF16-X8) : 8.25 bpw Core + 3.00 bpw Plane B + 0.25 bpw esc     = ~11.52 bpw (Best NEXUS-HEAD pruning)")
    print("  -mode  6 (BF16-X6) : 6.25 bpw Core + 5.00 bpw Plane B + 0.20 bpw esc     = ~11.48 bpw (Compact VRAM Core)")
    print("  -mode  4 (BF16-X4) : 4.25 bpw Core + 6.00 bpw Plane B + 1.60 bpw esc     = ~11.91 bpw (Ultra-compact 4-bit Core)")
    print("  Cold Tier (ZEXP-SM): zstd-1(exponent) + raw(S|M)                         = ~10.87-10.95 bpw (NVMe/Cloud Vault)")


def cmd_roofline(hot_bpw: float, cold_bpw: float) -> None:
    rows = analyze_1t_scaling(hot_bpw=hot_bpw, cold_zexp_bpw=cold_bpw)
    print(f"\nKOLITI-NEXUS Exact BF16 (KL==0) Roofline (hot={hot_bpw:.2f} bpw, cold={cold_bpw:.2f} bpw):\n")
    hdr = f"{'Model':34s} | {'BF16/Cold':13s} | {'Hardware Tier':46s} | {'B*':2s} | {'Raw M=1':7s} | {'NEXUS':7s} | {'Gain':5s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['model'][:34]:34s} | {r['raw_bf16_gb']:5.1f}/{r['nexus_cold_gb']:5.1f}GB | "
            f"{r['tier'][:46]:46s} | {r['optimal_B']:2d} | {r['raw_bf16_m1_tps']:7.2f} | "
            f"{r['nexus_exact_bf16_tps']:7.2f} | {r['speedup_vs_raw_bf16']:4.1f}x"
        )


def cmd_pack(safetensors_path: str, vault_dir: str, mode: int, max_tensors: int) -> None:
    import torch
    from safetensors import safe_open

    t0 = time.perf_counter()
    vault = NexusVaultHypervisor(vault_dir, ram_budget_mb=128.0, default_mode=mode)
    packed = 0
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if t.dtype != torch.bfloat16 or t.ndim != 2:
                continue
            u16 = t.view(torch.uint16).numpy()
            vault.put_bf16_shard(k, u16, mode=mode, compute_row_res_l2=("embed" in k or "lm_head" in k), pin_hot=False)
            packed += 1
            if max_tensors > 0 and packed >= max_tensors:
                break
    vault.save_index()
    tel = vault.telemetry()
    vault.close()
    print(json.dumps({
        "ok": True,
        "packed_2d_bf16_tensors": packed,
        "vault_dir": vault_dir,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "telemetry": tel,
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="koliti_nexus.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")

    p_rf = sub.add_parser("roofline")
    p_rf.add_argument("--hot-bpw", type=float, default=12.02)
    p_rf.add_argument("--cold-bpw", type=float, default=10.90)

    p_pk = sub.add_parser("pack")
    p_pk.add_argument("--safetensors", required=True)
    p_pk.add_argument("--vault-dir", required=True)
    p_pk.add_argument("--mode", type=int, default=NEXUS_MODE_X12, choices=[4, 6, 8, 12])
    p_pk.add_argument("--max-tensors", type=int, default=0)

    sub.add_parser("bench")
    sub.add_parser("worker")

    if len(sys.argv) >= 2 and sys.argv[1] == "worker":
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        worker_main()
        return

    args = ap.parse_args()
    if args.cmd == "info":
        cmd_info()
    elif args.cmd == "roofline":
        cmd_roofline(args.hot_bpw, args.cold_bpw)
    elif args.cmd == "pack":
        cmd_pack(args.safetensors, args.vault_dir, args.mode, args.max_tensors)
    elif args.cmd == "bench":
        from .bench.run_full_nexus_suite import main as bench_main
        bench_main()


if __name__ == "__main__":
    main()
