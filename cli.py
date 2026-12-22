"""KOLITI-NEXUS v25.0 CLI — Unified Nexter Local Cloud Cube, Benchmarks, & Legacy BF16 Tools.

Usage:
  python -m koliti_nexus.cli info
  python -m koliti_nexus.cli nexter-info
  python -m koliti_nexus.cli plan --model-gib 38 --nodes 4 --link 10G_ETH
  python -m koliti_nexus.cli cube --nodes 3 [--dashboard-port 8765] [--demo]
  python -m koliti_nexus.cli cloud-demo [--nodes 3]
  python -m koliti_nexus.cli roofline [--hot-bpw 12.02] [--cold-bpw 10.90]
  python -m koliti_nexus.cli pack --safetensors <path> --vault-dir <dir> [--mode 12]
  python -m koliti_nexus.cli worker --port 9101 --ram-mb 512 --vault-dir <dir>
  python -m koliti_nexus.cli bench
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any

import numpy as np

from .cloud.cube import NexusLocalCloudCube, start_dashboard_server
from .cloud.roofline_1t import analyze_1t_scaling
from .cloud.worker import main as worker_main
from .nexter.planner import sigma_nx_phase, solve_tier_lp, thermal_coupled_guard
from .nexter.runtime import sha256_bytes
from .nexter.security import backend_name as crypto_backend_name
from .nexter.spec import CANONICAL_NODE, NexterVector, detect_host_nexter_unit


def cmd_info() -> None:
    print("KOLITI-NEXUS v25.0 x nexter v4.1 — Unified Local-Cloud Engine")
    try:
        from .core.native_ffi import load_nexus_dll

        lib = load_nexus_dll()
        print(f"Native C++20 DLL: ONLINE (AVX2+FMA={bool(lib.nexus_has_avx2())}, threads={lib.nexus_get_num_threads()})")
    except Exception as exc:
        print(f"Native C++20 DLL: not loaded ({type(exc).__name__}); pure-Python Nexter v4.1 & NXC2 Cloud remain fully functional!")
    print(f"Control-Plane Auth Backend: {crypto_backend_name()}")
    print("Supported bit-exact BF16 modes (memcmp == 0 over all 65,536 IEEE-754 BF16 patterns):")
    print("  -mode 12 (BF16-X12): ~12.02 bpw (fastest AVX2/OpenCL exact)")
    print("  -mode  8 (BF16-X8) : ~11.52 bpw (best NEXUS-HEAD pruning)")
    print("  -mode  6 (BF16-X6) : ~11.48 bpw (compact VRAM core)")
    print("  -mode  4 (BF16-X4) : ~11.91 bpw (ultra-compact 4-bit core)")
    print("  Cold Tier (ZEXP-SM): ~10.87-10.95 bpw (NVMe/Cloud Vault)")


def cmd_nexter_info() -> None:
    host_nx = detect_host_nexter_unit(label="this-host")
    canon_nx = NexterVector.from_canonical_node(CANONICAL_NODE)
    print(json.dumps({
        "version": "nexter-v4.1",
        "auth_backend": crypto_backend_name(),
        "host_nexter_unit": host_nx.to_dict(),
        "canonical_node_reference": canon_nx.to_dict(),
    }, indent=2))


def cmd_plan(model_gib: float, vram_gib: float, ram_gib: float, nodes: int, link: str, ai: float, regime: str, v_dd: float) -> None:
    lp = solve_tier_lp(model_gib=model_gib, vram_gib=vram_gib, ram_gib=ram_gib)
    sig = sigma_nx_phase(nodes=nodes, link=link, ai_flop_per_byte=ai)
    th = thermal_coupled_guard(regime=regime, v_dd_v=v_dd)
    print(json.dumps({
        "lp_tier_plan": lp.to_dict(),
        "sigma_nx_phase": sig.to_dict(),
        "thermal_guard": th.to_dict(),
    }, indent=2))


async def _run_cloud_demo(num_workers: int) -> dict[str, Any]:
    cube = NexusLocalCloudCube(num_workers=num_workers, ram_per_worker_mb=128.0, disk_per_worker_mb=256.0, enable_native=False)
    await cube.start()
    rng = np.random.default_rng(2026)
    try:
        # 1. Zero-loss telemetry compression with EntropyGate (structured + random bypass)
        t_idx = np.arange(4096, dtype=np.int64)
        ch0 = (1000 + t_idx // 2 + (rng.integers(-2, 3, size=4096))).astype(np.int16)
        ch1 = (2000 + (t_idx // 3) * 2 + rng.integers(-1, 2, size=4096)).astype(np.int16)
        ch2 = (np.sin(t_idx * 0.02) * 500).astype(np.int16)
        ch3 = (np.cos(t_idx * 0.01) * 300).astype(np.int16)
        tele_raw = np.column_stack([ch0, ch1, ch2, ch3]).astype(np.int16).tobytes()

        blk_info = await cube.coordinator.put_nexter_block(
            "demo-telemetry-4ch", tele_raw, replicas=min(2, num_workers), channels=4, dtype="i16"
        )
        rand_raw = os.urandom(32768)
        rand_info = await cube.coordinator.put_nexter_block("demo-urandom-32k", rand_raw, replicas=1)

        # 2. Verify SHA-256 bit-exact retrieval
        get_meta, got_tele = await cube.coordinator.get_nexter_block("demo-telemetry-4ch", decompress=True)
        assert sha256_bytes(got_tele) == sha256_bytes(tele_raw), "Telemetry SHA-256 mismatch!"

        # 3. Distributed LSD Radix-8 sort job via Po2C
        unsorted = rng.integers(0, 2**32 - 1, size=32768, dtype=np.uint32)
        sort_meta, sorted_bytes = await cube.coordinator.dispatch_nexter_job("radix_sort_u32", unsorted.tobytes())
        sorted_out = np.frombuffer(sorted_bytes, dtype=np.uint32)
        assert np.array_equal(sorted_out, np.sort(unsorted)), "Distributed sort mismatch!"

        # 4. Simulate node failure & verify transparent R=2 replica failover
        failover_ok = False
        if num_workers >= 2:
            primary_owner = blk_info["replicas"][0]
            await cube.kill_worker(primary_owner)
            _, got_after_kill = await cube.coordinator.get_nexter_block("demo-telemetry-4ch", decompress=True)
            failover_ok = sha256_bytes(got_after_kill) == sha256_bytes(tele_raw)

        sync = await cube.coordinator.sync_crdt_all()
        snap = cube.snapshot()
        return {
            "telemetry_block": {
                "ratio_x": blk_info["descriptor"]["compression_ratio"],
                "codec": blk_info["descriptor"]["codec"],
                "replicas": blk_info["replicas"],
                "sha256_exact": True,
                "get_sha256": get_meta["sha256"][:16],
            },
            "urandom_negative_control": {
                "codec": rand_info["descriptor"]["codec"],
                "ratio_x": rand_info["descriptor"]["compression_ratio"],
                "bloat_bytes": max(0, rand_info["descriptor"]["physical_size_bytes"] - len(rand_raw)),
            },
            "distributed_sort": sort_meta,
            "failover_after_node_kill_exact": failover_ok,
            "crdt_sync": sync,
            "cube_snapshot": snap,
        }
    finally:
        await cube.stop()


def cmd_cloud_demo(num_workers: int, out_json: str = "") -> None:
    report = asyncio.run(_run_cloud_demo(num_workers))
    text = json.dumps(report, indent=2)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fp:
            fp.write(text + "\n")
    print(text)


def cmd_cube(num_workers: int, dashboard_port: int, ram_mb: float, disk_mb: float, enable_native: bool) -> None:
    async def _serve() -> None:
        cube = NexusLocalCloudCube(
            num_workers=num_workers,
            ram_per_worker_mb=ram_mb,
            disk_per_worker_mb=disk_mb,
            enable_native=enable_native,
        )
        snap = await cube.start()
        loop = asyncio.get_running_loop()
        httpd, _ = start_dashboard_server(cube, loop, host="127.0.0.1", port=dashboard_port)
        print(f"[nexus-cube] ONLINE: {snap['alive_nodes']} NXC2 nodes | dashboard http://127.0.0.1:{dashboard_port}/", flush=True)
        try:
            while True:
                await asyncio.sleep(5.0)
                await cube.coordinator.heartbeat_all()
                await cube.coordinator.sync_crdt_all()
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            httpd.shutdown()
            await cube.stop()

    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:
        pass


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
    from .cloud.vault_hypervisor import NexusVaultHypervisor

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
    sub.add_parser("nexter-info")

    p_pl = sub.add_parser("plan")
    p_pl.add_argument("--model-gib", type=float, default=38.0)
    p_pl.add_argument("--vram-gib", type=float, default=CANONICAL_NODE.vram_gib)
    p_pl.add_argument("--ram-gib", type=float, default=CANONICAL_NODE.ram_gib)
    p_pl.add_argument("--nodes", type=int, default=4)
    p_pl.add_argument("--link", default="10G_ETH")
    p_pl.add_argument("--ai", type=float, default=64.0)
    p_pl.add_argument("--regime", default="sic_nf20nm_K75")
    p_pl.add_argument("--vdd", type=float, default=0.45)

    p_demo = sub.add_parser("cloud-demo")
    p_demo.add_argument("--nodes", type=int, default=3)
    p_demo.add_argument("--out-json", default="")

    p_cube = sub.add_parser("cube")
    p_cube.add_argument("--nodes", type=int, default=3)
    p_cube.add_argument("--dashboard-port", type=int, default=8765)
    p_cube.add_argument("--ram-mb", type=float, default=256.0)
    p_cube.add_argument("--disk-mb", type=float, default=512.0)
    p_cube.add_argument("--enable-native", action="store_true")

    p_rf = sub.add_parser("roofline")
    p_rf.add_argument("--hot-bpw", type=float, default=12.02)
    p_rf.add_argument("--cold-bpw", type=float, default=10.90)

    p_pk = sub.add_parser("pack")
    p_pk.add_argument("--safetensors", required=True)
    p_pk.add_argument("--vault-dir", required=True)
    p_pk.add_argument("--mode", type=int, default=12, choices=[4, 6, 8, 12])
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
    elif args.cmd == "nexter-info":
        cmd_nexter_info()
    elif args.cmd == "plan":
        cmd_plan(args.model_gib, args.vram_gib, args.ram_gib, args.nodes, args.link, args.ai, args.regime, args.vdd)
    elif args.cmd == "cloud-demo":
        cmd_cloud_demo(args.nodes, args.out_json)
    elif args.cmd == "cube":
        cmd_cube(args.nodes, args.dashboard_port, args.ram_mb, args.disk_mb, args.enable_native)
    elif args.cmd == "roofline":
        cmd_roofline(args.hot_bpw, args.cold_bpw)
    elif args.cmd == "pack":
        cmd_pack(args.safetensors, args.vault_dir, args.mode, args.max_tensors)
    elif args.cmd == "bench":
        from .bench.run_full_nexus_suite import main as bench_main

        bench_main()


if __name__ == "__main__":
    main()
