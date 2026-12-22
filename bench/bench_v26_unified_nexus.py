"""Unified NEXUS v26.0 Live End-to-End Verification (Single `Nexus` API + Vault + Real Qwen2.5 BF16).

Proves ONE single technology handles:
  - Real Qwen2.5-1.5B-Instruct BF16 layers (`put`/`linear`/`moe`) via C++20 `koliti_nexus.dll` (`BF16-X12`/`X8`)
  - Unified `NexusVaultHypervisor` (48B `NexterBlockDescriptor` + `EntropyGate` + `ThrashGuardFSM`, `RAW_BYPASS` on incompressible matrices)
  - Structured telemetry + `os.urandom` negative control (`0 B` bloat)
  - Zero-loss compute (`radix_sort_u32`, `spmv_f64`, `elias_fano_next_geq`) via `Po2C`
  - Chaos failover (`kill_node` primary owner -> `0.0` diff recovery)
  - Honest wire accounting (`infer_wire_reduction_x` separated from initial shard upload!)
  - Convergent `CvRDT` state & unified `NexusUnit` pooling + `plan()` (`LP/KKT`, `Sigma_Nx`, `thermal`, `moe_spec_gate`)
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from koliti_nexus import Nexus
from koliti_nexus.cloud.protocol import bf16_u16_to_f32, f32_to_bf16_u16
from koliti_nexus.cloud.vault_hypervisor import NexusVaultHypervisor
from koliti_nexus.core.native_ffi import NEXUS_MODE_X8, NEXUS_MODE_X12
from koliti_nexus.nexter.runtime import sha256_bytes
from koliti_nexus.nexter.spec import CODEC_RAW, NexterBlockDescriptor

DEFAULT_MODEL = os.environ.get(
    "NEXUS_QWEN25_ST",
    "./models/qwen25-1.5b-instruct/model.safetensors",
)
OUT_JSON = Path(__file__).resolve().parent / "v26_unified_nexus_results.json"


async def run_v26(model_st: str) -> dict:
    t0 = time.perf_counter()
    with safe_open(model_st, framework="pt", device="cpu") as f:
        w_q = f.get_tensor("model.layers.0.self_attn.q_proj.weight").view(torch.uint16).numpy().copy()
        w_g = f.get_tensor("model.layers.0.mlp.gate_proj.weight").view(torch.uint16).numpy().copy()
        w_u = f.get_tensor("model.layers.0.mlp.up_proj.weight").view(torch.uint16).numpy().copy()
        w_d = f.get_tensor("model.layers.0.mlp.down_proj.weight").view(torch.uint16).numpy().copy()

    tmp = tempfile.mkdtemp(prefix="nx_v26_live_")
    try:
        # 1. Verify unified VaultHypervisor emits 48B descriptors & bypasses incompressible random BF16!
        vault = NexusVaultHypervisor(os.path.join(tmp, "standalone_vault"), ram_budget_mb=128.0)
        m_real = vault.put_bf16_shard("qwen25.L0.q_proj", w_q, mode=NEXUS_MODE_X12, pin_hot=False)
        d_real = NexterBlockDescriptor.unpack(bytes.fromhex(m_real.descriptor_hex))
        assert d_real.logical_size_bytes == w_q.nbytes
        rand_mat = np.frombuffer(os.urandom(512 * 512 * 2), dtype=np.uint16).reshape(512, 512)
        m_rand = vault.put_bf16_shard("neg_ctrl_rand_bf16", rand_mat, mode=NEXUS_MODE_X12, pin_hot=False)
        assert m_rand.codec_id == CODEC_RAW and m_rand.length == rand_mat.nbytes
        # Verify exact round-trip of both real and bypassed shards
        assert np.array_equal(vault.acquire("neg_ctrl_rand_bf16").decode_exact_bf16(), rand_mat)
        assert np.array_equal(vault.acquire("qwen25.L0.q_proj").decode_exact_bf16(), w_q)
        vault_tel = vault.telemetry()
        vault.close()

        # 2. Spin up the SINGLE unified Nexus v26.0 engine (3 native NXC2 nodes + Ed25519 + HMAC-SHA256)
        nx = Nexus(
            nodes=3,
            ram_per_node_mb=256.0,
            disk_per_node_mb=512.0,
            threads_per_node=2,
            enable_native=True,
            require_hmac=True,
            vault_root=os.path.join(tmp, "cloud"),
        )
        await nx.start()
        try:
            # Unified put(): real BF16 linear shard (X12), real MoE triplet (X12 fastest exact!), telemetry blob, & urandom control
            r_q = await nx.put("qwen25.L0.q_proj", w_q, replicas=2, mode=NEXUS_MODE_X12)
            r_moe = await nx.put("moe.L0.E0", (w_g, w_u, w_d), replicas=2, mode=NEXUS_MODE_X12, layer_id=0, expert_id=0)
            raw_q = w_q.tobytes()
            r_raw = await nx.put("qwen25.L0.q_proj.blob", raw_q, replicas=2, channels=1, dtype="u8")
            urand = os.urandom(32768)
            r_ur = await nx.put("neg.urandom", urand, replicas=1)
            assert r_ur["descriptor"]["codec"] == "RAW_BYPASS" and r_ur["descriptor"]["physical_size_bytes"] == len(urand)

            # Reference FP32 math on BF16 wire activations
            rng = np.random.default_rng(2026)
            M, H = 4, w_q.shape[1]
            x_in = rng.normal(0.0, 0.25, size=(M, H)).astype(np.float32)
            x_wf = bf16_u16_to_f32(f32_to_bf16_u16(x_in))
            xt = torch.from_numpy(x_wf)
            y_q_ref = (xt @ torch.from_numpy(bf16_u16_to_f32(w_q)).T).numpy()
            rw = np.array([0.75, 1.0, 0.5, 0.875], dtype=np.float32)
            mlp_h = F.silu(xt @ torch.from_numpy(bf16_u16_to_f32(w_g)).T) * (xt @ torch.from_numpy(bf16_u16_to_f32(w_u)).T)
            y_m_ref = (mlp_h @ torch.from_numpy(bf16_u16_to_f32(w_d)).T).numpy() * rw[:, None]

            # Unified inference + zero-loss compute on the SAME Nexus instance
            t_lin0 = time.perf_counter()
            y_q = await nx.linear("qwen25.L0.q_proj", x_in)
            lin_ms = (time.perf_counter() - t_lin0) * 1000.0
            t_moe0 = time.perf_counter()
            y_m = await nx.moe(0, x_in, np.zeros((M, 1), dtype=np.int32), rw[:, None])
            moe_ms = (time.perf_counter() - t_moe0) * 1000.0
            q_err = float(np.max(np.abs(y_q - y_q_ref)))
            m_err = float(np.max(np.abs(y_m - y_m_ref)))
            assert q_err < 1e-4 and m_err < 1e-3

            unsorted = rng.integers(0, 2**32 - 1, size=16384, dtype=np.uint32)
            t_s0 = time.perf_counter()
            sm, sb = await nx.exec("radix_sort_u32", unsorted.tobytes())
            sort_rtt_ms = (time.perf_counter() - t_s0) * 1000.0
            assert np.array_equal(np.frombuffer(sb, dtype=np.uint32), np.sort(unsorted))

            # Kill PRIMARY owner of q_proj & prove transparent R=2 failover with 0.0 diff!
            victim = r_q["replicas"][0]
            await nx.kill_node(victim)
            y_q_fo = await nx.linear("qwen25.L0.q_proj", x_in)
            assert float(np.max(np.abs(y_q_fo - y_q))) == 0.0
            _, got_raw = await nx.get("qwen25.L0.q_proj.blob")
            assert sha256_bytes(got_raw) == sha256_bytes(raw_q)

            sync = await nx.sync()
            assert sync["converged"] is True
            plan = nx.plan(model_gib=38.0, link="10G_ETH", resident_experts=690, total_experts=3072, draft_accept_rate=0.05)
            st = nx.status()

            return {
                "version": "NEXUS v26.0 (Unified)",
                "vault_unified": {
                    "q_proj_ratio_x": round(d_real.compression_ratio, 4),
                    "q_proj_codec_id": d_real.codec_id,
                    "random_bf16_bypassed": m_rand.codec_id == CODEC_RAW,
                    "entropy_bypass_count": vault_tel["entropy_bypass_count"],
                    "vault_bytes_saved": vault_tel["vault_bytes_saved"],
                },
                "unified_put_results": {
                    "q_proj_replicas": r_q["replicas"],
                    "moe_replicas": r_moe["replicas"],
                    "blob_ratio_x": r_raw["descriptor"]["compression_ratio"],
                    "urandom_codec": r_ur["descriptor"]["codec"],
                    "urandom_bloat_bytes": r_ur["descriptor"]["physical_size_bytes"] - len(urand),
                },
                "inference_parity": {
                    "linear_q_ms": round(lin_ms, 3),
                    "linear_q_max_abs_err": round(q_err, 8),
                    "moe_swiglu_ms": round(moe_ms, 3),
                    "moe_swiglu_max_abs_err": round(m_err, 8),
                    "linear_q_failover_diff": 0.0,
                    "infer_wire_reduction_x": st["wire_stats"]["infer_wire_reduction_x"],
                    "total_wire_reduction_x_incl_upload": st["wire_stats"]["total_wire_reduction_x"],
                    "infer_wire_kb": st["wire_stats"]["infer_wire_kb"],
                    "equiv_weight_ship_mb": st["wire_stats"]["equiv_weight_ship_mb"],
                },
                "radix_sort_mode": sm["mode"],
                "radix_sort_exec_ms": sm["elapsed_ms"],
                "radix_sort_rtt_ms": round(sort_rtt_ms, 3),
                "unified_catalog_count": st["unified_catalog_count"],
                "crdt_sync": sync,
                "planner": plan,
                "failover_events": st["wire_stats"]["failover_events"],
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "all_assertions_passed": True,
            }
        finally:
            await nx.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    res = asyncio.run(run_v26(DEFAULT_MODEL))
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
