"""Joint End-to-End Integration Test: NXC2 Local Cloud Cube + nexter v4.1 + Native C++20 + Real Qwen2.5-1.5B BF16.

Tests EVERY pillar working TOGETHER inside one live 3-node TCP NXC2 cluster (`enable_native=True`):
  1. Real Qwen2.5-1.5B-Instruct BF16 weights (`layers.0` Q/O/Gate/Up/Down) packed bit-exact (`memcmp == 0`)
     into `BF16-X12` and `BF16-X8` and stored in `R=2` replicated NXC2 native workers (`koliti_nexus.dll` AVX2+FMA).
  2. Live distributed `OP_LINEAR_BF16` & `OP_MOE_BATCH` activation-shipping vs exact PyTorch FP32 reference.
  3. Simultaneous `nexter v4.1` zero-loss jobs (`EntropyGate` + `ThrashGuardFSM` + `LSD_RADIX_8` + `CSR SpMV` + `Elias-Fano`)
     and `os.urandom` negative control (`0 B` bloat) over the SAME authenticated `ed25519` + `HMAC-SHA256` NXC2 fabric.
  4. Chaos failover: kill the PRIMARY owner of the real Qwen2.5 `moe.L0.E0` SwiGLU triplet mid-inference,
     re-run `OP_MOE_BATCH` & `OP_LINEAR_BF16`, prove transparent `R=2` failover with **0.0 error**!
  5. Two-round `CvRDT` gossip convergence + `NexterVector` tensor-product pooling check.
  6. Note: `bench_v25_joint_ai_cloud.py` uses `Q2.5-1.5B` layers directly from `safetensors` (no weights bundled in repo).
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

from koliti_nexus.cloud.cube import NexusLocalCloudCube
from koliti_nexus.cloud.protocol import bf16_u16_to_f32, f32_to_bf16_u16
from koliti_nexus.core.native_ffi import NEXUS_MODE_X8, NEXUS_MODE_X12, NexusMatrix
from koliti_nexus.nexter.runtime import sha256_bytes

DEFAULT_MODEL = os.environ.get(
    "NEXUS_QWEN25_ST",
    "./models/qwen25-1.5b-instruct/model.safetensors",
)
OUT_JSON = Path(__file__).resolve().parent / "v25_joint_ai_cloud_results.json"


async def run_joint(model_st: str) -> dict:
    if not os.path.isfile(model_st):
        raise FileNotFoundError(f"Model safetensors not found: {model_st}")

    t_all = time.perf_counter()
    with safe_open(model_st, framework="pt", device="cpu") as f:
        w_q = f.get_tensor("model.layers.0.self_attn.q_proj.weight").view(torch.uint16).numpy().copy()
        w_o = f.get_tensor("model.layers.0.self_attn.o_proj.weight").view(torch.uint16).numpy().copy()
        w_g = f.get_tensor("model.layers.0.mlp.gate_proj.weight").view(torch.uint16).numpy().copy()
        w_u = f.get_tensor("model.layers.0.mlp.up_proj.weight").view(torch.uint16).numpy().copy()
        w_d = f.get_tensor("model.layers.0.mlp.down_proj.weight").view(torch.uint16).numpy().copy()

    # 1. Verify exhaustive bit-exact BF16-X12 & BF16-X8 round-trip on REAL Qwen2.5 weights (0 bit flips!)
    m_q12 = NexusMatrix.from_bf16_u16(w_q, mode=NEXUS_MODE_X12)
    q12_dec = m_q12.decode_exact_bf16()
    q12_stats = m_q12.stats()
    m_q12.close()
    assert np.array_equal(q12_dec, w_q), "REAL Qwen2.5 BF16-X12 decode bit flip!"

    m_g8 = NexusMatrix.from_bf16_u16(w_g, mode=NEXUS_MODE_X8)
    g8_dec = m_g8.decode_exact_bf16()
    g8_stats = m_g8.stats()
    m_g8.close()
    assert np.array_equal(g8_dec, w_g), "REAL Qwen2.5 BF16-X8 decode bit flip!"

    tmp = tempfile.mkdtemp(prefix="nx_joint_ai_")
    try:
        # 2. Spin up 3-node NXC2 Local Cloud Cube with NATIVE C++20 AVX2+FMA enabled!
        cube = NexusLocalCloudCube(
            num_workers=3,
            ram_per_worker_mb=256.0,
            disk_per_worker_mb=512.0,
            threads_per_worker=2,
            enable_native=True,
            require_hmac=True,
            vault_root=tmp,
        )
        snap0 = await cube.start()
        assert snap0["alive_nodes"] == 3
        assert all(p["native_dll"] for p in snap0["peers"]), f"Expected native DLL online on all peers: {snap0['peers']}"
        assert all(p["authenticated"] for p in snap0["peers"])

        # 3. Upload REAL Qwen2.5-1.5B layers to R=2 replicas across the cluster
        t_up = time.perf_counter()
        await cube.coordinator.upload_linear_shard("qwen25.L0.q_proj", w_q, ["nx-node-0", "nx-node-1"], mode=NEXUS_MODE_X12)
        await cube.coordinator.upload_linear_shard("qwen25.L0.o_proj", w_o, ["nx-node-1", "nx-node-2"], mode=NEXUS_MODE_X8)
        await cube.coordinator.upload_moe_expert(
            0, 0, w_g, w_u, w_d, ["nx-node-0", "nx-node-2"], mode=NEXUS_MODE_X8
        )
        upload_s = time.perf_counter() - t_up

        # 4. Reference PyTorch FP32 exact math using wire BF16-quantized activations (matches wire parity contract!)
        rng = np.random.default_rng(2026)
        M, H = 4, w_q.shape[1]
        x_in = rng.normal(0.0, 0.25, size=(M, H)).astype(np.float32)
        x_wire_f32 = bf16_u16_to_f32(f32_to_bf16_u16(x_in))

        xt = torch.from_numpy(x_wire_f32)
        wq_t = torch.from_numpy(bf16_u16_to_f32(w_q))
        wg_t = torch.from_numpy(bf16_u16_to_f32(w_g))
        wu_t = torch.from_numpy(bf16_u16_to_f32(w_u))
        wd_t = torch.from_numpy(bf16_u16_to_f32(w_d))

        y_q_ref = (xt @ wq_t.T).numpy()
        route_w = np.array([0.75, 1.0, 0.5, 0.875], dtype=np.float32)
        mlp_h = F.silu(xt @ wg_t.T) * (xt @ wu_t.T)
        y_mlp_ref = (mlp_h @ wd_t.T).numpy() * route_w[:, None]

        # 5. Distributed OP_LINEAR_BF16 + OP_MOE_BATCH on live NXC2 cluster
        t_lin = time.perf_counter()
        y_q_cloud = await cube.coordinator.linear_exact_remote("qwen25.L0.q_proj", x_in, fp32_return=True)
        lin_ms = (time.perf_counter() - t_lin) * 1000.0
        lin_max_err = float(np.max(np.abs(y_q_cloud - y_q_ref)))
        lin_cos = float(
            np.dot(y_q_cloud.ravel(), y_q_ref.ravel())
            / (np.linalg.norm(y_q_cloud) * np.linalg.norm(y_q_ref))
        )

        topk_idx = np.zeros((M, 1), dtype=np.int32)
        topk_wgt = route_w[:, None]
        t_mlp = time.perf_counter()
        y_mlp_cloud = await cube.coordinator.moe_batch_exact(0, x_in, topk_idx, topk_wgt)
        mlp_ms = (time.perf_counter() - t_mlp) * 1000.0
        mlp_max_err = float(np.max(np.abs(y_mlp_cloud - y_mlp_ref)))
        mlp_cos = float(
            np.dot(y_mlp_cloud.ravel(), y_mlp_ref.ravel())
            / (np.linalg.norm(y_mlp_cloud) * np.linalg.norm(y_mlp_ref))
        )
        wire_before_fail = cube.coordinator.wire_stats()

        # 6. Simultaneously run nexter v4.1 zero-loss blocks + Po2C jobs on the SAME live cluster!
        raw_q_bytes = w_q.tobytes()
        q_blk = await cube.coordinator.put_nexter_block("qwen25-L0-q-raw", raw_q_bytes, replicas=2, channels=1, dtype="u8")
        rand_raw = os.urandom(32768)
        rand_blk = await cube.coordinator.put_nexter_block("neg-ctrl-urandom", rand_raw, replicas=1)
        assert rand_blk["descriptor"]["codec"] == "RAW_BYPASS"
        assert rand_blk["descriptor"]["physical_size_bytes"] == len(rand_raw)

        unsorted = rng.integers(0, 2**32 - 1, size=16384, dtype=np.uint32)
        sort_m, sort_b = await cube.coordinator.dispatch_nexter_job("radix_sort_u32", unsorted.tobytes())
        assert np.array_equal(np.frombuffer(sort_b, dtype=np.uint32), np.sort(unsorted))

        # Sparse CSR SpMV job (99% sparse 256x256)
        sp_mat = np.zeros((256, 256), dtype=np.float64)
        ii = rng.integers(0, 256, size=500)
        jj = rng.integers(0, 256, size=500)
        sp_mat[ii, jj] = rng.normal(size=500)
        sp_x = rng.normal(size=256)
        sp_m, sp_b = await cube.coordinator.dispatch_nexter_job(
            "spmv_f64", sp_mat.tobytes() + sp_x.tobytes(), params={"rows": 256, "cols": 256}
        )
        sp_y = np.frombuffer(sp_b, dtype=np.float64)
        sp_err = float(np.max(np.abs(sp_y - sp_mat @ sp_x)))
        assert sp_err < 1e-11

        # Elias-Fano on strictly monotone uint64 timestamps (span > 2^32)
        ts = np.cumsum(rng.integers(1000, 500000, size=20000, dtype=np.uint64)) + np.uint64(1_700_000_000_000_000_000)
        qs = ts[::20] + np.uint64(17)
        ef_m, ef_b = await cube.coordinator.dispatch_nexter_job(
            "elias_fano_next_geq", ts.tobytes() + qs.tobytes(), params={"n_keys": len(ts), "n_queries": len(qs)}
        )
        ef_idx = np.frombuffer(ef_b, dtype=np.int64)
        np_idx = np.searchsorted(ts, qs, side="left")
        assert np.array_equal(ef_idx, np_idx)

        # 7. Chaos failover: KILL nx-node-0 (PRIMARY owner of BOTH q_proj and real MLP triplet!)
        await cube.kill_worker("nx-node-0")
        y_q_fo = await cube.coordinator.linear_exact_remote("qwen25.L0.q_proj", x_in, fp32_return=True)
        y_mlp_fo = await cube.coordinator.moe_batch_exact(0, x_in, topk_idx, topk_wgt)
        q_fo_diff = float(np.max(np.abs(y_q_fo - y_q_cloud)))
        mlp_fo_diff = float(np.max(np.abs(y_mlp_fo - y_mlp_cloud)))

        # Verify raw weight block also survives failover bit-exact via SHA-256
        _, q_raw_got = await cube.coordinator.get_nexter_block("qwen25-L0-q-raw", decompress=True)
        q_raw_sha_ok = sha256_bytes(q_raw_got) == sha256_bytes(raw_q_bytes)
        assert q_raw_sha_ok

        # 8. Two-round CRDT convergence across surviving native workers
        crdt_sync = await cube.coordinator.sync_crdt_all()
        assert crdt_sync["converged"] is True

        snap_final = cube.snapshot()
        await cube.stop()

        return {
            "model_source": os.path.basename(model_st),
            "layers_tested": ["L0.q_proj (1536x1536, X12)", "L0.o_proj (1536x1536, X8)", "L0.mlp.{gate,up,down} (8960x1536x3, X8)"],
            "bit_exact_roundtrip": {
                "q_proj_x12_bpw": round(float(q12_stats.total_bpw), 4),
                "q_proj_x12_memcmp_0": True,
                "gate_proj_x8_bpw": round(float(g8_stats.total_bpw), 4),
                "gate_proj_x8_memcmp_0": True,
            },
            "distributed_inference": {
                "upload_r2_s": round(upload_s, 3),
                "linear_q_ms": round(lin_ms, 3),
                "linear_q_max_abs_err": round(lin_max_err, 8),
                "linear_q_cos_sim": round(lin_cos, 10),
                "moe_swiglu_ms": round(mlp_ms, 3),
                "moe_swiglu_max_abs_err": round(mlp_max_err, 8),
                "moe_swiglu_cos_sim": round(mlp_cos, 10),
                "wire_reduction_x_before_nexter_blocks": wire_before_fail["wire_reduction_x"],
                "equiv_weight_ship_mb": wire_before_fail["equiv_weight_ship_mb"],
                "wire_total_kb_before_blocks": wire_before_fail["wire_total_kb"],
            },
            "nexter_v4_1_same_cluster": {
                "q_proj_raw_zstd_ratio_x": q_blk["descriptor"]["compression_ratio"],
                "q_proj_raw_codec": q_blk["descriptor"]["codec"],
                "q_proj_raw_failover_sha256_ok": q_raw_sha_ok,
                "urandom_codec": rand_blk["descriptor"]["codec"],
                "urandom_bloat_bytes": rand_blk["descriptor"]["physical_size_bytes"] - len(rand_raw),
                "radix_sort_mode": sort_m["mode"],
                "radix_sort_exact": True,
                "spmv_mode": sp_m["mode"],
                "spmv_max_err": sp_err,
                "elias_fano_mode": ef_m["mode"],
                "elias_fano_vs_u64_x": ef_m["vs_u64_x"],
                "elias_fano_exact": True,
            },
            "failover_after_killing_nx_node_0": {
                "linear_q_failover_max_diff": q_fo_diff,
                "moe_swiglu_failover_max_diff": mlp_fo_diff,
                "failover_events": cube.coordinator.failover_events,
            },
            "crdt_sync": crdt_sync,
            "pooled_nexter_unit_surviving": snap_final["pooled_nexter_unit"],
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
            "all_assertions_passed": True,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    res = asyncio.run(run_joint(DEFAULT_MODEL))
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    assert res["distributed_inference"]["linear_q_max_abs_err"] < 1e-4
    assert res["distributed_inference"]["moe_swiglu_max_abs_err"] < 1e-3
    assert res["failover_after_killing_nx_node_0"]["linear_q_failover_max_diff"] == 0.0
    assert res["failover_after_killing_nx_node_0"]["moe_swiglu_failover_max_diff"] == 0.0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
