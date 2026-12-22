"""Tests for the SINGLE unified NEXUS v26.0 API (`from koliti_nexus import Nexus, ...`)."""
from __future__ import annotations

import asyncio
import os
import shutil
import tempfile

import numpy as np

from koliti_nexus import (
    Nexus,
    NexusBlock,
    NexusCRDT,
    NexusIdentity,
    NexusPolicy,
    NexusRuntime,
    NexusUnit,
    __version__,
)
from koliti_nexus.nexter.runtime import sha256_bytes


def test_unified_exports_and_version() -> None:
    assert __version__ == "27.0.0"
    assert NexusUnit.identity().m_cap_gib == 0.0
    assert NexusPolicy().should_bypass(7.95)
    assert NexusBlock is not None and NexusRuntime is not None
    assert NexusCRDT("n0").digest()
    assert NexusIdentity("n0").scheme in ("ed25519", "hmac-sha256")


def test_unified_nexus_put_get_exec_ai_vault_failover() -> None:
    """One `Nexus` instance handles bytes, negative controls, BF16 shards, MoE triplets,
    zero-loss compute jobs, unified Vault descriptors, R=2 failover, CRDT & planning."""
    tmp = tempfile.mkdtemp(prefix="nx_v26_")
    try:
        async def _run() -> None:
            nx = Nexus(
                nodes=3,
                ram_per_node_mb=128.0,
                disk_per_node_mb=256.0,
                threads_per_node=1,
                enable_native=False,  # works pure-Python everywhere (and native tested separately!)
                require_hmac=True,
                vault_root=tmp,
            )
            await nx.start()
            try:
                # 1. Unified put/get for structured telemetry (EntropyGate + 48B descriptor)
                t = np.arange(2048, dtype=np.int64)
                tele = np.column_stack([t, t // 2, t * 3 // 7, (t * 5) % 97]).astype(np.int16).tobytes()
                r_tele = await nx.put("tele-4ch", tele, replicas=2, channels=4, dtype="i16")
                assert r_tele["descriptor"]["compression_ratio"] > 1.5

                # 2. Negative control: random bytes bypass cleanly (0 B bloat)
                urand = os.urandom(16384)
                r_ur = await nx.put("rand-ctrl", urand, replicas=1)
                assert r_ur["descriptor"]["codec"] == "RAW_BYPASS"
                assert r_ur["descriptor"]["physical_size_bytes"] == len(urand)

                # 3. Unified zero-loss compute via Po2C
                rng = np.random.default_rng(26)
                arr = rng.integers(0, 2**32 - 1, size=8192, dtype=np.uint32)
                sm, sb = await nx.exec("radix_sort_u32", arr.tobytes())
                assert sm["epistemic_tag"] == "[ZERO-LOSS]"
                assert np.array_equal(np.frombuffer(sb, dtype=np.uint32), np.sort(arr))

                # 4. Unified planner (includes T^beta moe_spec_gate)
                plan = nx.plan(model_gib=38.0, link="10G_ETH", resident_experts=690, total_experts=3072, draft_accept_rate=0.05)
                assert plan["lp_tier_plan"]["dual_gap"] == 0.0
                assert plan["thermal_guard"]["status"] == "STABLE_SAFE"
                assert plan["moe_spec_gate"]["allow_spec"] is False

                # 5. Attach a mock GPU LLM engine exposing nexter_unit() and confirm pooling
                class _FakeGpuEngine:
                    def nexter_unit(self) -> NexusUnit:
                        return NexusUnit(c_fp_tflops=3.3, b_rw_gb_s=194.9, m_cap_gib=2.3, l_lat_ns=200.0, e_op_pj=53.0, h_rep_bpb=6.01, power_w=175.0, label="mock-gpu")

                base_cap = nx.unit().m_cap_gib
                nx.attach_gpu_engine(_FakeGpuEngine())
                assert np.isclose(nx.unit().m_cap_gib, base_cap + 2.3, atol=1e-4)

                # 6. Node-kill failover + CRDT sync + unified object catalog
                primary = r_tele["replicas"][0]
                await nx.kill_node(primary)
                _, got = await nx.get("tele-4ch")
                assert sha256_bytes(got) == sha256_bytes(tele)

                sync = await nx.sync()
                assert sync["converged"] is True
                st = nx.status()
                assert st["unified_catalog_count"] == 2
                assert st["attached_gpu_engines"] == 1
                assert len(st["wire_stats"]["failover_events"]) >= 1
            finally:
                await nx.close()

        asyncio.run(_run())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_avx2_zxsm_and_cpp_rans_lohi_bit_exact() -> None:
    """Exhaustive 65,536 IEEE-754 BF16 bijection + incompressible RAW_BYPASS refusal."""
    from koliti_nexus.core.native_ffi import (
        rans_lohi_decode,
        rans_lohi_encode,
        zexp_sm_decode,
        zexp_sm_encode,
    )

    all_u16 = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    z = zexp_sm_encode(all_u16)
    assert np.array_equal(zexp_sm_decode(z), all_u16)

    tiled = np.tile(all_u16, (8, 1))
    r = rans_lohi_encode(tiled)
    if r is not None:
        assert np.array_equal(rans_lohi_decode(r, tiled.shape[0], tiled.shape[1]), tiled)

    rand_u16 = np.frombuffer(os.urandom(256 * 256 * 2), dtype=np.uint16).reshape(256, 256)
    assert rans_lohi_encode(rand_u16) is None
