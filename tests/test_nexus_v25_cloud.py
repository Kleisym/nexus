"""Comprehensive tests for NEXUS v25.0 x nexter v4.1 (Zero-Loss Local Cloud Cube)."""
from __future__ import annotations

import asyncio
import os
import shutil
import tempfile

import numpy as np
import pytest

from koliti_nexus.cloud.cube import NexusLocalCloudCube
from koliti_nexus.cloud.protocol import (
    NXC1_HDR,
    NXC1_REQ_MAGIC,
    NXC2_REQ_MAGIC,
    NXC2_VERSION,
    OP_MOE_BATCH,
    OP_NEXTER_JOB,
    Nxc1Header,
    f32_to_bf16_u16,
    make_frame,
    pack_moe_batch_payload,
    pack_signed_envelope,
    unpack_moe_batch_payload,
    unpack_signed_envelope,
)
from koliti_nexus.nexter.crdt import (
    ClusterStateCRDT,
    GCounter,
    LWWMap,
    ORSet,
    PNCounter,
    verify_convergence,
)
from koliti_nexus.nexter.planner import (
    compress_breakeven_n,
    moe_spec_gate,
    sigma_nx_phase,
    solve_tier_lp,
    thermal_coupled_guard,
)
from koliti_nexus.nexter.runtime import (
    BitmapRankSelect,
    CRTNTTConvolver,
    EliasFano,
    EntropyGate,
    LSDRadixSorter,
    SparseCSRDispatcher,
    StructuredTelemetryCodec,
    ThrashGuardFSM,
    sha256_bytes,
)
from koliti_nexus.nexter.security import (
    NodeIdentity,
    ReplayGuard,
    generate_cluster_secret,
    hmac_sign,
    hmac_verify,
)
from koliti_nexus.nexter.spec import (
    BLOCK_DESC_STRUCT,
    CANONICAL_NODE,
    CODEC_DELTA_BP_ZSTD,
    FLAG_COMPRESSED,
    FLAG_IMMUTABLE,
    NexterBlockDescriptor,
    NexterVector,
    TierPolicy,
    amat_ns,
    coupling_kappa,
    detect_host_nexter_unit,
    total_raw_capacity_gib,
)


def test_nexter_cat4_monoidal_axioms() -> None:
    """Associativity, unit, and symmetry hold exactly (incl. zero-compute memory node)."""
    eye = NexterVector.identity()
    a = NexterVector(c_fp_tflops=10.0, c_int_tops=20.0, b_rw_gb_s=200.0, m_cap_gib=12.0, l_lat_ns=200.0, e_op_pj=3.0, h_rep_bpb=6.0, tau_sync_ns=2000.0, power_w=90.0, label="GPU")
    b = NexterVector(c_fp_tflops=0.0, c_int_tops=0.0, b_rw_gb_s=40.0, m_cap_gib=32.0, l_lat_ns=80.0, e_op_pj=0.0, h_rep_bpb=8.0, tau_sync_ns=100.0, power_w=10.0, label="RAM")
    c = NexterVector(c_fp_tflops=1.6, c_int_tops=10.0, b_rw_gb_s=35.0, m_cap_gib=1024.0, l_lat_ns=80000.0, e_op_pj=7.76, h_rep_bpb=7.2, tau_sync_ns=5000.0, power_w=90.0, label="NVMe")

    # Identity laws
    ab_l = eye.tensor(a)
    ab_r = a.tensor(eye)
    assert np.isclose(ab_l.m_cap_gib, a.m_cap_gib) and np.isclose(ab_r.e_op_pj, a.e_op_pj)

    # Symmetry
    ab = a.tensor(b)
    ba = b.tensor(a)
    assert np.isclose(ab.e_op_pj, ba.e_op_pj, atol=1e-12)
    assert np.isclose(ab.h_rep_bpb, ba.h_rep_bpb, atol=1e-12)

    # Associativity across zero-compute node B
    lhs = a.tensor(b).tensor(c)
    rhs = a.tensor(b.tensor(c))
    assert np.isclose(lhs.c_fp_tflops, rhs.c_fp_tflops, atol=1e-12)
    assert np.isclose(lhs.m_cap_gib, rhs.m_cap_gib, atol=1e-12)
    assert np.isclose(lhs.power_w or 0.0, rhs.power_w or 0.0, atol=1e-12)
    assert np.isclose(lhs.e_op_pj, rhs.e_op_pj, atol=1e-12)
    assert np.isclose(lhs.h_rep_bpb, rhs.h_rep_bpb, atol=1e-12)
    assert lhs.l_lat_ns == rhs.l_lat_ns == 80000.0

    # Canonical node reference matches R3-R10 (1068.0 GiB raw)
    assert total_raw_capacity_gib(CANONICAL_NODE) == 1068.0
    cn = NexterVector.from_canonical_node(CANONICAL_NODE)
    assert cn.orders_to_landauer is not None
    assert 8.5 < cn.orders_to_landauer < 10.5
    assert 21.5 < (cn.orders_to_margolus_levitin or 0.0) < 23.5
    assert np.isclose(coupling_kappa(2201.45, 221624.2, 1.0), 0.009933, atol=1e-4)


def test_block_descriptor_and_tier_policy() -> None:
    assert BLOCK_DESC_STRUCT.size == 48
    d = NexterBlockDescriptor(
        nexter_id=0xDEADBEEFCAFEBABE,
        logical_size_bytes=65536,
        physical_size_bytes=16384,
        flags=FLAG_IMMUTABLE | FLAG_COMPRESSED,
        codec_id=CODEC_DELTA_BP_ZSTD,
        entropy_q8=128,
        version_epoch=7,
    )
    raw = d.pack()
    assert len(raw) == 48
    d2 = NexterBlockDescriptor.unpack(raw)
    assert d2.nexter_id == d.nexter_id
    assert d2.logical_size_bytes == 65536 and d2.physical_size_bytes == 16384
    assert np.isclose(d2.compression_ratio, 4.0)

    pol = TierPolicy(min_compress_gain=0.08)
    assert pol.should_bypass(7.95)
    assert not pol.should_bypass(4.2)
    assert pol.accepts_compressed(1000, 800)
    assert not pol.accepts_compressed(1000, 950)
    assert amat_ns(0.98, 0.019, 0.001) > 0.0


def test_crdt_laws_and_convergence() -> None:
    g1, g2 = GCounter(), GCounter()
    g1.inc("a", 5)
    g2.inc("b", 7)
    g1.merge(g2)
    g1.merge(g2)  # idempotent
    assert g1.value() == 12

    pn = PNCounter()
    pn.inc("a", 10)
    pn.dec("b", 3)
    assert pn.value() == 7

    m1, m2 = LWWMap(), LWWMap()
    m1.set("k", "old", "n1", ts_ns=10)
    m2.set("k", "new", "n2", ts_ns=20)
    m1.merge(m2)
    assert m1.get("k") == "new"

    s1, s2 = ORSet(), ORSet()
    s1.add("b1", tag="t1")
    s2.add("b1", tag="t2")
    s1.remove("b1")  # removes only t1
    s1.merge(s2)     # add-wins preserves t2
    assert s1.contains("b1")

    c1, c2, c3 = ClusterStateCRDT("n1"), ClusterStateCRDT("n2"), ClusterStateCRDT("n3")
    c1.record_job(2, bytes_saved=1024)
    c1.add_block_owner("blk1", "n1", meta={"sz": 100})
    c2.record_job(3, bytes_saved=2048)
    c2.add_block_owner("blk1", "n2", meta={"sz": 100})
    c3.record_failover(1)

    for a, b in ((c1, c2), (c2, c3), (c3, c1), (c1, c2)):
        a.merge(b)
        b.merge(a)
    assert verify_convergence([c1, c2, c3])
    assert c1.jobs_completed.value() == 5
    assert c1.bytes_saved.value() == 3072
    assert c1.owners_of("blk1") == ["n1", "n2"]


def test_security_auth_and_replay_guard() -> None:
    ident = NodeIdentity("node-a")
    msg = b"NXC2-TEST-MESSAGE"
    sig = ident.sign(msg)
    assert ident.verify(msg, sig)
    assert not ident.verify(b"TAMPERED", sig)

    sec = generate_cluster_secret()
    h = hmac_sign(sec, msg)
    assert hmac_verify(sec, msg, h)
    assert not hmac_verify(generate_cluster_secret(), msg, h)

    rg = ReplayGuard(max_skew_s=60.0)
    assert rg.check_and_record("n1", 1000.0, now_s=1005.0)
    assert not rg.check_and_record("n1", 1000.0, now_s=1006.0)  # replay
    assert not rg.check_and_record("n2", 500.0, now_s=1006.0)   # stale


def test_planners_lp_sigma_thermal_gate() -> None:
    lp = solve_tier_lp(model_gib=38.0, vram_gib=12.0, ram_gib=32.0)
    assert np.isclose(lp.p_vram + lp.p_ram + lp.p_nvme, 1.0, atol=1e-6)
    assert lp.amat_ns_val > 0.0

    sig_10g = sigma_nx_phase(nodes=4, link="10G_ETH", ai_flop_per_byte=64.0)
    sig_400g = sigma_nx_phase(nodes=4, link="400G_OPT", ai_flop_per_byte=2000.0)
    assert sig_400g.sigma_nx > sig_10g.sigma_nx

    th_sic = thermal_coupled_guard(regime="sic_nf20nm_K75", p_static_300k_1v_w=40.0, v_dd_v=0.38)
    assert th_sic.converged and th_sic.status == "STABLE_SAFE"
    assert th_sic.t_junction_k is not None and 300.0 < th_sic.t_junction_k < 340.0

    assert compress_breakeven_n(1.0, 2.0, 1.0) == 1.0
    assert compress_breakeven_n(1.0, 1.0, 2.0) is None

    g_low = moe_spec_gate(resident_experts=100, total_experts=1000, draft_accept_rate=0.05, draft_len=4)
    g_high = moe_spec_gate(resident_experts=700, total_experts=1000, draft_accept_rate=0.80, draft_len=4)
    assert not g_low["allow_spec"] and g_high["allow_spec"]


def test_nxc2_protocol_and_envelope() -> None:
    assert NXC1_HDR.size == 64
    env = pack_signed_envelope({"op": "test", "n": 42}, b"\x01\x02\x03\x04")
    meta, raw = unpack_signed_envelope(env)
    assert meta == {"op": "test", "n": 42} and raw == b"\x01\x02\x03\x04"

    hdr_b, body_b = make_frame(magic=NXC2_REQ_MAGIC, op=OP_NEXTER_JOB, req_id=7, payload=env, compute_crc=True)
    h = Nxc1Header.unpack(hdr_b)
    assert h.ver == NXC2_VERSION and h.req_id == 7 and h.payload_len == len(body_b)

    tok_ids = np.array([0, 3, 7], dtype=np.uint16)
    r_slot = np.array([0, 0, 1, 2], dtype=np.uint16)
    r_exp = np.array([12, 44, 12, 99], dtype=np.uint16)
    r_w = np.array([0.4, 0.6, 1.0, 0.5], dtype=np.float32)
    x_u16 = f32_to_bf16_u16(np.arange(3 * 64, dtype=np.float32).reshape(3, 64) * 0.1)
    p = pack_moe_batch_payload(tok_ids, r_slot, r_exp, r_w, x_u16)
    t2, s2, e2, w2, x2 = unpack_moe_batch_payload(p, 3, 64, 4)
    assert np.array_equal(t2, tok_ids) and np.array_equal(s2, r_slot) and np.array_equal(e2, r_exp)
    assert np.allclose(w2, r_w) and np.array_equal(x2, x_u16)

    hdr1, _ = make_frame(magic=NXC1_REQ_MAGIC, op=OP_MOE_BATCH, req_id=9, payload=p, M=3, hidden_dim=64, aux_dim=4)
    assert Nxc1Header.unpack(hdr1).ver == 1


def test_nexter_runtime_core_primitives() -> None:
    rng = np.random.default_rng(7)
    gate = EntropyGate(zstd_level=3, h_high_bpb=7.75)
    assert not gate.probe(os.urandom(16384)).is_compressible

    arr = rng.integers(0, 2**32 - 1, size=8192, dtype=np.uint32)
    _, sorted_out = LSDRadixSorter().dispatch(arr)
    assert np.array_equal(sorted_out, np.sort(arr))

    # Structured telemetry round-trip
    t = np.arange(1024, dtype=np.int64)
    tele_raw = np.column_stack([t, t * 2, t // 3, (t * 5) % 97]).astype(np.int16).tobytes()
    codec = StructuredTelemetryCodec(zstd_level=3)
    enc = codec.encode_i16(tele_raw, n_ch=4)
    dec = codec.decode_i16(enc, n_frames=1024, n_ch=4)
    assert dec == tele_raw

    # ThrashGuard bypass FSM
    fsm = ThrashGuardFSM(h_high_bpb=7.75, suspect_after=1, trip_consecutive=2, cooldown_blocks=2)
    d1, p1 = fsm.decide(os.urandom(16384), gate)
    d2, p2 = fsm.decide(os.urandom(16384), gate)
    d3, p3 = fsm.decide(os.urandom(16384), gate)
    assert d1 == "BYPASS_RAW" and p1 is not None
    assert d2 == "BYPASS_RAW" and p2 is not None and fsm.state == "BYPASS_RAW"
    assert d3 == "BYPASS_RAW" and p3 is None and fsm.probes_skipped == 1


def test_live_3node_nxc2_cloud_cube_e2e() -> None:
    """End-to-end 3-node TCP NXC2 Local Cloud Cube: auth, blocks, Po2C jobs, failover, CRDT."""
    tmp = tempfile.mkdtemp(prefix="nx_e2e_")
    try:
        async def _scenario() -> None:
            cube = NexusLocalCloudCube(
                num_workers=3,
                ram_per_worker_mb=64.0,
                disk_per_worker_mb=128.0,
                threads_per_worker=1,
                enable_native=False,
                require_hmac=True,
                vault_root=tmp,
            )
            snap0 = await cube.start()
            assert snap0["alive_nodes"] == 3
            assert all(p["authenticated"] for p in snap0["peers"])
            assert snap0["pooled_nexter_unit"]["m_cap_gib"] > 0.0

            rng = np.random.default_rng(1234)
            # 1. Replicated zero-loss telemetry block (R=2)
            t = np.arange(4096, dtype=np.int64)
            tele = np.column_stack([t, t // 2, t * 3 // 5, (np.sin(t * 0.05) * 400).astype(np.int64)]).astype(np.int16)
            tele_raw = tele.tobytes()
            put_res = await cube.coordinator.put_nexter_block("e2e-tele", tele_raw, replicas=2, channels=4, dtype="i16")
            assert len(put_res["replicas"]) == 2
            assert put_res["descriptor"]["compression_ratio"] > 1.2

            # 2. Negative control: random incompressible bytes get zero bloat
            urand = os.urandom(16384)
            ur_res = await cube.coordinator.put_nexter_block("e2e-rand", urand, replicas=1)
            assert ur_res["descriptor"]["codec"] == "RAW_BYPASS"
            assert ur_res["descriptor"]["physical_size_bytes"] == len(urand)

            # 3. Distributed sort + entropy probe + bitmap job over Po2C
            unsorted = rng.integers(0, 2**32 - 1, size=16384, dtype=np.uint32)
            sm, sb = await cube.coordinator.dispatch_nexter_job("radix_sort_u32", unsorted.tobytes())
            assert np.array_equal(np.frombuffer(sb, dtype=np.uint32), np.sort(unsorted))
            assert sm["epistemic_tag"] == "[ZERO-LOSS]"

            em, _ = await cube.coordinator.dispatch_nexter_job("entropy_probe", urand)
            assert em["mode"] == "RAW_BYPASS"

            # 4. Kill primary owner of e2e-tele and verify seamless SHA-256-exact replica failover!
            primary = put_res["replicas"][0]
            await cube.kill_worker(primary)
            gm, got_tele = await cube.coordinator.get_nexter_block("e2e-tele", decompress=True)
            assert sha256_bytes(got_tele) == sha256_bytes(tele_raw)
            assert gm["sha256"] == sha256_bytes(tele_raw)
            assert len(cube.coordinator.failover_events) >= 1

            # 5. CRDT gossip convergence across surviving replicas
            sync = await cube.coordinator.sync_crdt_all()
            assert sync["converged"] is True

            # 6. Host unit probe sanity
            hu = detect_host_nexter_unit(label="probe")
            assert hu.m_cap_gib > 0.0
            await cube.stop()

        asyncio.run(_scenario())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
