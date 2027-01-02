"""Standalone v60.0 tests for heterogeneous supercluster planning, adaptive NXAC codec, and bandwidth audit."""

from __future__ import annotations

import ast
import math
import pathlib
import sys

import numpy as np
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nexus.cloud.supercluster import (
    ADAPTIVE_NXAC_MODES,
    ActivationWireCodec,
    AdaptiveCodecDecision,
    ClusterBandwidthAudit,
    HeteroClusterPlanner,
    HeteroSplitPlan,
    LocalCloudSuperCluster,
    WeakNodeProfile,
    build_cluster_bandwidth_audit,
    plan_heterogeneous_split,
    select_adaptive_nxac_codec,
)
from nexus.core.bandwidth_multipliers import EffectiveBandwidthAudit, PHYSICAL_LIMITS_NOTE


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float64).ravel()
    bv = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom <= 1e-12:
        return 1.0 if float(np.max(np.abs(av - bv))) <= 1e-12 else 0.0
    return float(np.dot(av, bv) / denom)


def test_split_planner_single_node_minimizes_comm() -> None:
    nodes = [
        WeakNodeProfile("edge-small", ram_mb=16.0, vram_mb=0.0, cpu_gflops=10.0, net_bw_mbps=20.0),
        WeakNodeProfile("ws-big", ram_mb=64.0, vram_mb=64.0, cpu_gflops=200.0, net_bw_mbps=1000.0),
    ]
    sizes = [4 * 1024 * 1024] * 8  # 32 MiB total fits cleanly on ws-big (96 MiB usable)

    plan_auto = plan_heterogeneous_split(nodes, sizes, hidden_dim=256, strategy="auto")
    plan_min = plan_heterogeneous_split(nodes, sizes, hidden_dim=256, strategy="min_comm")

    assert isinstance(plan_auto, HeteroSplitPlan)
    assert plan_auto.strategy == "single_node"
    assert len(plan_auto.stages) == 1
    assert plan_auto.stages[0].primary_node == "ws-big"
    assert plan_auto.stages[0].standby_node == "edge-small"
    assert plan_auto.stages[0].nvme_stream is False
    assert plan_auto.total_cross_node_raw_bytes_per_tok == 0
    assert plan_auto.total_cross_node_wire_bytes_per_tok == 0
    assert plan_min.strategy == "single_node"
    assert plan_min.total_cross_node_raw_bytes_per_tok == 0


def test_split_planner_hetero_pipeline_respects_caps_and_weights() -> None:
    # Usable caps (75%): n0=12 MiB, n1=24 MiB, n2=48 MiB -> total 84 MiB
    nodes = [
        WeakNodeProfile("n0-weak", ram_mb=16.0, vram_mb=0.0, cpu_gflops=10.0, net_bw_mbps=100.0),
        WeakNodeProfile("n1-mid", ram_mb=32.0, vram_mb=0.0, cpu_gflops=40.0, net_bw_mbps=200.0),
        WeakNodeProfile("n2-gpu", ram_mb=32.0, vram_mb=32.0, cpu_gflops=160.0, net_bw_mbps=1000.0),
    ]
    sizes = [4 * 1024 * 1024] * 16  # 64 MiB total > single node 48 MiB, < aggregate 84 MiB

    # Auto packs onto fewest fitting nodes (n2-gpu + n1-mid -> 1 boundary hop)
    auto_plan = plan_heterogeneous_split(nodes, sizes, hidden_dim=512, strategy="auto", replication=2)
    assert auto_plan.strategy == "pipeline"
    assert auto_plan.nvme_streamed_stages == 0
    assert len(auto_plan.stages) == 2
    assert auto_plan.pipeline_boundary_raw_bytes_per_tok == 512 * 4
    assert auto_plan.tensor_allreduce_raw_bytes_per_tok == 0
    assert auto_plan.total_cross_node_raw_bytes_per_tok == 512 * 4
    by_node = {st.primary_node: st.stage_bytes for st in auto_plan.stages}
    assert by_node["n2-gpu"] > by_node["n1-mid"]

    # Explicit pipeline uses all 3 nodes with contiguous coverage and cap compliance
    pp_plan = HeteroClusterPlanner.plan_heterogeneous_split(
        nodes, sizes, hidden_dim=512, strategy="pipeline", replication=2
    )
    assert pp_plan.strategy == "pipeline"
    assert len(pp_plan.stages) == 3
    assert pp_plan.nvme_streamed_stages == 0
    assert pp_plan.pipeline_boundary_raw_bytes_per_tok == 2 * 512 * 4

    covered: list[int] = []
    seen_primaries: set[str] = set()
    cap_map = {n.node_id: n.usable_bytes for n in nodes}
    for st in pp_plan.stages:
        assert st.stage_bytes <= cap_map[st.primary_node]
        assert st.standby_node is not None and st.standby_node != st.primary_node
        assert st.primary_node not in seen_primaries
        seen_primaries.add(st.primary_node)
        covered.extend(range(st.layer_start, st.layer_end))
    assert covered == list(range(16))
    assert pp_plan.node_assignments["n2-gpu"]["assigned_bytes"] >= pp_plan.node_assignments["n1-mid"]["assigned_bytes"]
    assert pp_plan.node_assignments["n1-mid"]["assigned_bytes"] >= pp_plan.node_assignments["n0-weak"]["assigned_bytes"]


def test_split_planner_compute_weight_alpha_shifts_allocation() -> None:
    nodes = [
        WeakNodeProfile("mem-heavy", ram_mb=64.0, vram_mb=0.0, cpu_gflops=10.0, net_bw_mbps=1000.0),
        WeakNodeProfile("cmp-heavy", ram_mb=64.0, vram_mb=0.0, cpu_gflops=200.0, net_bw_mbps=1000.0),
    ]
    sizes = [4 * 1024 * 1024] * 16  # 64 MiB total; each node holds 48 MiB usable

    p_mem = plan_heterogeneous_split(nodes, sizes, hidden_dim=256, strategy="pipeline", compute_weight_alpha=0.0)
    p_cmp = plan_heterogeneous_split(nodes, sizes, hidden_dim=256, strategy="pipeline", compute_weight_alpha=1.0)
    assert p_cmp.node_assignments["cmp-heavy"]["assigned_bytes"] > p_cmp.node_assignments["mem-heavy"]["assigned_bytes"]
    assert p_mem.estimated_load_balance_ratio >= 1.0
    assert p_cmp.estimated_load_balance_ratio >= 1.0


def test_split_planner_tensor_and_hybrid_oversized_layers() -> None:
    # Usable caps: 12 MiB, 24 MiB, 24 MiB -> max single node is 24 MiB.
    nodes = [
        WeakNodeProfile("t0", ram_mb=16.0, vram_mb=0.0, cpu_gflops=20.0, net_bw_mbps=1000.0),
        WeakNodeProfile("t1", ram_mb=16.0, vram_mb=16.0, cpu_gflops=80.0, net_bw_mbps=10000.0),
        WeakNodeProfile("t2", ram_mb=16.0, vram_mb=16.0, cpu_gflops=80.0, net_bw_mbps=10000.0),
    ]
    # Layer 2 is 40 MiB (> 24 MiB max single node, fits across t1+t2 = 48 MiB!)
    sizes = [4 * 1024 * 1024, 4 * 1024 * 1024, 40 * 1024 * 1024, 4 * 1024 * 1024]

    plan = plan_heterogeneous_split(
        nodes, sizes, hidden_dim=1024, syncs_per_layer=2, strategy="auto", allow_tensor_split=True, replication=2
    )
    assert plan.strategy == "hybrid"
    assert plan.nvme_streamed_stages == 0

    tp_stages = [s for s in plan.stages if s.split_mode == "tensor"]
    assert len(tp_stages) == 1
    tp_st = tp_stages[0]
    assert tp_st.layer_start == 2 and tp_st.layer_end == 3
    assert len(tp_st.tensor_shards) == 2
    assert {sh.node_id for sh in tp_st.tensor_shards} == {"t1", "t2"}
    assert tp_st.standby_node == "t0"
    assert sum(sh.weight_bytes for sh in tp_st.tensor_shards) == 40 * 1024 * 1024
    assert tp_st.tensor_shards[0].dim_start == 0
    assert tp_st.tensor_shards[-1].dim_end == 1024
    for i in range(len(tp_st.tensor_shards) - 1):
        assert tp_st.tensor_shards[i].dim_end == tp_st.tensor_shards[i + 1].dim_start
    for sh in tp_st.tensor_shards:
        assert sh.weight_bytes <= sh.node_usable_bytes
        assert sh.nvme_stream is False

    # Exact ring all-reduce formula: 1 layer * 2 syncs * 2*(tp-1)/tp * (hidden_dim * 4)
    expected_ar = 1 * 2 * int(round(2.0 * (2 - 1) / 2.0 * (1024 * 4)))
    assert tp_st.allreduce_raw_bytes_per_tok == expected_ar
    assert plan.tensor_allreduce_raw_bytes_per_tok == expected_ar

    # Explicit tensor-only strategy over equal oversized layers
    tp_only = plan_heterogeneous_split(
        nodes, [20 * 1024 * 1024] * 2, hidden_dim=512, strategy="tensor", max_tp_group_size=3
    )
    assert tp_only.strategy == "tensor"
    assert len(tp_only.stages) == 1
    assert sum(sh.weight_bytes for sh in tp_only.stages[0].tensor_shards) == 40 * 1024 * 1024
    assert tp_only.stages[0].tensor_shards[-1].dim_end == 512

    # When even aggregate cluster RAM is smaller than one layer, nvme_stream MUST be True
    tiny_nodes = [
        WeakNodeProfile("s0", ram_mb=2.0, cpu_gflops=5.0, net_bw_mbps=50.0),
        WeakNodeProfile("s1", ram_mb=2.0, cpu_gflops=5.0, net_bw_mbps=50.0),
    ]
    overflow = plan_heterogeneous_split(tiny_nodes, [16 * 1024 * 1024], hidden_dim=128, strategy="tensor")
    assert overflow.nvme_streamed_stages == 1
    assert all(sh.nvme_stream for sh in overflow.stages[0].tensor_shards)

    # Empty layers & validation errors
    empty_plan = plan_heterogeneous_split(nodes, [], hidden_dim=128)
    assert empty_plan.stages == () and empty_plan.total_model_bytes == 0
    with pytest.raises(ValueError):
        plan_heterogeneous_split([], [1024])
    with pytest.raises(ValueError):
        plan_heterogeneous_split(nodes, [1024], strategy="invalid_mode")
    with pytest.raises(ValueError):
        plan_heterogeneous_split(nodes, [1024], compute_weight_alpha=1.5)


def test_split_planner_json_serializable_and_legacy_compat() -> None:
    nodes = [
        WeakNodeProfile("p0", ram_mb=4.0, cpu_gflops=4.0, net_bw_mbps=10.0),
        WeakNodeProfile("p1", ram_mb=8.0, cpu_gflops=12.0, net_bw_mbps=100.0),
        WeakNodeProfile("p2", ram_mb=12.0, cpu_gflops=24.0, net_bw_mbps=1000.0),
    ]
    legacy = HeteroClusterPlanner.plan(nodes, [2 * 1024 * 1024] * 6, replication=2)
    assert len(legacy) >= 1 and all(st.standby_node is not None for st in legacy)
    assert HeteroClusterPlanner.select_net_mode(10.0) == "fwht_e8"
    assert HeteroClusterPlanner.select_net_mode(30.0) == "fwht_nxq4"
    assert HeteroClusterPlanner.select_net_mode(100.0) == "int8_g32"
    assert HeteroClusterPlanner.select_net_mode(1000.0) == "bf16"
    assert HeteroClusterPlanner.select_net_mode(10000.0) == "fp32"

    d = plan_heterogeneous_split(nodes, [2 * 1024 * 1024] * 6, hidden_dim=64).to_dict()
    assert "stages" in d and "total_cross_node_raw_bytes_per_tok" in d
    assert "estimated_load_balance_ratio" in d and "node_assignments" in d


def test_adaptive_nxac_codec_tiers_and_tradeoffs() -> None:
    # Check decisions across <20 Mbps -> 10 GbE LAN tiers
    d_10 = select_adaptive_nxac_codec(10.0, rtt_ms=15.0, rows=16, cols=1024, temporal_delta_eligible=False)
    d_10_delta = select_adaptive_nxac_codec(
        10.0, rtt_ms=15.0, rows=16, cols=1024, active_frac=0.20, temporal_delta_eligible=True
    )
    d_50 = select_adaptive_nxac_codec(50.0, rtt_ms=5.0, rows=16, cols=1024, temporal_delta_eligible=False)
    d_100 = select_adaptive_nxac_codec(100.0, rtt_ms=2.0, rows=16, cols=1024, temporal_delta_eligible=False)
    d_100_delta = select_adaptive_nxac_codec(
        100.0, rtt_ms=2.0, rows=16, cols=1024, active_frac=0.20, temporal_delta_eligible=True
    )
    d_1g = select_adaptive_nxac_codec(1000.0, rtt_ms=0.5, rows=16, cols=1024, temporal_delta_eligible=True)
    d_10g = select_adaptive_nxac_codec(10000.0, rtt_ms=0.1, rows=16, cols=1024, temporal_delta_eligible=True)

    for dec in (d_10, d_10_delta, d_50, d_100, d_100_delta, d_1g, d_10g):
        assert isinstance(dec, AdaptiveCodecDecision)
        assert dec.mode in ADAPTIVE_NXAC_MODES
        assert dec.cpu_cost_source == "modeled_default"
        assert dec.estimated_total_step_ms == pytest.approx(
            dec.estimated_wire_tx_ms + dec.estimated_codec_cpu_ms, abs=1e-5
        )
        assert dec.estimated_compression_ratio > 1.0
        assert dec.estimated_wire_bytes < dec.raw_bytes

    assert d_10.mode == "fwht_e8"
    assert d_10_delta.mode == "fwht_e8_delta"
    assert d_50.mode == "fwht_nxq4"
    assert d_100.mode == "fwht_nxq4"
    assert d_100_delta.mode == "fwht_e8_delta"
    assert d_1g.mode == "int8_g32"
    assert d_10g.mode == "int8_g32"

    # Strict wire-byte ordering across the 4 adaptive modes
    cand_map = {c["mode"]: c["wire_bytes"] for c in d_10_delta.candidates}
    assert (
        cand_map["fwht_e8_delta"]
        < cand_map["fwht_e8"]
        < cand_map["fwht_nxq4"]
        < cand_map["int8_g32"]
        < d_10_delta.raw_bytes
    )

    # Keyframe and high active_frac disable delta in favor of non-delta codec
    d_kf = select_adaptive_nxac_codec(
        10.0, rtt_ms=10.0, rows=16, cols=1024, active_frac=0.10, temporal_delta_eligible=True, is_keyframe=True
    )
    assert d_kf.mode == "fwht_e8"
    d_hot = select_adaptive_nxac_codec(
        10.0, rtt_ms=10.0, rows=16, cols=1024, active_frac=0.90, temporal_delta_eligible=True
    )
    assert d_hot.mode == "fwht_e8"

    # CPU budget, compression floor, cold_cwnd, and measured overrides
    d_cpu_cap = select_adaptive_nxac_codec(10.0, rtt_ms=10.0, rows=16, cols=1024, cpu_budget_ms=0.25)
    assert d_cpu_cap.mode == "int8_g32"
    d_ratio_floor = select_adaptive_nxac_codec(10000.0, rtt_ms=0.1, rows=16, cols=1024, min_compression_ratio=10.0)
    assert d_ratio_floor.mode == "fwht_e8"
    d_measured = select_adaptive_nxac_codec(
        10.0,
        rtt_ms=10.0,
        rows=16,
        cols=1024,
        measured_cpu_ms_by_mode={"fwht_e8": 50.0, "fwht_nxq4": 0.5, "int8_g32": 0.1},
    )
    assert d_measured.mode == "fwht_nxq4"
    assert d_measured.cpu_cost_source == "measured"

    d_cold = select_adaptive_nxac_codec(100.0, rtt_ms=30.0, rows=16, cols=1024, cold_cwnd=True)
    cold_map = {c["mode"]: c["extra_rtts"] for c in d_cold.candidates}
    assert cold_map["int8_g32"] >= 1
    assert cold_map["fwht_e8"] == 0

    with pytest.raises(ValueError):
        select_adaptive_nxac_codec(0.0)
    with pytest.raises(ValueError):
        select_adaptive_nxac_codec(100.0, rtt_ms=-1.0)
    with pytest.raises(ValueError):
        select_adaptive_nxac_codec(100.0, active_frac=1.2)
    with pytest.raises(ValueError):
        select_adaptive_nxac_codec(100.0, cpu_budget_ms=0.001)


def test_cluster_bandwidth_audit_integrity_and_invariance() -> None:
    nodes = [
        WeakNodeProfile("a", ram_mb=16.0, disk_bw_gbps=1.5, cpu_gflops=10.0, net_bw_mbps=1000.0),
        WeakNodeProfile("b", ram_mb=32.0, disk_bw_gbps=2.5, cpu_gflops=40.0, net_bw_mbps=1000.0),
    ]
    sizes = [16 * 1024 * 1024] * 4  # 64 MiB total; forces 2-node pipeline split
    split = plan_heterogeneous_split(nodes, sizes, hidden_dim=1024, strategy="pipeline")

    # Omitted node_local_bus_gbps must honestly disclose disk_bw_gbps source (never fabricated!)
    audit_profile = build_cluster_bandwidth_audit(
        nodes,
        baseline_bytes_per_tok=float(sum(sizes)),
        split_plan=split,
        hidden_dim=1024,
        lan_bw_mbps=1000.0,
    )
    assert isinstance(audit_profile.as_effective_bandwidth_audit(), EffectiveBandwidthAudit)
    assert audit_profile.local_bus_source == "node_profile_disk_bw_gbps"
    assert audit_profile.local_bus_measured is False
    assert audit_profile.aggregate_local_bus_gbps == pytest.approx(4.0, abs=1e-9)
    # Exact SI conversion: 1000 Mbps = 0.125 GB/s = 125_000_000 B/s
    assert audit_profile.physical_lan_bw_gbytes_s == pytest.approx(0.125, abs=1e-12)
    assert audit_profile.physical_lan_ceiling_tok_s == pytest.approx(125_000_000.0 / (1024 * 4), abs=1e-6)
    assert audit_profile.physical_limits_note.startswith(PHYSICAL_LIMITS_NOTE)

    # Partial vs full caller-supplied local bus measurements
    audit_mixed = build_cluster_bandwidth_audit(
        nodes,
        baseline_bytes_per_tok=float(sum(sizes)),
        split_plan=split,
        hidden_dim=1024,
        node_local_bus_gbps={"a": 25.0},
    )
    assert audit_mixed.local_bus_source == "mixed"
    assert audit_mixed.local_bus_measured is False

    base_audit = build_cluster_bandwidth_audit(
        nodes,
        baseline_bytes_per_tok=float(sum(sizes)),
        split_plan=split,
        hidden_dim=1024,
        lan_bw_mbps=1000.0,
        node_local_bus_gbps={"a": 25.0, "b": 55.0},
        wire_mode="fp32",
    )
    boosted_audit = build_cluster_bandwidth_audit(
        nodes,
        baseline_bytes_per_tok=float(sum(sizes)),
        split_plan=split,
        hidden_dim=1024,
        lan_bw_mbps=1000.0,
        node_local_bus_gbps={"a": 25.0, "b": 55.0},
        wire_mode="fwht_e8",
        quant_byte_reduction_x=4.0,
        kv_read_reduction_x=8.0,
        activation_skip_multiplier_x=1.5,
        spec_amortization_x=3.0,
        prefix_reuse_multiplier_x=2.0,
        io_ms=4.0,
        compute_ms=4.0,
        kl_divergence=0.0,
    )
    assert boosted_audit.local_bus_source == "caller_supplied"
    assert boosted_audit.local_bus_measured is True

    # STRICT physical ceiling invariance under ALL software multipliers
    assert boosted_audit.aggregate_audit.raw_physical_bus_gbps == base_audit.aggregate_audit.raw_physical_bus_gbps
    assert (
        boosted_audit.aggregate_audit.physical_bus_ceiling_tok_s
        == base_audit.aggregate_audit.physical_bus_ceiling_tok_s
    )
    assert boosted_audit.physical_lan_bw_mbps == base_audit.physical_lan_bw_mbps
    assert boosted_audit.physical_lan_bw_gbytes_s == base_audit.physical_lan_bw_gbytes_s
    assert boosted_audit.physical_lan_ceiling_tok_s == base_audit.physical_lan_ceiling_tok_s
    assert boosted_audit.bottleneck_physical_ceiling_tok_s == base_audit.bottleneck_physical_ceiling_tok_s

    # Software multipliers increase effective ceilings honestly and preserve KL certificate
    assert boosted_audit.effective_lan_tok_s_ceiling > base_audit.effective_lan_tok_s_ceiling
    assert boosted_audit.effective_cluster_tok_s_ceiling > base_audit.effective_cluster_tok_s_ceiling
    assert boosted_audit.aggregate_audit.kl_exact_certified is True

    # Bottleneck stage switches cleanly between lan_wire (slow LAN) and local_bus (fast LAN)
    slow_lan = build_cluster_bandwidth_audit(
        nodes,
        baseline_bytes_per_tok=1024.0 * 1024.0,
        split_plan=split,
        hidden_dim=1024,
        lan_bw_mbps=1.0,
        node_local_bus_gbps={"a": 25.0, "b": 55.0},
    )
    assert slow_lan.bottleneck_stage == "lan_wire"
    fast_lan = build_cluster_bandwidth_audit(
        nodes,
        baseline_bytes_per_tok=1024.0 * 1024.0 * 64.0,
        split_plan=split,
        hidden_dim=1024,
        lan_bw_mbps=10000.0,
        node_local_bus_gbps={"a": 10.0, "b": 10.0},
    )
    assert fast_lan.bottleneck_stage == "local_bus"

    # Single-node plan has zero LAN bytes and inf LAN ceiling
    solo = plan_heterogeneous_split(nodes[:1], [1024 * 1024], hidden_dim=128, strategy="auto")
    solo_audit = build_cluster_bandwidth_audit(
        nodes[:1],
        baseline_bytes_per_tok=1024.0 * 1024.0,
        split_plan=solo,
        hidden_dim=128,
    )
    assert math.isinf(solo_audit.physical_lan_ceiling_tok_s)
    assert solo_audit.bottleneck_stage == "single_node_local"

    # EffectiveBandwidthAudit-compatible dict surface
    d = boosted_audit.to_dict()
    for key in (
        "raw_physical_bus_gbps",
        "baseline_bytes_per_tok",
        "physical_bus_ceiling_tok_s",
        "effective_tok_s_multiplier_x",
        "effective_decode_tok_s_ceiling",
        "effective_decode_tok_s_with_dma",
        "kl_divergence",
        "kl_exact_certified",
        "physical_lan_bw_mbps",
        "physical_lan_bw_gbytes_s",
        "physical_lan_ceiling_tok_s",
        "per_node_local_bus_gbps",
        "wire_codec_compression_x",
        "effective_cluster_tok_s_ceiling",
        "bottleneck_stage",
        "local_bus_source",
        "local_bus_measured",
        "aggregate_audit",
    ):
        assert key in d


def test_live_hetero_supercluster_adaptive_failover_and_audit() -> None:
    rng = np.random.default_rng(60042)
    nodes = [
        WeakNodeProfile("phone-10m", ram_mb=16.0, vram_mb=0.0, disk_bw_gbps=0.5, cpu_gflops=6.0, net_bw_mbps=10.0),
        WeakNodeProfile("laptop-100m", ram_mb=32.0, vram_mb=0.0, disk_bw_gbps=2.0, cpu_gflops=24.0, net_bw_mbps=100.0),
        WeakNodeProfile("edge-1g", ram_mb=32.0, vram_mb=16.0, disk_bw_gbps=3.0, cpu_gflops=64.0, net_bw_mbps=1000.0),
    ]
    with LocalCloudSuperCluster(
        nodes,
        n_layers=6,
        hidden_dim=64,
        ffn_dim=128,
        replication=2,
        seed=60042,
        lan_rtt_ms=2.0,
    ) as sc:
        # Cluster-integrated helpers use live nodes, slab sizes, and hidden_dim
        sp = sc.plan_heterogeneous_split(strategy="pipeline")
        assert isinstance(sp, HeteroSplitPlan)
        assert sp.total_model_bytes == sc._slab_store.total_bytes
        dec = sc.select_adaptive_nxac_codec(10.0)
        assert dec.mode == "fwht_e8" and dec.cols == 64

        x1 = rng.standard_normal((4, 64)).astype(np.float32)
        x2 = (x1 + np.float32(0.01) * rng.standard_normal((4, 64)).astype(np.float32)).astype(np.float32)

        # Exact FP32 parity across R=2 chaos failover
        y_ref = sc.forward_pipeline(x1, compression="fp32")
        sc.kill_worker("phone-10m")
        y_after = sc.forward_pipeline(x1, compression="fp32")
        assert float(np.max(np.abs(y_after - y_ref))) == 0.0
        assert int(sc.status()["failover_events"]) >= 1

        # Adaptive compression end-to-end TCP pass with surviving workers + delta reset
        y_ad1 = sc.forward_pipeline(x1, compression="adaptive")
        y_ad2 = sc.forward_pipeline(x2, compression="adaptive")
        assert np.all(np.isfinite(y_ad1)) and np.all(np.isfinite(y_ad2))
        assert _cosine(y_ref, y_ad1) >= 0.94
        sc.reset_delta_state()

        # Live audit reflects dead node count and real measured wire compression ratio
        aud = sc.cluster_bandwidth_audit(spec_amortization_x=2.0, kl_divergence=0.0)
        assert isinstance(aud, ClusterBandwidthAudit)
        assert isinstance(aud.as_effective_bandwidth_audit(), EffectiveBandwidthAudit)
        assert aud.dead_node_count == 1
        assert aud.active_node_count == 2
        assert aud.measured_wire_compression_ratio is not None and aud.measured_wire_compression_ratio > 1.0
        assert aud.local_bus_source == "node_profile_disk_bw_gbps"
        assert aud.local_bus_measured is False

        # All legacy status keys remain intact
        st = sc.status()
        for k in (
            "status",
            "active_workers",
            "dead_workers",
            "stages",
            "wire_compression_ratio",
            "failover_events",
            "mac_algorithm",
        ):
            assert k in st


def test_nxac_codec_roundtrip_and_zero_sleep_ast() -> None:
    rng = np.random.default_rng(60099)
    x = rng.standard_normal((4, 128)).astype(np.float32)
    codec = ActivationWireCodec()
    for mode in ("int8_g32", "fwht_nxq4", "fwht_e8"):
        pkt = codec.encode(x, mode=mode, seq=7)
        dec, meta = codec.decode(pkt)
        assert meta["mode"] == mode and meta["mac_algorithm"] == "BLAKE2b-128"
        assert _cosine(x, dec) >= 0.94

    # AST zero-sleep audit across both owned files
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    for rel in (pathlib.Path("nexus/cloud/supercluster.py"), pathlib.Path("bench/test_cloud_v60.py")):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "sleep":
                    if isinstance(fn.value, ast.Name) and fn.value.id in ("time", "asyncio"):
                        pytest.fail(f"Forbidden {fn.value.id}.sleep() in {rel}")
