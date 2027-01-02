"""Standalone test suite for NEXUS v60.0 edge, mobile & resource-limiter budgets.

Validates:
  - All 4 device-tier planners (`mobile_2gb`, `mobile_4gb`, `laptop_8gb`,
    `workstation_multi_gpu`) and `DeviceTierBudget` schema/serialization.
  - Quantization (`mxfp4` 4.25 bpw, `i2_s` 2.125-2.25 bpw) + sparse KV page
    selection (`SparseKvPageSelector`) + activation sparsity
    (`OnlineSparsityPredictor`) byte accounting.
  - Honest ceiling separation: physical LPDDR/DDR/VRAM bus ceilings remain
    strictly invariant to software quantization/sparsity/speculation levers.
  - Full backward compatibility of `DeviceProfile` and `MobileSparseEngine`.
  - New `mobile_2gb` and `mobile_4gb` presets in `scripts/resource_limiter.py`
    without breaking existing presets or self-tests.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nexus.mobile_sparse import (  # noqa: E402
    BPW_FP16,
    BPW_I2_S_B128,
    BPW_I2_S_B256,
    BPW_I2_S_MAX,
    BPW_I2_S_MIN,
    BPW_MXFP4,
    DeviceProfile,
    DeviceTierBudget,
    EDGE_PHYSICAL_LIMITS_NOTE,
    MobileSparseEngine,
    list_edge_tier_names,
    plan_edge_mobile_budget,
)

RL_PATH = REPO_ROOT / "scripts" / "resource_limiter.py"


def _load_resource_limiter() -> Any:
    spec = importlib.util.spec_from_file_location("nexus_rl_test_v60", str(RL_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tier_names_and_defaults() -> None:
    tiers = list_edge_tier_names()
    assert tiers == ("mobile_2gb", "mobile_4gb", "laptop_8gb", "workstation_multi_gpu")

    params = 3_000_000_000
    budgets = {t: plan_edge_mobile_budget(t, params) for t in tiers}
    for name, b in budgets.items():
        assert isinstance(b, DeviceTierBudget)
        assert b.tier == name
        assert b.usable_ram_bytes > 0
        assert b.usable_fast_bytes == b.usable_ram_bytes + b.usable_vram_bytes
        assert b.model_quant_bytes > 0
        assert b.effective_bytes_per_tok > 0
        assert b.physical_bus_ceiling_tok_s > 0.0
        assert b.effective_tok_s_multiplier_x >= 1.0
        assert b.effective_decode_tok_s_ceiling == pytest.approx(
            b.physical_bus_ceiling_tok_s * b.effective_tok_s_multiplier_x,
            rel=1e-6,
        )
        assert "Software cannot physically widen" in b.physical_limits_note
        assert b.physical_limits_note == EDGE_PHYSICAL_LIMITS_NOTE
        d = b.to_dict()
        assert d["tier"] == name
        assert "physical_bus_ceiling_tok_s" in d
        assert "effective_decode_tok_s_ceiling" in d

    assert budgets["mobile_2gb"].zero_ram_kv is True
    assert budgets["mobile_2gb"].core_policy == "big_only"
    assert budgets["mobile_2gb"].quant_bpw == pytest.approx(BPW_I2_S_B256)
    assert budgets["mobile_4gb"].zero_ram_kv is True
    assert budgets["mobile_4gb"].core_policy == "big_only"
    assert budgets["mobile_4gb"].quant_bpw == pytest.approx(BPW_I2_S_B128)
    assert budgets["laptop_8gb"].quant_bpw == pytest.approx(BPW_MXFP4)
    assert budgets["workstation_multi_gpu"].gpu_count >= 2
    assert budgets["workstation_multi_gpu"].fits_in_fast_memory is True
    assert budgets["workstation_multi_gpu"].flash_stream_ceiling_tok_s is None


def test_quantization_bpw_math() -> None:
    params = 1_600_000_000
    b_fp16 = plan_edge_mobile_budget("laptop_8gb", params, quant_scheme="fp16", context_len=512)
    b_mxfp4 = plan_edge_mobile_budget("laptop_8gb", params, quant_scheme="mxfp4", context_len=512)
    b_i2_128 = plan_edge_mobile_budget("mobile_4gb", params, quant_scheme="i2_s_b128", context_len=512)
    b_i2_256 = plan_edge_mobile_budget("mobile_2gb", params, quant_scheme="i2_s_b256", context_len=512)

    assert BPW_MXFP4 == pytest.approx(4.25)
    assert BPW_I2_S_MIN == pytest.approx(2.125)
    assert BPW_I2_S_MAX == pytest.approx(2.25)

    assert b_fp16.quant_bpw == pytest.approx(BPW_FP16)
    assert b_fp16.model_quant_bytes == params * 2
    assert b_fp16.quant_byte_reduction_vs_fp16_x == pytest.approx(1.0)

    assert b_mxfp4.model_quant_bytes == int(round(params * (4.25 / 8.0)))
    assert b_mxfp4.quant_byte_reduction_vs_fp16_x == pytest.approx(16.0 / 4.25, rel=1e-6)

    assert b_i2_128.model_quant_bytes == int(round(params * (2.25 / 8.0)))
    assert b_i2_128.quant_byte_reduction_vs_fp16_x == pytest.approx(16.0 / 2.25, rel=1e-6)

    assert b_i2_256.model_quant_bytes == int(round(params * (2.125 / 8.0)))
    assert b_i2_256.quant_byte_reduction_vs_fp16_x == pytest.approx(16.0 / 2.125, rel=1e-6)
    assert b_i2_256.model_quant_bytes < b_i2_128.model_quant_bytes < b_mxfp4.model_quant_bytes < b_fp16.model_quant_bytes

    # Default alias `i2_s` stays within the documented 2.125-2.25 bpw envelope.
    b_i2_def = plan_edge_mobile_budget("mobile_4gb", params, quant_scheme="i2_s", context_len=512)
    assert BPW_I2_S_MIN <= b_i2_def.quant_bpw <= BPW_I2_S_MAX


def test_sparse_kv_and_predictor_measured_integration() -> None:
    rng = np.random.default_rng(7)
    n_tok = 256
    head_dim = 64
    keys = rng.standard_normal((n_tok, head_dim), dtype=np.float32)
    query = rng.standard_normal((head_dim,), dtype=np.float32)

    in_dim = 32
    inter_dim = 128
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    hot_idx = np.arange(0, 24)
    for _ in range(10):
        x = rng.standard_normal((in_dim,), dtype=np.float32)
        h = np.zeros((inter_dim,), dtype=np.float32)
        h[hot_idx] = rng.standard_normal((hot_idx.size,), dtype=np.float32)
        samples.append((x, h))

    b = plan_edge_mobile_budget(
        "mobile_4gb",
        2_000_000_000,
        context_len=n_tok,
        num_layers=16,
        num_kv_heads=4,
        head_dim=head_dim,
        kv_page_size=16,
        kv_budget_pages=2,
        kv_sink_pages=1,
        kv_local_pages=1,
        kv_elem_bytes=2.0,
        sample_keys=keys,
        sample_query=query,
        predictor_samples=samples,
        predictor_tau=0.0,
    )

    assert b.kv_selector_measured is True
    assert b.kv_selector_backend == "SparseKvPageSelector"
    assert b.kv_pages_total == 16
    assert b.kv_pages_kept == 4
    assert b.kv_bytes_active_read < b.kv_bytes_full_resident
    assert b.kv_bytes_total_read == b.kv_bytes_active_read + b.kv_metadata_bytes
    assert b.kv_skip_ratio == pytest.approx(0.75, abs=1e-6)

    assert b.sparsity_predictor_measured is True
    assert b.sparsity_predictor_backend == "OnlineSparsityPredictor"
    assert b.ffn_active_fraction == pytest.approx(24.0 / 128.0, abs=1e-6)
    assert b.activation_sparsity == pytest.approx(1.0 - 24.0 / 128.0, abs=1e-6)
    assert b.ffn_sparse_read_bytes_per_tok < b.ffn_dense_read_bytes_per_tok
    assert b.activation_skip_multiplier_x == pytest.approx(128.0 / 24.0, rel=1e-6)

    # Zero-RAM KV budget holds active KV + metadata instead of full KV history.
    assert b.kv_ram_bytes_budget == b.kv_bytes_total_read
    assert b.kv_ram_bytes_budget < b.kv_bytes_full_resident


def test_honest_ceiling_invariance_to_software_levers() -> None:
    params = 8_000_000_000
    base = plan_edge_mobile_budget(
        "mobile_2gb",
        params,
        quant_scheme="fp16",
        context_len=2048,
        kv_page_size=16,
        kv_budget_pages=128,
        kv_elem_bytes=2.0,
        activation_sparsity=0.0,
        spec_amortization_x=1.0,
        prefix_reuse_multiplier_x=1.0,
    )
    opt = plan_edge_mobile_budget(
        "mobile_2gb",
        params,
        quant_scheme="i2_s_b256",
        context_len=2048,
        kv_page_size=16,
        kv_budget_pages=4,
        kv_elem_bytes=1.0,
        activation_sparsity=0.75,
        spec_amortization_x=2.5,
        prefix_reuse_multiplier_x=2.0,
    )

    # Physical bus rate and raw FP16 physical ceiling MUST NEVER change under software optimizations.
    assert opt.ram_bw_gbs == base.ram_bw_gbs
    assert opt.primary_bus_bw_gbs == base.primary_bus_bw_gbs
    assert opt.baseline_fp16_bytes_per_tok == base.baseline_fp16_bytes_per_tok
    assert opt.physical_bus_ceiling_tok_s == pytest.approx(base.physical_bus_ceiling_tok_s, rel=1e-9)

    # Software multipliers legitimately raise effective decode ceiling strictly by lowering bytes/tok.
    assert opt.effective_bytes_per_tok < base.effective_bytes_per_tok
    assert opt.effective_tok_s_multiplier_x > base.effective_tok_s_multiplier_x
    assert opt.effective_decode_tok_s_ceiling > base.effective_decode_tok_s_ceiling
    assert opt.bandwidth_audit is not None
    assert opt.bandwidth_audit["physical_bus_ceiling_tok_s"] == pytest.approx(
        base.physical_bus_ceiling_tok_s,
        rel=1e-9,
    )
    assert opt.bandwidth_audit["kl_exact_certified"] is True

    # Spillover on 2 GiB mobile must report a separate finite flash streaming ceiling.
    assert opt.fits_in_fast_memory is False
    assert opt.flash_stream_bytes_per_tok > 0
    assert opt.flash_stream_ceiling_tok_s is not None
    assert opt.flash_stream_ceiling_tok_s > 0.0
    assert opt.estimated_decode_tok_s <= 2.5 * opt.flash_stream_ceiling_tok_s * 1.0001


def test_mobile_sparse_backward_compatibility() -> None:
    presets = DeviceProfile.presets()
    assert {"smartphone_6gb", "smartphone_12gb", "laptop_8gb", "pc_16gb", "workstation_64gb"}.issubset(presets)
    assert DeviceProfile.resolve("laptop_8gb").ram_gb == 8.0
    assert "ram_gb" in DeviceProfile.resolve("smartphone_6gb").to_dict()

    rng = np.random.default_rng(11)
    h_dim, i_dim = 32, 64
    wg = rng.standard_normal((i_dim, h_dim), dtype=np.float32) * 0.2
    wu = rng.standard_normal((i_dim, h_dim), dtype=np.float32) * 0.2
    wd = rng.standard_normal((h_dim, i_dim), dtype=np.float32) * 0.2
    x = rng.standard_normal((h_dim,), dtype=np.float32)

    eng = MobileSparseEngine(profile="smartphone_6gb", enable_prefetcher=False)
    y, stats = eng.ffn_forward(x, wg, wu, wd, tau=0.05)
    assert y.shape == (h_dim,)
    assert np.all(np.isfinite(y))
    assert stats["total_neurons"] == i_dim
    assert eng.steps_observed == 1
    hot, cold = eng.partition(inter_dim=i_dim, hot_fraction=0.25)
    assert hot.size + cold.size == i_dim

    layout = MobileSparseEngine.plan_mobile_layout(1_000_000_000, profile="smartphone_6gb")
    assert layout["model_params"] == 1_000_000_000
    assert 0.0 <= layout["hot_neuron_fraction"] <= 1.0
    assert layout["estimated_decode_tok_s"] > 0.0
    eng.close()


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        plan_edge_mobile_budget("unknown_tier", 1_000_000)
    with pytest.raises(ValueError):
        plan_edge_mobile_budget("mobile_2gb", 0)
    with pytest.raises(ValueError):
        plan_edge_mobile_budget("mobile_2gb", 1_000_000, quant_scheme="bogus_q")
    with pytest.raises(ValueError):
        plan_edge_mobile_budget("mobile_2gb", 1_000_000, ffn_fraction=1.2)


def test_resource_limiter_mobile_presets_and_backward_compat() -> None:
    rl = _load_resource_limiter()
    expected_existing = {"ultra_low", "background", "gaming_safe", "balanced", "max"}
    assert expected_existing.issubset(rl.PRESETS.keys())
    assert "mobile_2gb" in rl.PRESETS
    assert "mobile_4gb" in rl.PRESETS

    fake_host_2g = {
        "platform": "linux",
        "is_android": True,
        "isa": "neon",
        "cpu_count": 8,
        "ram_total_mb": 2048,
        "ram_avail_mb": 1400,
        "free_disk_bytes": 4 * 1024 ** 3,
    }
    rb2 = rl.resolve_budget(rl.preset_budget("mobile_2gb", host=fake_host_2g), host=fake_host_2g)
    assert rb2.gpu_mode == "cpu"
    assert rb2.core_policy == "big_only"
    assert rb2.zero_ram_kv is True
    assert rb2.kv_ram_pages == 0
    assert rb2.ram_mb == 1280
    assert rb2.priority == "low"
    assert rb2.cpu_threads == 2
    assert "cpu://neon:2?ram_mb=1280" == rb2.cloud_endpoints

    fake_host_4g = dict(fake_host_2g, ram_total_mb=4096, ram_avail_mb=3000)
    rb4 = rl.resolve_budget(rl.preset_budget("mobile_4gb", host=fake_host_4g), host=fake_host_4g)
    assert rb4.gpu_mode == "cpu"
    assert rb4.core_policy == "big_only"
    assert rb4.zero_ram_kv is True
    assert rb4.kv_ram_pages == 0
    assert rb4.ram_mb == 2816
    assert rb4.priority == "below_normal"
    assert rb4.cpu_threads == 4
    assert "cpu://neon:4?ram_mb=2816" == rb4.cloud_endpoints

    # On a small 1 GiB host, mobile presets stay >= 512 MiB and valid.
    tiny_host = dict(fake_host_2g, ram_total_mb=1024, ram_avail_mb=700, cpu_count=4)
    rb2_tiny = rl.resolve_budget(rl.preset_budget("mobile_2gb", host=tiny_host), host=tiny_host)
    assert 512 <= int(rb2_tiny.ram_mb or 0) <= 1024
    env2 = rl.build_env(rb2_tiny)
    assert env2["NEXUS_DISK_CONTEXT"] == "1"
    assert env2["NEXUS_DISK_CONTEXT_RAM_PAGES"] == "0"
    assert env2["NEXUS_CORE_POLICY"] == "big_only"
    assert env2["CUDA_VISIBLE_DEVICES"] == ""

    # All existing presets still resolve cleanly.
    for name in expected_existing:
        rb = rl.resolve_budget(rl.preset_budget(name, host=fake_host_4g), host=fake_host_4g)
        assert rb.cpu_threads >= 1
        assert rb.cloud_endpoints
