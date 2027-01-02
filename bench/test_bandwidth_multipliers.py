"""Standalone pytest suite for nexus.core.bandwidth_multipliers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nexus.core.bandwidth_multipliers import (
    PHYSICAL_LIMITS_NOTE,
    KvPageIndex,
    LowRankKeySketch,
    LutQuantMatrix,
    MultiTokenReadAmortizer,
    OnlineSparsityPredictor,
    SparseKvPageSelector,
    build_effective_bandwidth_audit,
    empirical_kl_divergence,
)
from nexus.core.verify import SpecTree


# ---------------------------------------------------------------------------
# 1. SparseKvPageSelector (min/max page-bound sparse KV)
# ---------------------------------------------------------------------------
def test_sparse_kv_upper_bound_monotonicity_and_needle_recall() -> None:
    rng = np.random.default_rng(42)
    n_tok, page_size, head_dim = 2048, 16, 64
    keys = rng.normal(0.0, 0.2, size=(n_tok, head_dim)).astype(np.float32)
    values = rng.normal(0.0, 1.0, size=(n_tok, head_dim)).astype(np.float32)
    query = rng.normal(0.0, 1.0, size=(head_dim,)).astype(np.float32)
    query /= np.linalg.norm(query)

    # Plant two strong needle tokens (logit ~11.0 after 1/sqrt(64) scaling).
    needle_positions = [325, 1140]
    for pos in needle_positions:
        keys[pos] = query * 88.0 + rng.normal(0.0, 0.05, size=(head_dim,)).astype(np.float32)
        values[pos] = rng.normal(3.0, 0.1, size=(head_dim,)).astype(np.float32)

    idx = KvPageIndex.from_keys(keys, page_size=page_size, sink_pages=1, local_pages=1)
    selector = SparseKvPageSelector()

    ub, lb = selector.score_pages(idx, query)
    inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
    for p in range(idx.num_pages):
        s = int(idx.page_starts[p])
        e = s + int(idx.page_lens[p])
        exact_page_scores = (keys[s:e].astype(np.float64) @ query.astype(np.float64)) * inv_sqrt_d
        assert float(np.max(exact_page_scores)) <= float(ub[p]) + 1e-12
        assert float(np.min(exact_page_scores)) >= float(lb[p]) - 1e-12

    res = selector.attend(idx, keys, values, query, budget_pages=8)
    kept = set(int(p) for p in res.selection.kept_pages)
    for pos in needle_positions:
        assert (pos // page_size) in kept

    assert res.selection.kv_skip_ratio >= 0.90
    assert res.selection.byte_reduction_x >= 10.0
    assert res.attn_recall_top_pages >= 0.50
    assert res.softmax_mass_captured >= 0.95
    assert res.cos_sim >= 0.98
    assert math.isfinite(res.max_abs_err)
    assert res.selection.kv_bytes_total_read == (
        res.selection.kv_bytes_read + res.selection.metadata_bytes_read
    )


def test_sparse_kv_edge_cases_and_exact_full_scan() -> None:
    selector = SparseKvPageSelector()

    # Empty cache
    empty_keys = np.empty((0, 32), dtype=np.float32)
    empty_vals = np.empty((0, 32), dtype=np.float32)
    q = np.ones((32,), dtype=np.float32)
    empty_idx = KvPageIndex.from_keys(empty_keys, page_size=16)
    empty_res = selector.attend(empty_idx, empty_keys, empty_vals, q, budget_pages=4)
    assert empty_res.selection.pages_kept == 0
    assert empty_res.cos_sim == 1.0
    assert np.all(empty_res.output == 0.0)

    # Partial trailing page + full-scan parity on flat uniform keys
    rng = np.random.default_rng(7)
    keys = rng.normal(0.0, 0.5, size=(37, 16)).astype(np.float32)
    vals = rng.normal(0.0, 1.0, size=(37, 16)).astype(np.float32)
    q16 = np.zeros((16,), dtype=np.float32)  # zero-norm query
    idx = KvPageIndex.from_keys(keys, page_size=16, sink_pages=1, local_pages=1)
    assert int(idx.page_lens[-1]) == 5

    full_res = selector.attend(idx, keys, vals, q16, budget_pages=100)
    assert full_res.selection.exact_full_scan is True
    assert full_res.selection.kv_skip_ratio == 0.0
    assert full_res.max_abs_err <= 1e-5
    assert full_res.cos_sim >= 0.999999

    # Causal cutoff excludes future pages
    causal_sel = selector.select(idx, np.ones((16,), dtype=np.float32), budget_pages=2, max_q_pos=15)
    assert int(np.max(causal_sel.kept_pages)) == 0

    # Certified mass pruning retains pages honestly on flat scores
    cert_res = selector.attend(
        idx, keys, vals, q16, budget_pages=0, cert_eps_mass=0.05
    )
    assert cert_res.selection.pages_kept == idx.num_pages

    # GQA divisibility & selection
    q_gqa = rng.normal(0.0, 1.0, size=(4, 16)).astype(np.float32)
    gqa_sels = selector.select_gqa([idx, idx], q_gqa, budget_pages=1)
    assert len(gqa_sels) == 2
    with pytest.raises(ValueError, match="divisible"):
        selector.select_gqa([idx, idx], q_gqa[:3], budget_pages=1)

    # Non-finite guards
    bad_keys = keys.copy()
    bad_keys[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        KvPageIndex.from_keys(bad_keys, page_size=16)


# ---------------------------------------------------------------------------
# 2. LowRankKeySketch (pre-RoPE key sketch + sparse value gather)
# ---------------------------------------------------------------------------
def test_low_rank_key_sketch_and_sparse_v_gather() -> None:
    rng = np.random.default_rng(123)
    n_tok, head_dim, rank = 512, 64, 16
    true_r = 8
    u_true = rng.normal(0.0, 1.0, size=(n_tok, true_r))
    v_true = rng.normal(0.0, 0.3, size=(true_r, head_dim))
    keys = (u_true @ v_true).astype(np.float32)
    values = rng.normal(0.0, 1.0, size=(n_tok, head_dim)).astype(np.float32)
    query = (rng.normal(0.0, 1.0, size=(true_r,)) @ v_true).astype(np.float32)

    # Add two orthogonal outlier landmark rows that SVD residual catches exactly.
    outlier_vec = rng.normal(0.0, 1.0, size=(head_dim,)).astype(np.float32)
    keys[100] = keys[100] + outlier_vec * 6.0
    keys[250] = keys[250] + outlier_vec * 5.0

    sketch = LowRankKeySketch.fit(
        keys, rank=rank, outlier_count=4, sink_tokens=4, local_tokens=8
    )
    assert sketch.sketch_byte_reduction_x >= 2.5
    assert 100 in set(int(i) for i in sketch.outlier_indices)
    assert 250 in set(int(i) for i in sketch.outlier_indices)

    res = sketch.attend(query, values, top_k=32, ref_keys=keys)
    assert res.v_skip_ratio >= 0.85
    assert res.cos_sim >= 0.97
    assert math.isfinite(res.max_abs_err)
    assert res.tokens_kept <= 4 + 8 + 4 + 32

    # Clamp rank > min(N, d) and handle N == 0
    tiny = LowRankKeySketch.fit(keys[:4], rank=64)
    assert tiny.rank == 4
    empty_sk = LowRankKeySketch.fit(np.empty((0, 16), dtype=np.float32), rank=8)
    empty_res = empty_sk.attend(np.ones((16,), dtype=np.float32), np.empty((0, 16), dtype=np.float32))
    assert empty_res.tokens_total == 0
    assert empty_res.cos_sim == 1.0


# ---------------------------------------------------------------------------
# 3. OnlineSparsityPredictor (exact tau == 0.0 + opt-in predictor)
# ---------------------------------------------------------------------------
def test_online_sparsity_predictor_exact_and_predicted_modes() -> None:
    rng = np.random.default_rng(99)
    in_dim, inter_dim, out_dim = 128, 512, 128
    w_down = rng.normal(0.0, 0.2, size=(out_dim, inter_dim)).astype(np.float32)

    # Fixed structured routing matrix: each hidden direction excites ~15% neurons
    # with a shared hot cluster + input-dependent cluster.
    hot_idx = np.arange(32)
    cluster_a = np.arange(32, 80)
    cluster_b = np.arange(80, 128)
    dir_vec = rng.normal(0.0, 1.0, size=(in_dim,)).astype(np.float32)
    dir_vec /= np.linalg.norm(dir_vec)

    def sample_pair() -> tuple[np.ndarray, np.ndarray]:
        is_a = bool(rng.random() < 0.5)
        sign = 1.0 if is_a else -1.0
        x = (sign * dir_vec * 2.0 + rng.normal(0.0, 0.15, size=(in_dim,))).astype(np.float32)
        h = np.zeros((inter_dim,), dtype=np.float32)
        h[hot_idx] = rng.uniform(0.5, 2.0, size=hot_idx.size).astype(np.float32)
        active_cluster = cluster_a if is_a else cluster_b
        h[active_cluster] = rng.uniform(0.8, 2.5, size=active_cluster.size).astype(np.float32)
        return x, h

    # Exact mode (tau == 0.0): zero dropped non-zeros, bit-exact reconstruction
    exact_pred = OnlineSparsityPredictor(in_dim, inter_dim, tau=0.0)
    for _ in range(10):
        x, h = sample_pair()
        r = exact_pred.apply_down_proj(w_down, x, h, weight_elem_bytes=2)
        assert r.exact_mode is True
        assert r.certificate.exact_mode is True
        assert r.certificate.dropped_nonzeros == 0
        assert r.bytes_skipped_ratio >= 0.80
        assert r.byte_reduction_x >= 5.0
        assert r.certificate.max_abs_err <= 1e-5
        assert r.certificate.cos_sim >= 0.999999

    # Online predictor mode (keep_k = 128, 75% weight column skip)
    online_pred = OnlineSparsityPredictor(
        in_dim, inter_dim, tau=0.0, hot_fraction=0.25, proj_dim=32, learning_rate=0.2
    )
    for _ in range(50):
        x, h = sample_pair()
        online_pred.observe(x, h)

    skips: list[float] = []
    recalls: list[float] = []
    cos_vals: list[float] = []
    for _ in range(20):
        x, h = sample_pair()
        r = online_pred.apply_down_proj(w_down, x, h, keep_k=128, weight_elem_bytes=2)
        assert r.exact_mode is False
        assert r.certificate.exact_mode is False
        skips.append(r.bytes_skipped_ratio)
        recalls.append(r.certificate.predicted_recall)
        cos_vals.append(r.certificate.cos_sim)
    assert float(np.mean(skips)) >= 0.70
    assert float(np.mean(recalls)) >= 0.90
    assert float(np.mean(cos_vals)) >= 0.97

    # Edge cases: all-zero h, negative tau, dense non-zero h with tau=0.0
    x0, _ = sample_pair()
    r_zero = exact_pred.apply_down_proj(w_down, x0, np.zeros((inter_dim,), dtype=np.float32))
    assert r_zero.bytes_skipped_ratio == 1.0
    assert r_zero.certificate.cos_sim == 1.0
    assert np.all(r_zero.y == 0.0)

    r_dense = exact_pred.apply_down_proj(w_down, x0, np.ones((inter_dim,), dtype=np.float32))
    assert r_dense.bytes_skipped_ratio == 0.0
    assert r_dense.certificate.max_abs_err <= 1e-5

    with pytest.raises(ValueError, match="tau"):
        OnlineSparsityPredictor(in_dim, inter_dim, tau=-0.1)


# ---------------------------------------------------------------------------
# 4. LutQuantMatrix (i2_s, tmac_q2, mxfp4)
# ---------------------------------------------------------------------------
def test_lut_quant_matrix_schemes_and_byte_ratios() -> None:
    rng = np.random.default_rng(2025)
    x = rng.normal(0.0, 1.0, size=(3, 256)).astype(np.float32)

    # Ternary i2_s block-128 & row-scale exact recovery on ternary source
    row_scales = rng.uniform(0.2, 1.5, size=(128, 1)).astype(np.float32)
    trits = rng.choice(np.asarray([-1.0, 0.0, 1.0], dtype=np.float32), size=(128, 256))
    w_tern = trits * row_scales

    m_i2s = LutQuantMatrix.from_float(w_tern, scheme="i2_s", block_size=128)
    a_i2s = m_i2s.audit(w_tern, x)
    assert a_i2s.dequant_cos_sim >= 0.999999
    assert a_i2s.dequant_max_abs_err <= 1e-5
    assert a_i2s.lut_vs_dequant_max_abs_err <= 1e-4
    assert a_i2s.byte_reduction_vs_fp16_x >= 7.0
    assert a_i2s.byte_reduction_vs_bf16_x >= 7.0

    m_i2s_row = LutQuantMatrix.from_float(w_tern, scheme="i2_s", block_size=0)
    a_i2s_row = m_i2s_row.audit(w_tern, x)
    # 256 cols -> 64 B trits + 4 B FP32 scale = 68 B vs 512 B FP16/BF16.
    assert abs(a_i2s_row.byte_reduction_vs_fp16_x - (512.0 / 68.0)) <= 1e-6
    assert a_i2s_row.dequant_cos_sim >= 0.999999
    # 1024 cols -> 256 B trits + 4 B FP32 scale = 260 B vs 2048 B FP16/BF16 (> 7.8x).
    w_tern_wide = rng.choice(np.asarray([-1.0, 0.0, 1.0], dtype=np.float32), size=(16, 1024)) * 0.75
    m_i2s_wide = LutQuantMatrix.from_float(w_tern_wide, scheme="i2_s", block_size=0)
    assert m_i2s_wide.byte_reduction_vs_fp16_x >= 7.8

    # T-MAC 2-bit group-32 LUT (symmetric 2.5 bpw -> 6.4x vs FP16/BF16)
    w_gauss = rng.normal(0.0, 0.5, size=(128, 256)).astype(np.float32)
    m_tmac = LutQuantMatrix.from_float(w_gauss, scheme="tmac_q2")
    a_tmac = m_tmac.audit(w_gauss, x)
    assert a_tmac.lut_vs_dequant_max_abs_err <= 1e-4
    assert a_tmac.byte_reduction_vs_fp16_x >= 6.0
    assert a_tmac.byte_reduction_vs_bf16_x >= 6.0

    # OCP MXFP4 (17 B / 32 elems -> 64/17 == 3.7647x vs FP16/BF16)
    m_mxfp4 = LutQuantMatrix.from_float(w_gauss, scheme="mxfp4")
    a_mxfp4 = m_mxfp4.audit(w_gauss, x)
    assert a_mxfp4.lut_vs_dequant_max_abs_err <= 1e-4
    assert abs(a_mxfp4.byte_reduction_vs_fp16_x - (64.0 / 17.0)) <= 1e-3
    assert a_mxfp4.dequant_cos_sim >= 0.985

    # MXFP4 e == 255 NaN-sentinel guard decodes strictly to 0.0
    m_guard = LutQuantMatrix.from_float(np.ones((4, 32), dtype=np.float32), scheme="mxfp4")
    m_guard.scales[1, 0] = np.uint8(255)
    dq = m_guard.dequant_f32()
    assert np.all(np.isfinite(dq))
    assert np.all(dq[1] == 0.0)

    # Unaligned shape + all-zero matrix + batched matmul
    w_unaligned = rng.normal(0.0, 1.0, size=(65, 130)).astype(np.float32)
    x_unaligned = rng.normal(0.0, 1.0, size=(2, 130)).astype(np.float32)
    for sch in ("i2_s", "tmac_q2", "mxfp4"):
        mu = LutQuantMatrix.from_float(w_unaligned, scheme=sch)
        au = mu.audit(w_unaligned, x_unaligned)
        assert au.lut_vs_dequant_max_abs_err <= 1e-4
        assert au.rows == 65 and au.cols == 130

    zeros = np.zeros((8, 32), dtype=np.float32)
    for sch in ("i2_s", "tmac_q2", "mxfp4"):
        mz = LutQuantMatrix.from_float(zeros, scheme=sch)
        yz = mz.matvec(np.ones((32,), dtype=np.float32))
        assert np.all(yz == 0.0)


# ---------------------------------------------------------------------------
# 5. MultiTokenReadAmortizer (exact KL == 0.0 linear & tree verify)
# ---------------------------------------------------------------------------
def _one_hot_logits(target_tok: int, vocab: int) -> np.ndarray:
    row = np.full((vocab,), -10.0, dtype=np.float64)
    row[int(target_tok)] = 10.0
    return row


def test_multi_token_read_amortizer_repetitive_stream_exact_kl_zero() -> None:
    vocab = 64
    period = 16
    pattern = [(i * 7 + 3) % vocab for i in range(period)]
    stream = pattern * 20  # 320 tokens

    w_bytes = 1_000_000
    amort = MultiTokenReadAmortizer(weight_bytes_single=w_bytes, max_draft_k=6, min_match=2)
    try:
        # Seed prompt with first 48 tokens
        prefix_len = 48
        amort.observe_tokens(stream[:prefix_len])
        emitted_all: list[int] = list(stream[:prefix_len])
        pos = prefix_len
        while pos < len(stream):
            drafts, in_backoff = amort.propose_linear()
            assert in_backoff is False
            m = len(drafts) + 1
            t_logits = np.stack(
                [_one_hot_logits(stream[min(pos + j, len(stream) - 1)], vocab) for j in range(m)],
                axis=0,
            )
            rep = amort.verify_linear_wave(drafts, t_logits, temperature=0.0)
            assert rep.kl_divergence == 0.0
            assert rep.bit_flips == 0
            # Truncate only at stream end
            take = min(len(rep.emitted_tokens), len(stream) - pos)
            assert rep.emitted_tokens[:take] == stream[pos : pos + take]
            emitted_all.extend(rep.emitted_tokens[:take])
            pos += len(rep.emitted_tokens)

        st = amort.stats()
        assert st.kl_divergence == 0.0
        assert st.bit_flips == 0
        assert st.mean_tau >= 3.0
        assert st.bytes_per_emitted_tok <= 0.35 * w_bytes
        assert st.effective_read_multiplier_x >= 2.8
    finally:
        amort.close()


def test_multi_token_read_amortizer_tree_and_backoff() -> None:
    vocab = 32
    pattern = [1, 2, 3, 4, 5, 6, 7, 8]
    stream = pattern * 16
    with MultiTokenReadAmortizer(
        weight_bytes_single=500_000,
        max_draft_k=5,
        warmup_waves=3,
        break_even_tau=1.15,
        backoff_cooldown=4,
    ) as amort:
        amort.observe_tokens(stream[:24])
        tree, backoff = amort.propose_tree(stream[23], max_depth=5, max_alt_branches=2)
        assert backoff is False
        assert tree.num_nodes >= 2
        # Build oracle logits matching the primary branch sequentially.
        t_logits = np.full((tree.num_nodes, vocab), -10.0, dtype=np.float64)
        for i in range(tree.num_nodes):
            expected_next = stream[(23 + tree.depths[i] + 1) % len(stream)]
            t_logits[i, expected_next] = 10.0
        rep = amort.verify_tree_wave(tree, t_logits, temperature=0.0)
        assert rep.kl_divergence == 0.0
        assert rep.bit_flips == 0
        assert len(rep.emitted_tokens) >= 2

        # Trigger break-even backoff on high-entropy mismatches
        amort.reset()
        rng = np.random.default_rng(77)
        saw_backoff = False
        for step in range(20):
            tok = int(rng.integers(0, vocab))
            if step == 0:
                amort.observe_tokens([tok])
            drafts, is_bo = amort.propose_linear()
            if is_bo:
                saw_backoff = True
            t_logits = np.stack([_one_hot_logits(int(rng.integers(0, vocab)), vocab) for _ in range(len(drafts) + 1)])
            r_bo = amort.verify_linear_wave(drafts, t_logits, backoff_active=is_bo)
            assert r_bo.kl_divergence == 0.0
            assert r_bo.bit_flips == 0
        # Force deterministic backoff verification with mismatched draft waves
        amort.reset()
        amort.observe_tokens([1, 2, 3, 4])
        saw_bo_det = False
        for _ in range(10):
            _, is_bo = amort.propose_linear()
            if is_bo:
                saw_bo_det = True
                t_logits = _one_hot_logits(31, vocab)[None, :]
                amort.verify_linear_wave([], t_logits, backoff_active=True)
            else:
                t_logits = np.stack([_one_hot_logits(31, vocab), _one_hot_logits(30, vocab)])
                amort.verify_linear_wave([0], t_logits, backoff_active=False)
        assert saw_bo_det or saw_backoff

        # Reject bad shape / cyclic SpecTree
        with pytest.raises(ValueError, match="target_logits"):
            amort.verify_linear_wave([1, 2], np.zeros((2, vocab), dtype=np.float64))
        bad_tree = SpecTree.create(0)
        bad_tree.token_ids.append(1)
        bad_tree.parents.append(1)  # self-cycle violating parent < idx
        bad_tree.depths.append(1)
        bad_tree.anc_masks.append(3)
        bad_tree.is_sam.append(True)
        bad_tree.children.append([])
        with pytest.raises(ValueError, match="topological"):
            amort.verify_tree_wave(bad_tree, np.zeros((2, vocab), dtype=np.float64))


def test_stochastic_exact_kl_zero_convergence() -> None:
    vocab = 4
    logits = np.asarray([1.8, 0.7, -0.2, -1.0], dtype=np.float64)
    shifted = logits - np.max(logits)
    target_probs = np.exp(shifted) / np.sum(np.exp(shifted))
    rng = np.random.default_rng(314)
    counts = np.zeros((vocab,), dtype=np.int64)
    n_trials = 6000
    with MultiTokenReadAmortizer(weight_bytes_single=100_000) as amort:
        q = np.asarray([0.55, 0.25, 0.15, 0.05], dtype=np.float64)
        for _ in range(n_trials):
            # Sample draft token from the deliberately biased draft distribution q != p.
            d_tok = int(rng.choice(vocab, p=q))
            t_logits = np.stack([logits, logits], axis=0)
            rep = amort.verify_linear_wave(
                [d_tok], t_logits, draft_probs_list=[q], temperature=1.0, rng=rng
            )
            counts[rep.emitted_tokens[0]] += 1
    kl = empirical_kl_divergence(counts, target_probs)
    assert kl < 0.01


# ---------------------------------------------------------------------------
# 6. EffectiveBandwidthAudit (honest physical ceiling vs software multipliers)
# ---------------------------------------------------------------------------
def test_effective_bandwidth_audit_orthogonality_and_honesty() -> None:
    base_audit = build_effective_bandwidth_audit(
        raw_physical_bus_gbps=25.6,
        baseline_bytes_per_tok=1_000_000_000.0,
        weight_fraction=0.80,
        kv_fraction=0.20,
    )
    opt_audit = build_effective_bandwidth_audit(
        raw_physical_bus_gbps=25.6,
        baseline_bytes_per_tok=1_000_000_000.0,
        weight_fraction=0.80,
        kv_fraction=0.20,
        kv_read_reduction_x=10.0,
        activation_skip_multiplier_x=4.0,
        quant_byte_reduction_x=3.764705882352941,
        spec_amortization_x=3.5,
        prefix_reuse_multiplier_x=2.0,
        io_ms=10.0,
        compute_ms=6.0,
        kl_divergence=0.0,
    )

    # Physical ceiling must remain strictly invariant under software multipliers.
    assert opt_audit.physical_bus_ceiling_tok_s == pytest.approx(base_audit.physical_bus_ceiling_tok_s, rel=0.0, abs=1e-12)
    assert opt_audit.physical_bus_ceiling_tok_s == pytest.approx(25.6, rel=0.0, abs=1e-12)

    expected_mult = 1.0 / (
        (0.80 / (3.764705882352941 * 4.0 * 3.5))
        + (0.20 / (10.0 * 2.0 * 3.5))
    )
    assert abs(opt_audit.effective_tok_s_multiplier_x - expected_mult) < 1e-9
    assert opt_audit.async_dma_overlap_efficiency == pytest.approx(0.60, abs=1e-12)
    assert opt_audit.dma_overlap_gain_x == pytest.approx(1.60, abs=1e-12)
    assert opt_audit.kl_exact_certified is True
    assert opt_audit.physical_limits_note == PHYSICAL_LIMITS_NOTE

    # Non-zero KL disables exact certification
    lossy = build_effective_bandwidth_audit(
        raw_physical_bus_gbps=25.6,
        baseline_bytes_per_tok=1e9,
        kl_divergence=0.02,
    )
    assert lossy.kl_exact_certified is False

    # Invalid inputs raise ValueError
    with pytest.raises(ValueError, match="raw_physical_bus_gbps"):
        build_effective_bandwidth_audit(raw_physical_bus_gbps=0.0, baseline_bytes_per_tok=1e6)
    with pytest.raises(ValueError, match="kv_read_reduction_x"):
        build_effective_bandwidth_audit(
            raw_physical_bus_gbps=10.0, baseline_bytes_per_tok=1e6, kv_read_reduction_x=0.5
        )
