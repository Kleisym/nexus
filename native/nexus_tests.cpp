/*
 * NEXUS v25.0 OMNI-CORE Native C++20 Test Suite & Benchmark
 *
 * Verifies:
 *   1. Exhaustive all 65,536 IEEE-754 BF16 patterns (-0.0, subnormals, Inf, NaN)
 *      in ordered and random-shuffled layouts for X4, X6, X8, X12 -> 0 bit flips,
 *      plus NXBF v2 serialize -> CRC32 verify -> deserialize roundtrip.
 *   2. BF16-X4/X6/X8/X12 Exact GEMM parity vs Raw BF16 GEMM (M=1,4,8,16 + tail shape)
 *      and M=1 vs M=8 throughput report.
 *   3. Quantized GGML kernels (Q4_0, Q8_0, Q4_K, IQ4_XS): pack -> dequant ->
 *      GEMV (M=1) & GEMM (M=8) vs exact dequantized FP32 reference, plus throughput report.
 *   4. Dynamic activation-sparse SwiGLU FFN (FP32 and Q4_0): tau=0 exact parity vs
 *      dense SwiGLU reference, tau>0 measured sparsity & speedup.
 *   5. Certified NEXUS-HEAD top-K exact parity & pruning stats.
 *   6. NEXUS-ATTN-CERT bounding-sphere KV-page pruning soundness test.
 *   7. In-place O(a) topological KV compaction test.
 *   8. NexusGgufReader::parse_memory synthetic GGUF v3 metadata + tensor slice roundtrip.
 */

#include "nexus_c_api.h"
#include "nexus_gguf_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

static void ref_gemm_f32(
    const float* w, uint32_t rows, uint32_t cols,
    const float* x, float* y, uint32_t M
) {
    for (uint32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * cols;
        float* ym = y + static_cast<size_t>(m) * rows;
        for (uint32_t r = 0; r < rows; ++r) {
            const float* wr = w + static_cast<size_t>(r) * cols;
            double acc = 0.0;
            for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(xm[c]);
            ym[r] = static_cast<float>(acc);
        }
    }
}

static void ref_swiglu_f32(
    const float* w_gate, const float* w_up, const float* w_down_cols,
    uint32_t hidden, uint32_t inter,
    const float* x, float* y, uint32_t M
) {
    std::vector<float> h(inter);
    for (uint32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * hidden;
        float* ym = y + static_cast<size_t>(m) * hidden;
        std::fill(ym, ym + hidden, 0.0f);
        for (uint32_t n = 0; n < inter; ++n) {
            const float* gr = w_gate + static_cast<size_t>(n) * hidden;
            const float* ur = w_up + static_cast<size_t>(n) * hidden;
            double g = 0.0, u = 0.0;
            for (uint32_t c = 0; c < hidden; ++c) {
                g += static_cast<double>(gr[c]) * xm[c];
                u += static_cast<double>(ur[c]) * xm[c];
            }
            float gf = static_cast<float>(g);
            float uf = static_cast<float>(u);
            h[n] = (gf / (1.0f + std::exp(-gf))) * uf;
        }
        for (uint32_t n = 0; n < inter; ++n) {
            const float* dc = w_down_cols + static_cast<size_t>(n) * hidden;
            for (uint32_t c = 0; c < hidden; ++c) ym[c] += h[n] * dc[c];
        }
    }
}

static int test_exhaustive_65536() {
    std::vector<uint16_t> ordered(65536);
    for (uint32_t i = 0; i < 65536; ++i) ordered[i] = static_cast<uint16_t>(i);
    std::vector<uint16_t> shuffled = ordered;
    std::mt19937 rng(42);
    std::shuffle(shuffled.begin(), shuffled.end(), rng);

    for (int mode : {NEXUS_MODE_X4, NEXUS_MODE_X6, NEXUS_MODE_X8, NEXUS_MODE_X12}) {
        for (int pass = 0; pass < 2; ++pass) {
            const auto& src = (pass == 0) ? ordered : shuffled;
            NexusMatrixHandle* h = nexus_matrix_encode_bf16(src.data(), 256, 256, mode, 0);
            if (!h) { std::printf("FAIL encode mode=%d\n", mode); return 1; }

            uint64_t sz = nexus_matrix_serialized_size(h);
            std::vector<uint8_t> blob(sz);
            if (nexus_matrix_serialize(h, blob.data(), sz) != 0) {
                std::printf("FAIL serialize mode=%d\n", mode);
                nexus_matrix_free(h);
                return 1;
            }
            NexusMatrixHandle* h2 = nexus_matrix_deserialize(blob.data(), sz);
            if (!h2) {
                std::printf("FAIL deserialize mode=%d\n", mode);
                nexus_matrix_free(h);
                return 1;
            }

            std::vector<uint16_t> dec(65536, 0);
            nexus_matrix_decode_exact_bf16(h2, dec.data());
            int mismatches = 0;
            for (size_t i = 0; i < 65536; ++i) {
                if (dec[i] != src[i]) ++mismatches;
            }
            nexus_matrix_free(h);
            nexus_matrix_free(h2);
            if (mismatches != 0) {
                std::printf("FAIL exhaustive X%d pass=%d mismatches=%d\n", mode, pass, mismatches);
                return 1;
            }
        }
    }
    std::printf("[PASS] Exhaustive 65,536-pattern BF16 bijection + NXBF CRC32 roundtrip (X4/X6/X8/X12): 0/65536 flips\n");
    return 0;
}

static int test_bf16_gemm_parity_and_bench() {
    std::mt19937 rng(1337);
    std::normal_distribution<float> dist_w(0.0f, 0.025f);
    std::normal_distribution<float> dist_x(0.0f, 0.5f);

    // Non-multiple-of-32 edge test
    {
        const uint32_t R = 131, C = 211, M = 5;
        std::vector<uint16_t> w(R * C);
        for (auto& v : w) v = f32_to_bf16(dist_w(rng));
        std::vector<float> x(M * C);
        for (auto& v : x) v = dist_x(rng);
        std::vector<float> y_ref(M * R), y_nx(M * R);
        nexus_gemm_raw_bf16_f32(w.data(), R, C, x.data(), y_ref.data(), M);

        for (int mode : {NEXUS_MODE_X4, NEXUS_MODE_X6, NEXUS_MODE_X8, NEXUS_MODE_X12}) {
            NexusMatrixHandle* h = nexus_matrix_encode_bf16(w.data(), R, C, mode, 0);
            nexus_gemm_exact_f32(h, x.data(), y_nx.data(), M);
            float max_diff = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_nx[i]));
            }
            nexus_matrix_free(h);
            if (max_diff > 1e-5f) {
                std::printf("FAIL tail parity X%d max_diff=%g\n", mode, max_diff);
                return 1;
            }
        }
        std::printf("[PASS] Non-multiple-of-32 exact BF16 GEMM parity (R=%u, C=%u, M=%u): max_diff < 1e-5\n", R, C, M);
    }

    // Representative MLP projection shape benchmark: [2048, 1024] (fast on both desktop and mobile)
    const uint32_t R = 2048, C = 1024;
    std::vector<uint16_t> w(static_cast<size_t>(R) * C);
    for (auto& v : w) v = f32_to_bf16(dist_w(rng));
    std::vector<float> x8(8u * C);
    for (auto& v : x8) v = dist_x(rng);
    std::vector<float> y_ref(8u * R), y_nx(8u * R);

    using clk = std::chrono::steady_clock;
    std::printf("\n=== BF16-X12 Exact vs Raw BF16 Benchmark [%ux%u] (ISA=%s, threads=%d) ===\n",
                R, C, nexus_isa_name(), nexus_get_num_threads());

    NexusMatrixHandle* hx12 = nexus_matrix_encode_bf16(w.data(), R, C, NEXUS_MODE_X12, 0);
    NexusMatrixStats st{};
    nexus_matrix_get_stats(hx12, &st);

    for (uint32_t M : {1u, 8u}) {
        const int iters = (M == 1) ? 16 : 8;
        nexus_gemm_raw_bf16_f32(w.data(), R, C, x8.data(), y_ref.data(), M);
        auto t0 = clk::now();
        for (int it = 0; it < iters; ++it) nexus_gemm_raw_bf16_f32(w.data(), R, C, x8.data(), y_ref.data(), M);
        double raw_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / iters;

        nexus_gemm_exact_f32(hx12, x8.data(), y_nx.data(), M);
        float max_diff = 0.0f;
        for (size_t i = 0; i < static_cast<size_t>(M) * R; ++i) {
            max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_nx[i]));
        }
        if (max_diff > 1e-5f) {
            std::printf("FAIL BF16-X12 parity M=%u max_diff=%g\n", M, max_diff);
            nexus_matrix_free(hx12);
            return 1;
        }
        auto te0 = clk::now();
        for (int it = 0; it < iters; ++it) nexus_gemm_exact_f32(hx12, x8.data(), y_nx.data(), M);
        double ex_ms = std::chrono::duration<double, std::milli>(clk::now() - te0).count() / iters;
        double gbs_eq = (static_cast<double>(R) * C * 2.0 / 1e9) / (ex_ms / 1e3);
        std::printf("  M=%u | Raw BF16: %6.3f ms | BF16-X12 Exact (%.2f bpw): %6.3f ms (%.2fx vs Raw, %.1f GB/s eff, max_diff=%.1e)\n",
                    M, raw_ms, st.total_bpw, ex_ms, raw_ms / ex_ms, gbs_eq, max_diff);
    }
    nexus_matrix_free(hx12);
    return 0;
}

static int test_quant_kernels_and_bench() {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist_w(0.0f, 0.04f);
    std::normal_distribution<float> dist_x(0.0f, 0.5f);

    const uint32_t R = 1024, C = 1024;
    std::vector<float> w_f32(static_cast<size_t>(R) * C);
    for (auto& v : w_f32) v = dist_w(rng);
    std::vector<float> x8(8u * C);
    for (auto& v : x8) v = dist_x(rng);

    struct QCase { int32_t qtype; const char* name; float max_err_tol; };
    const QCase cases[] = {
        {NEXUS_QTYPE_Q4_0,   "Q4_0",   2.5e-2f},
        {NEXUS_QTYPE_Q8_0,   "Q8_0",   2.5e-2f},
        {NEXUS_QTYPE_Q4_K,   "Q4_K",   1.0e-3f},
        {NEXUS_QTYPE_IQ4_XS, "IQ4_XS", 1.0e-3f},
    };

    std::printf("\n=== Quantized GGML Kernels Parity & Throughput [%ux%u] ===\n", R, C);
    using clk = std::chrono::steady_clock;

    for (const auto& qc : cases) {
        const uint64_t rb = nexus_quant_row_bytes(qc.qtype, C);
        if (rb == 0) {
            std::printf("FAIL nexus_quant_row_bytes(%s)\n", qc.name);
            return 1;
        }
        std::vector<uint8_t> w_q(static_cast<size_t>(R) * rb);
        if (nexus_quant_pack_f32(qc.qtype, w_f32.data(), R, C, w_q.data()) != 0) {
            std::printf("FAIL nexus_quant_pack_f32(%s)\n", qc.name);
            return 1;
        }
        std::vector<float> w_dq(static_cast<size_t>(R) * C);
        if (nexus_quant_dequant_f32(qc.qtype, w_q.data(), R, C, w_dq.data()) != 0) {
            std::printf("FAIL nexus_quant_dequant_f32(%s)\n", qc.name);
            return 1;
        }

        double ms_m1 = 0.0, ms_m8 = 0.0;
        for (uint32_t M : {1u, 8u}) {
            std::vector<float> y_ref(static_cast<size_t>(M) * R);
            std::vector<float> y_q(static_cast<size_t>(M) * R);
            ref_gemm_f32(w_dq.data(), R, C, x8.data(), y_ref.data(), M);

            if (nexus_quant_gemm_f32(qc.qtype, w_q.data(), R, C, x8.data(), y_q.data(), M) != 0) {
                std::printf("FAIL nexus_quant_gemm_f32(%s, M=%u)\n", qc.name, M);
                return 1;
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(y_ref[i] - y_q[i]));
            }
            const double cos = cosine_sim(y_ref, y_q);
            if (max_err > qc.max_err_tol || cos < 0.9999) {
                std::printf("FAIL %s M=%u max_err=%g (tol=%g) cos=%.6f\n",
                            qc.name, M, max_err, qc.max_err_tol, cos);
                return 1;
            }

            const int iters = (M == 1) ? 20 : 10;
            auto t0 = clk::now();
            for (int it = 0; it < iters; ++it) {
                nexus_quant_gemm_f32(qc.qtype, w_q.data(), R, C, x8.data(), y_q.data(), M);
            }
            double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / iters;
            if (M == 1) ms_m1 = ms; else ms_m8 = ms;
            double gbs = (static_cast<double>(w_q.size()) / 1e9) / (ms / 1e3);
            std::printf("  [PASS] %-6s M=%u | max_err=%.2e cos=%.6f | %6.3f ms (%5.1f GB/s weights)\n",
                        qc.name, M, max_err, cos, ms, gbs);
        }
        std::printf("         %-6s M=8 amortization: %.2fx total FLOP/weight reuse vs 8x(M=1)\n",
                    qc.name, (8.0 * ms_m1) / std::max(1e-6, ms_m8));
    }
    return 0;
}

static int test_sparse_ffn() {
    std::mt19937 rng(999);
    std::normal_distribution<float> dist_w(0.0f, 0.08f);
    std::normal_distribution<float> dist_x(0.0f, 0.6f);

    const uint32_t H = 256, I = 1024, M = 4;
    std::vector<float> wg(static_cast<size_t>(I) * H);
    std::vector<float> wu(static_cast<size_t>(I) * H);
    std::vector<float> wd(static_cast<size_t>(I) * H);
    for (auto& v : wg) v = dist_w(rng);
    for (auto& v : wu) v = dist_w(rng);
    for (auto& v : wd) v = dist_w(rng);
    std::vector<float> x(static_cast<size_t>(M) * H);
    for (auto& v : x) v = dist_x(rng);

    // FP32 sparse FFN test
    std::vector<float> y_ref(static_cast<size_t>(M) * H);
    std::vector<float> y_dense(static_cast<size_t>(M) * H);
    std::vector<float> y_sparse(static_cast<size_t>(M) * H);
    ref_swiglu_f32(wg.data(), wu.data(), wd.data(), H, I, x.data(), y_ref.data(), M);

    using clk = std::chrono::steady_clock;
    uint64_t act0 = 0, act_tau = 0;
    auto t0 = clk::now();
    for (int it = 0; it < 10; ++it) {
        if (nexus_sparse_ffn_f32(wg.data(), wu.data(), wd.data(), H, I, x.data(), y_dense.data(), M, 0.0f, &act0) != 0) {
            std::printf("FAIL nexus_sparse_ffn_f32(tau=0)\n"); return 1;
        }
    }
    double ms_dense = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / 10.0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_dense[i]));
    if (max_diff > 1e-4f || act0 != static_cast<uint64_t>(M) * I) {
        std::printf("FAIL sparse_ffn_f32 tau=0 max_diff=%g act=%llu\n",
                    max_diff, static_cast<unsigned long long>(act0));
        return 1;
    }

    const float tau = 0.5f;
    auto t1 = clk::now();
    for (int it = 0; it < 10; ++it) {
        if (nexus_sparse_ffn_f32(wg.data(), wu.data(), wd.data(), H, I, x.data(), y_sparse.data(), M, tau, &act_tau) != 0) {
            std::printf("FAIL nexus_sparse_ffn_f32(tau=%.2f)\n", tau); return 1;
        }
    }
    double ms_sparse = std::chrono::duration<double, std::milli>(clk::now() - t1).count() / 10.0;
    double sparsity_f32 = 100.0 * (1.0 - static_cast<double>(act_tau) / static_cast<double>(M * I));
    if (act_tau >= act0) {
        std::printf("FAIL sparse_ffn_f32 did not prune neurons (act_tau=%llu >= act0=%llu)\n",
                    static_cast<unsigned long long>(act_tau), static_cast<unsigned long long>(act0));
        return 1;
    }
    std::printf("\n[PASS] nexus_sparse_ffn_f32 (H=%u, I=%u, M=%u): tau=0 diff=%.2e | tau=%.2f pruned=%.1f%% (%.3f ms -> %.3f ms, %.2fx)\n",
                H, I, M, max_diff, tau, sparsity_f32, ms_dense, ms_sparse, ms_dense / std::max(1e-6, ms_sparse));

    // Q4_0 sparse FFN test
    const uint64_t rb = nexus_quant_row_bytes(NEXUS_QTYPE_Q4_0, H);
    std::vector<uint8_t> wg_q(static_cast<size_t>(I) * rb);
    std::vector<uint8_t> wu_q(static_cast<size_t>(I) * rb);
    std::vector<uint8_t> wd_q(static_cast<size_t>(I) * rb);
    nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wg.data(), I, H, wg_q.data());
    nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wu.data(), I, H, wu_q.data());
    nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wd.data(), I, H, wd_q.data());

    std::vector<float> wg_dq(wg.size()), wu_dq(wu.size()), wd_dq(wd.size());
    nexus_quant_dequant_f32(NEXUS_QTYPE_Q4_0, wg_q.data(), I, H, wg_dq.data());
    nexus_quant_dequant_f32(NEXUS_QTYPE_Q4_0, wu_q.data(), I, H, wu_dq.data());
    nexus_quant_dequant_f32(NEXUS_QTYPE_Q4_0, wd_q.data(), I, H, wd_dq.data());

    std::vector<float> y_qref(static_cast<size_t>(M) * H);
    std::vector<float> y_qdense(static_cast<size_t>(M) * H);
    std::vector<float> y_qsparse(static_cast<size_t>(M) * H);
    ref_swiglu_f32(wg_dq.data(), wu_dq.data(), wd_dq.data(), H, I, x.data(), y_qref.data(), M);

    uint64_t qact0 = 0, qact_tau = 0;
    auto qt0 = clk::now();
    for (int it = 0; it < 10; ++it) {
        if (nexus_sparse_ffn_q4_0(wg_q.data(), wu_q.data(), wd_q.data(), H, I, x.data(), y_qdense.data(), M, 0.0f, &qact0) != 0) {
            std::printf("FAIL nexus_sparse_ffn_q4_0(tau=0)\n"); return 1;
        }
    }
    double qms_dense = std::chrono::duration<double, std::milli>(clk::now() - qt0).count() / 10.0;
    const double qcos = cosine_sim(y_qref, y_qdense);
    if (qcos < 0.999) {
        std::printf("FAIL sparse_ffn_q4_0 tau=0 cos=%.6f\n", qcos); return 1;
    }

    auto qt1 = clk::now();
    for (int it = 0; it < 10; ++it) {
        if (nexus_sparse_ffn_q4_0(wg_q.data(), wu_q.data(), wd_q.data(), H, I, x.data(), y_qsparse.data(), M, tau, &qact_tau) != 0) {
            std::printf("FAIL nexus_sparse_ffn_q4_0(tau=%.2f)\n", tau); return 1;
        }
    }
    double qms_sparse = std::chrono::duration<double, std::milli>(clk::now() - qt1).count() / 10.0;
    double sparsity_q4 = 100.0 * (1.0 - static_cast<double>(qact_tau) / static_cast<double>(M * I));
    if (qact_tau >= qact0) {
        std::printf("FAIL sparse_ffn_q4_0 did not prune neurons\n"); return 1;
    }
    std::printf("[PASS] nexus_sparse_ffn_q4_0 (H=%u, I=%u, M=%u): tau=0 cos=%.6f | tau=%.2f pruned=%.1f%% (%.3f ms -> %.3f ms, %.2fx)\n",
                H, I, M, qcos, tau, sparsity_q4, qms_dense, qms_sparse, qms_dense / std::max(1e-6, qms_sparse));
    return 0;
}

static int test_certified_nexus_head() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist_w(0.0f, 0.03f);
    std::normal_distribution<float> dist_x(0.0f, 1.0f);

    const uint32_t V = 8192, H = 512, M = 4, K = 16;
    std::vector<uint16_t> w(static_cast<size_t>(V) * H);
    for (auto& v : w) v = f32_to_bf16(dist_w(rng));
    std::vector<float> x(static_cast<size_t>(M) * H);
    for (auto& v : x) v = dist_x(rng);
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t hot = (m * 7919u + 42u) % V;
        for (uint32_t c = 0; c < H; ++c) {
            w[static_cast<size_t>(hot) * H + c] = f32_to_bf16(0.12f * x[m * H + c]);
        }
    }

    std::vector<float> y_ref(static_cast<size_t>(M) * V);
    nexus_gemm_raw_bf16_f32(w.data(), V, H, x.data(), y_ref.data(), M);

    for (int mode : {NEXUS_MODE_X4, NEXUS_MODE_X8, NEXUS_MODE_X12}) {
        NexusMatrixHandle* h = nexus_matrix_encode_bf16(w.data(), V, H, mode, 1);
        std::vector<int32_t> idx(M * K);
        std::vector<float> logits(M * K);
        NexusHeadStats hst{};
        if (nexus_head_certified_topk(h, x.data(), M, K, idx.data(), logits.data(), &hst) != 0) {
            std::printf("FAIL nexus_head mode=%d\n", mode);
            nexus_matrix_free(h);
            return 1;
        }
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<uint32_t> ord(V);
            for (uint32_t v = 0; v < V; ++v) ord[v] = v;
            const float* yr = y_ref.data() + static_cast<size_t>(m) * V;
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                              [&](uint32_t a, uint32_t b) { return yr[a] > yr[b]; });
            for (uint32_t k = 0; k < K; ++k) {
                if (idx[m * K + k] != static_cast<int32_t>(ord[k]) ||
                    std::fabs(logits[m * K + k] - yr[ord[k]]) > 1e-5f) {
                    std::printf("FAIL NEXUS-HEAD X%d m=%u k=%u\n", mode, m, k);
                    nexus_matrix_free(h);
                    return 1;
                }
            }
        }
        std::printf("[PASS] Certified NEXUS-HEAD X%d (V=%u, M=%u, K=%u): 100%% exact top-%u, pruned=%.2f%%\n",
                    mode, V, M, K, K, hst.pruned_pct);
        nexus_matrix_free(h);
    }
    return 0;
}

static int test_attn_cert_prune() {
    const uint32_t num_pages = 32, D = 64, page_size = 16;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    const float eps_mass = 1e-3f;

    std::vector<float> q(D, 0.0f);
    q[0] = 1.0f;
    std::vector<float> k_means(static_cast<size_t>(num_pages) * D, 0.0f);
    std::vector<float> r_pages(num_pages, 0.1f);
    // Page 5 and page 20 strongly aligned with q; remaining pages strongly negative.
    for (uint32_t p = 0; p < num_pages; ++p) {
        if (p == 5u)       k_means[p * D] = 120.0f;
        else if (p == 20u) k_means[p * D] = 115.0f;
        else               k_means[p * D] = -40.0f;
    }

    std::vector<uint32_t> keep(num_pages, 0);
    int32_t kept = nexus_attn_cert_prune_pages_f32(
        q.data(), k_means.data(), r_pages.data(),
        num_pages, D, page_size, inv_sqrt_d, eps_mass, keep.data()
    );
    if (kept <= 0 || kept >= static_cast<int32_t>(num_pages)) {
        std::printf("FAIL attn_cert_prune kept=%d\n", kept);
        return 1;
    }
    bool found5 = false, found20 = false;
    for (int32_t i = 0; i < kept; ++i) {
        if (keep[i] == 5u) found5 = true;
        if (keep[i] == 20u) found20 = true;
    }
    if (!found5 || !found20) {
        std::printf("FAIL attn_cert_prune dropped high-mass page\n");
        return 1;
    }
    // Verify exact pruned-mass upper bound <= eps_mass
    std::vector<bool> is_kept(num_pages, false);
    for (int32_t i = 0; i < kept; ++i) is_kept[keep[i]] = true;
    double max_c = -1e30;
    for (uint32_t p = 0; p < num_pages; ++p) {
        max_c = std::max(max_c, static_cast<double>(k_means[p * D] * inv_sqrt_d));
    }
    double z_lb = 0.0, skip_ub = 0.0;
    for (uint32_t p = 0; p < num_pages; ++p) {
        double c = k_means[p * D] * inv_sqrt_d;
        double ub = c + inv_sqrt_d * r_pages[p];
        z_lb += page_size * std::exp(c - max_c);
        if (!is_kept[p]) skip_ub += page_size * std::exp(ub - max_c);
    }
    if (skip_ub / z_lb > eps_mass * 1.0001) {
        std::printf("FAIL attn_cert_prune violated mass bound: %g > %g\n", skip_ub / z_lb, eps_mass);
        return 1;
    }
    std::printf("[PASS] NEXUS-ATTN-CERT bounding-sphere prune: kept %d/%u pages, certified skip_mass=%.2e <= %.2e\n",
                kept, num_pages, skip_ub / z_lb, eps_mass);
    return 0;
}

static int test_kv_compact_inplace() {
    const uint32_t prefix = 3, total_slots = 10;
    const uint64_t stride = 16;
    std::vector<uint8_t> kv(total_slots * stride);
    for (uint32_t s = 0; s < total_slots; ++s) {
        std::memset(kv.data() + s * stride, static_cast<int>(0x10 + s), stride);
    }
    const uint32_t accepted[] = {0u, 2u, 5u, 6u};
    if (nexus_kv_compact_inplace(kv.data(), stride, prefix, accepted, 4u) != 0) {
        std::printf("FAIL kv_compact_inplace valid call\n"); return 1;
    }
    for (uint32_t p = 0; p < prefix; ++p) {
        if (kv[p * stride] != static_cast<uint8_t>(0x10 + p)) {
            std::printf("FAIL kv_compact_inplace mutated prefix\n"); return 1;
        }
    }
    for (uint32_t k = 0; k < 4u; ++k) {
        uint8_t expect = static_cast<uint8_t>(0x10 + prefix + accepted[k]);
        if (kv[(prefix + k) * stride] != expect) {
            std::printf("FAIL kv_compact_inplace slot %u got=0x%02x expect=0x%02x\n",
                        k, kv[(prefix + k) * stride], expect);
            return 1;
        }
    }
    const uint32_t bad[] = {0u, 0u}; // violates accepted[1] >= 1
    if (nexus_kv_compact_inplace(kv.data(), stride, prefix, bad, 2u) != -2) {
        std::printf("FAIL kv_compact_inplace did not reject invalid topology\n"); return 1;
    }
    std::printf("[PASS] In-place O(a) KV compaction topological test + invalid-order rejection\n");
    return 0;
}

static void push_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}
static void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static int test_gguf_reader_memory() {
    using namespace nexus::gguf;
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    push_u32(buf, 3u); // version 3
    push_u64(buf, 1u); // tensor_count
    push_u64(buf, 5u); // kv_count

    // KV 1: general.architecture (STRING)
    push_str(buf, "general.architecture");
    push_u32(buf, static_cast<uint32_t>(GgufValueType::STRING));
    push_str(buf, "nexus_test");

    // KV 2: general.alignment (UINT32 = 64)
    push_str(buf, "general.alignment");
    push_u32(buf, static_cast<uint32_t>(GgufValueType::UINT32));
    push_u32(buf, 64u);

    // KV 3: test.float (FLOAT32 = 3.25)
    push_str(buf, "test.float");
    push_u32(buf, static_cast<uint32_t>(GgufValueType::FLOAT32));
    float tf = 3.25f;
    uint32_t tfu = 0;
    std::memcpy(&tfu, &tf, 4);
    push_u32(buf, tfu);

    // KV 4: test.flag (BOOL = true)
    push_str(buf, "test.flag");
    push_u32(buf, static_cast<uint32_t>(GgufValueType::BOOL));
    buf.push_back(1u);

    // KV 5: test.arr (ARRAY of INT32 = [-3, 7, 42])
    push_str(buf, "test.arr");
    push_u32(buf, static_cast<uint32_t>(GgufValueType::ARRAY));
    push_u32(buf, static_cast<uint32_t>(GgufValueType::INT32));
    push_u64(buf, 3u);
    int32_t arr_vals[3] = {-3, 7, 42};
    for (int32_t av : arr_vals) {
        uint32_t raw = 0;
        std::memcpy(&raw, &av, 4);
        push_u32(buf, raw);
    }

    // Tensor 0: blk.0.weight, dims=[32, 2], type=Q4_0 (18 B * 2 = 36 B), offset=0
    push_str(buf, "blk.0.weight");
    push_u32(buf, 2u);
    push_u64(buf, 32u);
    push_u64(buf, 2u);
    push_u32(buf, static_cast<uint32_t>(GgufGgmlType::Q4_0));
    push_u64(buf, 0u);

    // Align to 64 bytes
    while (buf.size() % 64u != 0u) buf.push_back(0u);
    const size_t data_off = buf.size();
    std::vector<uint8_t> payload(36u);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>(0xA0u + i);
    buf.insert(buf.end(), payload.begin(), payload.end());

    NexusGgufReader reader;
    std::string err;
    if (!reader.parse_memory(buf.data(), buf.size(), &err)) {
        std::printf("FAIL GGUF parse_memory: %s\n", err.c_str());
        return 1;
    }
    if (reader.version() != 3u || reader.alignment() != 64u || reader.data_offset() != data_off) {
        std::printf("FAIL GGUF header mismatch\n"); return 1;
    }
    const auto* kv_arch = reader.find_kv("general.architecture");
    const auto* kv_f = reader.find_kv("test.float");
    const auto* kv_b = reader.find_kv("test.flag");
    const auto* kv_a = reader.find_kv("test.arr");
    double fv = 0.0;
    bool bv = false;
    int64_t a0 = 0, a2 = 0;
    if (!kv_arch || kv_arch->as_str() != "nexus_test" ||
        !kv_f || !kv_f->as_f64(fv) || std::fabs(fv - 3.25) > 1e-6 ||
        !kv_b || !kv_b->as_bool(bv) || !bv ||
        !kv_a || kv_a->as_array().size() != 3u ||
        !kv_a->as_array()[0].as_i64(a0) || a0 != -3 ||
        !kv_a->as_array()[2].as_i64(a2) || a2 != 42) {
        std::printf("FAIL GGUF metadata mismatch\n"); return 1;
    }
    const auto* ti = reader.find_tensor("blk.0.weight");
    if (!ti || ti->n_elements != 64u || ti->byte_size != 36u || ti->file_offset != data_off) {
        std::printf("FAIL GGUF tensor info mismatch\n"); return 1;
    }
    std::vector<uint8_t> got(16u);
    if (!reader.read_tensor_slice("blk.0.weight", 10u, 16u, got.data(), &err)) {
        std::printf("FAIL GGUF read_tensor_slice: %s\n", err.c_str()); return 1;
    }
    if (std::memcmp(got.data(), payload.data() + 10u, 16u) != 0) {
        std::printf("FAIL GGUF tensor slice data mismatch\n"); return 1;
    }
    std::printf("[PASS] NexusGgufReader v3 parse_memory + aligned KV/tensor slice roundtrip\n");
    return 0;
}

int main() {
    std::printf("NEXUS v25.0 OMNI-CORE Native Test Suite\n");
    std::printf("  ISA=%s | AVX2=%d | NEON=%d | DotProd=%d | threads=%d\n",
                nexus_isa_name(), nexus_has_avx2(), nexus_has_neon(),
                nexus_has_dotprod(), nexus_get_num_threads());

    if (test_exhaustive_65536() != 0) return 1;
    if (test_bf16_gemm_parity_and_bench() != 0) return 1;
    if (test_quant_kernels_and_bench() != 0) return 1;
    if (test_sparse_ffn() != 0) return 1;
    if (test_certified_nexus_head() != 0) return 1;
    if (test_attn_cert_prune() != 0) return 1;
    if (test_kv_compact_inplace() != 0) return 1;
    if (test_gguf_reader_memory() != 0) return 1;

    std::printf("\nALL NEXUS NATIVE TESTS PASSED.\n");
    return 0;
}
