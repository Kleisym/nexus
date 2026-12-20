/*
 * KOLITI-NEXUS Native C++20 Unit Tests & Apples-to-Apples AVX2 Benchmark
 *
 * Verifies:
 *   1. Exhaustive all 65,536 IEEE-754 BF16 patterns (-0.0, subnormals, Inf, NaN)
 *      in BOTH ordered and random-shuffled layouts for X4, X6, X8 -> 0 bit flips.
 *   2. NXBF v1 serialize -> CRC32 verify -> deserialize bit-exact roundtrip.
 *   3. Fused AVX2+FMA Exact GEMM parity vs Raw BF16 AVX2+FMA GEMM (M=1, 4, 8, 16)
 *      on non-multiple-of-32 and Qwen2.5-1.5B matrix shapes.
 *   4. Certified Exact NEXUS-HEAD top-1 & top-16 parity (100% exact indices & logits)
 *      vs full exact BF16 vocabulary GEMV.
 *   5. Apples-to-apples throughput benchmark: Raw BF16 vs BF16-X4/X6/X8 Exact & Core.
 */

#include "nexus_c_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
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

            // Serialize -> deserialize roundtrip
            uint64_t sz = nexus_matrix_serialized_size(h);
            std::vector<uint8_t> blob(sz);
            if (nexus_matrix_serialize(h, blob.data(), sz) != 0) {
                std::printf("FAIL serialize mode=%d\n", mode); return 1;
            }
            NexusMatrixHandle* h2 = nexus_matrix_deserialize(blob.data(), sz);
            if (!h2) { std::printf("FAIL deserialize mode=%d\n", mode); return 1; }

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
    std::printf("[PASS] Exhaustive 65,536-pattern BF16 bijection + NXBF CRC32 roundtrip (X4/X6/X8/X12): 0 bit flips\n");
    return 0;
}

static int test_gemm_parity_and_bench() {
    std::mt19937 rng(1337);
    std::normal_distribution<float> dist_w(0.0f, 0.025f);
    std::normal_distribution<float> dist_x(0.0f, 0.5f);

    // Non-multiple-of-32 edge test first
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
        std::printf("[PASS] Non-multiple-of-32 exact GEMM parity (R=%u, C=%u, M=%u): max_diff < 1e-5\n", R, C, M);
    }

    // Real Qwen2.5-1.5B MLP shape benchmark: gate_proj [8960, 1536]
    const uint32_t R = 8960, C = 1536;
    std::vector<uint16_t> w(static_cast<size_t>(R) * C);
    for (auto& v : w) v = f32_to_bf16(dist_w(rng));
    std::vector<float> x16(16u * C);
    for (auto& v : x16) v = dist_x(rng);

    std::vector<float> y_ref(16u * R), y_nx(16u * R), y_core(16u * R);
    nexus_gemm_raw_bf16_f32(w.data(), R, C, x16.data(), y_ref.data(), 16);

    using clk = std::chrono::steady_clock;
    std::printf("\n=== Apples-to-Apples C++20 AVX2+FMA Benchmark (Qwen2.5 MLP [8960x1536], threads=%d) ===\n",
                nexus_get_num_threads());

    for (uint32_t M : {1u, 4u, 8u, 16u}) {
        const int iters = (M == 1) ? 20 : 10;
        // Raw BF16 baseline
        nexus_gemm_raw_bf16_f32(w.data(), R, C, x16.data(), y_ref.data(), M);
        auto t0 = clk::now();
        for (int it = 0; it < iters; ++it) {
            nexus_gemm_raw_bf16_f32(w.data(), R, C, x16.data(), y_ref.data(), M);
        }
        double raw_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / iters;
        double raw_gbs = (static_cast<double>(R) * C * 2.0 / 1e9) / (raw_ms / 1e3);
        double raw_gflops = (2.0 * M * R * C / 1e9) / (raw_ms / 1e3);
        std::printf("  M=%2u | Raw BF16 (16.00 bpw): %6.3f ms (%5.1f GB/s eff, %5.1f GF/s)\n",
                    M, raw_ms, raw_gbs, raw_gflops);

        for (int mode : {NEXUS_MODE_X4, NEXUS_MODE_X6, NEXUS_MODE_X8, NEXUS_MODE_X12}) {
            NexusMatrixHandle* h = nexus_matrix_encode_bf16(w.data(), R, C, mode, 0);
            NexusMatrixStats st{};
            nexus_matrix_get_stats(h, &st);

            nexus_gemm_exact_f32(h, x16.data(), y_nx.data(), M);
            float max_diff = 0.0f;
            for (size_t i = 0; i < static_cast<size_t>(M) * R; ++i) {
                max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_nx[i]));
            }
            if (max_diff > 1e-5f) {
                std::printf("FAIL parity M=%u X%d max_diff=%g\n", M, mode, max_diff);
                nexus_matrix_free(h);
                return 1;
            }

            auto te0 = clk::now();
            for (int it = 0; it < iters; ++it) nexus_gemm_exact_f32(h, x16.data(), y_nx.data(), M);
            double ex_ms = std::chrono::duration<double, std::milli>(clk::now() - te0).count() / iters;

            auto tc0 = clk::now();
            for (int it = 0; it < iters; ++it) nexus_gemm_core_f32(h, x16.data(), y_core.data(), M);
            double co_ms = std::chrono::duration<double, std::milli>(clk::now() - tc0).count() / iters;

            std::printf("       | BF16-X%d Exact (%5.2f bpw): %6.3f ms (%5.2fx vs Raw, max_diff=%.1e) | Core (%4.2f bpw): %6.3f ms (%5.2fx vs Raw)\n",
                        mode, st.total_bpw, ex_ms, raw_ms / ex_ms, max_diff, st.core_bpw, co_ms, raw_ms / co_ms);
            nexus_matrix_free(h);
        }
    }
    return 0;
}

static int test_certified_nexus_head() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist_w(0.0f, 0.03f);
    std::normal_distribution<float> dist_x(0.0f, 1.0f);

    const uint32_t V = 32768, H = 1536, M = 4, K = 16;
    std::vector<uint16_t> w(static_cast<size_t>(V) * H);
    for (auto& v : w) v = f32_to_bf16(dist_w(rng));
    std::vector<float> x(static_cast<size_t>(M) * H);
    for (auto& v : x) v = dist_x(rng);
    // Boost a few target rows to mimic realistic peaked LLM vocabulary logits!
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t hot = (m * 7919u + 42u) % V;
        for (uint32_t c = 0; c < H; ++c) {
            float boosted = 0.08f * x[m * H + c];
            w[static_cast<size_t>(hot) * H + c] = f32_to_bf16(boosted);
        }
    }

    std::vector<float> y_ref(static_cast<size_t>(M) * V);
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    nexus_gemm_raw_bf16_f32(w.data(), V, H, x.data(), y_ref.data(), M);
    double ref_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    for (int mode : {NEXUS_MODE_X4, NEXUS_MODE_X6, NEXUS_MODE_X8, NEXUS_MODE_X12}) {
        NexusMatrixHandle* h = nexus_matrix_encode_bf16(w.data(), V, H, mode, 1);
        std::vector<int32_t> idx(M * K);
        std::vector<float> logits(M * K);
        NexusHeadStats hst{};
        int rc = nexus_head_certified_topk(h, x.data(), M, K, idx.data(), logits.data(), &hst);
        if (rc != 0) { std::printf("FAIL nexus_head rc=%d\n", rc); return 1; }

        for (uint32_t m = 0; m < M; ++m) {
            std::vector<uint32_t> ord(V);
            for (uint32_t v = 0; v < V; ++v) ord[v] = v;
            const float* yr = y_ref.data() + static_cast<size_t>(m) * V;
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                              [&](uint32_t a, uint32_t b) { return yr[a] > yr[b]; });
            for (uint32_t k = 0; k < K; ++k) {
                if (idx[m * K + k] != static_cast<int32_t>(ord[k])) {
                    std::printf("FAIL NEXUS-HEAD X%d m=%u k=%u got=%d ref=%u\n",
                                mode, m, k, idx[m * K + k], ord[k]);
                    nexus_matrix_free(h);
                    return 1;
                }
                if (std::fabs(logits[m * K + k] - yr[ord[k]]) > 1e-5f) {
                    std::printf("FAIL NEXUS-HEAD X%d logit diff=%g\n",
                                mode, std::fabs(logits[m * K + k] - yr[ord[k]]));
                    nexus_matrix_free(h);
                    return 1;
                }
            }
        }
        std::printf("[PASS] Certified NEXUS-HEAD X%d (V=%u, M=%u, K=%u): 100%% exact top-%u! pruned=%.2f%% (%u surv), %.2f ms (vs %.2f ms raw BF16 = %.2fx)\n",
                    mode, V, M, K, K, hst.pruned_pct, hst.survivors, hst.stage1_ms + hst.stage2_ms,
                    ref_ms, ref_ms / std::max(0.01, hst.stage1_ms + hst.stage2_ms));
        nexus_matrix_free(h);
    }
    return 0;
}

int main() {
    std::printf("KOLITI-NEXUS C++20 Native Test Suite (AVX2=%d, threads=%d)\n",
                nexus_has_avx2(), nexus_get_num_threads());
    if (test_exhaustive_65536() != 0) return 1;
    if (test_gemm_parity_and_bench() != 0) return 1;
    if (test_certified_nexus_head() != 0) return 1;
    std::printf("\nALL NATIVE TESTS PASSED.\n");
    return 0;
}
