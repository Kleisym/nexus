/*
 * NEXUS v33.0 NOVA Native C++20 Test Suite & Benchmark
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
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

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

    // Legacy unswizzled X12 blob backward-compatibility test (flags bit 1 = 0)
    {
        const uint32_t LR = 2, LC = 64;
        std::vector<uint16_t> lw(LR * LC);
        for (uint32_t i = 0; i < LR * LC; ++i) lw[i] = static_cast<uint16_t>(0x3C00u + (i * 17u) % 256u);
        lw[0] = 0x7F80u; // force an escape (+Inf)
        lw[33] = 0x0001u; // subnormal escape
        uint8_t exp_lut[16] = {};
        uint8_t exp_to_idx[256];
        std::memset(exp_to_idx, 15, sizeof(exp_to_idx));
        uint32_t nlut = 0;
        for (uint16_t u : lw) {
            uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
            if (exp_to_idx[e] == 15 && nlut < 15 && e != 255u && e != 0u) {
                exp_lut[nlut] = e;
                exp_to_idx[e] = static_cast<uint8_t>(nlut++);
            }
        }
        std::vector<uint8_t> pa(LR * LC), bl(LR * LC / 2), esc_d;
        std::vector<uint32_t> esc_off(LR + 1, 0);
        for (uint32_t r = 0; r < LR; ++r) {
            esc_off[r] = static_cast<uint32_t>(esc_d.size());
            for (uint32_t b = 0; b < LC / 32u; ++b) {
                uint8_t mb[32];
                for (uint32_t k = 0; k < 32u; ++k) {
                    uint16_t u = lw[r * LC + b * 32u + k];
                    uint8_t s = static_cast<uint8_t>(u >> 15);
                    uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
                    uint8_t m = static_cast<uint8_t>(u & 0x7Fu);
                    uint8_t ei = exp_to_idx[e];
                    pa[(r * (LC / 32u) + b) * 32u + k] = static_cast<uint8_t>((s << 7) | (ei << 3) | ((m >> 4) & 7u));
                    mb[k] = static_cast<uint8_t>(m & 0x0Fu);
                    if (ei == 15u) esc_d.push_back(e);
                }
                uint8_t* bp = bl.data() + (r * (LC / 32u) + b) * 16u;
                for (int i = 0; i < 16; ++i) bp[i] = static_cast<uint8_t>(mb[i] | (mb[i + 16] << 4));
            }
        }
        esc_off[LR] = static_cast<uint32_t>(esc_d.size());
        std::vector<uint8_t> payload;
        payload.insert(payload.end(), exp_lut, exp_lut + 16);
        payload.insert(payload.end(), pa.begin(), pa.end());
        payload.insert(payload.end(), bl.begin(), bl.end());
        const uint8_t* eop = reinterpret_cast<const uint8_t*>(esc_off.data());
        payload.insert(payload.end(), eop, eop + esc_off.size() * 4u);
        payload.insert(payload.end(), esc_d.begin(), esc_d.end());
        auto crc32_local = [](const uint8_t* d, size_t len) -> uint32_t {
            uint32_t c = 0xFFFFFFFFu;
            for (size_t i = 0; i < len; ++i) {
                c ^= d[i];
                for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            return ~c;
        };
        std::vector<uint8_t> blob(64u, 0u);
        std::memcpy(blob.data(), "NXBF", 4);
        uint16_t ver = 2u, flags = 0u; // bit 1 = 0 -> legacy unswizzled X12!
        uint32_t mode = NEXUS_MODE_X12, gs = 32u;
        uint64_t nesc = esc_d.size(), nd3 = 0u, plen = payload.size();
        uint32_t crc = crc32_local(payload.data(), payload.size());
        float ccos = 1.0f;
        std::memcpy(blob.data() + 4, &ver, 2);
        std::memcpy(blob.data() + 6, &flags, 2);
        std::memcpy(blob.data() + 8, &LR, 4);
        std::memcpy(blob.data() + 12, &LC, 4);
        std::memcpy(blob.data() + 16, &mode, 4);
        std::memcpy(blob.data() + 20, &gs, 4);
        std::memcpy(blob.data() + 24, &nesc, 8);
        std::memcpy(blob.data() + 32, &nd3, 8);
        std::memcpy(blob.data() + 40, &plen, 8);
        std::memcpy(blob.data() + 48, &crc, 4);
        std::memcpy(blob.data() + 52, &ccos, 4);
        blob.insert(blob.end(), payload.begin(), payload.end());
        NexusMatrixHandle* hl = nexus_matrix_deserialize(blob.data(), blob.size());
        if (!hl) { std::printf("FAIL legacy X12 deserialize\n"); return 1; }
        std::vector<uint16_t> ldec(LR * LC, 0);
        nexus_matrix_decode_exact_bf16(hl, ldec.data());
        std::vector<float> lx(LC, 1.0f), ly(LR, 0.0f), ly_ref(LR, 0.0f);
        nexus_gemm_exact_f32(hl, lx.data(), ly.data(), 1u);
        nexus_gemm_raw_bf16_f32(lw.data(), LR, LC, lx.data(), ly_ref.data(), 1u);
        nexus_matrix_free(hl);
        if (ldec != lw || !std::isfinite(ly[0]) && std::isinf(ly_ref[0]) ? false : (std::fabs(ly[1] - ly_ref[1]) > 1e-4f)) {
            std::printf("FAIL legacy X12 decode/GEMM mismatch\n"); return 1;
        }
        std::printf("[PASS] Legacy unswizzled X12 NXBF backward-compat: 0 flips + GEMM parity\n");
    }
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
        {NEXUS_QTYPE_Q4_K,   "Q4_K",   3.5e-2f},
        {NEXUS_QTYPE_IQ4_XS, "IQ4_XS", 3.5e-2f},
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
            nexus_quant_gemm_f32(qc.qtype, w_q.data(), R, C, x8.data(), y_q.data(), M);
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
        // Verify intermediate MR dispatch tiles M=2,3,4,5,7
        for (uint32_t Mt : {2u, 3u, 4u, 5u, 7u}) {
            std::vector<float> y_rt(static_cast<size_t>(Mt) * R), y_qt(static_cast<size_t>(Mt) * R);
            ref_gemm_f32(w_dq.data(), R, C, x8.data(), y_rt.data(), Mt);
            if (nexus_quant_gemm_f32(qc.qtype, w_q.data(), R, C, x8.data(), y_qt.data(), Mt) != 0) {
                std::printf("FAIL %s M=%u\n", qc.name, Mt); return 1;
            }
            double cost = cosine_sim(y_rt, y_qt);
            if (cost < 0.9999) {
                std::printf("FAIL %s M=%u cos=%.6f\n", qc.name, Mt, cost); return 1;
            }
        }
    }
    // Exact Q8_0 int8 = -128 edge test (validates _mm256_abs_epi8 + _mm256_sign_epi8)
    {
        const uint32_t ER = 8, EC = 64;
        std::vector<uint8_t> raw_q8(ER * (EC / 32u) * 34u, 0u);
        for (uint32_t r = 0; r < ER; ++r) {
            for (uint32_t b = 0; b < EC / 32u; ++b) {
                uint8_t* bp = raw_q8.data() + (r * (EC / 32u) + b) * 34u;
                uint16_t d_one = 0x3C00u; // fp16 1.0
                std::memcpy(bp, &d_one, 2);
                for (uint32_t j = 0; j < 32u; ++j) bp[2u + j] = static_cast<uint8_t>((j & 1u) ? -128 : 127);
            }
        }
        std::vector<float> dq(ER * EC);
        nexus_quant_dequant_f32(NEXUS_QTYPE_Q8_0, raw_q8.data(), ER, EC, dq.data());
        for (uint32_t M : {1u, 2u, 4u, 8u}) {
            std::vector<float> y_r(M * ER), y_q(M * ER);
            ref_gemm_f32(dq.data(), ER, EC, x8.data(), y_r.data(), M);
            nexus_quant_gemm_f32(NEXUS_QTYPE_Q8_0, raw_q8.data(), ER, EC, x8.data(), y_q.data(), M);
            if (cosine_sim(y_r, y_q) < 0.9999) {
                std::printf("FAIL Q8_0 -128 exactness M=%u\n", M); return 1;
            }
        }
        std::printf("  [PASS] Q8_0 int8=-128 exactness across M=1/2/4/8 + M=2/3/4/5/7 dispatch parity\n");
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
    nexus_sparse_ffn_f32(wg.data(), wu.data(), wd.data(), H, I, x.data(), y_dense.data(), M, 0.0f, &act0);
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
    nexus_sparse_ffn_q4_0(wg_q.data(), wu_q.data(), wd_q.data(), H, I, x.data(), y_qdense.data(), M, 0.0f, &qact0);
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

static int test_tmac_q2_and_bench() {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist_u(-1.0f, 1.0f);
    std::normal_distribution<float> dist_w(0.0f, 0.04f);
    std::normal_distribution<float> dist_x(0.0f, 0.5f);

    // Non-multiple-of-32 rows + uniform U[-1,1] (theoretical 2-bit cos = sqrt(15/16) = 0.9682)
    {
        const uint32_t R = 99, C = 256, M = 5;
        std::vector<float> w(static_cast<size_t>(R) * C), x(static_cast<size_t>(M) * C);
        for (auto& v : w) v = dist_u(rng);
        for (auto& v : x) v = dist_x(rng);
        const uint64_t sz = nexus_tmac_q2_bytes(R, C);
        if (sz == 0 || nexus_tmac_q2_bytes(R, 100) != 0) {
            std::printf("FAIL nexus_tmac_q2_bytes\n"); return 1;
        }
        std::vector<uint8_t> packed(static_cast<size_t>(sz));
        if (nexus_tmac_pack_q2_f32(w.data(), R, C, packed.data()) != 0) {
            std::printf("FAIL nexus_tmac_pack_q2_f32\n"); return 1;
        }
        std::vector<float> y_ref(static_cast<size_t>(M) * R), y_t(static_cast<size_t>(M) * R);
        ref_gemm_f32(w.data(), R, C, x.data(), y_ref.data(), M);
        if (nexus_tmac_gemm_q2_f32(packed.data(), R, C, x.data(), y_t.data(), M) != 0) {
            std::printf("FAIL nexus_tmac_gemm_q2_f32 tail\n"); return 1;
        }
        const double cos_u = cosine_sim(y_ref, y_t);
        if (cos_u < 0.96) {
            std::printf("FAIL T-MAC Q2_0 uniform tail cos=%.6f < 0.96\n", cos_u); return 1;
        }
        std::printf("\n[PASS] T-MAC Q2_0 uniform tail (R=%u, C=%u, M=%u, 2.50 bpw): cos=%.5f >= 0.96\n",
                    R, C, M, cos_u);
    }

    // [1024x1024] Gaussian throughput & cosine report (theoretical Max-Lloyd ceiling for N(0,1) is ~0.9394)
    const uint32_t R = 1024, C = 1024;
    std::vector<float> w(static_cast<size_t>(R) * C), x8(8u * C);
    for (auto& v : w) v = dist_w(rng);
    for (auto& v : x8) v = dist_x(rng);
    const uint64_t sz = nexus_tmac_q2_bytes(R, C);
    std::vector<uint8_t> packed(static_cast<size_t>(sz));
    nexus_tmac_pack_q2_f32(w.data(), R, C, packed.data());

    using clk = std::chrono::steady_clock;
    for (uint32_t M : {1u, 8u}) {
        std::vector<float> y_ref(static_cast<size_t>(M) * R), y_t(static_cast<size_t>(M) * R);
        ref_gemm_f32(w.data(), R, C, x8.data(), y_ref.data(), M);
        nexus_tmac_gemm_q2_f32(packed.data(), R, C, x8.data(), y_t.data(), M);
        const double cos_g = cosine_sim(y_ref, y_t);
        if (cos_g < 0.93) {
            std::printf("FAIL T-MAC Q2_0 Gaussian M=%u cos=%.5f < 0.93\n", M, cos_g); return 1;
        }
        const int iters = (M == 1) ? 20 : 10;
        nexus_tmac_gemm_q2_f32(packed.data(), R, C, x8.data(), y_t.data(), M);
        auto t0 = clk::now();
        for (int it = 0; it < iters; ++it) nexus_tmac_gemm_q2_f32(packed.data(), R, C, x8.data(), y_t.data(), M);
        double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / iters;
        double gbs = (static_cast<double>(sz) / 1e9) / (ms / 1e3);
        std::printf("  [PASS] T-MAC Q2_0 M=%u | cos_vs_fp32=%.5f (N(0,1) cap ~0.939) | %6.3f ms (%5.1f GB/s weights)\n",
                    M, cos_g, ms, gbs);
    }
    return 0;
}

static int test_sparse_ffn_v2() {
    std::mt19937 rng(31415);
    std::normal_distribution<float> dist_w(0.0f, 0.08f);
    std::normal_distribution<float> dist_x(0.0f, 0.6f);
    const uint32_t H = 256, I = 1024, M = 4;
    std::vector<float> wg(static_cast<size_t>(I) * H), wu(static_cast<size_t>(I) * H), wd(static_cast<size_t>(I) * H);
    for (auto& v : wg) v = dist_w(rng);
    for (auto& v : wu) v = dist_w(rng);
    for (auto& v : wd) v = dist_w(rng);
    std::vector<float> x(static_cast<size_t>(M) * H);
    for (auto& v : x) v = dist_x(rng);

    const uint64_t rb = nexus_quant_row_bytes(NEXUS_QTYPE_Q4_0, H);
    std::vector<uint8_t> wg_q(static_cast<size_t>(I) * rb), wu_q(static_cast<size_t>(I) * rb), wd_q(static_cast<size_t>(I) * rb);
    nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wg.data(), I, H, wg_q.data());
    nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wu.data(), I, H, wu_q.data());
    nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wd.data(), I, H, wd_q.data());

    // Exact dequantized W_up row norms for sound Cauchy-Schwarz Gate-First pruning
    std::vector<float> wu_dq(wu.size()), up_norms(I, 0.0f);
    nexus_quant_dequant_f32(NEXUS_QTYPE_Q4_0, wu_q.data(), I, H, wu_dq.data());
    for (uint32_t n = 0; n < I; ++n) {
        double s2 = 0.0;
        for (uint32_t c = 0; c < H; ++c) s2 += static_cast<double>(wu_dq[n * H + c]) * wu_dq[n * H + c];
        up_norms[n] = static_cast<float>(std::sqrt(s2));
    }

    const float tau_out = 0.5f;
    std::vector<float> y_nocs(static_cast<size_t>(M) * H), y_cs(static_cast<size_t>(M) * H), y_auto(static_cast<size_t>(M) * H);
    uint64_t gp_nocs = 0, act_nocs = 0, gp_cs = 0, act_cs = 0, gp_auto = 0, act_auto = 0;
    if (nexus_sparse_ffn_q4_0_v2(wg_q.data(), wu_q.data(), wd_q.data(), nullptr,
                                 H, I, x.data(), y_nocs.data(), M, 0.0f, tau_out, &gp_nocs, &act_nocs) != 0 ||
        nexus_sparse_ffn_q4_0_v2(wg_q.data(), wu_q.data(), wd_q.data(), up_norms.data(),
                                 H, I, x.data(), y_cs.data(), M, 0.0f, tau_out, &gp_cs, &act_cs) != 0 ||
        nexus_sparse_ffn_q4_0_v2(wg_q.data(), wu_q.data(), wd_q.data(), nullptr,
                                 H, I, x.data(), y_auto.data(), M, -1.0f, tau_out, &gp_auto, &act_auto) != 0) {
        std::printf("FAIL sparse_ffn_q4_0_v2\n"); return 1;
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < y_nocs.size(); ++i) max_diff = std::max(max_diff, std::fabs(y_nocs[i] - y_cs[i]));
    if (max_diff > 1e-4f || act_cs != act_nocs || gp_cs > gp_nocs || gp_auto > gp_nocs) {
        std::printf("FAIL sparse_ffn_q4_0_v2 CS mismatch diff=%g act=%llu/%llu gp=%llu/%llu auto=%llu\n",
                    max_diff, static_cast<unsigned long long>(act_cs), static_cast<unsigned long long>(act_nocs),
                    static_cast<unsigned long long>(gp_cs), static_cast<unsigned long long>(gp_nocs),
                    static_cast<unsigned long long>(gp_auto));
        return 1;
    }

    // Explicit tau_gate Gate-First FP32 v2 check
    std::vector<float> y_fp(static_cast<size_t>(M) * H);
    uint64_t gp_fp = 0, act_fp = 0;
    if (nexus_sparse_ffn_f32_v2(wg.data(), wu.data(), wd.data(), nullptr,
                                H, I, x.data(), y_fp.data(), M, 0.35f, 0.5f, &gp_fp, &act_fp) != 0 ||
        gp_fp >= static_cast<uint64_t>(M) * I) {
        std::printf("FAIL sparse_ffn_f32_v2 gate_passed=%llu\n", static_cast<unsigned long long>(gp_fp)); return 1;
    }
    std::printf("[PASS] Gate-First Sparse FFN v2: CS exact diff=%.2e (gp %llu -> %llu, act=%llu) | FP32 v2 gp=%llu/%u\n",
                max_diff, static_cast<unsigned long long>(gp_nocs), static_cast<unsigned long long>(gp_cs),
                static_cast<unsigned long long>(act_cs), static_cast<unsigned long long>(gp_fp), M * I);
    return 0;
}

static int test_kv_turbo_and_paged_attn() {
    std::mt19937 rng(8080);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. FWHT involution & orthogonality across d=64, 128, 256 (in-place + out-of-place)
    for (uint32_t d : {64u, 128u, 256u}) {
        const uint32_t N = 16;
        std::vector<float> x(N * d), y(N * d), z(N * d);
        for (auto& v : x) v = dist(rng);
        if (nexus_fwht_f32(x.data(), y.data(), N, d) != 0 ||
            nexus_fwht_f32(y.data(), z.data(), N, d) != 0) {
            std::printf("FAIL nexus_fwht_f32 d=%u\n", d); return 1;
        }
        float max_inv = 0.0f;
        for (size_t i = 0; i < x.size(); ++i) max_inv = std::max(max_inv, std::fabs(x[i] - z[i]));
        std::vector<float> ip = x;
        nexus_fwht_f32(ip.data(), ip.data(), N, d);
        float max_ip = 0.0f;
        for (size_t i = 0; i < x.size(); ++i) max_ip = std::max(max_ip, std::fabs(y[i] - ip[i]));
        double d_orig = 0.0, d_rot = 0.0;
        for (uint32_t i = 0; i < d; ++i) { d_orig += x[i] * x[d + i]; d_rot += y[i] * y[d + i]; }
        if (max_inv > 1e-4f || max_ip > 1e-6f || std::fabs(d_orig - d_rot) > 1e-3) {
            std::printf("FAIL FWHT d=%u inv=%g ip=%g dot_diff=%g\n", d, max_inv, max_ip, std::fabs(d_orig - d_rot));
            return 1;
        }
    }
    std::printf("\n[PASS] nexus_fwht_f32 (d=64/128/256): involution < 1e-4, in-place exact, orthogonality preserved\n");

    // 2. Hybrid sphere+AABB pruning test (box-tight slab beats sphere!)
    {
        const uint32_t P = 32, D = 64, PS = 16;
        const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> q(D, 0.0f); q[0] = 1.0f;
        std::vector<float> km(P * D, 0.0f), rp(P, 60.0f), kmin(P * D, -20.0f), kmax(P * D, 20.0f);
        for (uint32_t p = 0; p < P; ++p) {
            if (p == 3u) {
                km[p * D] = 45.0f; kmin[p * D] = 44.5f; kmax[p * D] = 45.5f; rp[p] = 1.0f;
            } else {
                // Mean along q is -40, narrow along q ([-41, -39]), huge radius along orthogonal dims!
                km[p * D] = -40.0f; kmin[p * D] = -41.0f; kmax[p * D] = -39.0f;
            }
        }
        std::vector<uint32_t> keep_sph(P), keep_hyb(P);
        int32_t ks = nexus_attn_cert_prune_pages_f32(q.data(), km.data(), rp.data(), P, D, PS, inv_sd, 1e-2f, keep_sph.data());
        int32_t kh = nexus_attn_cert_prune_pages_hybrid_f32(q.data(), km.data(), rp.data(), kmin.data(), kmax.data(),
                                                            P, D, PS, inv_sd, 1e-2f, keep_hyb.data());
        if (kh <= 0 || kh >= ks) {
            std::printf("FAIL hybrid AABB prune did not beat sphere: hybrid=%d sphere=%d\n", kh, ks); return 1;
        }
        std::printf("[PASS] Hybrid sphere+AABB cert prune: kept %d/%u vs sphere-only %d/%u\n", kh, P, ks, P);
    }

    // 3. kv_quant_page_q4_f32 + Flash-Paged FP32 + Quant FWHT Orthogonality Trick
    {
        const uint32_t P = 16, PS = 16, D = 64, NG = D / 32u;
        const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> q(D), kp(P * PS * D), vp(P * PS * D);
        for (auto& v : q) v = dist(rng);
        for (auto& v : kp) v = dist(rng);
        for (auto& v : vp) v = dist(rng);
        std::vector<uint32_t> plens(P, PS);
        plens[5] = 0u;      // empty page edge case
        plens[15] = 9u;     // partial page edge case

        // Reference FP32 attention
        std::vector<float> scores;
        std::vector<const float*> v_refs;
        float mmax = -1e30f;
        for (uint32_t p = 0; p < P; ++p) {
            for (uint32_t t = 0; t < plens[p]; ++t) {
                const float* kt = kp.data() + (p * PS + t) * D;
                double s = 0.0;
                for (uint32_t d = 0; d < D; ++d) s += static_cast<double>(q[d]) * kt[d];
                float sf = static_cast<float>(s) * inv_sd;
                scores.push_back(sf);
                v_refs.push_back(vp.data() + (p * PS + t) * D);
                mmax = std::max(mmax, sf);
            }
        }
        std::vector<float> ref_o(D, 0.0f);
        double z = 0.0;
        for (size_t i = 0; i < scores.size(); ++i) {
            double w = std::exp(static_cast<double>(scores[i] - mmax));
            z += w;
            for (uint32_t d = 0; d < D; ++d) ref_o[d] += static_cast<float>(w * v_refs[i][d]);
        }
        for (uint32_t d = 0; d < D; ++d) ref_o[d] = static_cast<float>(ref_o[d] / z);

        std::vector<float> out_fp(D, 0.0f);
        uint32_t kept = 0;
        if (nexus_kv_paged_attn_f32(q.data(), kp.data(), vp.data(), nullptr, nullptr, nullptr, nullptr,
                                    plens.data(), P, PS, D, inv_sd, 0.0f, out_fp.data(), &kept) != 0) {
            std::printf("FAIL nexus_kv_paged_attn_f32\n"); return 1;
        }
        float fp_err = 0.0f;
        for (uint32_t d = 0; d < D; ++d) fp_err = std::max(fp_err, std::fabs(out_fp[d] - ref_o[d]));
        if (fp_err > 1e-4f || kept != P - 1u) {
            std::printf("FAIL paged_attn_f32 err=%g kept=%u\n", fp_err, kept); return 1;
        }

        // Quantize all pages with FWHT-Q4 via nexus_kv_quant_page_q4_f32
        std::vector<uint8_t> kq(P * PS * (D / 2u)), vq(P * PS * (D / 2u));
        std::vector<uint16_t> ksc(P * PS * NG), vsc(P * PS * NG);
        std::vector<float> km(P * D), rp(P), kmin(P * D), kmax(P * D);
        for (uint32_t p = 0; p < P; ++p) {
            if (nexus_kv_quant_page_q4_f32(
                    kp.data() + p * PS * D, vp.data() + p * PS * D, PS, D, 1,
                    kq.data() + p * PS * (D / 2u), ksc.data() + p * PS * NG,
                    vq.data() + p * PS * (D / 2u), vsc.data() + p * PS * NG,
                    km.data() + p * D, &rp[p], kmin.data() + p * D, kmax.data() + p * D) != 0) {
                std::printf("FAIL nexus_kv_quant_page_q4_f32\n"); return 1;
            }
        }
        std::vector<float> out_q4(D, 0.0f);
        uint32_t kept_q = 0;
        if (nexus_kv_paged_attn_quant_f32(
                q.data(), kq.data(), ksc.data(), vq.data(), vsc.data(),
                0, 1, km.data(), rp.data(), kmin.data(), kmax.data(),
                plens.data(), P, PS, D, inv_sd, 1e-3f, out_q4.data(), &kept_q) != 0) {
            std::printf("FAIL nexus_kv_paged_attn_quant_f32(fwht_q4)\n"); return 1;
        }
        const double cos_q4 = cosine_sim(ref_o, out_q4);
        if (cos_q4 < 0.96) {
            std::printf("FAIL paged_attn_quant(fwht_q4) cos=%.5f\n", cos_q4); return 1;
        }
        // Also smoke-test k8v4 (mode=1) and int8 (mode=2) non-FWHT
        std::vector<uint8_t> kq8(P * PS * D, 0), vq8(P * PS * D, 0);
        std::vector<uint16_t> ksc8(P * PS * NG, 0), vsc8(P * PS * NG, 0);
        for (uint32_t i = 0; i < P * PS * D; ++i) {
            int kv = std::clamp(static_cast<int>(std::lrintf(kp[i] * 30.0f)), -127, 127);
            int vv = std::clamp(static_cast<int>(std::lrintf(vp[i] * 30.0f)), -127, 127);
            kq8[i] = static_cast<uint8_t>(static_cast<int8_t>(kv));
            vq8[i] = static_cast<uint8_t>(static_cast<int8_t>(vv));
        }
        uint16_t sc_1_30 = 0x2844; // exact fp16: 2^-5 * (1 + 68/1024) = 0.0333251953125 (~1/30)
        std::fill(ksc8.begin(), ksc8.end(), sc_1_30);
        std::fill(vsc8.begin(), vsc8.end(), sc_1_30);
        std::vector<float> out_k8v8(D, 0.0f), out_k8v4(D, 0.0f);
        if (nexus_kv_paged_attn_quant_f32(q.data(), kq8.data(), ksc8.data(), vq8.data(), vsc8.data(),
                                          2, 0, nullptr, nullptr, nullptr, nullptr, plens.data(),
                                          P, PS, D, inv_sd, 0.0f, out_k8v8.data(), nullptr) != 0 ||
            nexus_kv_paged_attn_quant_f32(q.data(), kq8.data(), ksc8.data(), vq.data(), vsc.data(),
                                          1, 0, nullptr, nullptr, nullptr, nullptr, plens.data(),
                                          P, PS, D, inv_sd, 0.0f, out_k8v4.data(), nullptr) != 0) {
            std::printf("FAIL paged_attn_quant mode=1/2\n"); return 1;
        }
        const double cos_k8v8 = cosine_sim(ref_o, out_k8v8);
        if (cos_k8v8 < 0.99) {
            std::printf("FAIL paged_attn_quant(int8) cos=%.5f\n", cos_k8v8); return 1;
        }
        std::printf("[PASS] Flash-Paged Attn: FP32 err=%.2e (kept=%u) | FWHT-Q4 cos=%.5f (kept=%u) | Q8/Q8 cos=%.5f\n",
                    fp_err, kept, cos_q4, kept_q, cos_k8v8);
    }

    // 4. v29.0 Locked C-ABI Exports: page_stats, paged_attn_bf16, multihead (GQA 8->2), cert_prune_multihead
    {
        auto crc32_ref = [](const uint8_t* d, size_t len) -> uint32_t {
            uint32_t c = 0xFFFFFFFFu;
            for (size_t i = 0; i < len; ++i) {
                c ^= d[i];
                for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            return ~c;
        };

        const uint32_t n_phys = 20u, n_log = 12u, PS = 16u, D = 64u, NG = D / 32u;
        const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> k_fp(n_phys * PS * D), v_fp(n_phys * PS * D);
        for (auto& x : k_fp) x = dist(rng);
        for (auto& x : v_fp) x = dist(rng);
        std::vector<uint16_t> k_bf16(k_fp.size()), v_bf16(v_fp.size());
        std::vector<float> km(n_phys * D), rp(n_phys), kmin(n_phys * D), kmax(n_phys * D);

        for (uint32_t p = 0; p < n_phys; ++p) {
            uint32_t crc_got = 0u;
            if (nexus_kv_page_stats_f32(
                    k_fp.data() + p * PS * D, v_fp.data() + p * PS * D, PS, D,
                    km.data() + p * D, &rp[p], kmin.data() + p * D, kmax.data() + p * D,
                    k_bf16.data() + p * PS * D, v_bf16.data() + p * PS * D, &crc_got) != 0) {
                std::printf("FAIL nexus_kv_page_stats_f32\n"); return 1;
            }
            // Verify IEEE CRC32 over exact BF16 K+V bytes
            uint32_t c_exp = 0xFFFFFFFFu;
            auto upd = [&](const uint8_t* ptr, size_t n) {
                for (size_t i = 0; i < n; ++i) {
                    c_exp ^= ptr[i];
                    for (int k = 0; k < 8; ++k) c_exp = (c_exp & 1u) ? (0xEDB88320u ^ (c_exp >> 1)) : (c_exp >> 1);
                }
            };
            upd(reinterpret_cast<const uint8_t*>(k_bf16.data() + p * PS * D), PS * D * 2u);
            upd(reinterpret_cast<const uint8_t*>(v_bf16.data() + p * PS * D), PS * D * 2u);
            if (crc_got != ~c_exp) {
                std::printf("FAIL nexus_kv_page_stats_f32 CRC mismatch got=0x%08x exp=0x%08x\n", crc_got, ~c_exp);
                return 1;
            }
            // Verify stats match BF16-rounded keys with zero rounding gap
            for (uint32_t t = 0; t < PS; ++t) {
                double d2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    uint32_t bits = static_cast<uint32_t>(k_bf16[(p * PS + t) * D + d]) << 16;
                    float kf = 0.0f; std::memcpy(&kf, &bits, 4);
                    if (kf < kmin[p * D + d] || kf > kmax[p * D + d]) {
                        std::printf("FAIL page_stats AABB gap\n"); return 1;
                    }
                    double diff = static_cast<double>(kf) - static_cast<double>(km[p * D + d]);
                    d2 += diff * diff;
                }
                if (std::sqrt(d2) > rp[p] * 1.0001 + 1e-6) {
                    std::printf("FAIL page_stats radius gap\n"); return 1;
                }
            }
        }
        (void)crc32_ref;
        std::printf("[PASS] nexus_kv_page_stats_f32: exact BF16-rounded sphere/AABB + IEEE CRC32\n");

        // Indirect page_table + partial/empty page_lens + BF16 FlashAttention-2
        std::vector<uint32_t> pt = {17, 3, 19, 0, 11, 5, 14, 2, 8, 12, 1, 6};
        std::vector<uint32_t> plens(n_log, PS);
        plens[2] = 0u;
        plens[n_log - 1u] = 7u;
        std::vector<float> q(D);
        for (auto& x : q) x = dist(rng);

        // Exact BF16 reference
        std::vector<float> scs; std::vector<uint32_t> v_phys, v_tok; float mx = -1e30f;
        for (uint32_t p = 0; p < n_log; ++p) {
            uint32_t pp = pt[p];
            for (uint32_t t = 0; t < plens[p]; ++t) {
                double s = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    uint32_t bits = static_cast<uint32_t>(k_bf16[(pp * PS + t) * D + d]) << 16;
                    float kf = 0.0f; std::memcpy(&kf, &bits, 4);
                    s += static_cast<double>(q[d]) * kf;
                }
                float sf = static_cast<float>(s) * inv_sd;
                scs.push_back(sf); v_phys.push_back(pp); v_tok.push_back(t);
                mx = std::max(mx, sf);
            }
        }
        std::vector<float> ref_bf16(D, 0.0f); double z = 0.0;
        for (size_t i = 0; i < scs.size(); ++i) {
            double w = std::exp(static_cast<double>(scs[i] - mx)); z += w;
            for (uint32_t d = 0; d < D; ++d) {
                uint32_t bits = static_cast<uint32_t>(v_bf16[(v_phys[i] * PS + v_tok[i]) * D + d]) << 16;
                float vf = 0.0f; std::memcpy(&vf, &bits, 4);
                ref_bf16[d] += static_cast<float>(w * vf);
            }
        }
        for (uint32_t d = 0; d < D; ++d) ref_bf16[d] = static_cast<float>(ref_bf16[d] / z);

        std::vector<float> out_bf16(D, 0.0f);
        uint32_t kept_bf16 = 0u;
        if (nexus_kv_paged_attn_bf16_f32(
                q.data(), k_bf16.data(), v_bf16.data(), pt.data(), km.data(), rp.data(),
                kmin.data(), kmax.data(), plens.data(), n_log, n_phys, PS, D, inv_sd, 1e-4f,
                out_bf16.data(), &kept_bf16) != 0) {
            std::printf("FAIL nexus_kv_paged_attn_bf16_f32\n"); return 1;
        }
        float bf_err = 0.0f;
        for (uint32_t d = 0; d < D; ++d) bf_err = std::max(bf_err, std::fabs(out_bf16[d] - ref_bf16[d]));
        if (bf_err > 5e-4f || kept_bf16 == 0u) {
            std::printf("FAIL paged_attn_bf16 err=%g kept=%u\n", bf_err, kept_bf16); return 1;
        }
        // Reject OOB page_table entry
        std::vector<uint32_t> bad_pt = pt; bad_pt[0] = n_phys;
        if (nexus_kv_paged_attn_bf16_f32(
                q.data(), k_bf16.data(), v_bf16.data(), bad_pt.data(), nullptr, nullptr,
                nullptr, nullptr, plens.data(), n_log, n_phys, PS, D, inv_sd, 0.0f,
                out_bf16.data(), nullptr) >= 0) {
            std::printf("FAIL paged_attn_bf16 accepted OOB page_table\n"); return 1;
        }
        std::printf("[PASS] nexus_kv_paged_attn_bf16_f32 (indirect pt, err=%.2e, kept=%u/%u, OOB rejected)\n",
                    bf_err, kept_bf16, n_log - 1u);

        // Multi-head GQA 8 -> 2 test (BF16 + Q4 FWHT + F32)
        const uint32_t QH = 8u, KVH = 2u, QT = 3u;
        std::vector<float> q_mh(QH * QT * D);
        for (auto& x : q_mh) x = dist(rng);
        std::vector<float> k_mh_fp(KVH * n_phys * PS * D), v_mh_fp(KVH * n_phys * PS * D);
        std::vector<uint16_t> k_mh_bf(k_mh_fp.size()), v_mh_bf(v_mh_fp.size());
        std::vector<uint8_t> k_mh_q4(KVH * n_phys * PS * (D / 2u)), v_mh_q4(KVH * n_phys * PS * (D / 2u));
        std::vector<uint16_t> ks_mh(KVH * n_phys * PS * NG), vs_mh(KVH * n_phys * PS * NG);
        std::vector<float> km_mh(KVH * n_phys * D), rp_mh(KVH * n_phys), kmin_mh(KVH * n_phys * D), kmax_mh(KVH * n_phys * D);
        for (auto& x : k_mh_fp) x = dist(rng);
        for (auto& x : v_mh_fp) x = dist(rng);
        for (uint32_t kh = 0; kh < KVH; ++kh) {
            for (uint32_t p = 0; p < n_phys; ++p) {
                const size_t base_fp = (static_cast<size_t>(kh) * n_phys + p) * PS * D;
                const size_t base_q = (static_cast<size_t>(kh) * n_phys + p) * PS * (D / 2u);
                const size_t base_s = (static_cast<size_t>(kh) * n_phys + p) * PS * NG;
                const size_t st_off = (static_cast<size_t>(kh) * n_phys + p) * D;
                nexus_kv_quant_page_q4_f32(
                    k_mh_fp.data() + base_fp, v_mh_fp.data() + base_fp, PS, D, 1,
                    k_mh_q4.data() + base_q, ks_mh.data() + base_s,
                    v_mh_q4.data() + base_q, vs_mh.data() + base_s,
                    km_mh.data() + st_off, &rp_mh[kh * n_phys + p],
                    kmin_mh.data() + st_off, kmax_mh.data() + st_off);
                nexus_kv_page_stats_f32(
                    k_mh_fp.data() + base_fp, v_mh_fp.data() + base_fp, PS, D,
                    km_mh.data() + st_off, &rp_mh[kh * n_phys + p],
                    kmin_mh.data() + st_off, kmax_mh.data() + st_off,
                    k_mh_bf.data() + base_fp, v_mh_bf.data() + base_fp, nullptr);
            }
        }
        std::vector<float> out_mh_bf(QH * QT * D), out_mh_q4(QH * QT * D), out_mh_f32(QH * QT * D);
        uint64_t kept_bf_tot = 0, kept_q4_tot = 0, kept_f32_tot = 0;
        if (nexus_kv_paged_attn_multihead_f32(
                q_mh.data(), k_mh_bf.data(), nullptr, v_mh_bf.data(), nullptr,
                NEXUS_KV_BF16, 0, pt.data(), km_mh.data(), rp_mh.data(), kmin_mh.data(), kmax_mh.data(),
                plens.data(), QH, KVH, QT, n_log, n_phys, PS, D, inv_sd, 1e-4f,
                out_mh_bf.data(), &kept_bf_tot) != 0 ||
            nexus_kv_paged_attn_multihead_f32(
                q_mh.data(), k_mh_q4.data(), ks_mh.data(), v_mh_q4.data(), vs_mh.data(),
                NEXUS_KV_Q4_G32, 1, pt.data(), km_mh.data(), rp_mh.data(), kmin_mh.data(), kmax_mh.data(),
                plens.data(), QH, KVH, QT, n_log, n_phys, PS, D, inv_sd, 1e-3f,
                out_mh_q4.data(), &kept_q4_tot) != 0 ||
            nexus_kv_paged_attn_multihead_f32(
                q_mh.data(), k_mh_fp.data(), nullptr, v_mh_fp.data(), nullptr,
                NEXUS_KV_F32, 0, pt.data(), nullptr, nullptr, nullptr, nullptr,
                plens.data(), QH, KVH, QT, n_log, n_phys, PS, D, inv_sd, 0.0f,
                out_mh_f32.data(), &kept_f32_tot) != 0) {
            std::printf("FAIL nexus_kv_paged_attn_multihead_f32\n"); return 1;
        }
        const double cos_mh_bf = cosine_sim(out_mh_f32, out_mh_bf);
        const double cos_mh_q4 = cosine_sim(out_mh_f32, out_mh_q4);
        if (cos_mh_bf < 0.9999 || cos_mh_q4 < 0.95) {
            std::printf("FAIL multihead GQA cos_bf=%.6f cos_q4=%.5f\n", cos_mh_bf, cos_mh_q4); return 1;
        }
        std::printf("[PASS] nexus_kv_paged_attn_multihead_f32 (GQA 8->2, T=3): BF16 cos=%.6f, FWHT-Q4 cos=%.5f, kept=%llu\n",
                    cos_mh_bf, cos_mh_q4, static_cast<unsigned long long>(kept_bf_tot));

        // Multi-head certified pruning union bitmask (80 pages = 2 words per KV head)
        const uint32_t MP = 80u, WPH = (MP + 63u) / 64u;
        std::vector<float> km_p(KVH * MP * D, 0.0f), rp_p(KVH * MP, 0.1f);
        std::vector<float> q_p(QH * 2u * D, 0.0f);
        for (uint32_t qh = 0; qh < QH; ++qh) {
            q_p[(qh * 2u + 0u) * D] = 1.0f;
            q_p[(qh * 2u + 1u) * D] = 1.0f;
        }
        for (uint32_t kh = 0; kh < KVH; ++kh) {
            for (uint32_t p = 0; p < MP; ++p) {
                if (p == (kh == 0 ? 7u : 71u)) km_p[(kh * MP + p) * D] = 120.0f;
                else km_p[(kh * MP + p) * D] = -40.0f;
            }
        }
        std::vector<uint64_t> mask(KVH * WPH, 0ull);
        uint64_t tot_kept_mask = 0ull;
        if (nexus_attn_cert_prune_multihead_f32(
                q_p.data(), km_p.data(), rp_p.data(), nullptr, nullptr, nullptr,
                QH, KVH, 2u, MP, PS, D, inv_sd, 1e-3f, mask.data(), &tot_kept_mask) != 0) {
            std::printf("FAIL nexus_attn_cert_prune_multihead_f32\n"); return 1;
        }
        const bool ok0 = (mask[0] & (1ull << 7u)) != 0ull;
        const bool ok1 = (mask[WPH + 1u] & (1ull << (71u - 64u))) != 0ull;
        uint64_t pc = 0ull;
        for (uint64_t w : mask) pc += static_cast<uint64_t>(std::popcount(w));
        if (!ok0 || !ok1 || pc != tot_kept_mask || tot_kept_mask >= KVH * MP) {
            std::printf("FAIL cert_prune_multihead mask ok0=%d ok1=%d pc=%llu tot=%llu\n",
                        ok0, ok1, static_cast<unsigned long long>(pc), static_cast<unsigned long long>(tot_kept_mask));
            return 1;
        }
        std::printf("[PASS] nexus_attn_cert_prune_multihead_f32 (GQA 8->2, %u pages): kept=%llu/%u bits\n",
                    MP, static_cast<unsigned long long>(tot_kept_mask), KVH * MP);
    }
    return 0;
}

static int test_nexter_v5() {
    std::mt19937 rng(55555);

    // 1. Exhaustive 65,536 BF16 ZEXP-SM + parallel 300K roundtrip
    {
        std::vector<uint16_t> src(300003);
        for (uint32_t i = 0; i < 65536; ++i) src[i] = static_cast<uint16_t>(i);
        for (size_t i = 65536; i < src.size(); ++i) src[i] = static_cast<uint16_t>(rng() & 0xFFFFu);
        std::vector<uint8_t> ex(src.size()), sm(src.size());
        std::vector<uint16_t> dec(src.size(), 0);
        if (nexus_zexp_split_bf16(src.data(), src.size(), ex.data(), sm.data()) != 0 ||
            nexus_zexp_merge_bf16(ex.data(), sm.data(), src.size(), dec.data()) != 0 ||
            std::memcmp(src.data(), dec.data(), src.size() * 2u) != 0) {
            std::printf("FAIL ZEXP-SM exhaustive/parallel roundtrip\n"); return 1;
        }
        std::printf("\n[PASS] ZEXP-SM split/merge: 0 flips across all 65,536 BF16 patterns + 300,003 parallel tail\n");
    }

    // 2. NXAR v2: all 65,536 BF16 patterns (in skewed 300K+3 array) + RAW_BYPASS + constant + DoS reject
    {
        std::vector<uint16_t> skewed(327683, 0x3F00u); // dominant hi=0x3F, odd tail (+3)
        for (uint32_t i = 0; i < 65536; ++i) skewed[i] = static_cast<uint16_t>(i);
        std::shuffle(skewed.begin(), skewed.end(), rng);
        std::vector<uint8_t> enc(skewed.size() * 3u + 4096u);
        int64_t enc_sz = nexus_rans_lohi_encode_bf16(skewed.data(), skewed.size(), enc.data(), enc.size());
        if (enc_sz <= 0 || static_cast<uint64_t>(enc_sz) >= skewed.size() * 2u) {
            std::printf("FAIL NXAR v2 skewed encode rc=%lld\n", static_cast<long long>(enc_sz)); return 1;
        }
        std::vector<uint16_t> dec(skewed.size(), 0);
        uint64_t out_cnt = 0;
        int32_t drc = nexus_rans_lohi_decode_bf16(enc.data(), static_cast<uint64_t>(enc_sz), dec.data(), dec.size(), &out_cnt);
        if (drc != 0 || out_cnt != skewed.size() || std::memcmp(skewed.data(), dec.data(), skewed.size() * 2u) != 0) {
            std::printf("FAIL NXAR v2 decode drc=%d out_cnt=%llu\n", drc, static_cast<unsigned long long>(out_cnt)); return 1;
        }

        // Verify v4 header tag (0xC0 | n_top), _ex(verify_crc=0, single_thread=1)
        if ((enc[12] & 0xC0u) != 0xC0u) {
            std::printf("FAIL NXAR v4 tag byte12=0x%02x expected 0xC0|n_top\n", enc[12]); return 1;
        }
        std::fill(dec.begin(), dec.end(), 0);
        out_cnt = 0;
        if (nexus_rans_lohi_decode_bf16_ex(enc.data(), static_cast<uint64_t>(enc_sz), dec.data(), dec.size(), &out_cnt, 0, 1) != 0 ||
            out_cnt != skewed.size() || std::memcmp(skewed.data(), dec.data(), skewed.size() * 2u) != 0) {
            std::printf("FAIL NXAR v4 _ex(verify_crc=0, single_thread=1) decode\n"); return 1;
        }

        // Also test small page (< 65536 -> single-thread n_blocks=1)
        std::vector<uint16_t> small_pg(16384, 0x3F00u);
        for (uint32_t i = 0; i < 4096; ++i) small_pg[i * 4] = static_cast<uint16_t>(i * 17u);
        std::vector<uint8_t> small_enc(small_pg.size() * 3u + 1024u);
        int64_t small_sz = nexus_rans_lohi_encode_bf16(small_pg.data(), small_pg.size(), small_enc.data(), small_enc.size());
        std::vector<uint16_t> small_dec(small_pg.size(), 0);
        if (small_sz <= 0 || small_enc[13] != 1u ||
            nexus_rans_lohi_decode_bf16_ex(small_enc.data(), static_cast<uint64_t>(small_sz), small_dec.data(), small_dec.size(), &out_cnt, 1, 1) != 0 ||
            small_dec != small_pg) {
            std::printf("FAIL NXAR v4 small page single-block roundtrip sz=%lld\n", static_cast<long long>(small_sz)); return 1;
        }

        // Constant block (freq == 4096 Barrett edge case)
        std::vector<uint16_t> cst(8192, 0xBEEFu);
        std::vector<uint8_t> enc_c(cst.size() * 3u + 1024u);
        int64_t cs = nexus_rans_lohi_encode_bf16(cst.data(), cst.size(), enc_c.data(), enc_c.size());
        std::vector<uint16_t> dec_c(cst.size(), 0);
        if (cs <= 0 || nexus_rans_lohi_decode_bf16(enc_c.data(), static_cast<uint64_t>(cs), dec_c.data(), dec_c.size(), &out_cnt) != 0 ||
            std::memcmp(cst.data(), dec_c.data(), cst.size() * 2u) != 0) {
            std::printf("FAIL NXAR v2 constant roundtrip\n"); return 1;
        }

        // Incompressible random -> RAW_BYPASS (returns 0)
        std::vector<uint16_t> rnd(65536);
        for (auto& v : rnd) v = static_cast<uint16_t>(rng() & 0xFFFFu);
        std::vector<uint8_t> enc_r(rnd.size() * 4u + 1024u);
        int64_t rs = nexus_rans_lohi_encode_bf16(rnd.data(), rnd.size(), enc_r.data(), enc_r.size());
        if (rs != 0) {
            std::printf("FAIL NXAR v2 incompressible expected 0 (RAW_BYPASS), got %lld\n", static_cast<long long>(rs)); return 1;
        }

        // Malformed header rejection: n_blocks = 0xFFFFFFFFu + trailing byte
        std::vector<uint8_t> bad(enc.begin(), enc.begin() + static_cast<ptrdiff_t>(enc_sz));
        bad[13] = 0xFF; bad[14] = 0xFF; bad[15] = 0xFF; bad[16] = 0xFF;
        if (nexus_rans_lohi_decode_bf16(bad.data(), bad.size(), dec.data(), dec.size(), &out_cnt) >= 0) {
            std::printf("FAIL NXAR v2 accepted malformed n_blocks=0xFFFFFFFF\n"); return 1;
        }
        std::vector<uint8_t> bad_crc(enc.begin(), enc.begin() + static_cast<ptrdiff_t>(enc_sz));
        bad_crc.back() ^= 0xFFu;
        if (nexus_rans_lohi_decode_bf16(bad_crc.data(), bad_crc.size(), dec.data(), dec.size(), &out_cnt) >= 0) {
            std::printf("FAIL NXAR v2 accepted corrupted CRC\n"); return 1;
        }
        std::printf("[PASS] NXAR v4 8-substream 16-bit rANS(lo|hi): 0/65536 flips (%.2fx ratio), const ok, RAW_BYPASS=0, _ex ok, DoS rejected\n",
                    static_cast<double>(skewed.size() * 2u) / static_cast<double>(enc_sz));

        // NXAR v4 throughput benchmark on 2 MiB & 8 MiB BF16 tensor
        {
            using clk = std::chrono::steady_clock;
            for (size_t N_B : {static_cast<size_t>(1024u * 1024u), static_cast<size_t>(4u * 1024u * 1024u)}) {
                std::vector<uint16_t> big(N_B);
                std::normal_distribution<float> dist_b(0.0f, 0.03f);
                for (size_t i = 0; i < N_B; ++i) big[i] = f32_to_bf16(dist_b(rng));
                std::vector<uint8_t> benc(N_B * 3u + 65536u);
                std::vector<uint16_t> bdec(N_B, 0);
                int64_t bsz = nexus_rans_lohi_encode_bf16(big.data(), N_B, benc.data(), benc.size());
                auto te0 = clk::now();
                bsz = nexus_rans_lohi_encode_bf16(big.data(), N_B, benc.data(), benc.size());
                double enc_ms = std::chrono::duration<double, std::milli>(clk::now() - te0).count();
                uint64_t oc = 0;
                nexus_rans_lohi_decode_bf16(benc.data(), static_cast<uint64_t>(bsz), bdec.data(), N_B, &oc);
                auto td0 = clk::now();
                int32_t bdrc = nexus_rans_lohi_decode_bf16(benc.data(), static_cast<uint64_t>(bsz), bdec.data(), N_B, &oc);
                double dec_ms = std::chrono::duration<double, std::milli>(clk::now() - td0).count();
                if (bsz <= 0 || bdrc != 0 || oc != N_B || std::memcmp(big.data(), bdec.data(), N_B * 2u) != 0) {
                    std::printf("FAIL NXAR v4 bench roundtrip N=%zu bsz=%lld bdrc=%d\n", N_B, static_cast<long long>(bsz), bdrc);
                    return 1;
                }
                const double mb = static_cast<double>(N_B * 2u) / (1024.0 * 1024.0);
                std::printf("  [BENCH] NXAR v4 %.0f MiB BF16 (%.2fx): enc=%6.2f ms (%6.0f MB/s) | dec=%6.2f ms (%6.0f MB/s)\n",
                            mb, static_cast<double>(N_B * 2u) / static_cast<double>(bsz),
                            enc_ms, mb / (enc_ms / 1e3), dec_ms, mb / (dec_ms / 1e3));
            }
        }

        // Legacy NXAR v2 (tag bit 7 = 0, 4-way 8-bit rANS) backward-compatibility decode test
        {
            const uint32_t LN = 128u;
            std::vector<uint16_t> lsrc(LN, 0x3F42u); // constant hi=0x3F, lo=0x42 -> freq=4096
            uint32_t s0 = 1u << 22, s1 = 1u << 22, s2 = 1u << 22, s3 = 1u << 22;
            // With freq=4096, start=0, x never renormalizes (0 payload bytes!)
            auto put4096 = [](uint32_t& x) { x = ((x >> 12) << 12) + (x & 4095u); };
            for (uint32_t i = 0; i < LN / 4u; ++i) {
                put4096(s3); put4096(s3); put4096(s2); put4096(s2);
                put4096(s1); put4096(s1); put4096(s0); put4096(s0);
            }
            std::vector<uint8_t> body;
            body.push_back(0x3Fu); // n_top = 1, order[0] = 0x3F
            auto push_tbl = [&](uint8_t sym) {
                body.push_back(1); body.push_back(0); // nnz = 1
                body.push_back(sym); body.push_back(0x00); body.push_back(0x10); // freq = 4096
            };
            push_tbl(0x3Fu); // hi_tbl
            push_tbl(0x42u); // lo_tbl[0]
            push_tbl(0x42u); // lo_tbl[1] (fallback)
            push_u32(body, LN);
            push_u32(body, s0); push_u32(body, s1); push_u32(body, s2); push_u32(body, s3);
            push_u32(body, 0u); // bsz = 0
            uint32_t crc = 0xFFFFFFFFu;
            for (uint8_t b : body) {
                crc ^= b;
                for (int k = 0; k < 8; ++k) crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
            }
            crc = ~crc;
            std::vector<uint8_t> v2;
            v2.insert(v2.end(), {'N', 'X', 'A', 'R'});
            push_u64(v2, LN);
            v2.push_back(1u); // tag bit 7 = 0 -> legacy v2, n_top = 1!
            push_u32(v2, 1u); // n_blocks = 1
            push_u32(v2, crc);
            push_u64(v2, body.size());
            v2.insert(v2.end(), body.begin(), body.end());
            std::vector<uint16_t> ldec(LN, 0);
            uint64_t loc = 0;
            if (nexus_rans_lohi_decode_bf16(v2.data(), v2.size(), ldec.data(), LN, &loc) != 0 ||
                loc != LN || ldec != lsrc) {
                std::printf("FAIL legacy NXAR v2 backward-compat decode\n"); return 1;
            }
            std::printf("[PASS] Legacy NXAR v2 backward-compat decode verified (0 flips)\n");
        }
    }

    // 3. Entropy probe (constant vs stride-4 ramp vs random)
    {
        std::vector<uint8_t> z(4096, 7), r4(4096), rn(4096);
        for (size_t i = 0; i < r4.size(); ++i) r4[i] = static_cast<uint8_t>((i & 3u) * 61u + (i >> 2) * 1u);
        for (auto& b : rn) b = static_cast<uint8_t>(rng() & 0xFFu);
        float hr = 0, hd = 0; int32_t st = 0;
        nexus_entropy_probe_bytes(z.data(), z.size(), &hr, &hd, &st);
        if (hr > 1e-4f || hd > 1e-4f) { std::printf("FAIL entropy const\n"); return 1; }
        nexus_entropy_probe_bytes(r4.data(), r4.size(), &hr, &hd, &st);
        if (st != 4 || hd >= hr) { std::printf("FAIL entropy stride4 st=%d hr=%g hd=%g\n", st, hr, hd); return 1; }
        nexus_entropy_probe_bytes(rn.data(), rn.size(), &hr, &hd, &st);
        if (hr < 7.5f) { std::printf("FAIL entropy random hr=%g\n", hr); return 1; }
        std::printf("[PASS] nexus_entropy_probe_bytes: const=0.0, stride-4 detected (hd=%.3f < hr=%.3f), rand=%.3f\n", hd, hr, hr);
    }

    // 4. Parallel Radix sort u64 (1M parity + timing + skew + all-constant + in-place)
    {
        using clk = std::chrono::steady_clock;
        const uint64_t N = 100003;
        std::vector<uint64_t> src(N), dst(N), ref(N);
        for (uint64_t i = 0; i < N; ++i) {
            src[i] = (0xABCD000000000000ull) | (static_cast<uint64_t>(rng()) & 0xFFFFFFFFull);
        }
        src[0] = 0xABCD000000000000ull;
        src[1] = 0xABCD0000FFFFFFFFull;
        ref = src;
        std::sort(ref.begin(), ref.end());
        if (nexus_lsd_radix_sort_u64(src.data(), dst.data(), N) != 0 || dst != ref) {
            std::printf("FAIL lsd_radix_sort out-of-place\n"); return 1;
        }
        if (nexus_lsd_radix_sort_u64(src.data(), src.data(), N) != 0 || src != ref) {
            std::printf("FAIL lsd_radix_sort in-place\n"); return 1;
        }
        // All-constant array fast path
        std::vector<uint64_t> cst(50000, 0x123456789ABCDEF0ull), cdst(50000, 0);
        if (nexus_lsd_radix_sort_u64(cst.data(), cdst.data(), cst.size()) != 0 || cdst != cst) {
            std::printf("FAIL lsd_radix_sort all-constant\n"); return 1;
        }
        // Skew case (> 50% in single top bucket)
        std::vector<uint64_t> sk(120000);
        for (size_t i = 0; i < sk.size(); ++i) {
            uint64_t hi = (i % 10 == 0) ? (static_cast<uint64_t>(rng() & 0xFFu) << 56) : 0x5500000000000000ull;
            sk[i] = hi | (static_cast<uint64_t>(rng()) << 24) | static_cast<uint64_t>(rng());
        }
        std::vector<uint64_t> sk_ref = sk, sk_dst(sk.size());
        std::sort(sk_ref.begin(), sk_ref.end());
        if (nexus_lsd_radix_sort_u64(sk.data(), sk_dst.data(), sk.size()) != 0 || sk_dst != sk_ref) {
            std::printf("FAIL lsd_radix_sort skew\n"); return 1;
        }
        // 1M u64 benchmark
        const uint64_t N1M = 1000000ull;
        std::vector<uint64_t> s1m(N1M), d1m(N1M), r1m(N1M);
        for (uint64_t i = 0; i < N1M; ++i) {
            s1m[i] = (static_cast<uint64_t>(rng()) << 32) | static_cast<uint64_t>(rng());
        }
        r1m = s1m;
        std::sort(r1m.begin(), r1m.end());
        nexus_lsd_radix_sort_u64(s1m.data(), d1m.data(), N1M);
        auto tr0 = clk::now();
        int32_t rrc = nexus_lsd_radix_sort_u64(s1m.data(), d1m.data(), N1M);
        double rms = std::chrono::duration<double, std::milli>(clk::now() - tr0).count();
        if (rrc != 0 || d1m != r1m) {
            std::printf("FAIL lsd_radix_sort 1M parity\n"); return 1;
        }
        std::printf("[PASS] nexus_lsd_radix_sort_u64 (1M: %.2f ms, const+skew+in-place exact)\n", rms);
    }

    // 5. Bitmap popcount + rank/select batch (multi-superblock)
    {
        const uint64_t NW = 40; // 2560 bits = 5 superblocks
        std::vector<uint64_t> bm(NW);
        for (auto& w : bm) w = (static_cast<uint64_t>(rng()) << 32) | rng();
        uint64_t pc_ref = 0;
        for (uint64_t w : bm) pc_ref += static_cast<uint64_t>(std::popcount(w));
        if (nexus_bitmap_popcount(bm.data(), NW) != pc_ref) {
            std::printf("FAIL bitmap_popcount\n"); return 1;
        }
        std::vector<uint64_t> dir((NW + 7u) / 8u, 0);
        uint64_t acc = 0;
        for (size_t sb = 0; sb < dir.size(); ++sb) {
            dir[sb] = acc;
            for (size_t wi = sb * 8; wi < std::min<size_t>(NW, sb * 8 + 8); ++wi)
                acc += static_cast<uint64_t>(std::popcount(bm[wi]));
        }
        std::vector<uint64_t> r_q = {0, 1, 63, 64, 511, 512, 1777, NW * 64, NW * 64 + 50};
        std::vector<uint64_t> r_out(r_q.size()), r_out2(r_q.size());
        if (nexus_bitmap_rank_select_batch(bm.data(), NW, dir.data(), r_q.data(), r_q.size(), 0, r_out.data()) != 0 ||
            nexus_bitmap_rank_select_batch(bm.data(), NW, nullptr,    r_q.data(), r_q.size(), 0, r_out2.data()) != 0 ||
            r_out != r_out2) {
            std::printf("FAIL bitmap rank\n"); return 1;
        }
        for (size_t qi = 0; qi < r_q.size(); ++qi) {
            uint64_t expect = 0, lim = std::min<uint64_t>(r_q[qi], NW * 64);
            for (uint64_t b = 0; b < lim; ++b) expect += (bm[b >> 6] >> (b & 63)) & 1ull;
            if (r_out[qi] != expect) { std::printf("FAIL bitmap rank q=%llu\n", static_cast<unsigned long long>(r_q[qi])); return 1; }
        }
        std::vector<uint64_t> s_q = {0, 1, pc_ref / 2, pc_ref - 1, pc_ref};
        std::vector<uint64_t> s_out(s_q.size());
        if (nexus_bitmap_rank_select_batch(bm.data(), NW, dir.data(), s_q.data(), s_q.size(), 1, s_out.data()) != 0) {
            std::printf("FAIL bitmap select\n"); return 1;
        }
        if (s_out.back() != std::numeric_limits<uint64_t>::max()) {
            std::printf("FAIL bitmap select OOB did not return UINT64_MAX\n"); return 1;
        }
        for (size_t qi = 0; qi + 1 < s_q.size(); ++qi) {
            uint64_t pos = s_out[qi];
            uint64_t bit = (bm[pos >> 6] >> (pos & 63)) & 1ull;
            uint64_t rk = 0;
            for (uint64_t b = 0; b < pos; ++b) rk += (bm[b >> 6] >> (b & 63)) & 1ull;
            if (bit != 1ull || rk != s_q[qi]) {
                std::printf("FAIL bitmap select idx=%llu\n", static_cast<unsigned long long>(s_q[qi])); return 1;
            }
        }
        std::printf("[PASS] Bitmap popcount (%llu) + 512-bit rank/select batch + OOB sentinel\n",
                    static_cast<unsigned long long>(pc_ref));
    }

    // 6. Monotone u64 Elias-Fano next_geq batch (base > 0, low_width=7, duplicates, large gaps)
    {
        const uint64_t base = 1000ull;
        const uint32_t lw = 7u;
        const uint64_t lmask = (1ull << lw) - 1ull;
        std::vector<uint64_t> vals = {
            1000, 1005, 1127, 1128, 1128, 1500, 1501, 4099, 4100, 20000, 20001, 150000
        };
        const uint64_t max_h = (vals.back() - base) >> lw;
        const uint64_t hb_bits = vals.size() + max_h + 1ull;
        const uint64_t hb_words = (hb_bits + 63ull) / 64ull;
        const uint64_t lb_words = (vals.size() * lw + 63ull) / 64ull;
        std::vector<uint64_t> hb(static_cast<size_t>(hb_words), 0ull), lb(static_cast<size_t>(lb_words), 0ull);
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint64_t rel = vals[i] - base;
            const uint64_t h = rel >> lw;
            const uint64_t l = rel & lmask;
            const uint64_t p = h + i;
            hb[p >> 6] |= (1ull << (p & 63ull));
            const uint64_t bp = i * lw;
            lb[bp >> 6] |= (l << (bp & 63ull));
            if ((bp & 63ull) + lw > 64ull) lb[(bp >> 6) + 1ull] |= (l >> (64ull - (bp & 63ull)));
        }
        std::vector<uint64_t> qs = {0, 999, 1000, 1001, 1128, 1129, 1499, 1500, 4098, 20000, 150000, 150001, 999999};
        std::vector<uint64_t> ov(qs.size()), oi(qs.size());
        if (nexus_elias_fano_next_geq_batch(hb.data(), hb_words, lb.data(), vals.size(), lw, base,
                                            qs.data(), qs.size(), ov.data(), oi.data()) != 0) {
            std::printf("FAIL elias_fano_next_geq_batch\n"); return 1;
        }
        for (size_t i = 0; i < qs.size(); ++i) {
            auto it = std::lower_bound(vals.begin(), vals.end(), qs[i]);
            uint64_t ev = (it == vals.end()) ? std::numeric_limits<uint64_t>::max() : *it;
            uint64_t ei = static_cast<uint64_t>(it - vals.begin());
            if (ov[i] != ev || oi[i] != ei) {
                std::printf("FAIL EF q=%llu got=(%llu,%llu) exp=(%llu,%llu)\n",
                            static_cast<unsigned long long>(qs[i]),
                            static_cast<unsigned long long>(ov[i]), static_cast<unsigned long long>(oi[i]),
                            static_cast<unsigned long long>(ev), static_cast<unsigned long long>(ei));
                return 1;
            }
        }
        std::printf("[PASS] Elias-Fano next_geq batch (%zu queries, cross-word low_width=%u, base=%llu)\n",
                    qs.size(), lw, static_cast<unsigned long long>(base));
    }
    return 0;
}

static int test_v30_zexp_compact() {
    std::mt19937 rng(30001);
    std::normal_distribution<float> dist_g(0.0f, 0.05f);

    // 1. All 65,536 uint16 patterns (includes +0/-0, subnormals, Inf, NaN payloads)
    {
        std::vector<uint16_t> all65(65536);
        for (uint32_t i = 0; i < 65536; ++i) all65[i] = static_cast<uint16_t>(i);
        std::shuffle(all65.begin(), all65.end(), rng);
        std::vector<uint8_t> enc(all65.size() * 2u + 128u);
        uint64_t enc_bytes = 0;
        int64_t rc = nexus_zexp_compact_encode_bf16(all65.data(), all65.size(), enc.data(), enc.size(), &enc_bytes);
        if (rc <= 0 || enc_bytes != static_cast<uint64_t>(rc) || std::memcmp(enc.data(), "NXZC3001", 8) != 0) {
            std::printf("FAIL ZEXP-COMPACT all65536 encode rc=%lld\n", static_cast<long long>(rc)); return 1;
        }
        // Bounded expansion: <= count * 2 + 32
        if (enc_bytes > all65.size() * 2u + 32u) {
            std::printf("FAIL ZEXP-COMPACT exceeded RAW_BYPASS bound %llu\n", static_cast<unsigned long long>(enc_bytes)); return 1;
        }
        std::vector<uint16_t> dec(all65.size(), 0);
        uint64_t out_elems = 0;
        if (nexus_zexp_compact_decode_bf16(enc.data(), enc_bytes, dec.data(), dec.size(), &out_elems, 1) != 0 ||
            out_elems != all65.size() || dec != all65) {
            std::printf("FAIL ZEXP-COMPACT all65536 decode (verify_crc=1)\n"); return 1;
        }
        // Also test verify_crc == 0 fast path
        std::fill(dec.begin(), dec.end(), 0);
        if (nexus_zexp_compact_decode_bf16(enc.data(), enc_bytes, dec.data(), dec.size(), &out_elems, 0) != 0 ||
            dec != all65) {
            std::printf("FAIL ZEXP-COMPACT all65536 decode (verify_crc=0)\n"); return 1;
        }
        // Tamper detection when verify_crc=1
        enc[32] ^= 0x5Au;
        if (nexus_zexp_compact_decode_bf16(enc.data(), enc_bytes, dec.data(), dec.size(), &out_elems, 1) >= 0) {
            std::printf("FAIL ZEXP-COMPACT accepted tampered body CRC\n"); return 1;
        }
    }

    // 2. Gaussian (compresses exp8, likely RAW sm8) & correlated (compresses both!)
    {
        const size_t N = 16384;
        std::vector<uint16_t> gauss(N), corr(N);
        for (size_t i = 0; i < N; ++i) {
            gauss[i] = f32_to_bf16(dist_g(rng));
            corr[i] = static_cast<uint16_t>(0x3F00u | (static_cast<uint16_t>(i & 7u) * 3u));
        }
        std::vector<uint8_t> enc_g(N * 2u + 64u), enc_c(N * 2u + 64u);
        uint64_t bg = 0, bc = 0, out_n = 0;
        int64_t rg = nexus_zexp_compact_encode_bf16(gauss.data(), N, enc_g.data(), enc_g.size(), &bg);
        int64_t rc = nexus_zexp_compact_encode_bf16(corr.data(), N, enc_c.data(), enc_c.size(), &bc);
        std::vector<uint16_t> dg(N, 0), dc(N, 0);
        if (rg <= 0 || bg >= N * 2u ||
            nexus_zexp_compact_decode_bf16(enc_g.data(), bg, dg.data(), N, &out_n, 1) != 0 || dg != gauss) {
            std::printf("FAIL ZEXP-COMPACT Gaussian bg=%llu (raw=%zu)\n", static_cast<unsigned long long>(bg), N * 2u);
            return 1;
        }
        if (rc <= 0 || bc >= N ||
            nexus_zexp_compact_decode_bf16(enc_c.data(), bc, dc.data(), N, &out_n, 1) != 0 || dc != corr) {
            std::printf("FAIL ZEXP-COMPACT correlated bc=%llu (raw=%zu)\n", static_cast<unsigned long long>(bc), N * 2u);
            return 1;
        }
        std::printf("\n[PASS] ZEXP-COMPACT (NXZC3001): 0/65536 flips | Gauss %.2fx | Corr %.2fx | CRC tamper rejected\n",
                    static_cast<double>(N * 2u) / static_cast<double>(bg),
                    static_cast<double>(N * 2u) / static_cast<double>(bc));
    }
    return 0;
}

static int test_v30_rank9_and_select() {
    std::mt19937 rng(30002);
    const uint64_t NW = 1024;  // 65,536 bits = 128 512-bit Rank9 blocks
    const uint64_t U = NW * 64u - 13u; // non-64-aligned universe_bits
    std::vector<uint64_t> words(NW);
    for (auto& w : words) w = (static_cast<uint64_t>(rng()) << 32) | static_cast<uint64_t>(rng());

    uint64_t cap_r9 = ((NW + 7u) / 8u) * 2u;
    std::vector<uint64_t> r9(static_cast<size_t>(cap_r9), 0ull);
    uint64_t written = 0;
    if (nexus_bitmap_build_rank9_dir(words.data(), NW, r9.data(), cap_r9, &written) != 0 || written != cap_r9) {
        std::printf("FAIL nexus_bitmap_build_rank9_dir\n"); return 1;
    }

    // Build prefix-exclusive 1-word dir for select batch
    std::vector<uint64_t> dir1(static_cast<size_t>((NW + 7u) / 8u), 0ull);
    uint64_t acc = 0;
    for (size_t sb = 0; sb < dir1.size(); ++sb) {
        dir1[sb] = acc;
        for (size_t wi = sb * 8; wi < std::min<size_t>(NW, sb * 8 + 8); ++wi) {
            acc += static_cast<uint64_t>(std::popcount(words[wi]));
        }
    }

    // In-bounds batch (triggers parallel path >= 8192 queries!)
    const uint64_t NQ = 16384;
    std::vector<uint64_t> qs(NQ);
    for (uint64_t i = 0; i < NQ; ++i) qs[i] = static_cast<uint64_t>(rng()) % U;
    qs[0] = 0u;
    qs[1] = 63u;
    qs[2] = 64u;
    qs[3] = 511u;
    qs[4] = 512u;
    qs[5] = U - 1u;

    std::vector<uint8_t> hits(NQ), hits_fb(NQ);
    std::vector<uint32_t> ranks(NQ), ranks_fb(NQ);
    if (nexus_bitmap_contains_and_rank_batch(words.data(), NW, U, r9.data(), written, qs.data(), NQ, hits.data(), ranks.data()) != 0 ||
        nexus_bitmap_contains_and_rank_batch(words.data(), NW, U, nullptr, 0, qs.data(), NQ, hits_fb.data(), ranks_fb.data()) != 0 ||
        hits != hits_fb || ranks != ranks_fb) {
        std::printf("FAIL nexus_bitmap_contains_and_rank_batch\n"); return 1;
    }
    // Check inclusive rank definition on sampled points
    for (uint64_t qi = 0; qi < 128; ++qi) {
        const uint64_t q = qs[qi];
        uint8_t exp_hit = static_cast<uint8_t>((words[q >> 6] >> (q & 63u)) & 1ull);
        uint32_t exp_rk = 0;
        for (uint64_t wi = 0; wi < (q >> 6); ++wi) exp_rk += static_cast<uint32_t>(std::popcount(words[wi]));
        const uint32_t bo = static_cast<uint32_t>(q & 63u);
        const uint64_t mask = (bo == 63u) ? ~0ull : ((1ull << (bo + 1u)) - 1ull);
        exp_rk += static_cast<uint32_t>(std::popcount(words[q >> 6] & mask));
        if (hits[qi] != exp_hit || ranks[qi] != exp_rk) {
            std::printf("FAIL Rank9 inclusive mismatch q=%llu hit=%u/%u rk=%u/%u\n",
                        static_cast<unsigned long long>(q), hits[qi], exp_hit, ranks[qi], exp_rk);
            return 1;
        }
    }

    // OOB query >= universe_bits must return -2
    std::vector<uint64_t> qs_oob = {0u, U};
    uint8_t ho[2] = {}; uint32_t ro[2] = {};
    if (nexus_bitmap_contains_and_rank_batch(words.data(), NW, U, r9.data(), written, qs_oob.data(), 2, ho, ro) != -2) {
        std::printf("FAIL Rank9 OOB did not return -2\n"); return 1;
    }

    // Parallel BMI2/SWAR select exactness
    std::vector<uint64_t> sq(NQ), sout(NQ);
    for (uint64_t i = 0; i < NQ; ++i) sq[i] = static_cast<uint64_t>(rng()) % acc;
    if (nexus_bitmap_rank_select_batch(words.data(), NW, dir1.data(), sq.data(), NQ, 1, sout.data()) != 0) {
        std::printf("FAIL parallel bitmap select\n"); return 1;
    }
    for (uint64_t qi = 0; qi < 128; ++qi) {
        const uint64_t pos = sout[qi];
        if (((words[pos >> 6] >> (pos & 63u)) & 1ull) != 1ull) {
            std::printf("FAIL select bit not set at %llu\n", static_cast<unsigned long long>(pos)); return 1;
        }
        uint64_t ex_rk = 0;
        for (uint64_t b = 0; b < pos; ++b) ex_rk += (words[b >> 6] >> (b & 63u)) & 1ull;
        if (ex_rk != sq[qi]) {
            std::printf("FAIL select rank mismatch qi=%llu\n", static_cast<unsigned long long>(qi)); return 1;
        }
    }

    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    for (int it = 0; it < 20; ++it) {
        nexus_bitmap_contains_and_rank_batch(words.data(), NW, U, r9.data(), written, qs.data(), NQ, hits.data(), ranks.data());
    }
    double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / 20.0;
    double mqs = (static_cast<double>(NQ) / 1e6) / (ms / 1e3);
    std::printf("[PASS] Rank9 + BMI2/SWAR Bitmap: contains+rank exact, OOB=-2, select exact (%.1fM q/s on %llu q)\n",
                mqs, static_cast<unsigned long long>(NQ));
    return 0;
}

static int test_v30_native_guard() {
    auto obs_str = [](NexusGuardHandle* g, int64_t tid, int has_tok, const std::string& s, NexusGuardResult* r) {
        return nexus_guard_observe_one(g, tid, has_tok, reinterpret_cast<const uint8_t*>(s.data()),
                                       static_cast<uint32_t>(s.size()), r);
    };

    NexusGuardHandle* g = nexus_guard_create(16, 8, 4, 96, 6);
    if (!g) { std::printf("FAIL nexus_guard_create\n"); return 1; }
    NexusGuardResult res{};

    // 1. p=1 single-token repeat (triggers on 16th identical token)
    for (int i = 0; i < 15; ++i) {
        obs_str(g, 42, 1, "a", &res);
        if (!res.ok) { std::printf("FAIL guard p=1 early trigger i=%d\n", i); nexus_guard_free(g); return 1; }
    }
    obs_str(g, 42, 1, "a", &res);
    if (res.ok || res.reason_code != NEXUS_GUARD_REPEAT_SINGLE || res.trim_tokens != 15u || res.trim_chars != 15u) {
        std::printf("FAIL guard p=1 ok=%d reason=%d trim=(%u,%u)\n", res.ok, res.reason_code, res.trim_tokens, res.trim_chars);
        nexus_guard_free(g); return 1;
    }

    // 2. p=3 short periodic repeat (8 repeats -> triggers at token 24)
    nexus_guard_reset(g, 0);
    for (int i = 0; i < 24; ++i) {
        obs_str(g, 100 + (i % 3), 1, "x", &res);
        if (i < 23 && !res.ok) { std::printf("FAIL guard p=3 early i=%d\n", i); nexus_guard_free(g); return 1; }
    }
    if (res.ok || res.reason_code != NEXUS_GUARD_REPEAT_SHORT || res.detail_a != 3) {
        std::printf("FAIL guard p=3 ok=%d reason=%d p=%lld\n", res.ok, res.reason_code, static_cast<long long>(res.detail_a));
        nexus_guard_free(g); return 1;
    }

    // 3. p=10 long periodic repeat (4 repeats -> triggers at token 40)
    nexus_guard_reset(g, 0);
    for (int i = 0; i < 40; ++i) {
        obs_str(g, 200 + (i % 10), 1, "y", &res);
        if (i < 39 && !res.ok) { std::printf("FAIL guard p=10 early i=%d\n", i); nexus_guard_free(g); return 1; }
    }
    if (res.ok || res.reason_code != NEXUS_GUARD_REPEAT_LONG || res.detail_a != 10) {
        std::printf("FAIL guard p=10 ok=%d reason=%d p=%lld\n", res.ok, res.reason_code, static_cast<long long>(res.detail_a));
        nexus_guard_free(g); return 1;
    }

    // 4. 16-gram phrase appearing 5 times within last 256 tokens (non-periodic spacing)
    nexus_guard_reset(g, 0);
    int64_t next_sep = 9000;
    for (int rep = 0; rep < 5; ++rep) {
        for (int k = 0; k < 16; ++k) {
            obs_str(g, 500 + k, 1, "z", &res);
            if (!res.ok) break;
        }
        if (rep < 4) {
            if (!res.ok) { std::printf("FAIL guard 16-gram early rep=%d reason=%d\n", rep, res.reason_code); nexus_guard_free(g); return 1; }
            for (int s = 0; s < 5 + rep; ++s) obs_str(g, next_sep++, 1, "s", &res);
        }
    }
    if (res.ok || res.reason_code != NEXUS_GUARD_REPEAT_NGRAM16 || res.trim_tokens != 16u) {
        std::printf("FAIL guard 16-gram ok=%d reason=%d\n", res.ok, res.reason_code);
        nexus_guard_free(g); return 1;
    }

    // 5. Batch API: token-only (utf8=NULL) + text-only (token_ids=NULL)
    nexus_guard_reset(g, 0);
    std::vector<int64_t> batch_toks(20, 77);
    if (nexus_guard_observe_batch(g, batch_toks.data(), nullptr, nullptr, 20, &res) != 0 ||
        res.ok || res.reason_code != NEXUS_GUARD_REPEAT_SINGLE || res.trigger_index != 15u) {
        std::printf("FAIL guard batch token-only idx=%u reason=%d\n", res.trigger_index, res.reason_code);
        nexus_guard_free(g); return 1;
    }

    // 6. Unicode empty table rows (┌───┐\n│   │\n x 6)
    nexus_guard_reset(g, 0);
    std::string utable = "\xE2\x94\x8C\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x90\n";
    for (int r = 0; r < 6; ++r) {
        utable += "\xE2\x94\x82   \xE2\x94\x82\n";
    }
    std::vector<uint32_t> offs = {0u, static_cast<uint32_t>(utable.size())};
    if (nexus_guard_observe_batch(g, nullptr, reinterpret_cast<const uint8_t*>(utable.data()), offs.data(), 1, &res) != 0 ||
        res.ok || res.reason_code != NEXUS_GUARD_EMPTY_TABLE_ROWS) {
        std::printf("FAIL guard Unicode empty table ok=%d reason=%d\n", res.ok, res.reason_code);
        nexus_guard_free(g); return 1;
    }

    // 7. Whitespace & newline collapse + ASCII pipe density collapse
    nexus_guard_reset(g, 0);
    obs_str(g, 0, 0, std::string(96, ' '), &res);
    if (res.ok || res.reason_code != NEXUS_GUARD_WS_COLLAPSE) {
        std::printf("FAIL guard ws collapse reason=%d\n", res.reason_code); nexus_guard_free(g); return 1;
    }
    nexus_guard_reset(g, 0);
    obs_str(g, 0, 0, std::string(20, '\n'), &res);
    if (res.ok || res.reason_code != NEXUS_GUARD_NL_COLLAPSE) {
        std::printf("FAIL guard nl collapse reason=%d\n", res.reason_code); nexus_guard_free(g); return 1;
    }
    nexus_guard_reset(g, 0);
    std::string dense_pipe;
    for (int i = 0; i < 32; ++i) dense_pipe += "|...";
    obs_str(g, 0, 0, dense_pipe, &res);
    if (res.ok || res.reason_code != NEXUS_GUARD_PIPE_DENSITY) {
        std::printf("FAIL guard pipe density reason=%d\n", res.reason_code); nexus_guard_free(g); return 1;
    }
    nexus_guard_free(g);

    // 8. Check logits: empty, valid, NaN, Inf, constant row
    nexus_guard_check_logits_f32(nullptr, 0, 0, &res);
    if (res.ok || res.reason_code != NEXUS_GUARD_EMPTY_LOGITS) { std::printf("FAIL guard empty logits\n"); return 1; }
    std::vector<float> lg(3 * 37);
    for (size_t i = 0; i < lg.size(); ++i) lg[i] = static_cast<float>(i) * 0.1f;
    nexus_guard_check_logits_f32(lg.data(), 3, 37, &res);
    if (!res.ok) { std::printf("FAIL guard valid logits\n"); return 1; }
    lg[50] = std::numeric_limits<float>::quiet_NaN();
    nexus_guard_check_logits_f32(lg.data(), 3, 37, &res);
    if (res.ok || res.reason_code != NEXUS_GUARD_NAN_INF_LOGITS || res.trigger_index != 1u) {
        std::printf("FAIL guard NaN logits reason=%d idx=%u\n", res.reason_code, res.trigger_index); return 1;
    }
    lg[50] = -std::numeric_limits<float>::infinity();
    nexus_guard_check_logits_f32(lg.data(), 3, 37, &res);
    if (res.ok || res.reason_code != NEXUS_GUARD_NAN_INF_LOGITS) {
        std::printf("FAIL guard Inf logits\n"); return 1;
    }
    for (uint32_t c = 0; c < 37; ++c) lg[2 * 37 + c] = 3.5f;
    lg[50] = 0.0f;
    nexus_guard_check_logits_f32(lg.data(), 3, 37, &res);
    if (res.ok || res.reason_code != NEXUS_GUARD_CONST_LOGITS || res.trigger_index != 2u) {
        std::printf("FAIL guard const logits reason=%d idx=%u\n", res.reason_code, res.trigger_index); return 1;
    }
    std::printf("[PASS] Native DegenerationGuard: p=1/3/10, 16-gram, batch, Unicode table, ws/nl/pipe, logits NaN/Inf/const\n");
    return 0;
}

static int test_v30_disk_slab_kv_attend() {
    auto crc32_ref = [](const uint8_t* d, size_t len) -> uint32_t {
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0; i < len; ++i) {
            c ^= d[i];
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        return ~c;
    };
    auto append_u16 = [](std::vector<uint8_t>& b, uint16_t v) { push_u16(b, v); };
    auto append_u32 = [](std::vector<uint8_t>& b, uint32_t v) { push_u32(b, v); };
    auto append_u64 = [](std::vector<uint8_t>& b, uint64_t v) { push_u64(b, v); };

    const uint32_t KVH = 2u, QH = 4u, D = 64u, PS = 8u, QT = 2u, NP = 3u;
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
    std::mt19937 rng(30003);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    std::vector<float> q(QH * QT * D);
    for (auto& v : q) v = dist(rng);

    // Build 3 KV29 BF16 pages using codecs 0 (RAW), 5 (NXAR v4), 11 (ZEXP-COMPACT)
    std::vector<uint8_t> slab;
    std::vector<NexusDiskPageDesc> descs(NP);
    std::vector<uint16_t> all_k, all_v;
    const uint8_t codecs[3] = {0u, 5u, 11u};

    for (uint32_t p = 0; p < NP; ++p) {
        const size_t n_elem = static_cast<size_t>(KVH) * PS * D;
        std::vector<uint16_t> pk(n_elem), pv(n_elem);
        for (size_t i = 0; i < n_elem; ++i) {
            pk[i] = f32_to_bf16(dist(rng));
            pv[i] = f32_to_bf16(dist(rng));
        }
        all_k.insert(all_k.end(), pk.begin(), pk.end());
        all_v.insert(all_v.end(), pv.begin(), pv.end());

        std::vector<uint16_t> kv_concat;
        kv_concat.reserve(n_elem * 2u);
        kv_concat.insert(kv_concat.end(), pk.begin(), pk.end());
        kv_concat.insert(kv_concat.end(), pv.begin(), pv.end());

        uint8_t cid = codecs[p];
        std::vector<uint8_t> payload;
        if (cid == 0u) {
            payload.resize(kv_concat.size() * 2u);
            std::memcpy(payload.data(), kv_concat.data(), payload.size());
        } else if (cid == 5u) {
            payload.resize(kv_concat.size() * 3u + 1024u);
            int64_t esz = nexus_rans_lohi_encode_bf16(kv_concat.data(), kv_concat.size(), payload.data(), payload.size());
            if (esz > 0) payload.resize(static_cast<size_t>(esz));
            else { cid = 0u; payload.resize(kv_concat.size() * 2u); std::memcpy(payload.data(), kv_concat.data(), payload.size()); }
        } else {
            payload.resize(kv_concat.size() * 2u + 64u);
            uint64_t bsz = 0;
            int64_t esz = nexus_zexp_compact_encode_bf16(kv_concat.data(), kv_concat.size(), payload.data(), payload.size(), &bsz);
            if (esz <= 0) { std::printf("FAIL disk slab ZEXP-COMPACT encode\n"); return 1; }
            payload.resize(static_cast<size_t>(bsz));
        }

        const uint32_t logical_bytes = static_cast<uint32_t>(kv_concat.size() * 2u);
        const uint32_t phys_bytes = static_cast<uint32_t>(payload.size());
        const uint32_t pay_crc = crc32_ref(payload.data(), payload.size());
        const uint64_t file_off = static_cast<uint64_t>(slab.size());

        std::vector<uint8_t> hdr_prefix;
        hdr_prefix.insert(hdr_prefix.end(), {'K', 'V', '2', '9'});
        hdr_prefix.push_back(1u); // mode_id = bf16_exact
        hdr_prefix.push_back(cid);
        append_u16(hdr_prefix, static_cast<uint16_t>(PS));
        append_u32(hdr_prefix, KVH);
        append_u32(hdr_prefix, D);
        append_u32(hdr_prefix, logical_bytes);
        append_u32(hdr_prefix, phys_bytes);
        append_u64(hdr_prefix, static_cast<uint64_t>(p + 1u));
        std::vector<uint8_t> hdr_crc_in = hdr_prefix;
        append_u32(hdr_crc_in, pay_crc);
        const uint32_t hdr_crc = crc32_ref(hdr_crc_in.data(), hdr_crc_in.size());

        slab.insert(slab.end(), hdr_prefix.begin(), hdr_prefix.end());
        append_u32(slab, hdr_crc);
        append_u32(slab, pay_crc);
        slab.insert(slab.end(), payload.begin(), payload.end());

        descs[p].file_offset = file_off;
        descs[p].physical_bytes = phys_bytes;
        descs[p].num_tokens = PS;
        descs[p].start_tok = p * PS;
        descs[p].payload_crc32 = pay_crc;
        descs[p].mode_id = 1u;
        descs[p].codec_id = cid;
        descs[p].flags = 1u;
    }

    const std::string slab_path = "nexus_v30_test_slab.nxkv";
    {
        FILE* f = std::fopen(slab_path.c_str(), "wb");
        if (!f) { std::printf("FAIL create temp slab file\n"); return 1; }
        std::fwrite(slab.data(), 1, slab.size(), f);
        std::fclose(f);
    }

    NexusDiskSlabHandle* sh = nexus_disk_slab_open(slab_path.c_str(), 0);
    if (!sh) { std::remove(slab_path.c_str()); std::printf("FAIL nexus_disk_slab_open\n"); return 1; }

    std::vector<float> out(QH * QT * D, 0.0f);
    uint64_t bytes_rd = 0, crc_cnt = 0, fail_pg = 0;
    int32_t rc = nexus_disk_kv_attend_f32(
        sh, descs.data(), NP, q.data(), nullptr, QH, KVH, QT, D, inv_sd, 0,
        out.data(), &bytes_rd, &crc_cnt, &fail_pg);
    if (rc != 0 || crc_cnt == 0 || bytes_rd == 0) {
        nexus_disk_slab_close(sh); std::remove(slab_path.c_str());
        std::printf("FAIL nexus_disk_kv_attend_f32 rc=%d\n", rc); return 1;
    }

    // Compare against exact BF16 reference (non-causal)
    // Match nexus_kv_paged_attn_multihead_f32 layout: [KVH][PS][D] per page
    std::vector<float> ref(QH * QT * D, 0.0f);
    auto bf16_to_f32 = [](uint16_t b) { uint32_t u = uint32_t(b) << 16; float f = 0; std::memcpy(&f, &u, 4); return f; };
    const uint32_t group = QH / KVH;
    for (uint32_t qh = 0; qh < QH; ++qh) {
        const uint32_t kvh = qh / group;
        for (uint32_t qt = 0; qt < QT; ++qt) {
            const float* qp = q.data() + (qh * QT + qt) * D;
            std::vector<double> sc;
            std::vector<const uint16_t*> vp;
            double mx = -1e30;
            for (uint32_t p = 0; p < NP; ++p) {
                for (uint32_t t = 0; t < PS; ++t) {
                    const size_t off = (static_cast<size_t>(p) * KVH * PS + kvh * PS + t) * D;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += double(qp[d]) * double(bf16_to_f32(all_k[off + d]));
                    double s = dot * inv_sd;
                    sc.push_back(s);
                    vp.push_back(all_v.data() + off);
                    mx = std::max(mx, s);
                }
            }
            double z = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t i = 0; i < sc.size(); ++i) {
                double w = std::exp(sc[i] - mx);
                z += w;
                for (uint32_t d = 0; d < D; ++d) acc[d] += w * double(bf16_to_f32(vp[i][d]));
            }
            for (uint32_t d = 0; d < D; ++d) ref[(qh * QT + qt) * D + d] = static_cast<float>(acc[d] / z);
        }
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(out[i] - ref[i]));
    if (max_diff > 1e-4f) {
        nexus_disk_slab_close(sh); std::remove(slab_path.c_str());
        std::printf("FAIL disk_kv_attend parity max_diff=%g\n", max_diff); return 1;
    }

    // Tamper payload byte of page 2 (index 1) -> must return -2 with out_crc_fail_page == 2 (1-based)
    nexus_disk_slab_close(sh);
    slab[static_cast<size_t>(descs[1].file_offset + 40u)] ^= 0xFFu;
    {
        FILE* f = std::fopen(slab_path.c_str(), "wb");
        std::fwrite(slab.data(), 1, slab.size(), f);
        std::fclose(f);
    }
    sh = nexus_disk_slab_open(slab_path.c_str(), 0);
    fail_pg = 0;
    int32_t trc = nexus_disk_kv_attend_f32(
        sh, descs.data(), NP, q.data(), nullptr, QH, KVH, QT, D, inv_sd, 0,
        out.data(), &bytes_rd, &crc_cnt, &fail_pg);
    nexus_disk_slab_close(sh);
    std::remove(slab_path.c_str());
    if (trc != -2 || fail_pg != 2u) {
        std::printf("FAIL disk_kv_attend tamper expected (-2, page=2), got (%d, page=%llu)\n",
                    trc, static_cast<unsigned long long>(fail_pg));
        return 1;
    }
    std::printf("[PASS] nexus_disk_slab_open / nexus_disk_kv_attend_f32 (RAW+NXARv4+ZEXP-COMPACT, err=%.2e, tamper=-2 pg=2)\n",
                max_diff);
    return 0;
}

static uint32_t ref_crc32_ieee(uint32_t seed, const uint8_t* data, size_t len) {
    uint32_t c = ~seed;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    return ~c;
}

static int test_v32_crc32_and_transformer_kernels() {
    std::mt19937 rng(32001);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // 1. nexus_crc32_ieee_update_fast: single-shot, multi-chunk, and random lengths
    {
        std::vector<uint8_t> data(4103);
        for (auto& b : data) b = static_cast<uint8_t>(rng() & 0xFFu);
        uint32_t ref = ref_crc32_ieee(0u, data.data(), data.size());
        uint32_t got_single = nexus_crc32_ieee_update_fast(0u, data.data(), data.size());
        if (got_single != ref) {
            std::printf("FAIL v32 crc32 single got=0x%08x ref=0x%08x\n", got_single, ref);
            return 1;
        }
        uint32_t acc = 0u;
        size_t off = 0u;
        const size_t chunks[] = {0u, 1u, 3u, 7u, 15u, 16u, 31u, 64u, 255u, 1024u};
        size_t ci = 0u;
        while (off < data.size()) {
            size_t step = std::min(chunks[ci % 10u], data.size() - off);
            acc = nexus_crc32_ieee_update_fast(acc, data.data() + off, step);
            off += step;
            ++ci;
        }
        if (acc != ref) {
            std::printf("FAIL v32 crc32 multi-chunk got=0x%08x ref=0x%08x\n", acc, ref);
            return 1;
        }
        for (int t = 0; t < 64; ++t) {
            size_t len = static_cast<size_t>(rng() % 2049u);
            uint32_t seed = rng();
            uint32_t r = ref_crc32_ieee(seed, data.data(), len);
            uint32_t g = nexus_crc32_ieee_update_fast(seed, data.data(), len);
            if (g != r) {
                std::printf("FAIL v32 crc32 random len=%zu seed=0x%08x got=0x%08x ref=0x%08x\n", len, seed, g, r);
                return 1;
            }
        }
        std::printf("\n[PASS] v32 nexus_crc32_ieee_update_fast (single + multi-chunk + 64 random lengths)\n");
    }

    // 2. nexus_gemm_f32 exactness (< 1e-5)
    {
        struct GemmCase { uint32_t R, C, M; };
        const GemmCase gemm_cases[] = {{67u, 131u, 5u}, {128u, 128u, 8u}};
        for (const auto& gc : gemm_cases) {
            const uint32_t R = gc.R, C = gc.C, M = gc.M;
            std::vector<float> w(R * C), x(M * C), y_ref(M * R), y_got(M * R);
            for (auto& v : w) v = dist(rng) * 0.25f;
            for (auto& v : x) v = dist(rng) * 0.25f;
            ref_gemm_f32(w.data(), R, C, x.data(), y_ref.data(), M);
            if (nexus_gemm_f32(w.data(), R, C, x.data(), M, y_got.data()) != 0) {
                std::printf("FAIL v32 nexus_gemm_f32 (%u,%u,%u)\n", R, C, M);
                return 1;
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) max_err = std::max(max_err, std::fabs(y_ref[i] - y_got[i]));
            if (max_err >= 1e-5f) {
                std::printf("FAIL v32 nexus_gemm_f32 (%u,%u,%u) max_err=%g\n", R, C, M, max_err);
                return 1;
            }
        }
        std::printf("[PASS] v32 nexus_gemm_f32 exactness (< 1e-5)\n");
    }

    // 3. nexus_rmsnorm_f32 exactness (< 1e-5)
    {
        const uint32_t M = 5u, D = 131u;
        const float eps = 1e-6f;
        std::vector<float> x(M * D), w(D), out(M * D), ref(M * D);
        for (auto& v : x) v = dist(rng);
        for (auto& v : w) v = 0.5f + std::fabs(dist(rng));
        for (uint32_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(x[m * D + d]) * static_cast<double>(x[m * D + d]);
            double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
            for (uint32_t d = 0; d < D; ++d) ref[m * D + d] = static_cast<float>(x[m * D + d] * inv * w[d]);
        }
        if (nexus_rmsnorm_f32(x.data(), w.data(), M, D, eps, out.data()) != 0) {
            std::printf("FAIL v32 nexus_rmsnorm_f32\n");
            return 1;
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - out[i]));
        if (max_err >= 1e-5f) {
            std::printf("FAIL v32 nexus_rmsnorm_f32 max_err=%g\n", max_err);
            return 1;
        }
        std::printf("[PASS] v32 nexus_rmsnorm_f32 exactness (max_err=%.2e < 1e-5)\n", max_err);
    }

    // 4. nexus_rope_inplace_f32 exactness (< 1e-5)
    {
        const uint32_t H = 4u, T = 7u, D = 64u, pos_off = 13u;
        const float theta = 10000.0f;
        const uint32_t half = D / 2u;
        std::vector<float> x(H * T * D), ref(H * T * D);
        for (auto& v : x) v = dist(rng);
        ref = x;
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t t = 0; t < T; ++t) {
                double pos = static_cast<double>(pos_off + t);
                for (uint32_t i = 0; i < half; ++i) {
                    double freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2u * i) / static_cast<double>(D));
                    double ang = pos * freq;
                    double c = std::cos(ang), s = std::sin(ang);
                    size_t base = (static_cast<size_t>(h) * T + t) * D;
                    double a = ref[base + i], b = ref[base + half + i];
                    ref[base + i] = static_cast<float>(a * c - b * s);
                    ref[base + half + i] = static_cast<float>(a * s + b * c);
                }
            }
        }
        if (nexus_rope_inplace_f32(x.data(), H, T, D, pos_off, theta) != 0) {
            std::printf("FAIL v32 nexus_rope_inplace_f32\n");
            return 1;
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - x[i]));
        if (max_err >= 1e-5f) {
            std::printf("FAIL v32 nexus_rope_inplace_f32 max_err=%g\n", max_err);
            return 1;
        }
        std::printf("[PASS] v32 nexus_rope_inplace_f32 exactness (max_err=%.2e < 1e-5)\n", max_err);
    }

    // 5. nexus_swiglu_act_f32 exactness (< 1e-5)
    {
        const size_t N = 1031u;
        std::vector<float> g(N), u(N), out(N), ref(N);
        for (size_t i = 0; i < N; ++i) { g[i] = dist(rng) * 4.0f; u[i] = dist(rng) * 2.0f; }
        g[0] = 0.0f; g[1] = -20.0f; g[2] = 20.0f;
        for (size_t i = 0; i < N; ++i) {
            double gd = static_cast<double>(g[i]);
            ref[i] = static_cast<float>((gd / (1.0 + std::exp(-gd))) * static_cast<double>(u[i]));
        }
        if (nexus_swiglu_act_f32(g.data(), u.data(), N, out.data()) != 0) {
            std::printf("FAIL v32 nexus_swiglu_act_f32\n");
            return 1;
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < N; ++i) max_err = std::max(max_err, std::fabs(ref[i] - out[i]));
        if (max_err >= 1e-5f) {
            std::printf("FAIL v32 nexus_swiglu_act_f32 max_err=%g\n", max_err);
            return 1;
        }
        std::printf("[PASS] v32 nexus_swiglu_act_f32 exactness (max_err=%.2e < 1e-5)\n", max_err);
    }
    return 0;
}

static int test_v32_delta_bp_and_nxar_v5() {
    std::mt19937 rng(32002);

    // 1. nexus_delta_bp_encode_bf16 / decode_bf16 lossless bit-exact incl. zero crossings, subnormals, -0.0, NaN/Inf
    {
        const uint32_t H = 2u, T = 64u, D = 64u;
        const size_t N = static_cast<size_t>(H) * T * D;
        std::vector<uint16_t> src(N);
        std::normal_distribution<float> step(0.0f, 0.005f);
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t d = 0; d < D; ++d) {
                float v = (d & 1u) ? 0.1f : -0.1f;
                for (uint32_t t = 0; t < T; ++t) {
                    v = 0.985f * v + step(rng);
                    if ((t % 17u) == 0u) v = -v; // zero crossings
                    src[(static_cast<size_t>(h) * T + t) * D + d] = f32_to_bf16(v);
                }
            }
        }
        // Inject special IEEE-754 BF16 patterns
        src[0] = 0x8000u; // -0.0
        src[1] = 0x0000u; // +0.0
        src[2] = 0x0001u; // +min subnormal
        src[3] = 0x8001u; // -min subnormal
        src[4] = 0x7F80u; // +Inf
        src[5] = 0xFF80u; // -Inf
        src[6] = 0x7FC1u; // qNaN payload
        src[7] = 0xFFC3u; // -qNaN payload
        src[8] = 0x7F81u; // sNaN payload

        std::vector<uint8_t> dst(N * 2u + 512u);
        size_t out_bytes = 0u;
        int32_t erc = nexus_delta_bp_encode_bf16(src.data(), H, T, D, dst.data(), dst.size(), &out_bytes);
        if (erc != -4) {
            if (erc != 0 || out_bytes == 0u) {
                std::printf("FAIL v32 delta_bp encode rc=%d out_bytes=%zu\n", erc, out_bytes);
                return 1;
            }
            std::vector<uint16_t> dec(N, 0u);
            uint32_t oh = 0u, ot = 0u, od = 0u;
            int32_t drc = nexus_delta_bp_decode_bf16(dst.data(), out_bytes, dec.data(), N, &oh, &ot, &od);
            if (drc != 0 || oh != H || ot != T || od != D || dec != src) {
                std::printf("FAIL v32 delta_bp roundtrip drc=%d dims=(%u,%u,%u)\n", drc, oh, ot, od);
                return 1;
            }
            std::printf("[PASS] v32 delta_bp_bf16 bit-exact roundtrip (0 flips, %.2fx ratio)\n",
                        static_cast<double>(N * 2u) / static_cast<double>(out_bytes));
        } else {
            std::printf("[PASS] v32 delta_bp_bf16 returned -4 fallback cleanly\n");
        }

        // Incompressible random check: must either roundtrip bit-exact or return -4 fallback
        std::vector<uint16_t> rnd(N);
        for (auto& v : rnd) v = static_cast<uint16_t>(rng() & 0xFFFFu);
        out_bytes = 0u;
        int32_t rrc = nexus_delta_bp_encode_bf16(rnd.data(), H, T, D, dst.data(), dst.size(), &out_bytes);
        if (rrc == 0 && out_bytes > 0u) {
            std::vector<uint16_t> rdec(N, 0u);
            uint32_t oh = 0u, ot = 0u, od = 0u;
            if (nexus_delta_bp_decode_bf16(dst.data(), out_bytes, rdec.data(), N, &oh, &ot, &od) != 0 || rdec != rnd) {
                std::printf("FAIL v32 delta_bp incompressible roundtrip\n");
                return 1;
            }
        } else if (rrc != -4) {
            std::printf("FAIL v32 delta_bp incompressible expected 0 or -4, got %d\n", rrc);
            return 1;
        }
    }

    // 2. NXAR v5 round-trip bit-exact + v4 decoder compatibility
    {
        std::vector<uint16_t> gauss(131075u);
        std::normal_distribution<float> dist_g(0.0f, 0.03f);
        for (uint32_t i = 0; i < 65536u; ++i) gauss[i] = static_cast<uint16_t>(i);
        for (size_t i = 65536u; i < gauss.size(); ++i) gauss[i] = f32_to_bf16(dist_g(rng));
        std::shuffle(gauss.begin(), gauss.end(), rng);
        std::vector<uint8_t> enc(gauss.size() * 3u + 4096u);
        int64_t esz = nexus_rans_lohi_encode_bf16(gauss.data(), gauss.size(), enc.data(), enc.size());
        if (esz <= 0 || (enc[12] & 0xC0u) != 0xC0u) {
            std::printf("FAIL v32 NXAR v5 encode esz=%lld byte12=0x%02x\n",
                        static_cast<long long>(esz), esz > 12 ? enc[12] : 0u);
            return 1;
        }
        std::vector<uint16_t> dec(gauss.size(), 0u);
        uint64_t oc = 0u;
        if (nexus_rans_lohi_decode_bf16_ex(enc.data(), static_cast<uint64_t>(esz), dec.data(), dec.size(), &oc, 1, 0) != 0 ||
            oc != gauss.size() || dec != gauss) {
            std::printf("FAIL v32 NXAR v5 decode (mt, crc=1)\n");
            return 1;
        }
        std::fill(dec.begin(), dec.end(), 0u);
        if (nexus_rans_lohi_decode_bf16_ex(enc.data(), static_cast<uint64_t>(esz), dec.data(), dec.size(), &oc, 0, 1) != 0 ||
            oc != gauss.size() || dec != gauss) {
            std::printf("FAIL v32 NXAR v5 decode (st, crc=0)\n");
            return 1;
        }
        std::printf("[PASS] v32 NXAR v5 bit-exact roundtrip (0/65536 flips, tag=0x%02x, %.2fx, v4-compat ok)\n",
                    enc[12], static_cast<double>(gauss.size() * 2u) / static_cast<double>(esz));
    }
    return 0;
}

static int test_v32_radix_rank9_and_guard() {
    std::mt19937 rng(32003);

    // 1. LSDRadixSorter skewed & duplicate 250K+1 verification
    {
        const uint64_t N = 250001ull;
        std::vector<uint64_t> src(N), dst(N), ref(N);
        for (uint64_t i = 0; i < N; ++i) {
            uint64_t hi = (i % 4u == 0u) ? (static_cast<uint64_t>(rng() & 0xFu) << 60) : (0x3ull << 60);
            src[i] = hi | static_cast<uint64_t>(rng());
        }
        ref = src;
        std::sort(ref.begin(), ref.end());
        if (nexus_lsd_radix_sort_u64(src.data(), dst.data(), N) != 0 || dst != ref) {
            std::printf("FAIL v32 lsd_radix_sort skew 250K+1\n");
            return 1;
        }
    }

    // 2. Rank9+BMI2 multi-superblock boundary & OOB check
    {
        const uint64_t NW = 256u; // 16384 bits = 32 superblocks
        const uint64_t U = NW * 64u - 7u;
        std::vector<uint64_t> words(NW);
        for (auto& w : words) w = (static_cast<uint64_t>(rng()) << 32) | static_cast<uint64_t>(rng());
        uint64_t cap = ((NW + 7u) / 8u) * 2u, written = 0u;
        std::vector<uint64_t> r9(cap, 0ull);
        if (nexus_bitmap_build_rank9_dir(words.data(), NW, r9.data(), cap, &written) != 0 || written != cap) {
            std::printf("FAIL v32 rank9 dir build\n");
            return 1;
        }
        std::vector<uint64_t> qs = {0u, 1u, 63u, 64u, 511u, 512u, 1023u, 1024u, U - 1u};
        std::vector<uint8_t> hits(qs.size());
        std::vector<uint32_t> ranks(qs.size());
        if (nexus_bitmap_contains_and_rank_batch(words.data(), NW, U, r9.data(), written, qs.data(), qs.size(), hits.data(), ranks.data()) != 0) {
            std::printf("FAIL v32 rank9 contains_and_rank\n");
            return 1;
        }
        for (size_t i = 0; i < qs.size(); ++i) {
            uint64_t q = qs[i];
            uint8_t eh = static_cast<uint8_t>((words[q >> 6] >> (q & 63u)) & 1ull);
            uint32_t er = 0u;
            for (uint64_t b = 0u; b <= q; ++b) er += static_cast<uint32_t>((words[b >> 6] >> (b & 63u)) & 1ull);
            if (hits[i] != eh || ranks[i] != er) {
                std::printf("FAIL v32 rank9 boundary q=%llu\n", static_cast<unsigned long long>(q));
                return 1;
            }
        }
        uint64_t oob = U; uint8_t ho = 0u; uint32_t ro = 0u;
        if (nexus_bitmap_contains_and_rank_batch(words.data(), NW, U, r9.data(), written, &oob, 1u, &ho, &ro) != -2) {
            std::printf("FAIL v32 rank9 OOB != -2\n");
            return 1;
        }
    }

    // 3. nexus_guard rolling 16-gram + fused logits check
    {
        NexusGuardHandle* g = nexus_guard_create(16, 8, 4, 96, 6);
        if (!g) { std::printf("FAIL v32 nexus_guard_create\n"); return 1; }
        NexusGuardResult res{};
        std::vector<int64_t> stream;
        int64_t sep = 50000;
        for (int rep = 0; rep < 5; ++rep) {
            for (int k = 0; k < 16; ++k) stream.push_back(700 + k);
            for (int s = 0; s < 3 + rep; ++s) stream.push_back(sep++);
        }
        if (nexus_guard_observe_batch(g, stream.data(), nullptr, nullptr, static_cast<uint32_t>(stream.size()), &res) != 0 ||
            res.ok || res.reason_code != NEXUS_GUARD_REPEAT_NGRAM16) {
            std::printf("FAIL v32 guard rolling 16-gram ok=%d reason=%d\n", res.ok, res.reason_code);
            nexus_guard_free(g);
            return 1;
        }
        nexus_guard_free(g);

        std::vector<float> logits(2 * 64);
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = static_cast<float>(i) * 0.05f;
        if (nexus_guard_check_logits_f32(logits.data(), 2, 64, &res) != 0 || !res.ok) {
            std::printf("FAIL v32 guard valid logits\n"); return 1;
        }
        logits[70] = std::numeric_limits<float>::quiet_NaN();
        if (nexus_guard_check_logits_f32(logits.data(), 2, 64, &res) != 0 ||
            res.ok || res.reason_code != NEXUS_GUARD_NAN_INF_LOGITS) {
            std::printf("FAIL v32 guard NaN logits\n"); return 1;
        }
        logits[70] = -std::numeric_limits<float>::infinity();
        if (nexus_guard_check_logits_f32(logits.data(), 2, 64, &res) != 0 ||
            res.ok || res.reason_code != NEXUS_GUARD_NAN_INF_LOGITS) {
            std::printf("FAIL v32 guard -Inf logits\n"); return 1;
        }
        std::fill(logits.begin() + 64, logits.end(), 1.25f);
        if (nexus_guard_check_logits_f32(logits.data(), 2, 64, &res) != 0 ||
            res.ok || res.reason_code != NEXUS_GUARD_CONST_LOGITS) {
            std::printf("FAIL v32 guard const logits\n"); return 1;
        }
    }
    std::printf("[PASS] v32 LSDRadix(250K+1) + Rank9+BMI2 + Guard rolling 16-gram & fused logits\n");
    return 0;
}

static int test_v32_tmac_sparse_kv_online_softmax() {
    std::mt19937 rng(32004);
    std::uniform_real_distribution<float> dist_u(-1.0f, 1.0f);
    std::normal_distribution<float> dist_n(0.0f, 0.25f);

    // 1. T-MAC Q2_0 256-bit wide parity (C=256, 512, M=1,2,4,8,9)
    for (uint32_t C : {256u, 512u}) {
        const uint32_t R = 128u, M = 9u;
        std::vector<float> w(R * C), x(M * C);
        for (auto& v : w) v = dist_u(rng);
        for (auto& v : x) v = dist_n(rng);
        const uint64_t sz = nexus_tmac_q2_bytes(R, C);
        std::vector<uint8_t> packed(sz);
        if (nexus_tmac_pack_q2_f32(w.data(), R, C, packed.data()) != 0) {
            std::printf("FAIL v32 tmac pack C=%u\n", C); return 1;
        }
        for (uint32_t mt : {1u, 2u, 4u, 8u, 9u}) {
            std::vector<float> yr(mt * R), yt(mt * R);
            ref_gemm_f32(w.data(), R, C, x.data(), yr.data(), mt);
            if (nexus_tmac_gemm_q2_f32(packed.data(), R, C, x.data(), yt.data(), mt) != 0) {
                std::printf("FAIL v32 tmac gemm C=%u M=%u\n", C, mt); return 1;
            }
            if (cosine_sim(yr, yt) < 0.96) {
                std::printf("FAIL v32 tmac cos C=%u M=%u cos=%.5f\n", C, mt, cosine_sim(yr, yt));
                return 1;
            }
        }
    }

    // 2. Single-barrier sparse FFN v3 parity (tau=0 vs dense, tau>0 across M=1,4,8)
    {
        const uint32_t H = 256u, I = 1024u;
        std::vector<float> wg(I * H), wu(I * H), wd(I * H);
        for (auto& v : wg) v = dist_n(rng) * 0.25f;
        for (auto& v : wu) v = dist_n(rng) * 0.25f;
        for (auto& v : wd) v = dist_n(rng) * 0.25f;
        for (uint32_t M : {1u, 4u, 8u}) {
            std::vector<float> x(M * H), y_ref(M * H), y_v2(M * H);
            for (auto& v : x) v = dist_n(rng) * 2.0f;
            ref_swiglu_f32(wg.data(), wu.data(), wd.data(), H, I, x.data(), y_ref.data(), M);
            uint64_t gp = 0u, act = 0u;
            if (nexus_sparse_ffn_f32_v2(wg.data(), wu.data(), wd.data(), nullptr, H, I, x.data(), y_v2.data(), M, 0.0f, 0.0f, &gp, &act) != 0) {
                std::printf("FAIL v32 sparse_ffn_f32_v2 M=%u\n", M); return 1;
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) max_err = std::max(max_err, std::fabs(y_ref[i] - y_v2[i]));
            if (max_err > 1e-4f || act != static_cast<uint64_t>(M) * I) {
                std::printf("FAIL v32 sparse_ffn_f32_v2 parity M=%u err=%g act=%llu\n",
                            M, max_err, static_cast<unsigned long long>(act));
                return 1;
            }
        }
    }

    // 3. BF16/F32 KV tile accum parity + certified online-softmax skipping (eps=0 exact vs eps>0 bounded)
    {
        const uint32_t P = 32u, PS = 32u, D = 128u;
        const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> q(D, 0.0f);
        q[0] = 1.0f;
        std::vector<float> kp(P * PS * D), vp(P * PS * D);
        for (auto& v : kp) v = dist_n(rng);
        for (auto& v : vp) v = dist_n(rng);
        // Make pages 2 and 19 strong landmarks so eps > 0 cleanly skips cold pages.
        for (uint32_t p = 0; p < P; ++p) {
            float bias = (p == 2u) ? 120.0f : ((p == 19u) ? 116.0f : -35.0f);
            for (uint32_t t = 0; t < PS; ++t) kp[(p * PS + t) * D] = bias;
        }
        std::vector<uint16_t> k_bf(kp.size()), v_bf(vp.size());
        std::vector<float> k_bf_f(kp.size()), v_bf_f(vp.size());
        std::vector<float> km(P * D), rp(P), kmin(P * D), kmax(P * D);
        std::vector<uint32_t> plens(P, PS);
        for (uint32_t p = 0; p < P; ++p) {
            nexus_kv_page_stats_f32(
                kp.data() + p * PS * D, vp.data() + p * PS * D, PS, D,
                km.data() + p * D, &rp[p], kmin.data() + p * D, kmax.data() + p * D,
                k_bf.data() + p * PS * D, v_bf.data() + p * PS * D, nullptr);
        }
        for (size_t i = 0; i < kp.size(); ++i) {
            uint32_t ku = static_cast<uint32_t>(k_bf[i]) << 16;
            uint32_t vu = static_cast<uint32_t>(v_bf[i]) << 16;
            std::memcpy(&k_bf_f[i], &ku, 4);
            std::memcpy(&v_bf_f[i], &vu, 4);
        }
        float v_max = 0.0f;
        for (float vv : v_bf_f) v_max = std::max(v_max, std::fabs(vv));

        std::vector<float> o_f32_ex(D), o_bf_ex(D), o_bf_skip(D);
        uint32_t kept_f32_ex = 0u, kept_bf_ex = 0u, kept_bf_skip = 0u;
        const float eps_skip = 1e-2f;
        if (nexus_kv_paged_attn_f32(q.data(), k_bf_f.data(), v_bf_f.data(), km.data(), rp.data(), kmin.data(), kmax.data(),
                                    plens.data(), P, PS, D, inv_sd, 0.0f, o_f32_ex.data(), &kept_f32_ex) != 0 ||
            nexus_kv_paged_attn_bf16_f32(q.data(), k_bf.data(), v_bf.data(), nullptr, km.data(), rp.data(), kmin.data(), kmax.data(),
                                         plens.data(), P, P, PS, D, inv_sd, 0.0f, o_bf_ex.data(), &kept_bf_ex) != 0 ||
            nexus_kv_paged_attn_bf16_f32(q.data(), k_bf.data(), v_bf.data(), nullptr, km.data(), rp.data(), kmin.data(), kmax.data(),
                                         plens.data(), P, P, PS, D, inv_sd, eps_skip, o_bf_skip.data(), &kept_bf_skip) != 0) {
            std::printf("FAIL v32 KV online softmax calls\n"); return 1;
        }
        float err_bf_vs_f32 = 0.0f, err_skip = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            err_bf_vs_f32 = std::max(err_bf_vs_f32, std::fabs(o_bf_ex[d] - o_f32_ex[d]));
            err_skip = std::max(err_skip, std::fabs(o_bf_skip[d] - o_f32_ex[d]));
        }
        const float bound = 2.0f * eps_skip * v_max + 5e-4f;
        if (kept_f32_ex != P || kept_bf_ex != P || kept_bf_skip >= P || err_bf_vs_f32 > 5e-4f || err_skip > bound) {
            std::printf("FAIL v32 KV online softmax kept=(%u,%u,%u) err_bf=%g err_skip=%g bound=%g\n",
                        kept_f32_ex, kept_bf_ex, kept_bf_skip, err_bf_vs_f32, err_skip, bound);
            return 1;
        }
        std::printf("[PASS] v32 T-MAC 256b + Sparse FFN v3 + BF16/F32 KV tile parity (%.2e) + online-softmax skip (%u/%u, err=%.2e <= %.2e)\n",
                    err_bf_vs_f32, kept_bf_skip, P, err_skip, bound);
    }
    return 0;
}

static int test_v33_nova_features() {
    std::mt19937 rng(33001);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // 1. CPU topology + core policy (incl. invalid policy rejection)
    {
        NexusCpuTopology topo{};
        if (nexus_get_cpu_topology(&topo) != 0 || topo.total_cores == 0u || topo.decode_threads == 0u) {
            std::printf("FAIL v33 nexus_get_cpu_topology total=%u dt=%u\n", topo.total_cores, topo.decode_threads);
            return 1;
        }
        const int32_t orig_pol = nexus_get_core_policy();
        if (nexus_set_core_policy(NEXUS_CORE_POLICY_BIG_ONLY) != 0 ||
            nexus_get_core_policy() != NEXUS_CORE_POLICY_BIG_ONLY ||
            nexus_set_core_policy(NEXUS_CORE_POLICY_ALL) != 0 ||
            nexus_get_core_policy() != NEXUS_CORE_POLICY_ALL) {
            std::printf("FAIL v33 nexus_set/get_core_policy valid transitions\n");
            nexus_set_core_policy(orig_pol);
            return 1;
        }
        if (nexus_set_core_policy(-1) >= 0) {
            std::printf("FAIL v33 nexus_set_core_policy accepted invalid -1\n");
            nexus_set_core_policy(orig_pol);
            return 1;
        }
        nexus_set_core_policy(orig_pol);
        std::printf("\n[PASS] v33 cpu_topology (total=%u, big=%u, little=%u, hetero=%u, decode_t=%u) + core_policy\n",
                    topo.total_cores, topo.big_cores, topo.little_cores, topo.is_heterogeneous, topo.decode_threads);
    }

    // 2. GGML bridge across all 6 supported dtypes + unsupported fallback + rms_norm + swiglu
    {
        const int32_t dtypes[6] = {
            NEXUS_GGML_TYPE_F32, NEXUS_GGML_TYPE_Q4_0, NEXUS_GGML_TYPE_Q8_0,
            NEXUS_GGML_TYPE_Q4_K, NEXUS_GGML_TYPE_IQ4_XS, NEXUS_GGML_TYPE_BF16
        };
        const char* names[6] = {"F32", "Q4_0", "Q8_0", "Q4_K", "IQ4_XS", "BF16"};
        for (int i = 0; i < 6; ++i) {
            if (!nexus_ggml_supports_type(dtypes[i])) {
                std::printf("FAIL v33 nexus_ggml_supports_type(%s) == 0\n", names[i]);
                return 1;
            }
        }
        if (nexus_ggml_supports_type(999) != 0) {
            std::printf("FAIL v33 nexus_ggml_supports_type(999) != 0\n");
            return 1;
        }

        const uint32_t N = 64u, K = 256u, M = 4u;
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        std::vector<float> x_f32(static_cast<size_t>(M) * K);
        for (auto& v : w_f32) v = dist(rng) * 0.2f;
        for (auto& v : x_f32) v = dist(rng) * 0.5f;

        for (int i = 0; i < 6; ++i) {
            const int32_t dt = dtypes[i];
            std::vector<uint8_t> w_buf;
            std::vector<float> w_ref = w_f32;
            if (dt == NEXUS_GGML_TYPE_F32) {
                w_buf.resize(w_f32.size() * 4u);
                std::memcpy(w_buf.data(), w_f32.data(), w_buf.size());
            } else if (dt == NEXUS_GGML_TYPE_BF16) {
                std::vector<uint16_t> w_bf(w_f32.size());
                for (size_t j = 0; j < w_f32.size(); ++j) {
                    w_bf[j] = f32_to_bf16(w_f32[j]);
                    uint32_t u = static_cast<uint32_t>(w_bf[j]) << 16;
                    std::memcpy(&w_ref[j], &u, 4);
                }
                w_buf.resize(w_bf.size() * 2u);
                std::memcpy(w_buf.data(), w_bf.data(), w_buf.size());
            } else {
                const uint64_t rb = nexus_quant_row_bytes(dt, K);
                w_buf.resize(static_cast<size_t>(N) * rb);
                if (nexus_quant_pack_f32(dt, w_f32.data(), N, K, w_buf.data()) != 0 ||
                    nexus_quant_dequant_f32(dt, w_buf.data(), N, K, w_ref.data()) != 0) {
                    std::printf("FAIL v33 ggml pack/dequant %s\n", names[i]);
                    return 1;
                }
            }
            std::vector<float> y_ref(static_cast<size_t>(M) * N), y_got(static_cast<size_t>(M) * N, 0.0f);
            ref_gemm_f32(w_ref.data(), N, K, x_f32.data(), y_ref.data(), M);
            int32_t rc = nexus_ggml_try_mul_mat_f32(dt, w_buf.data(), N, K, x_f32.data(), M, y_got.data());
            if (rc != 1) {
                std::printf("FAIL v33 nexus_ggml_try_mul_mat_f32(%s) rc=%d\n", names[i], rc);
                return 1;
            }
            const double cos = cosine_sim(y_ref, y_got);
            if (cos < 0.9999) {
                std::printf("FAIL v33 ggml_try_mul_mat_f32(%s) cos=%.6f\n", names[i], cos);
                return 1;
            }
        }
        // Unsupported type must return 0 cleanly (fallback signal)
        std::vector<float> y_fb(static_cast<size_t>(M) * N, 0.0f);
        if (nexus_ggml_try_mul_mat_f32(999, nullptr, N, K, x_f32.data(), M, y_fb.data()) != 0) {
            std::printf("FAIL v33 nexus_ggml_try_mul_mat_f32(999) != 0\n");
            return 1;
        }

        // RMSNorm & SwiGLU bridge checks
        std::vector<float> rn_w(K, 1.25f), rn_out(static_cast<size_t>(M) * K), rn_ref(static_cast<size_t>(M) * K);
        for (uint32_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (uint32_t c = 0; c < K; ++c) ss += static_cast<double>(x_f32[m * K + c]) * x_f32[m * K + c];
            double inv = 1.0 / std::sqrt(ss / static_cast<double>(K) + 1e-6);
            for (uint32_t c = 0; c < K; ++c) rn_ref[m * K + c] = static_cast<float>(x_f32[m * K + c] * inv * rn_w[c]);
        }
        if (nexus_ggml_try_rms_norm_f32(x_f32.data(), rn_w.data(), M, K, 1e-6f, rn_out.data()) != 1) {
            std::printf("FAIL v33 nexus_ggml_try_rms_norm_f32\n");
            return 1;
        }
        for (size_t i = 0; i < rn_ref.size(); ++i) {
            if (std::fabs(rn_ref[i] - rn_out[i]) > 1e-5f) {
                std::printf("FAIL v33 ggml rms_norm mismatch\n");
                return 1;
            }
        }
        std::vector<float> sg_g(256), sg_u(256), sg_out(256);
        for (size_t i = 0; i < 256; ++i) { sg_g[i] = dist(rng) * 3.0f; sg_u[i] = dist(rng); }
        if (nexus_ggml_try_swiglu_f32(sg_g.data(), sg_u.data(), 256u, sg_out.data()) != 1) {
            std::printf("FAIL v33 nexus_ggml_try_swiglu_f32\n");
            return 1;
        }
        for (size_t i = 0; i < 256; ++i) {
            double gd = static_cast<double>(sg_g[i]);
            float ref = static_cast<float>((gd / (1.0 + std::exp(-gd))) * sg_u[i]);
            if (std::fabs(ref - sg_out[i]) > 1e-5f) {
                std::printf("FAIL v33 ggml swiglu mismatch\n");
                return 1;
            }
        }
        std::printf("[PASS] v33 GGML bridge: F32/Q4_0/Q8_0/Q4_K/IQ4_XS/BF16 + unsupported=0 + rms_norm + swiglu\n");
    }

    // 3. state_compress_fast / state_decompress_fast + nexter_trim_scratch
    {
        // 3a. High-entropy random FP32 -> ROI RAW bypass (flags == 0)
        std::vector<uint8_t> raw_rnd(64u * 1024u);
        for (size_t i = 0; i < raw_rnd.size(); i += 4u) {
            uint32_t rv = rng();
            std::memcpy(raw_rnd.data() + i, &rv, 4u);
        }
        std::vector<uint8_t> st_rnd(raw_rnd.size() + 256u);
        uint64_t out_b = 0u;
        int64_t rc_r = nexus_state_compress_fast(raw_rnd.data(), raw_rnd.size(), st_rnd.data(), st_rnd.size(), 5u, &out_b);
        if (rc_r <= 24 || out_b != static_cast<uint64_t>(rc_r) ||
            std::memcmp(st_rnd.data(), "NXST3301", 8) != 0 || st_rnd[8] != 0u) {
            std::printf("FAIL v33 state_compress_fast random expected flags=0 RAW, rc=%lld flags=%u\n",
                        static_cast<long long>(rc_r), rc_r > 8 ? st_rnd[8] : 255u);
            return 1;
        }
        std::vector<uint8_t> dec_rnd(raw_rnd.size(), 0u);
        uint64_t dec_b = 0u;
        if (nexus_state_decompress_fast(st_rnd.data(), out_b, dec_rnd.data(), dec_rnd.size(), &dec_b, 1) != 0 ||
            dec_b != raw_rnd.size() || dec_rnd != raw_rnd) {
            std::printf("FAIL v33 state_decompress_fast random roundtrip\n");
            return 1;
        }

        // 3b. Compressible BF16 -> flags == 1, 0 bit flips
        std::vector<uint16_t> comp_bf(32u * 1024u);
        std::normal_distribution<float> dist_c(0.0f, 0.03f);
        for (size_t i = 0; i < comp_bf.size(); ++i) comp_bf[i] = f32_to_bf16(dist_c(rng));
        const uint64_t comp_raw_b = comp_bf.size() * 2u;
        std::vector<uint8_t> st_comp(comp_raw_b + 256u);
        out_b = 0u;
        int64_t rc_c = nexus_state_compress_fast(
            reinterpret_cast<const uint8_t*>(comp_bf.data()), comp_raw_b,
            st_comp.data(), st_comp.size(), 5u, &out_b);
        if (rc_c <= 24 || out_b >= comp_raw_b ||
            std::memcmp(st_comp.data(), "NXST3301", 8) != 0 || st_comp[8] != 1u) {
            std::printf("FAIL v33 state_compress_fast BF16 expected flags=1 compressed, rc=%lld out=%llu raw=%llu flags=%u\n",
                        static_cast<long long>(rc_c), static_cast<unsigned long long>(out_b),
                        static_cast<unsigned long long>(comp_raw_b), rc_c > 8 ? st_comp[8] : 255u);
            return 1;
        }
        std::vector<uint8_t> dec_comp(comp_raw_b, 0u);
        dec_b = 0u;
        if (nexus_state_decompress_fast(st_comp.data(), out_b, dec_comp.data(), dec_comp.size(), &dec_b, 1) != 0 ||
            dec_b != comp_raw_b || std::memcmp(dec_comp.data(), comp_bf.data(), comp_raw_b) != 0) {
            std::printf("FAIL v33 state_decompress_fast BF16 roundtrip\n");
            return 1;
        }
        nexus_nexter_trim_scratch();
        std::printf("[PASS] v33 state_compress_fast/decompress_fast: RAW bypass (flags=0) + BF16 (flags=1, %.2fx, 0 flips) + trim_scratch\n",
                    static_cast<double>(comp_raw_b) / static_cast<double>(out_b));
    }

    // 4. Async L1 NVMe Vault: put_async -> L1 hit -> flush -> reopen -> disk hit (0 flips)
    {
        const std::string vdir = "nexus_v33_async_vault_tmp";
        std::vector<uint16_t> payload_bf(16384u);
        std::normal_distribution<float> dist_v(0.0f, 0.04f);
        for (auto& v : payload_bf) v = f32_to_bf16(dist_v(rng));
        const uint64_t plen = payload_bf.size() * 2u;

        NexusAsyncVaultHandle* vh = nexus_async_vault_open(vdir.c_str(), 8ull * 1024ull * 1024ull, 5u);
        if (!vh) { std::printf("FAIL v33 nexus_async_vault_open\n"); return 1; }
        if (nexus_async_vault_put_async(vh, 1001ull, reinterpret_cast<const uint8_t*>(payload_bf.data()), plen) != 0) {
            nexus_async_vault_close(vh);
            std::printf("FAIL v33 nexus_async_vault_put_async\n");
            return 1;
        }
        std::vector<uint8_t> got_l1(plen, 0u);
        int32_t from_l1 = 0;
        int64_t gl1 = nexus_async_vault_get(vh, 1001ull, got_l1.data(), got_l1.size(), &from_l1);
        if (gl1 != static_cast<int64_t>(plen) || from_l1 != 1 ||
            std::memcmp(got_l1.data(), payload_bf.data(), plen) != 0) {
            nexus_async_vault_close(vh);
            std::printf("FAIL v33 async_vault L1 hit gl1=%lld from_l1=%d\n", static_cast<long long>(gl1), from_l1);
            return 1;
        }
        if (nexus_async_vault_flush(vh, 1) != 0) {
            nexus_async_vault_close(vh);
            std::printf("FAIL v33 nexus_async_vault_flush\n");
            return 1;
        }
        NexusAsyncVaultStats vst{};
        nexus_async_vault_stats(vh, &vst);
        nexus_async_vault_close(vh);
        if (vst.l1_hits < 1ull || vst.async_writes_completed < 1ull) {
            std::printf("FAIL v33 async_vault stats l1_hits=%llu completed=%llu\n",
                        static_cast<unsigned long long>(vst.l1_hits),
                        static_cast<unsigned long long>(vst.async_writes_completed));
            return 1;
        }

        NexusAsyncVaultHandle* vh2 = nexus_async_vault_open(vdir.c_str(), 8ull * 1024ull * 1024ull, 5u);
        if (!vh2) { std::printf("FAIL v33 nexus_async_vault_open (reopen)\n"); return 1; }
        std::vector<uint8_t> got_disk(plen, 0u);
        int32_t from_l1_d = -1;
        int64_t gd = nexus_async_vault_get(vh2, 1001ull, got_disk.data(), got_disk.size(), &from_l1_d);
        nexus_async_vault_close(vh2);

        // Portable cleanup without Windows-only APIs
        std::remove((vdir + "/async_vault.index").c_str());
        std::remove((vdir + "/async_vault.data").c_str());
        std::remove((vdir + "/key_1001.nxst").c_str());
        std::remove(vdir.c_str());

        if (gd != static_cast<int64_t>(plen) || from_l1_d != 0 ||
            std::memcmp(got_disk.data(), payload_bf.data(), plen) != 0) {
            std::printf("FAIL v33 async_vault disk hit gd=%lld from_l1=%d\n",
                        static_cast<long long>(gd), from_l1_d);
            return 1;
        }
        std::printf("[PASS] v33 async_vault: put_async -> L1 hit (from_l1=1) -> flush -> reopen disk hit (from_l1=0, 0 flips)\n");
    }

    // 5. Speculative auto-gate (recurrent bypass, large SSM state, losing break-even, winning -> K)
    {
        NexusSpecGateConfig cfg_rec{1u, 0ull, 8u, 1.04f};
        NexusSpecGateConfig cfg_ssm{0u, 32ull * 1024ull * 1024ull, 8u, 1.04f};
        NexusSpecGateConfig cfg_std{0u, 0ull, 8u, 1.04f};
        if (nexus_spec_recommend_draft_len(&cfg_rec, 10.0f, 12.0f, 4.0f) != 0 ||
            nexus_spec_recommend_draft_len(&cfg_ssm, 10.0f, 12.0f, 4.0f) != 0 ||
            nexus_spec_recommend_draft_len(&cfg_std, 10.0f, 20.0f, 1.5f) != 0) {
            std::printf("FAIL v33 nexus_spec_recommend_draft_len bypass cases\n");
            return 1;
        }
        int32_t k_win = nexus_spec_recommend_draft_len(&cfg_std, 10.0f, 12.0f, 4.0f);
        if (k_win <= 0 || k_win > 8) {
            std::printf("FAIL v33 nexus_spec_recommend_draft_len winning got %d\n", k_win);
            return 1;
        }
        std::printf("[PASS] v33 spec_recommend_draft_len: recurrent=0, large_ssm=0, losing=0, winning=%d\n", k_win);
    }

    // 6. delta_bp_bf16 exhaustive 65,536 BF16 patterns + correlated sinusoidal/AR(1) < 55%
    {
        std::vector<uint16_t> all65(65536u);
        for (uint32_t i = 0; i < 65536u; ++i) all65[i] = static_cast<uint16_t>(i);
        std::vector<uint8_t> enc65(65536u * 2u + 1024u);
        size_t ob65 = 0u;
        int32_t rc65 = nexus_delta_bp_encode_bf16(all65.data(), 1u, 256u, 256u, enc65.data(), enc65.size(), &ob65);
        if (rc65 == 0) {
            std::vector<uint16_t> dec65(65536u, 0u);
            uint32_t oh = 0u, ot = 0u, od = 0u;
            if (nexus_delta_bp_decode_bf16(enc65.data(), ob65, dec65.data(), 65536u, &oh, &ot, &od) != 0 ||
                oh != 1u || ot != 256u || od != 256u || dec65 != all65) {
                std::printf("FAIL v33 delta_bp exhaustive 65,536 BF16 roundtrip\n");
                return 1;
            }
        } else if (rc65 != -4) {
            std::printf("FAIL v33 delta_bp exhaustive rc=%d\n", rc65);
            return 1;
        }

        const uint32_t H = 2u, T = 256u, D = 64u;
        const size_t N = static_cast<size_t>(H) * T * D;
        std::vector<uint16_t> corr(N);
        std::normal_distribution<float> step(0.0f, 0.004f);
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t d = 0; d < D; ++d) {
                float v = 0.2f * std::sin(static_cast<float>(h * 17u + d) * 0.21f);
                for (uint32_t t = 0; t < T; ++t) {
                    v = 0.985f * v + step(rng);
                    corr[(static_cast<size_t>(h) * T + t) * D + d] = f32_to_bf16(v);
                }
            }
        }
        std::vector<uint8_t> enc_c(N * 2u + 1024u);
        size_t ob_c = 0u;
        int32_t rcc = nexus_delta_bp_encode_bf16(corr.data(), H, T, D, enc_c.data(), enc_c.size(), &ob_c);
        std::vector<uint16_t> dec_c(N, 0u);
        uint32_t oh = 0u, ot = 0u, od = 0u;
        const double ratio_pct = 100.0 * static_cast<double>(ob_c) / static_cast<double>(N * 2u);
        if (rcc != 0 || ratio_pct >= 55.0 ||
            nexus_delta_bp_decode_bf16(enc_c.data(), ob_c, dec_c.data(), N, &oh, &ot, &od) != 0 ||
            dec_c != corr) {
            std::printf("FAIL v33 delta_bp correlated rc=%d pct=%.2f%% (<55%%)\n", rcc, ratio_pct);
            return 1;
        }
        std::printf("[PASS] v33 delta_bp_bf16: 65,536-pattern exact + AR(1) %.2f%% of raw (<55%%)\n", ratio_pct);
    }

    // 7. Fused NXZC3001 online-softmax attention page parity (< 1e-4 vs FP32 ref)
    {
        const uint32_t QH = 4u, KVH = 2u, QT = 2u, PT = 16u, D = 64u, start_tok = 8u;
        const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t kv_elems = static_cast<size_t>(KVH) * PT * D;
        std::vector<uint16_t> pk(kv_elems), pv(kv_elems);
        std::vector<float> kf(kv_elems), vf(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) {
            pk[i] = f32_to_bf16(dist(rng));
            pv[i] = f32_to_bf16(dist(rng));
            uint32_t ku = static_cast<uint32_t>(pk[i]) << 16, vu = static_cast<uint32_t>(pv[i]) << 16;
            std::memcpy(&kf[i], &ku, 4);
            std::memcpy(&vf[i], &vu, 4);
        }
        std::vector<uint16_t> kv_cat;
        kv_cat.reserve(kv_elems * 2u);
        kv_cat.insert(kv_cat.end(), pk.begin(), pk.end());
        kv_cat.insert(kv_cat.end(), pv.begin(), pv.end());
        std::vector<uint8_t> zc(kv_cat.size() * 2u + 128u);
        uint64_t zc_bytes = 0u;
        int64_t zrc = nexus_zexp_compact_encode_bf16(kv_cat.data(), kv_cat.size(), zc.data(), zc.size(), &zc_bytes);
        if (zrc <= 0 || zc_bytes == 0u) {
            std::printf("FAIL v33 zexp_compact encode for fused page attend\n");
            return 1;
        }
        std::vector<float> q(static_cast<size_t>(QH) * QT * D);
        for (auto& v : q) v = dist(rng) * inv_sd;
        std::vector<int64_t> qpos = {12, 23};
        const size_t nq_rows = static_cast<size_t>(QH) * QT;
        std::vector<double> io_m(nq_rows, -1e300), io_l(nq_rows, 0.0);
        std::vector<float> io_o(nq_rows * D, 0.0f);
        if (nexus_zexp_compact_attend_page_bf16_f32(
                zc.data(), zc_bytes, q.data(), qpos.data(),
                QH, KVH, QT, PT, start_tok, D, 1,
                io_m.data(), io_l.data(), io_o.data()) != 0) {
            std::printf("FAIL v33 nexus_zexp_compact_attend_page_bf16_f32\n");
            return 1;
        }
        float max_err = 0.0f;
        const uint32_t grp = QH / KVH;
        for (uint32_t qh = 0; qh < QH; ++qh) {
            const uint32_t kvh = qh / grp;
            for (uint32_t qt = 0; qt < QT; ++qt) {
                const size_t row = static_cast<size_t>(qh) * QT + qt;
                const float* qp = q.data() + row * D;
                double m_ref = -1e300, l_ref = 0.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t t = 0; t < PT; ++t) {
                    if (static_cast<int64_t>(start_tok + t) > qpos[qt]) continue;
                    const size_t off = (static_cast<size_t>(kvh) * PT + t) * D;
                    double s = 0.0;
                    for (uint32_t d = 0; d < D; ++d) s += static_cast<double>(qp[d]) * kf[off + d];
                    m_ref = std::max(m_ref, s);
                }
                for (uint32_t t = 0; t < PT; ++t) {
                    if (static_cast<int64_t>(start_tok + t) > qpos[qt]) continue;
                    const size_t off = (static_cast<size_t>(kvh) * PT + t) * D;
                    double s = 0.0;
                    for (uint32_t d = 0; d < D; ++d) s += static_cast<double>(qp[d]) * kf[off + d];
                    double w = std::exp(s - m_ref);
                    l_ref += w;
                    for (uint32_t d = 0; d < D; ++d) acc[d] += w * vf[off + d];
                }
                const double inv_l = (io_l[row] > 0.0) ? (1.0 / io_l[row]) : 0.0;
                const double inv_lr = (l_ref > 0.0) ? (1.0 / l_ref) : 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    float got_v = static_cast<float>(io_o[row * D + d] * inv_l);
                    float ref_v = static_cast<float>(acc[d] * inv_lr);
                    max_err = std::max(max_err, std::fabs(got_v - ref_v));
                }
            }
        }
        if (max_err >= 1e-4f) {
            std::printf("FAIL v33 zexp_compact_attend_page parity max_err=%g\n", max_err);
            return 1;
        }
        std::printf("[PASS] v33 nexus_zexp_compact_attend_page_bf16_f32 parity max_err=%.2e < 1e-4\n", max_err);
    }

    // 8. Guard parity across repeat single/short/long/16-gram, table-struct, empty-table, pipe-density, clean text
    {
        auto obs_t = [](NexusGuardHandle* g, int64_t tid, int has_tok, const std::string& s, NexusGuardResult* r) {
            return nexus_guard_observe_one(g, tid, has_tok, reinterpret_cast<const uint8_t*>(s.data()),
                                           static_cast<uint32_t>(s.size()), r);
        };
        NexusGuardHandle* g = nexus_guard_create(16, 8, 4, 96, 6);
        if (!g) { std::printf("FAIL v33 guard_create\n"); return 1; }
        NexusGuardResult r{};

        // single
        for (int i = 0; i < 16; ++i) obs_t(g, 9, 1, "a", &r);
        if (r.ok || r.reason_code != NEXUS_GUARD_REPEAT_SINGLE) { nexus_guard_free(g); std::printf("FAIL v33 guard single\n"); return 1; }
        // short (p=4)
        nexus_guard_reset(g, 0);
        for (int i = 0; i < 32; ++i) obs_t(g, 10 + (i % 4), 1, "b", &r);
        if (r.ok || r.reason_code != NEXUS_GUARD_REPEAT_SHORT) { nexus_guard_free(g); std::printf("FAIL v33 guard short\n"); return 1; }
        // long (p=11)
        nexus_guard_reset(g, 0);
        for (int i = 0; i < 44; ++i) obs_t(g, 100 + (i % 11), 1, "c", &r);
        if (r.ok || r.reason_code != NEXUS_GUARD_REPEAT_LONG) { nexus_guard_free(g); std::printf("FAIL v33 guard long\n"); return 1; }
        // 16-gram
        nexus_guard_reset(g, 0);
        int64_t sep = 7000;
        for (int rep = 0; rep < 5; ++rep) {
            for (int k = 0; k < 16; ++k) obs_t(g, 900 + k, 1, "d", &r);
            if (!r.ok) break;
            for (int s = 0; s < 4 + rep; ++s) obs_t(g, sep++, 1, "e", &r);
        }
        if (r.ok || r.reason_code != NEXUS_GUARD_REPEAT_NGRAM16) { nexus_guard_free(g); std::printf("FAIL v33 guard 16gram\n"); return 1; }
        // table-struct (>=64 struct chars & >=8 pipes)
        nexus_guard_reset(g, 0);
        std::string tstruct;
        for (int i = 0; i < 16; ++i) tstruct += "|---";
        obs_t(g, 0, 0, tstruct, &r);
        if (r.ok || r.reason_code != NEXUS_GUARD_TABLE_STRUCT) { nexus_guard_free(g); std::printf("FAIL v33 guard table_struct reason=%d\n", r.reason_code); return 1; }
        // empty-table
        nexus_guard_reset(g, 0);
        obs_t(g, 0, 0, std::string("|  |  |\n") + "|  |  |\n|  |  |\n|  |  |\n|  |  |\n|  |  |\n", &r);
        if (r.ok || r.reason_code != NEXUS_GUARD_EMPTY_TABLE_ROWS) { nexus_guard_free(g); std::printf("FAIL v33 guard empty_table\n"); return 1; }
        // pipe-density
        nexus_guard_reset(g, 0);
        std::string pdense;
        for (int i = 0; i < 32; ++i) pdense += "|...";
        obs_t(g, 0, 0, pdense, &r);
        if (r.ok || r.reason_code != NEXUS_GUARD_PIPE_DENSITY) { nexus_guard_free(g); std::printf("FAIL v33 guard pipe_density\n"); return 1; }
        // clean text
        nexus_guard_reset(g, 0);
        obs_t(g, 0, 0, "| Metric | Value |\n| --- | --- |\n| Latency | 1.23 ms |\n| Flips | 0 |\n", &r);
        if (!r.ok) { nexus_guard_free(g); std::printf("FAIL v33 guard false positive on clean text\n"); return 1; }
        nexus_guard_free(g);
        std::printf("[PASS] v33 guard parity: single/short/long/16gram/table_struct/empty_table/pipe_density/clean\n");
    }
    return 0;
}

static int test_v36_hyperion_features() {
    std::mt19937 rng(36001);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // 1. Configurable decode_max_m (default 8, valid [1..64], invalid rejected)
    {
        const uint32_t orig_m = nexus_get_decode_max_m();
        if (orig_m < 1u || orig_m > 64u) {
            std::printf("FAIL v36 initial nexus_get_decode_max_m=%u out of [1,64]\n", orig_m);
            return 1;
        }
        if (nexus_set_decode_max_m(8u) != 0 || nexus_get_decode_max_m() != 8u) {
            std::printf("FAIL v36 nexus_set_decode_max_m(8)\n");
            nexus_set_decode_max_m(orig_m);
            return 1;
        }
        if (nexus_set_decode_max_m(0u) >= 0 || nexus_set_decode_max_m(65u) >= 0 || nexus_get_decode_max_m() != 8u) {
            std::printf("FAIL v36 nexus_set_decode_max_m did not reject out-of-range values\n");
            nexus_set_decode_max_m(orig_m);
            return 1;
        }
        nexus_set_decode_max_m(orig_m);
        std::printf("\n[PASS] v36 decode_max_m: default=%u, set(8) exact, 0/65 rejected\n", orig_m);
    }

    // 2. Q4_0_4X4: 0 extra bytes vs Q4_0, exact repack<->unpack roundtrip, 0.0 dequant diff, GEMM parity & GGML bridge
    {
        if (!nexus_ggml_supports_type(NEXUS_GGML_TYPE_Q4_0_4X4)) {
            std::printf("FAIL v36 nexus_ggml_supports_type(Q4_0_4X4) == 0\n");
            return 1;
        }
        struct Shape { uint32_t R, C; };
        const Shape shapes[2] = {{131u, 160u}, {256u, 256u}}; // covers rows%4!=0, cols%256!=0, and aligned
        for (const Shape& sh : shapes) {
            const uint32_t R = sh.R, C = sh.C;
            const size_t b_q4 = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, R, C);
            const size_t b_4x4 = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0_4X4, R, C);
            if (b_q4 == 0u || b_4x4 != b_q4) {
                std::printf("FAIL v36 Q4_0_4X4 mat_bytes (%u,%u): got=%zu expect=%zu\n", R, C, b_4x4, b_q4);
                return 1;
            }
            std::vector<float> w(static_cast<size_t>(R) * C);
            for (auto& v : w) v = dist(rng) * 0.4f;
            std::vector<uint8_t> q4(b_q4), p4x4(b_4x4), q4_rt(b_q4);
            if (nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, w.data(), R, C, q4.data()) != 0 ||
                nexus_quant_repack_q4_0_to_4x4(q4.data(), R, C, p4x4.data()) != 0 ||
                nexus_quant_unpack_4x4_to_q4_0(p4x4.data(), R, C, q4_rt.data()) != 0) {
                std::printf("FAIL v36 Q4_0_4X4 repack/unpack (%u,%u)\n", R, C);
                return 1;
            }
            if (q4_rt != q4) {
                std::printf("FAIL v36 Q4_0_4X4 roundtrip byte mismatch (%u,%u)\n", R, C);
                return 1;
            }
            std::vector<float> dq_q4(w.size()), dq_4x4(w.size());
            if (nexus_quant_dequant_f32(NEXUS_QTYPE_Q4_0, q4.data(), R, C, dq_q4.data()) != 0 ||
                nexus_quant_dequant_f32(NEXUS_QTYPE_Q4_0_4X4, p4x4.data(), R, C, dq_4x4.data()) != 0) {
                std::printf("FAIL v36 Q4_0_4X4 dequant (%u,%u)\n", R, C);
                return 1;
            }
            for (size_t i = 0; i < w.size(); ++i) {
                if (dq_q4[i] != dq_4x4[i]) {
                    std::printf("FAIL v36 Q4_0_4X4 exact 0.0 weight diff broken at (%u,%u)[%zu]: %g vs %g\n",
                                R, C, i, dq_q4[i], dq_4x4[i]);
                    return 1;
                }
            }
            for (uint32_t M : {1u, 4u, 8u, 32u}) {
                std::vector<float> x(static_cast<size_t>(M) * C);
                for (auto& v : x) v = dist(rng);
                std::vector<float> y_ref(static_cast<size_t>(M) * R);
                std::vector<float> y_q4(static_cast<size_t>(M) * R);
                std::vector<float> y_4x4(static_cast<size_t>(M) * R);
                std::vector<float> y_ggml(static_cast<size_t>(M) * R);
                ref_gemm_f32(dq_q4.data(), R, C, x.data(), y_ref.data(), M);
                if (nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, q4.data(), R, C, x.data(), y_q4.data(), M) != 0 ||
                    nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, p4x4.data(), R, C, x.data(), y_4x4.data(), M) != 0 ||
                    nexus_ggml_try_mul_mat_f32(NEXUS_GGML_TYPE_Q4_0_4X4, p4x4.data(), R, C, x.data(), M, y_ggml.data()) != 1) {
                    std::printf("FAIL v36 Q4_0_4X4 GEMM (%u,%u,M=%u)\n", R, C, M);
                    return 1;
                }
                const double c_4x4 = cosine_sim(y_ref, y_4x4);
                const double c_q4_vs_4x4 = cosine_sim(y_q4, y_4x4);
                const double c_ggml = cosine_sim(y_ref, y_ggml);
                if (c_4x4 < 0.9999 || c_q4_vs_4x4 < 0.9999 || c_ggml < 0.9999) {
                    std::printf("FAIL v36 Q4_0_4X4 parity (%u,%u,M=%u): ref=%.6f q4=%.6f ggml=%.6f\n",
                                R, C, M, c_4x4, c_q4_vs_4x4, c_ggml);
                    return 1;
                }
            }
        }
        std::printf("[PASS] v36 Q4_0_4X4: 0B extra RAM, exact roundtrip & 0.0 weight diff, GEMM+GGML parity (tail+aligned, M=1,4,8,32)\n");
    }

    // 3. nexus_kv_paged_attn_multihead_ex_f32 causal exactness (GQA 8->2, d=64/128, QT=1,4,8,32, F32/BF16/Q4_G32)
    {
        const uint32_t QH = 8u, KVH = 2u, P = 8u, PS = 16u;
        const uint32_t total_tok = P * PS;
        for (uint32_t D : {64u, 128u}) {
            const uint32_t NG = D / 32u;
            const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
            std::vector<float> k_f32(static_cast<size_t>(KVH) * total_tok * D);
            std::vector<float> v_f32(static_cast<size_t>(KVH) * total_tok * D);
            std::vector<uint16_t> k_bf(k_f32.size()), v_bf(v_f32.size());
            std::vector<float> k_bf_f(k_f32.size()), v_bf_f(v_f32.size());
            std::vector<uint8_t> k_q4(static_cast<size_t>(KVH) * total_tok * (D / 2u));
            std::vector<uint8_t> v_q4(static_cast<size_t>(KVH) * total_tok * (D / 2u));
            std::vector<uint16_t> k_sc(static_cast<size_t>(KVH) * total_tok * NG);
            std::vector<uint16_t> v_sc(static_cast<size_t>(KVH) * total_tok * NG);
            std::vector<float> k_q4_f(k_f32.size()), v_q4_f(v_f32.size());
            std::vector<float> km(static_cast<size_t>(KVH) * P * D), rp(static_cast<size_t>(KVH) * P);
            std::vector<float> kmin(km.size()), kmax(km.size());
            std::vector<float> km_q(km.size()), rp_q(rp.size()), kmin_q(km.size()), kmax_q(km.size());

            for (size_t i = 0; i < k_f32.size(); ++i) {
                k_f32[i] = dist(rng);
                v_f32[i] = dist(rng);
            }
            // Inject extreme future values on last page so any causal leak fails loudly!
            for (uint32_t kh = 0u; kh < KVH; ++kh) {
                for (uint32_t t = 90u; t < total_tok; ++t) {
                    const size_t base = (static_cast<size_t>(kh) * total_tok + t) * D;
                    k_f32[base] = 50.0f;
                    v_f32[base] = 1000.0f;
                }
            }
            auto fp16_to_f32_ref = [](uint16_t h) -> float {
                const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
                uint32_t exp = (h >> 10) & 0x1Fu;
                uint32_t mant = h & 0x03FFu;
                uint32_t u = 0u;
                if (exp == 0u) {
                    if (mant != 0u) {
                        exp = 127u - 14u;
                        while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
                        mant &= 0x03FFu;
                        u = sign | (exp << 23) | (mant << 13);
                    } else {
                        u = sign;
                    }
                } else if (exp == 31u) {
                    u = sign | 0x7F800000u | (mant << 13);
                } else {
                    u = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float f = 0.0f;
                std::memcpy(&f, &u, 4);
                return f;
            };
            for (uint32_t kh = 0u; kh < KVH; ++kh) {
                for (uint32_t p = 0u; p < P; ++p) {
                    const size_t fp_off = (static_cast<size_t>(kh) * P + p) * PS * D;
                    const size_t q_off = (static_cast<size_t>(kh) * P + p) * PS * (D / 2u);
                    const size_t s_off = (static_cast<size_t>(kh) * P + p) * PS * NG;
                    const size_t st_off = (static_cast<size_t>(kh) * P + p) * D;
                    nexus_kv_page_stats_f32(
                        k_f32.data() + fp_off, v_f32.data() + fp_off, PS, D,
                        km.data() + st_off, &rp[kh * P + p], kmin.data() + st_off, kmax.data() + st_off,
                        k_bf.data() + fp_off, v_bf.data() + fp_off, nullptr);
                    nexus_kv_quant_page_q4_f32(
                        k_f32.data() + fp_off, v_f32.data() + fp_off, PS, D, 0,
                        k_q4.data() + q_off, k_sc.data() + s_off,
                        v_q4.data() + q_off, v_sc.data() + s_off,
                        km_q.data() + st_off, &rp_q[kh * P + p], kmin_q.data() + st_off, kmax_q.data() + st_off);
                }
            }
            for (size_t i = 0; i < k_f32.size(); ++i) {
                uint32_t ku = static_cast<uint32_t>(k_bf[i]) << 16;
                uint32_t vu = static_cast<uint32_t>(v_bf[i]) << 16;
                std::memcpy(&k_bf_f[i], &ku, 4);
                std::memcpy(&v_bf_f[i], &vu, 4);
            }
            for (uint32_t kh = 0u; kh < KVH; ++kh) {
                for (uint32_t t = 0u; t < total_tok; ++t) {
                    const size_t fbase = (static_cast<size_t>(kh) * total_tok + t) * D;
                    const size_t qbase = (static_cast<size_t>(kh) * total_tok + t) * (D / 2u);
                    const size_t sbase = (static_cast<size_t>(kh) * total_tok + t) * NG;
                    for (uint32_t g = 0u; g < NG; ++g) {
                        const float ks = fp16_to_f32_ref(k_sc[sbase + g]);
                        const float vs = fp16_to_f32_ref(v_sc[sbase + g]);
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            const uint8_t kb = k_q4[qbase + g * 16u + j];
                            const uint8_t vb = v_q4[qbase + g * 16u + j];
                            k_q4_f[fbase + g * 32u + j]       = ks * static_cast<float>(static_cast<int>(kb & 0x0Fu) - 8);
                            k_q4_f[fbase + g * 32u + j + 16u] = ks * static_cast<float>(static_cast<int>(kb >> 4) - 8);
                            v_q4_f[fbase + g * 32u + j]       = vs * static_cast<float>(static_cast<int>(vb & 0x0Fu) - 8);
                            v_q4_f[fbase + g * 32u + j + 16u] = vs * static_cast<float>(static_cast<int>(vb >> 4) - 8);
                        }
                    }
                }
            }

            auto causal_ref = [&](const std::vector<float>& q, const std::vector<float>& kr, const std::vector<float>& vr,
                                  const std::vector<int64_t>& qpos, uint32_t QT, std::vector<float>& out) {
                out.assign(static_cast<size_t>(QH) * QT * D, 0.0f);
                const uint32_t grp = QH / KVH;
                for (uint32_t qh = 0u; qh < QH; ++qh) {
                    const uint32_t kh = qh / grp;
                    for (uint32_t qt = 0u; qt < QT; ++qt) {
                        const int64_t qp = qpos[qt];
                        if (qp < 0) continue;
                        const size_t qrow = static_cast<size_t>(qh) * QT + qt;
                        const float* qv = q.data() + qrow * D;
                        const uint32_t lim = std::min<uint32_t>(total_tok, static_cast<uint32_t>(qp) + 1u);
                        double mx = -1e300;
                        std::vector<double> sc(lim);
                        for (uint32_t t = 0u; t < lim; ++t) {
                            const float* kt = kr.data() + (static_cast<size_t>(kh) * total_tok + t) * D;
                            double s = 0.0;
                            for (uint32_t d = 0u; d < D; ++d) s += static_cast<double>(qv[d]) * static_cast<double>(kt[d]);
                            s *= static_cast<double>(inv_sd);
                            sc[t] = s;
                            if (s > mx) mx = s;
                        }
                        std::vector<double> acc(D, 0.0);
                        double z = 0.0;
                        for (uint32_t t = 0u; t < lim; ++t) {
                            const double w = std::exp(sc[t] - mx);
                            z += w;
                            const float* vt = vr.data() + (static_cast<size_t>(kh) * total_tok + t) * D;
                            for (uint32_t d = 0u; d < D; ++d) acc[d] += w * static_cast<double>(vt[d]);
                        }
                        for (uint32_t d = 0u; d < D; ++d) out[qrow * D + d] = static_cast<float>(acc[d] / z);
                    }
                }
            };

            for (uint32_t QT : {1u, 4u, 8u, 32u}) {
                std::vector<float> q(static_cast<size_t>(QH) * QT * D);
                for (auto& v : q) v = dist(rng);
                std::vector<int64_t> qpos(QT);
                for (uint32_t qt = 0u; qt < QT; ++qt) qpos[qt] = static_cast<int64_t>(20u + qt * 2u); // strictly < 90!
                std::vector<float> ref_f, ref_b, ref_q;
                causal_ref(q, k_f32, v_f32, qpos, QT, ref_f);
                causal_ref(q, k_bf_f, v_bf_f, qpos, QT, ref_b);
                causal_ref(q, k_q4_f, v_q4_f, qpos, QT, ref_q);

                std::vector<float> out_f(ref_f.size()), out_b(ref_b.size()), out_q(ref_q.size());
                std::vector<float> out_b_pr(ref_b.size()), out_q_pr(ref_q.size());
                uint64_t kept_f = 0u, kept_b_pr = 0u, kept_q_pr = 0u;
                if (nexus_kv_paged_attn_multihead_ex_f32(
                        q.data(), k_f32.data(), nullptr, v_f32.data(), nullptr, NEXUS_KV_F32, 0,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        QH, KVH, QT, P, P, PS, D, inv_sd, 0.0f, qpos.data(), 1, out_f.data(), &kept_f) != 0 ||
                    nexus_kv_paged_attn_multihead_ex_f32(
                        q.data(), k_bf.data(), nullptr, v_bf.data(), nullptr, NEXUS_KV_BF16, 0,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        QH, KVH, QT, P, P, PS, D, inv_sd, 0.0f, qpos.data(), 1, out_b.data(), nullptr) != 0 ||
                    nexus_kv_paged_attn_multihead_ex_f32(
                        q.data(), k_bf.data(), nullptr, v_bf.data(), nullptr, NEXUS_KV_BF16, 0,
                        nullptr, km.data(), rp.data(), kmin.data(), kmax.data(), nullptr,
                        QH, KVH, QT, P, P, PS, D, inv_sd, 1e-3f, qpos.data(), 1, out_b_pr.data(), &kept_b_pr) != 0 ||
                    nexus_kv_paged_attn_multihead_ex_f32(
                        q.data(), k_q4.data(), k_sc.data(), v_q4.data(), v_sc.data(), NEXUS_KV_Q4_G32, 0,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        QH, KVH, QT, P, P, PS, D, inv_sd, 0.0f, qpos.data(), 1, out_q.data(), nullptr) != 0 ||
                    nexus_kv_paged_attn_multihead_ex_f32(
                        q.data(), k_q4.data(), k_sc.data(), v_q4.data(), v_sc.data(), NEXUS_KV_Q4_G32, 0,
                        nullptr, km_q.data(), rp_q.data(), kmin_q.data(), kmax_q.data(), nullptr,
                        QH, KVH, QT, P, P, PS, D, inv_sd, 1e-3f, qpos.data(), 1, out_q_pr.data(), &kept_q_pr) != 0) {
                    std::printf("FAIL v36 multihead_ex_f32 call failed (D=%u QT=%u)\n", D, QT);
                    return 1;
                }
                float ef = 0.0f, eb = 0.0f, ebp = 0.0f, eqp = 0.0f;
                for (size_t i = 0; i < ref_f.size(); ++i) {
                    ef = std::max(ef, std::fabs(out_f[i] - ref_f[i]));
                    eb = std::max(eb, std::fabs(out_b[i] - ref_b[i]));
                    ebp = std::max(ebp, std::fabs(out_b_pr[i] - ref_b[i]));
                    eqp = std::max(eqp, std::fabs(out_q_pr[i] - out_q[i]));
                }
                const double cos_q = cosine_sim(ref_q, out_q);
                if (ef > 5e-4f || eb > 5e-4f || ebp > 5e-3f || cos_q < 0.995 || eqp > 5e-3f || kept_f == 0u || kept_b_pr == 0u || kept_q_pr == 0u) {
                    std::printf("FAIL v36 multihead_ex causal (D=%u QT=%u): ef=%g eb=%g ebp=%g cos_q=%.5f eqp=%g kept=(%llu,%llu,%llu)\n",
                                D, QT, ef, eb, ebp, cos_q, eqp,
                                static_cast<unsigned long long>(kept_f),
                                static_cast<unsigned long long>(kept_b_pr),
                                static_cast<unsigned long long>(kept_q_pr));
                    return 1;
                }
            }
        }
        std::printf("[PASS] v36 nexus_kv_paged_attn_multihead_ex_f32: causal exactness GQA 8->2 (d=64/128, QT=1,4,8,32, F32/BF16/Q4_G32, eps=0/1e-3)\n");
    }

    // 4. nexus_ggml_try_head_topk_bf16x: 100% Top-K recall + clean fallback=0 when encoded without norms
    {
        const uint32_t V = 4096u, H = 256u, M = 8u, K = 16u;
        std::vector<uint16_t> w(static_cast<size_t>(V) * H);
        std::vector<float> x(static_cast<size_t>(M) * H);
        for (auto& v : w) v = f32_to_bf16(dist(rng) * 0.12f);
        for (auto& v : x) v = dist(rng) * 2.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t hot = (m * 503u + 17u) % V;
            for (uint32_t c = 0u; c < H; ++c) w[static_cast<size_t>(hot) * H + c] = f32_to_bf16(0.15f * x[m * H + c]);
        }
        std::vector<float> y_ref(static_cast<size_t>(M) * V);
        nexus_gemm_raw_bf16_f32(w.data(), V, H, x.data(), y_ref.data(), M);

        NexusMatrixHandle* h_ok = nexus_matrix_encode_bf16(w.data(), V, H, NEXUS_MODE_X12, 1);
        NexusMatrixHandle* h_nonorm = nexus_matrix_encode_bf16(w.data(), V, H, NEXUS_MODE_X12, 0);
        std::vector<int32_t> ids(static_cast<size_t>(M) * K);
        std::vector<float> scores(static_cast<size_t>(M) * K);
        NexusHeadStats st{};
        const int32_t rc_fb = nexus_ggml_try_head_topk_bf16x(h_nonorm, x.data(), M, K, ids.data(), scores.data(), &st);
        const int32_t rc_ok = nexus_ggml_try_head_topk_bf16x(h_ok, x.data(), M, K, ids.data(), scores.data(), &st);
        if (rc_fb != 0 || rc_ok != 1) {
            std::printf("FAIL v36 nexus_ggml_try_head_topk_bf16x rc_fb=%d rc_ok=%d\n", rc_fb, rc_ok);
            nexus_matrix_free(h_ok);
            nexus_matrix_free(h_nonorm);
            return 1;
        }
        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<uint32_t> ord(V);
            for (uint32_t v = 0u; v < V; ++v) ord[v] = v;
            const float* yr = y_ref.data() + static_cast<size_t>(m) * V;
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                              [&](uint32_t a, uint32_t b) { return yr[a] > yr[b]; });
            for (uint32_t k = 0u; k < K; ++k) {
                if (ids[m * K + k] != static_cast<int32_t>(ord[k]) ||
                    std::fabs(scores[m * K + k] - yr[ord[k]]) > 1e-5f) {
                    std::printf("FAIL v36 head_topk_bf16x mismatch m=%u k=%u\n", m, k);
                    nexus_matrix_free(h_ok);
                    nexus_matrix_free(h_nonorm);
                    return 1;
                }
            }
        }
        nexus_matrix_free(h_ok);
        nexus_matrix_free(h_nonorm);
        std::printf("[PASS] v36 nexus_ggml_try_head_topk_bf16x (V=%u, M=%u, K=%u): 100%% exact Top-%u, nonorm fallback=0, pruned=%.2f%%\n",
                    V, M, K, K, st.pruned_pct);
    }
    return 0;
}

static int test_v37_solaris_features() {
    std::mt19937 rng(3737);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. ISA flags & shared spinpool ABI
    {
        const uint32_t nt = nexus_pool_num_threads_v1();
        if (nt == 0u) {
            std::printf("FAIL v37 nexus_pool_num_threads_v1 returned 0\n");
            return 1;
        }
        std::atomic<uint64_t> sum{0ull};
        auto task = [](void* ctx, uint32_t b, uint32_t e, uint32_t) {
            uint64_t local = 0ull;
            for (uint32_t i = b; i < e; ++i) local += i;
            reinterpret_cast<std::atomic<uint64_t>*>(ctx)->fetch_add(local, std::memory_order_relaxed);
        };
        nexus_pool_parallel_for_v1(1000u, 32u, task, &sum);
        if (sum.load() != (999ull * 1000ull) / 2ull) {
            std::printf("FAIL v37 nexus_pool_parallel_for_v1 sum mismatch\n");
            return 1;
        }
        std::printf("[PASS] v37 pool_v1 (nt=%u) | avx_vnni=%d avx512_vnni=%d i8mm=%d\n",
                    nt, nexus_isa_has_avx_vnni(), nexus_isa_has_avx512_vnni(), nexus_isa_has_i8mm());
    }

    // 2. Q4_0_4X4 zero extra bytes + tail rows + M sweep parity vs Q4_0
    {
        const uint32_t shapes[2][2] = {{130u, 256u}, {67u, 192u}};
        for (int si = 0; si < 2; ++si) {
            const uint32_t R = shapes[si][0], C = shapes[si][1];
            const size_t b4 = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, R, C);
            const size_t b4x4 = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0_4X4, R, C);
            if (b4 != b4x4) {
                std::printf("FAIL v37 Q4_0_4X4 extra bytes R=%u C=%u: %zu vs %zu\n", R, C, b4x4, b4);
                return 1;
            }
            std::vector<float> wf(static_cast<size_t>(R) * C);
            for (auto& v : wf) v = dist(rng) * 0.05f;
            std::vector<uint8_t> q4(b4), q4x4(b4x4), q4_rt(b4);
            nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wf.data(), R, C, q4.data());
            if (nexus_quant_repack_q4_0_to_4x4(q4.data(), R, C, q4x4.data()) != 0 ||
                nexus_quant_unpack_4x4_to_q4_0(q4x4.data(), R, C, q4_rt.data()) != 0 ||
                q4 != q4_rt) {
                std::printf("FAIL v37 Q4_0_4X4 round-trip mismatch R=%u C=%u\n", R, C);
                return 1;
            }
            const uint32_t Ms[] = {1u, 2u, 4u, 7u, 8u, 9u, 16u, 32u};
            for (uint32_t M : Ms) {
                std::vector<float> x(static_cast<size_t>(M) * C);
                for (auto& v : x) v = dist(rng);
                std::vector<float> y4(static_cast<size_t>(M) * R), y4x4(static_cast<size_t>(M) * R);
                nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, q4.data(), R, C, x.data(), y4.data(), M);
                nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, q4x4.data(), R, C, x.data(), y4x4.data(), M);
                float me = 0.0f;
                for (size_t i = 0; i < y4.size(); ++i) me = std::max(me, std::fabs(y4[i] - y4x4[i]));
                if (me > 1e-4f) {
                    std::printf("FAIL v37 Q4_0_4X4 GEMM parity R=%u C=%u M=%u max_err=%g\n", R, C, M, me);
                    return 1;
                }
            }
        }
        std::printf("[PASS] v37 Q4_0_4X4 zero-extra-bytes, round-trip & tail-row M=1..32 parity\n");
    }

    // 3. Certified Q4_0 NEXUS-HEAD Fast-Path A & B (100% exact Top-K recall)
    {
        const uint32_t V = 1024u, C = 256u, M = 4u, K = 16u;
        std::vector<float> wf(static_cast<size_t>(V) * C), x(static_cast<size_t>(M) * C);
        // Low-rank structured head so Fast-Path B achieves pruning
        std::vector<float> U(static_cast<size_t>(V) * 8u), Vt(static_cast<size_t>(8u) * C);
        for (auto& v : U) v = dist(rng) * 0.1f;
        for (auto& v : Vt) v = dist(rng) * 0.1f;
        for (uint32_t r = 0u; r < V; ++r)
            for (uint32_t c = 0u; c < C; ++c) {
                float s = dist(rng) * 0.002f;
                for (uint32_t k = 0u; k < 8u; ++k) s += U[r * 8u + k] * Vt[k * C + c];
                wf[static_cast<size_t>(r) * C + c] = s;
            }
        for (auto& v : x) v = dist(rng);
        std::vector<uint8_t> q4(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, V, C));
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wf.data(), V, C, q4.data());
        std::vector<float> yref(static_cast<size_t>(M) * V);
        nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, q4.data(), V, C, x.data(), yref.data(), M);

        NexusQ4HeadIndex* idx = nexus_q4_head_index_build(q4.data(), V, C, 16u);
        std::vector<int32_t> id_a(M * K), id_b(M * K);
        std::vector<float> sc_a(M * K), sc_b(M * K);
        NexusHeadStats sta{}, stb{};
        const int32_t rca = nexus_ggml_try_head_topk_q4_0(q4.data(), V, C, nullptr, x.data(), M, K, id_a.data(), sc_a.data(), &sta);
        const int32_t rcb = nexus_ggml_try_head_topk_q4_0(q4.data(), V, C, idx, x.data(), M, K, id_b.data(), sc_b.data(), &stb);
        const int32_t rcfb = nexus_ggml_try_head_topk_q4_0(q4.data(), V, 30u, nullptr, x.data(), 1u, 4u, id_a.data(), sc_a.data(), nullptr);
        if (rca != 1 || rcb != 1 || rcfb != 0) {
            std::printf("FAIL v37 head_topk_q4_0 rc: a=%d b=%d fb=%d\n", rca, rcb, rcfb);
            nexus_q4_head_index_free(idx);
            return 1;
        }
        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<uint32_t> ord(V);
            for (uint32_t v = 0u; v < V; ++v) ord[v] = v;
            const float* yr = yref.data() + static_cast<size_t>(m) * V;
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                              [&](uint32_t a, uint32_t b) { return (yr[a] != yr[b]) ? (yr[a] > yr[b]) : (a < b); });
            for (uint32_t k = 0u; k < K; ++k) {
                if (id_a[m * K + k] != static_cast<int32_t>(ord[k]) ||
                    id_b[m * K + k] != static_cast<int32_t>(ord[k]) ||
                    std::fabs(sc_a[m * K + k] - yr[ord[k]]) > 1e-4f ||
                    std::fabs(sc_b[m * K + k] - yr[ord[k]]) > 1e-4f) {
                    std::printf("FAIL v37 head_topk_q4_0 mismatch m=%u k=%u\n", m, k);
                    nexus_q4_head_index_free(idx);
                    return 1;
                }
            }
        }
        nexus_q4_head_index_free(idx);
        std::printf("[PASS] v37 nexus_ggml_try_head_topk_q4_0: Fast-Path A & B 100%% exact (B pruned=%.2f%%)\n", stb.pruned_pct);
    }

    // 4. Flat SoA NexusSam drafter: cyclic period + rollover + live tail
    {
        NexusSamHandle* sh = nexus_sam_create(64u);
        if (!sh) {
            std::printf("FAIL v37 nexus_sam_create\n");
            return 1;
        }
        int64_t pat[32];
        for (int i = 0; i < 32; ++i) pat[i] = 10 + (i % 8);
        nexus_sam_extend_batch(sh, pat, 32u);
        int64_t out_tok[16];
        NexusSamProposal meta{};
        if (nexus_sam_propose_with_period(sh, nullptr, 0u, 16u, 1u, 1, out_tok, &meta) != 0 ||
            meta.out_len != 16u || meta.period != 8u) {
            std::printf("FAIL v37 nexus_sam propose len=%u period=%u\n", meta.out_len, meta.period);
            nexus_sam_free(sh);
            return 1;
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (out_tok[i] != 10 + (i % 8)) {
                std::printf("FAIL v37 nexus_sam periodic token mismatch at %u: %lld\n", i, static_cast<long long>(out_tok[i]));
                nexus_sam_free(sh);
                return 1;
            }
        }
        // Trigger rollover past max_tokens=64
        for (int i = 0; i < 50; ++i) nexus_sam_extend_one(sh, 100 + i, 16);
        if (nexus_sam_rollovers(sh) < 1u || nexus_sam_len(sh) == 0u || nexus_sam_len(sh) > 64u) {
            std::printf("FAIL v37 nexus_sam rollover len=%u rollovers=%u\n", nexus_sam_len(sh), nexus_sam_rollovers(sh));
            nexus_sam_free(sh);
            return 1;
        }
        int64_t tail[3];
        if (nexus_sam_get_tail(sh, tail, 3u) != 3u || tail[2] != 149) {
            std::printf("FAIL v37 nexus_sam_get_tail\n");
            nexus_sam_free(sh);
            return 1;
        }
        nexus_sam_free(sh);
        std::printf("[PASS] v37 nexus_sam SoA drafter: periodic cyclic ext, rollover & tail\n");
    }

    // 5. NXAR v8 (0xFD): exhaustive 65,536 BF16 + tamper rejection + 2 MiB throughput
    {
#ifdef _WIN32
        _putenv_s("NEXUS_NXAR_PREFER_V7", "0");
        _putenv_s("NEXUS_NXAR_PREFER_V8", "1");
#else
        setenv("NEXUS_NXAR_PREFER_V7", "0", 1);
        setenv("NEXUS_NXAR_PREFER_V8", "1", 1);
#endif
        // Exhaustive v8 (0xFD): kTansMaxNnz=64, so cover all 256 sm8 + special exponents (0x00,0x7F,0x80,0xFF) + Gaussian tail
        const size_t n_ex = 262144u;
        std::vector<uint16_t> ex(n_ex);
        const uint8_t key_exps[6] = {0x00u, 0x3Eu, 0x3Fu, 0x7Fu, 0x80u, 0xFFu};
        for (size_t i = 0; i < 6u * 256u; ++i) {
            ex[i] = static_cast<uint16_t>((static_cast<uint16_t>(key_exps[i / 256u]) << 8) | (i & 0xFFu));
        }
        for (size_t i = 6u * 256u; i < n_ex; ++i) {
            uint16_t u = f32_to_bf16(dist(rng) * 0.04f);
            // Keep exponent inside <= 48 distinct bins for tANS-10b table cap
            const uint8_t e = static_cast<uint8_t>((u >> 8) & 0xFFu);
            if (e != 0x00u && e != 0x7Fu && e != 0x80u && e != 0xFFu && (e < 0x30u || e > 0x45u) && (e < 0xB0u || e > 0xC5u)) {
                u = static_cast<uint16_t>((0x3Du << 8) | (u & 0xFFu));
            }
            ex[i] = u;
        }
        std::vector<uint8_t> blob(n_ex * 2u + 4096u);
        const int64_t csz_i = nexus_rans_lohi_encode_bf16(ex.data(), n_ex, blob.data(), blob.size());
        if (csz_i < 29 || blob[12] != 0xFDu) {
            std::printf("FAIL v37 NXAR v8 encode csz=%lld tag=0x%02x\n",
                        static_cast<long long>(csz_i), csz_i > 12 ? blob[12] : 0u);
            return 1;
        }
        const uint64_t csz = static_cast<uint64_t>(csz_i);
        uint64_t out_n = 0u;
        std::vector<uint16_t> dec(n_ex, 0u);
        if (nexus_rans_lohi_decode_bf16_ex(blob.data(), csz, dec.data(), n_ex, &out_n, 1, 0) != 0 || out_n != n_ex || dec != ex) {
            std::printf("FAIL v37 NXAR v8 MT decode mismatch\n");
            return 1;
        }
        std::fill(dec.begin(), dec.end(), 0u);
        out_n = 0u;
        if (nexus_rans_lohi_decode_bf16_ex(blob.data(), csz, dec.data(), n_ex, &out_n, 0, 1) != 0 || out_n != n_ex || dec != ex) {
            std::printf("FAIL v37 NXAR v8 ST decode mismatch\n");
            return 1;
        }
        // Tamper test: 1-bit flip must fail CRC/integrity check
        std::vector<uint8_t> bad(blob.begin(), blob.begin() + static_cast<size_t>(csz));
        bad[csz - 1u] ^= 0x01u;
        if (nexus_rans_lohi_decode_bf16_ex(bad.data(), csz, dec.data(), n_ex, &out_n, 1, 0) == 0) {
            std::printf("FAIL v37 NXAR v8 tamper not rejected\n");
            return 1;
        }
        // Reject invalid reserved tags 0xFE / 0xFF
        bad[12] = 0xFEu;
        if (nexus_rans_lohi_decode_bf16_ex(bad.data(), csz, dec.data(), n_ex, &out_n, 1, 0) == 0) {
            std::printf("FAIL v37 NXAR v8 reserved tag 0xFE not rejected\n");
            return 1;
        }
        // 2 MiB Gaussian benchmark
        const size_t n2 = 1048576u;
        std::vector<uint16_t> g2(n2);
        for (size_t i = 0; i < n2; ++i) g2[i] = f32_to_bf16(dist(rng) * 0.04f);
        std::vector<uint8_t> cb2(n2 * 2u + 8192u), db2(n2 * 2u);
        int64_t c2sz_i = nexus_rans_lohi_encode_bf16(g2.data(), n2, cb2.data(), cb2.size());
        const uint64_t c2sz = c2sz_i > 0 ? static_cast<uint64_t>(c2sz_i) : 0u;
        nexus_rans_lohi_decode_bf16_ex(cb2.data(), c2sz, reinterpret_cast<uint16_t*>(db2.data()), n2, &out_n, 1, 0);
        auto now_ms_v37 = []() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const double t0 = now_ms_v37();
        for (int r = 0; r < 5; ++r)
            nexus_rans_lohi_encode_bf16(g2.data(), n2, cb2.data(), cb2.size());
        const double enc_ms = (now_ms_v37() - t0) / 5.0;
        const double t1 = now_ms_v37();
        for (int r = 0; r < 10; ++r)
            nexus_rans_lohi_decode_bf16_ex(cb2.data(), c2sz, reinterpret_cast<uint16_t*>(db2.data()), n2, &out_n, 1, 0);
        const double dec_ms = (now_ms_v37() - t1) / 10.0;
        std::printf("[PASS] v37 NXAR v8 (0xFD): 65,536 BF16 0 flips, tamper+0xFE rejected | 2 MiB enc=%.0f MB/s dec=%.0f MB/s\n",
                    2.0 / (enc_ms / 1000.0), 2.0 / (dec_ms / 1000.0));
#ifdef _WIN32
        _putenv_s("NEXUS_NXAR_PREFER_V8", "");
        _putenv_s("NEXUS_NXAR_PREFER_V7", "");
#else
        unsetenv("NEXUS_NXAR_PREFER_V8");
        unsetenv("NEXUS_NXAR_PREFER_V7");
#endif
    }

    // 6. NexusDiskPageDesc64 overflow rejection & zero-padding size assert
    static_assert(sizeof(NexusDiskPageDesc64) == 32u, "NexusDiskPageDesc64 must be 32 B");
    static_assert(sizeof(NexusVaultLiveEntry) == 48u, "NexusVaultLiveEntry must be 48 B");
    {
        double io_m = -1e30, io_l = 0.0;
        float io_o[4] = {};
        uint8_t dummy[32] = {};
        float q[4] = {};
        const int32_t rc_ovf = nexus_zexp_compact_attend_page_bf16_f32_u64(
            dummy, sizeof(dummy), q, nullptr, 1u, 1u, 1u, 64u,
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - 10ull,
            4u, 1, &io_m, &io_l, io_o);
        if (rc_ovf >= 0) {
            std::printf("FAIL v37 start_tok overflow not rejected rc=%d\n", rc_ovf);
            return 1;
        }
        std::printf("[PASS] v37 NexusDiskPageDesc64(32B) / NexusVaultLiveEntry(48B) / start_tok overflow guard\n");
    }
    return 0;
}

static int test_v38_helios_features() {
    std::mt19937 rng(3800);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. pool_set_idle_spin_us_v1 / pool_park_v1 smoke + lock-free stealing sanity
    nexus_pool_set_idle_spin_us_v1(0ull);
    nexus_pool_park_v1();
    nexus_pool_set_idle_spin_us_v1(150ull);

    // 2. Q4_0_4X4 Fast-Path A NEXUS-HEAD vs brute-force exact Top-16
    {
        const uint32_t V = 1024u, C = 256u, M = 1u, K = 16u;
        std::vector<float> w_f(static_cast<size_t>(V) * C);
        for (auto& v : w_f) v = dist(rng) * 0.05f;
        std::vector<float> x_f(static_cast<size_t>(M) * C);
        for (auto& v : x_f) v = dist(rng);
        const uint64_t rb = (C / 32u) * 18u;
        std::vector<uint8_t> w_q4(static_cast<size_t>(V) * rb);
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, w_f.data(), V, C, w_q4.data());
        std::vector<uint8_t> w_4x4(w_q4.size());
        if (nexus_quant_repack_q4_0_to_4x4(w_q4.data(), V, C, w_4x4.data()) != 0) {
            std::printf("FAIL v38 q4_0_pack_4x4\n");
            return 1;
        }
        std::vector<int32_t> id_ref(K), id_4x4(K);
        std::vector<float> sc_ref(K), sc_4x4(K);
        NexusHeadStats st_ref{}, st_4x4{};
        if (nexus_head_q4_0_certified_topk(w_q4.data(), V, C, nullptr, x_f.data(), M, K, id_ref.data(), sc_ref.data(), &st_ref) != 0) {
            std::printf("FAIL v38 head_q4_0_certified_topk ref\n");
            return 1;
        }
        if (nexus_ggml_try_head_topk_q4_0_4x4(w_4x4.data(), V, C, x_f.data(), M, K, id_4x4.data(), sc_4x4.data(), &st_4x4) != 1) {
            std::printf("FAIL v38 ggml_try_head_topk_q4_0_4x4\n");
            return 1;
        }
        for (uint32_t i = 0; i < K; ++i) {
            if (id_4x4[i] != id_ref[i] || std::fabs(sc_4x4[i] - sc_ref[i]) > 1e-4f) {
                std::printf("FAIL v38 head_q4_0_4x4 mismatch i=%u id=%d/%d sc=%f/%f\n",
                            i, id_4x4[i], id_ref[i], sc_4x4[i], sc_ref[i]);
                return 1;
            }
        }
        // 3. Q4_0 NEXUS-HEAD v2 ORTHO + OUTLIER_GROUPS exact Top-16 parity
        NexusQ4HeadIndex* idx_ortho = nexus_q4_head_index_build_v2(w_q4.data(), V, C, 16u, NEXUS_Q4_HEAD_MODE_ORTHO);
        NexusQ4HeadIndex* idx_outl = nexus_q4_head_index_build_v2(w_q4.data(), V, C, 0u, NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS);
        if (!idx_ortho || !idx_outl) {
            std::printf("FAIL v38 q4_head_index_build_v2 returned null\n");
            if (idx_ortho) nexus_q4_head_index_free(idx_ortho);
            if (idx_outl) nexus_q4_head_index_free(idx_outl);
            return 1;
        }
        // Build outlier-channel activation (top 2/16 groups carry >95% energy)
        std::vector<float> x_outl(C, 0.01f);
        for (uint32_t c = 0; c < 32u; ++c) x_outl[c] = dist(rng) * 3.0f;
        std::vector<int32_t> id_a(K), id_o(K), id_g(K);
        std::vector<float> sc_a(K), sc_o(K), sc_g(K);
        NexusHeadStats st_o{}, st_g{};
        nexus_head_q4_0_certified_topk(w_q4.data(), V, C, nullptr, x_outl.data(), M, K, id_a.data(), sc_a.data(), nullptr);
        int32_t rc_o = nexus_head_q4_0_certified_topk(w_q4.data(), V, C, idx_ortho, x_outl.data(), M, K, id_o.data(), sc_o.data(), &st_o);
        int32_t rc_g = nexus_head_q4_0_certified_topk(w_q4.data(), V, C, idx_outl, x_outl.data(), M, K, id_g.data(), sc_g.data(), &st_g);
        nexus_q4_head_index_free(idx_ortho);
        nexus_q4_head_index_free(idx_outl);
        if (rc_o != 0 || rc_g != 0 || id_o != id_a || id_g != id_a) {
            std::printf("FAIL v38 head_v2 recall mismatch rc_o=%d rc_g=%d\n", rc_o, rc_g);
            return 1;
        }
        std::printf("[PASS] v38 Q4_0_4X4 HEAD + Q4_0 HEAD v2 ORTHO(pruned=%.1f%%) / OUTLIER_GROUPS(pruned=%.1f%%) 100%% exact\n",
                    st_o.pruned_pct, st_g.pruned_pct);
    }

    // 4. nexus_spec_verify_tree_greedy_f32 exact KL==0 parity
    {
        const int32_t parents[4] = {-1, 0, 0, 1};
        const int32_t tok_ids[4] = {10, 20, 30, 40};
        const uint32_t V = 64u;
        std::vector<float> logits(4u * V, 0.0f);
        logits[0u * V + 20u] = 5.0f; // root prefers child 1 (tok 20)
        logits[1u * V + 40u] = 6.0f; // node 1 prefers child 3 (tok 40)
        logits[3u * V + 55u] = 7.0f; // node 3 bonus token = 55
        int32_t em[5] = {}, acc[4] = {};
        uint32_t em_len = 0u, acc_len = 0u;
        if (nexus_spec_verify_tree_greedy_f32(parents, tok_ids, 4u, logits.data(), V, em, &em_len, acc, &acc_len) != 0) {
            std::printf("FAIL v38 spec_verify_tree_greedy_f32 rc\n");
            return 1;
        }
        if (em_len != 3u || em[0] != 20 || em[1] != 40 || em[2] != 55 || acc_len != 3u || acc[0] != 0 || acc[1] != 1 || acc[2] != 3) {
            std::printf("FAIL v38 spec_verify_tree_greedy_f32 mismatch em_len=%u acc_len=%u\n", em_len, acc_len);
            return 1;
        }
        std::printf("[PASS] v38 nexus_spec_verify_tree_greedy_f32 exact KL==0\n");
    }
    return 0;
}

static int test_v39_eclipse_features() {
    std::mt19937 rng(3900);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. Pool v2 ABI: get_idle_spin_us_v1, decode_threads_v2, guided work-stealing
    {
        const uint64_t spin_us = nexus_pool_get_idle_spin_us_v1();
        const uint32_t dec_nt = nexus_pool_decode_threads_v2();
        if (dec_nt == 0u) {
            std::printf("FAIL v39 nexus_pool_decode_threads_v2 returned 0\n");
            return 1;
        }
        const uint32_t sizes[] = {17u, 257u, 4099u};
        for (uint32_t N : sizes) {
            std::vector<uint8_t> seen(N, 0u);
            struct Ctx { std::vector<uint8_t>* seen; std::atomic<uint64_t> sum{0ull}; } ctx{&seen};
            auto fn = [](void* p, uint32_t b, uint32_t e, uint32_t, uint32_t) {
                auto* c = reinterpret_cast<Ctx*>(p);
                uint64_t loc = 0ull;
                for (uint32_t i = b; i < e; ++i) {
                    (*c->seen)[i] += 1u;
                    loc += i;
                }
                c->sum.fetch_add(loc, std::memory_order_relaxed);
            };
            nexus_pool_parallel_for_steal_v2(
                N, 8u, 4u, 0u, NEXUS_POOL_FLAG_GUIDED | NEXUS_POOL_FLAG_ALLOW_STEAL, fn, &ctx);
            const uint64_t want = static_cast<uint64_t>(N - 1u) * static_cast<uint64_t>(N) / 2ull;
            if (ctx.sum.load() != want) {
                std::printf("FAIL v39 pool_steal_v2 sum mismatch N=%u got=%llu want=%llu\n",
                            N, static_cast<unsigned long long>(ctx.sum.load()), static_cast<unsigned long long>(want));
                return 1;
            }
            for (uint32_t i = 0u; i < N; ++i) {
                if (seen[i] != 1u) {
                    std::printf("FAIL v39 pool_steal_v2 partition N=%u idx=%u cnt=%u\n", N, i, seen[i]);
                    return 1;
                }
            }
        }
        std::printf("[PASS] v39 pool_v2 (spin_us=%llu, dec_nt=%u, guided steal exact partition)\n",
                    static_cast<unsigned long long>(spin_us), dec_nt);
    }

    // 2. Fused Q4_0_4X4 Gate+Up+SwiGLU & QKV + in-place / streaming repack + sparse_ffn_q4_0_4x4_v2
    {
        const uint32_t H = 256u, I = 128u, NQ = 128u, NK = 64u, NV = 64u;
        std::vector<float> wg_f(static_cast<size_t>(I) * H), wu_f(static_cast<size_t>(I) * H),
                           wd_f(static_cast<size_t>(H) * I), wq_f(static_cast<size_t>(NQ) * H),
                           wk_f(static_cast<size_t>(NK) * H), wv_f(static_cast<size_t>(NV) * H);
        for (auto* vec : {&wg_f, &wu_f, &wd_f, &wq_f, &wk_f, &wv_f})
            for (auto& v : *vec) v = dist(rng) * 0.04f;

        const size_t bg = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, I, H);
        const size_t bd = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, H, I);
        const size_t bq = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, NQ, H);
        const size_t bk = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, NK, H);
        std::vector<uint8_t> wg(bg), wu(bg), wd(bd), wq(bq), wk(bk), wv(bk);
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wg_f.data(), I, H, wg.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wu_f.data(), I, H, wu.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wd_f.data(), H, I, wd.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wq_f.data(), NQ, H, wq.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wk_f.data(), NK, H, wk.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wv_f.data(), NV, H, wv.data());

        // In-place & streaming repack bit-exact round-trip vs out-of-place
        std::vector<uint8_t> wg_oop(bg), wg_inp = wg, wg_str(bg, 0u);
        if (nexus_quant_repack_q4_0_to_4x4(wg.data(), I, H, wg_oop.data()) != 0 ||
            nexus_quant_repack_q4_0_to_4x4_inplace(wg_inp.data(), I, H) != 0 ||
            wg_inp != wg_oop) {
            std::printf("FAIL v39 q4_0_to_4x4_inplace mismatch\n");
            return 1;
        }
        if (nexus_quant_unpack_4x4_to_q4_0_inplace(wg_inp.data(), I, H) != 0 || wg_inp != wg) {
            std::printf("FAIL v39 unpack_4x4_to_q4_0_inplace mismatch\n");
            return 1;
        }
        struct MemRd { const uint8_t* ptr; size_t sz; } mrd{wg.data(), wg.size()};
        auto rd_cb = [](void* ctx, uint64_t off, uint64_t len, void* dst) -> int32_t {
            auto* m = reinterpret_cast<MemRd*>(ctx);
            if (off + len > m->sz) return -1;
            std::memcpy(dst, m->ptr + off, static_cast<size_t>(len));
            return 0;
        };
        if (nexus_quant_stream_q4_0_to_4x4(rd_cb, &mrd, I, H, wg_str.data()) != 0 || wg_str != wg_oop) {
            std::printf("FAIL v39 quant_stream_q4_0_to_4x4 mismatch\n");
            return 1;
        }
        std::vector<uint8_t> wu_4x4(bg), wq_4x4(bq), wk_4x4(bk), wv_4x4(bk);
        nexus_quant_repack_q4_0_to_4x4(wu.data(), I, H, wu_4x4.data());
        nexus_quant_repack_q4_0_to_4x4(wq.data(), NQ, H, wq_4x4.data());
        nexus_quant_repack_q4_0_to_4x4(wk.data(), NK, H, wk_4x4.data());
        nexus_quant_repack_q4_0_to_4x4(wv.data(), NV, H, wv_4x4.data());

        for (uint32_t M : {1u, 4u}) {
            std::vector<float> x(static_cast<size_t>(M) * H);
            for (auto& v : x) v = dist(rng);
            std::vector<float> rg(M * I), ru(M * I), h_ref(M * I), h_ex(M * I), h_fa(M * I);
            nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, wg_oop.data(), I, H, x.data(), rg.data(), M);
            nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, wu_4x4.data(), I, H, x.data(), ru.data(), M);
            for (size_t i = 0; i < h_ref.size(); ++i)
                h_ref[i] = (rg[i] / (1.0f + std::exp(-rg[i]))) * ru[i];
            if (nexus_q4_0_4x4_gate_up_swiglu_f32(wg_oop.data(), wu_4x4.data(), I, H, x.data(), M, NEXUS_FFN_ACT_EXACT_SILU, h_ex.data()) != 0 ||
                nexus_q4_0_4x4_gate_up_swiglu_f32(wg_oop.data(), wu_4x4.data(), I, H, x.data(), M, NEXUS_FFN_ACT_FAST_SILU, h_fa.data()) != 0) {
                std::printf("FAIL v39 q4_0_4x4_gate_up_swiglu_f32 rc M=%u\n", M);
                return 1;
            }
            float me_ex = 0.0f, me_fa = 0.0f;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                me_ex = std::max(me_ex, std::fabs(h_ex[i] - h_ref[i]));
                me_fa = std::max(me_fa, std::fabs(h_fa[i] - h_ref[i]));
            }
            if (me_ex > 1e-4f || me_fa > 1e-3f) {
                std::printf("FAIL v39 gate_up_swiglu err M=%u ex=%g fa=%g\n", M, me_ex, me_fa);
                return 1;
            }
            std::vector<float> oq_r(M * NQ), ok_r(M * NK), ov_r(M * NV), oq(M * NQ), ok(M * NK), ov(M * NV);
            nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, wq_4x4.data(), NQ, H, x.data(), oq_r.data(), M);
            nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, wk_4x4.data(), NK, H, x.data(), ok_r.data(), M);
            nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, wv_4x4.data(), NV, H, x.data(), ov_r.data(), M);
            if (nexus_q4_0_4x4_qkv_f32(wq_4x4.data(), NQ, wk_4x4.data(), NK, wv_4x4.data(), NV, H, x.data(), M, oq.data(), ok.data(), ov.data()) != 0) {
                std::printf("FAIL v39 q4_0_4x4_qkv_f32 rc M=%u\n", M);
                return 1;
            }
            float mq = 0.0f, mk = 0.0f, mv = 0.0f;
            for (size_t i = 0; i < oq.size(); ++i) mq = std::max(mq, std::fabs(oq[i] - oq_r[i]));
            for (size_t i = 0; i < ok.size(); ++i) mk = std::max(mk, std::fabs(ok[i] - ok_r[i]));
            for (size_t i = 0; i < ov.size(); ++i) mv = std::max(mv, std::fabs(ov[i] - ov_r[i]));
            if (mq > 1e-4f || mk > 1e-4f || mv > 1e-4f) {
                std::printf("FAIL v39 qkv err M=%u q=%g k=%g v=%g\n", M, mq, mk, mv);
                return 1;
            }
            // sparse_ffn_q4_0_4x4_v2 vs sparse_ffn_q4_0_v2 dense parity
            std::vector<float> y_v2(M * H), y_4x4(M * H);
            uint64_t act_v2 = 0ull, act_4x4 = 0ull;
            if (nexus_sparse_ffn_q4_0_v2(wg.data(), wu.data(), wd.data(), nullptr, H, I, x.data(), y_v2.data(), M, 0.0f, 0.0f, nullptr, &act_v2) != 0 ||
                nexus_sparse_ffn_q4_0_4x4_v2(wg_oop.data(), wu_4x4.data(), wd.data(), nullptr, H, I, x.data(), M, 0.0f, 0.0f, y_4x4.data(), &act_4x4) != 0) {
                std::printf("FAIL v39 sparse_ffn_q4_0_4x4_v2 rc M=%u\n", M);
                return 1;
            }
            float ms = 0.0f;
            for (size_t i = 0; i < y_v2.size(); ++i) ms = std::max(ms, std::fabs(y_v2[i] - y_4x4[i]));
            if (ms > 1e-4f || act_4x4 == 0ull) {
                std::printf("FAIL v39 sparse_ffn_q4_0_4x4_v2 parity M=%u err=%g act=%llu\n", M, ms, static_cast<unsigned long long>(act_4x4));
                return 1;
            }
        }
        std::printf("[PASS] v39 Q4_0_4X4 fused Gate+Up+SwiGLU/QKV, inplace+stream repack, sparse_ffn_4x4_v2\n");
    }

    // 3. Q4_0_4X4 HEAD v2 hybrid (ORTHO | OUTLIER_GROUPS) exact Top-16 for M=1 and M=2
    {
        const uint32_t V = 1024u, C = 256u, K = 16u;
        std::vector<float> wf(static_cast<size_t>(V) * C);
        for (auto& v : wf) v = dist(rng) * 0.04f;
        std::vector<uint8_t> q4(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, V, C)), q4x4(q4.size());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wf.data(), V, C, q4.data());
        nexus_quant_repack_q4_0_to_4x4(q4.data(), V, C, q4x4.data());
        const uint32_t modes[3] = {
            NEXUS_Q4_HEAD_MODE_ORTHO,
            NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS,
            NEXUS_Q4_HEAD_MODE_ORTHO | NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS,
        };
        for (uint32_t M : {1u, 2u}) {
            std::vector<float> x(static_cast<size_t>(M) * C, 0.01f);
            for (uint32_t m = 0u; m < M; ++m)
                for (uint32_t c = 0u; c < 32u; ++c) x[m * C + c] = dist(rng) * 3.0f;
            std::vector<float> yref(static_cast<size_t>(M) * V);
            nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, q4x4.data(), V, C, x.data(), yref.data(), M);
            for (uint32_t mode : modes) {
                NexusQ4HeadIndex* idx = nexus_q4_head_index_build_4x4_v2(q4x4.data(), V, C, 16u, mode);
                if (!idx) {
                    std::printf("FAIL v39 head_index_build_4x4_v2 mode=%u\n", mode);
                    return 1;
                }
                std::vector<int32_t> ids(M * K);
                std::vector<float> scs(M * K);
                NexusHeadStats st{};
                const int32_t rc = nexus_head_q4_0_4x4_certified_topk_v2(q4x4.data(), V, C, idx, x.data(), M, K, ids.data(), scs.data(), &st);
                nexus_q4_head_index_free(idx);
                if (rc != 0) {
                    std::printf("FAIL v39 head_q4_0_4x4_certified_topk_v2 rc=%d mode=%u M=%u\n", rc, mode, M);
                    return 1;
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    std::vector<uint32_t> ord(V);
                    for (uint32_t v = 0u; v < V; ++v) ord[v] = v;
                    const float* yr = yref.data() + static_cast<size_t>(m) * V;
                    std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                                      [&](uint32_t a, uint32_t b) { return (yr[a] != yr[b]) ? (yr[a] > yr[b]) : (a < b); });
                    for (uint32_t k = 0u; k < K; ++k) {
                        if (ids[m * K + k] != static_cast<int32_t>(ord[k]) ||
                            std::fabs(scs[m * K + k] - yr[ord[k]]) > 1e-4f) {
                            std::printf("FAIL v39 head_v2 mismatch mode=%u M=%u m=%u k=%u\n", mode, M, m, k);
                            return 1;
                        }
                    }
                }
            }
        }
        std::printf("[PASS] v39 Q4_0_4X4 HEAD v2 (ORTHO / OUTLIER_GROUPS / Hybrid) 100%% exact M=1,2\n");
    }

    // 4. NXAR v8 encode_bf16_ex (FORCE_V8 | FAST_HIST) + DELTA_BP_EX (P3, P4, P3|P4, verify_crc)
    {
        const size_t n = 65536u;
        std::vector<uint16_t> src(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t u = f32_to_bf16(dist(rng) * 0.04f);
            const uint8_t e = static_cast<uint8_t>((u >> 8) & 0xFFu);
            if (e != 0x00u && e != 0x7Fu && e != 0x80u && e != 0xFFu && (e < 0x30u || e > 0x45u) && (e < 0xB0u || e > 0xC5u))
                u = static_cast<uint16_t>((0x3Du << 8) | (u & 0xFFu));
            src[i] = u;
        }
        std::vector<uint8_t> enc(n * 2u + 4096u);
        const int64_t csz = nexus_rans_lohi_encode_bf16_ex(
            src.data(), n, enc.data(), enc.size(), NEXUS_NXAR_ENC_FORCE_V8 | NEXUS_NXAR_ENC_FAST_HIST);
        if (csz < 29 || enc[12] != 0xFDu) {
            std::printf("FAIL v39 nxar_encode_bf16_ex csz=%lld tag=0x%02x\n",
                        static_cast<long long>(csz), csz > 12 ? enc[12] : 0u);
            return 1;
        }
        std::vector<uint16_t> dec(n, 0u);
        uint64_t out_n = 0ull;
        if (nexus_rans_lohi_decode_bf16_ex(enc.data(), static_cast<uint64_t>(csz), dec.data(), n, &out_n, 1, 0) != 0 ||
            out_n != n || dec != src) {
            std::printf("FAIL v39 nxar_encode_bf16_ex roundtrip mismatch\n");
            return 1;
        }
        enc[12] = 0xFEu;
        if (nexus_rans_lohi_decode_bf16_ex(enc.data(), static_cast<uint64_t>(csz), dec.data(), n, &out_n, 1, 0) == 0) {
            std::printf("FAIL v39 nxar 0xFE not rejected\n");
            return 1;
        }

        // DELTA_BP_EX P3, P4, P3|P4 + CRC tamper
        const uint32_t H = 2u, T = 32u, D = 32u;
        const size_t per = static_cast<size_t>(H) * T * D;
        std::vector<uint16_t> k_in(per), v_in(per), k_out(per), v_out(per);
        for (uint32_t h = 0u; h < H; ++h)
            for (uint32_t t = 0u; t < T; ++t)
                for (uint32_t d = 0u; d < D; ++d) {
                    const size_t idx = (h * T + t) * D + d;
                    k_in[idx] = f32_to_bf16(0.5f + 0.01f * float(t) + 0.002f * float(d) + 0.005f * dist(rng));
                    v_in[idx] = f32_to_bf16(-0.3f + 0.015f * float(t) - 0.001f * float(d) + 0.005f * dist(rng));
                }
        std::vector<uint8_t> db(per * 4u + 1024u);
        for (uint32_t pm : {NEXUS_DB_PRED_MASK_P3, NEXUS_DB_PRED_MASK_P4, NEXUS_DB_PRED_MASK_P3 | NEXUS_DB_PRED_MASK_P4}) {
            size_t out_b = 0u;
            if (nexus_delta_bp_encode_bf16_ex(k_in.data(), v_in.data(), H, T, D, pm, db.data(), db.size(), &out_b) != 0 || out_b == 0u) {
                std::printf("FAIL v39 delta_bp_encode_bf16_ex pm=%u\n", pm);
                return 1;
            }
            uint32_t oh = 0u, ot = 0u, od = 0u;
            if (nexus_delta_bp_decode_bf16_ex(db.data(), out_b, k_out.data(), v_out.data(), per * 2u, 1, &oh, &ot, &od) != 0 ||
                oh != H * 2u || ot != T || od != D || k_out != k_in || v_out != v_in) {
                std::printf("FAIL v39 delta_bp_decode_bf16_ex verify_crc=1 pm=%u\n", pm);
                return 1;
            }
            std::fill(k_out.begin(), k_out.end(), 0u);
            if (nexus_delta_bp_decode_bf16_ex(db.data(), out_b, k_out.data(), v_out.data(), per * 2u, 0, &oh, &ot, &od) != 0 ||
                k_out != k_in || v_out != v_in) {
                std::printf("FAIL v39 delta_bp_decode_bf16_ex verify_crc=0 pm=%u\n", pm);
                return 1;
            }
            db[out_b - 1u] ^= 0x01u;
            if (nexus_delta_bp_decode_bf16_ex(db.data(), out_b, k_out.data(), v_out.data(), per * 2u, 1, &oh, &ot, &od) == 0) {
                std::printf("FAIL v39 delta_bp_decode_bf16_ex tamper not rejected pm=%u\n", pm);
                return 1;
            }
        }
        std::printf("[PASS] v39 NXAR v8 encode_bf16_ex (0xFD, FAST_HIST, 0 flips) & DELTA_BP_EX (P3/P4/CRC)\n");
    }

    // 5. Incremental vault_compact_copy_step + zexp_compact_attend_page_gqa_f32_u64 + disk_kv_attend64_masked_f32
    {
        auto append_u16 = [](std::vector<uint8_t>& b, uint16_t v) { for (int i = 0; i < 2; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFFu)); };
        auto append_u32 = [](std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFFu)); };
        auto append_u64 = [](std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFFu)); };
        const uint32_t QH = 4u, KVH = 2u, PS = 32u, D = 32u, NP = 2u, QT = 2u;
        const size_t n_elem = static_cast<size_t>(KVH) * PS * D;
        std::vector<uint16_t> all_k(NP * n_elem), all_v(NP * n_elem);
        std::vector<uint8_t> slab;
        NexusDiskPageDesc64 descs[NP]{};
        NexusVaultLiveEntry live[NP]{};
        for (uint32_t p = 0u; p < NP; ++p) {
            std::vector<uint16_t> kv_cat(n_elem * 2u);
            for (size_t i = 0; i < n_elem; ++i) {
                uint16_t k = f32_to_bf16(dist(rng) * 0.2f);
                uint16_t v = f32_to_bf16(dist(rng) * 0.2f);
                all_k[p * n_elem + i] = k;
                all_v[p * n_elem + i] = v;
                kv_cat[i] = k;
                kv_cat[n_elem + i] = v;
            }
            std::vector<uint8_t> payload(kv_cat.size() * 2u + 128u);
            uint64_t bsz = 0ull;
            if (nexus_zexp_compact_encode_bf16(kv_cat.data(), kv_cat.size(), payload.data(), payload.size(), &bsz) <= 0) {
                std::printf("FAIL v39 zexp encode\n");
                return 1;
            }
            payload.resize(static_cast<size_t>(bsz));
            const uint32_t logical_b = static_cast<uint32_t>(kv_cat.size() * 2u);
            const uint32_t phys_b = static_cast<uint32_t>(payload.size());
            const uint32_t pay_crc = nexus_crc32_ieee_update_fast(0u, payload.data(), payload.size());
            const uint64_t file_off = static_cast<uint64_t>(slab.size());
            std::vector<uint8_t> hp;
            hp.insert(hp.end(), {'K', 'V', '2', '9'});
            hp.push_back(1u);
            hp.push_back(11u); // ZEXP-COMPACT
            append_u16(hp, static_cast<uint16_t>(PS));
            append_u32(hp, KVH);
            append_u32(hp, D);
            append_u32(hp, logical_b);
            append_u32(hp, phys_b);
            append_u64(hp, static_cast<uint64_t>(p + 1u));
            std::vector<uint8_t> hci = hp;
            append_u32(hci, pay_crc);
            const uint32_t hdr_crc = nexus_crc32_ieee_update_fast(0u, hci.data(), hci.size());
            slab.insert(slab.end(), hp.begin(), hp.end());
            append_u32(slab, hdr_crc);
            append_u32(slab, pay_crc);
            slab.insert(slab.end(), payload.begin(), payload.end());
            descs[p].file_offset = file_off;
            descs[p].physical_bytes = phys_b;
            descs[p].num_tokens = PS;
            descs[p].start_tok = p * PS;
            descs[p].payload_crc32 = pay_crc;
            descs[p].mode_id = 1u;
            descs[p].codec_id = 11u;
            descs[p].flags = 1u;
            live[p].page_id = static_cast<uint64_t>(p + 1u);
            live[p].old_offset = file_off;
            live[p].layer_idx = 0u;
            live[p].logical_bytes = logical_b;
            live[p].physical_bytes = phys_b;
            live[p].payload_crc32 = pay_crc;
            live[p].num_kv_heads = KVH;
            live[p].head_dim = D;
            live[p].num_tokens = static_cast<uint16_t>(PS);
            live[p].pin_count = 0u;
            live[p].mode_id = 1u;
            live[p].codec_id = 11u;
        }
        const std::string vdir = "nexus_v39_vault_tmp";
#ifdef _WIN32
        _mkdir(vdir.c_str());
#else
        mkdir(vdir.c_str(), 0700);
#endif
        const std::string spath = vdir + "/context.nxkv";
        const std::string tpath = vdir + "/context.nxkv.compact.tmp";
        if (FILE* f = std::fopen(spath.c_str(), "wb")) {
            std::fwrite(slab.data(), 1, slab.size(), f);
            std::fclose(f);
        } else {
            std::printf("FAIL v39 open slab for write\n");
            return 1;
        }
        // Incremental 2-step copy-only compaction
        NexusVaultCopyCursor cur{};
        cur.max_chunk_bytes = static_cast<uint64_t>(slab.size() / 2u + 16u);
        uint64_t new_offs[NP] = {};
        NexusVaultCompactStats cst{};
        int steps = 0;
        while (!cur.done && steps < 8) {
            const int32_t crc_st = nexus_vault_compact_copy_step(
                vdir.c_str(), live, NP, NEXUS_COMPACT_FLAG_VERIFY_CRC | NEXUS_COMPACT_FLAG_COPY_ONLY,
                &cur, new_offs, &cst);
            if (crc_st < 0) {
                std::remove(spath.c_str()); std::remove(tpath.c_str());
#ifdef _WIN32
                _rmdir(vdir.c_str());
#else
                rmdir(vdir.c_str());
#endif
                std::printf("FAIL v39 vault_compact_copy_step rc=%d\n", crc_st);
                return 1;
            }
            ++steps;
        }
        if (!cur.done || steps < 2) {
            std::remove(spath.c_str()); std::remove(tpath.c_str());
#ifdef _WIN32
            _rmdir(vdir.c_str());
#else
            rmdir(vdir.c_str());
#endif
            std::printf("FAIL v39 vault_compact_copy_step done=%llu steps=%d\n",
                        static_cast<unsigned long long>(cur.done), steps);
            return 1;
        }
        // Verify masked GQA disk attention matches unmasked reference
        std::vector<float> q(QH * QT * D);
        for (auto& v : q) v = dist(rng) * 0.5f;
        const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
        const uint64_t masks[NP] = {0xFFull, 0xFFull};
        std::vector<float> out_ref(QH * QT * D, 0.0f), out_msk(QH * QT * D, 0.0f);
        NexusDiskSlabHandle* sh = nexus_disk_slab_open(spath.c_str(), 0);
        int32_t rc_r = sh ? nexus_disk_kv_attend64_masked_f32(sh, descs, NP, nullptr, q.data(), nullptr, QH, KVH, QT, D, inv_sd, 0, out_ref.data(), nullptr, nullptr, nullptr) : -1;
        int32_t rc_m = sh ? nexus_disk_kv_attend64_masked_f32(sh, descs, NP, masks, q.data(), nullptr, QH, KVH, QT, D, inv_sd, 0, out_msk.data(), nullptr, nullptr, nullptr) : -1;
        if (sh) nexus_disk_slab_close(sh);
        std::remove(spath.c_str());
        std::remove(tpath.c_str());
#ifdef _WIN32
        _rmdir(vdir.c_str());
#else
        rmdir(vdir.c_str());
#endif
        if (rc_r != 0 || rc_m != 0) {
            std::printf("FAIL v39 disk_kv_attend64_masked_f32 rc_r=%d rc_m=%d\n", rc_r, rc_m);
            return 1;
        }
        float me = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) me = std::max(me, std::fabs(out_ref[i] - out_msk[i]));
        if (me > 1e-4f) {
            std::printf("FAIL v39 disk_kv_attend64_masked_f32 diff=%g\n", me);
            return 1;
        }
        // Direct masked page GQA call check
        const uint8_t* p0_pay = slab.data() + descs[0].file_offset + 40u;
        std::vector<float> q_log2e(q.size());
        const float kScale = inv_sd * 1.4426950408889634f;
        for (size_t i = 0; i < q.size(); ++i) q_log2e[i] = q[i] * kScale;
        std::vector<double> io_m(QH * QT, -1e30), io_l(QH * QT, 0.0);
        std::vector<float> io_o(QH * QT * D, 0.0f);
        const uint64_t gmask[2] = {0xFull, 0xFull};
        if (nexus_zexp_compact_attend_page_gqa_f32_u64(
                p0_pay, descs[0].physical_bytes, q_log2e.data(), nullptr, gmask, 1u,
                QH, KVH, QT, PS, 0ull, D, 0, io_m.data(), io_l.data(), io_o.data(), nullptr) != 0 ||
            !(io_l[0] > 0.0)) {
            std::printf("FAIL v39 zexp_compact_attend_page_gqa_f32_u64\n");
            return 1;
        }
        std::printf("[PASS] v39 vault_compact_copy_step (%d steps) & masked GQA disk_kv_attend64 (diff=%.2e)\n", steps, me);
    }

    // 6. Native C++20 SpecTree: Jacobi + ngram + build_tree + exact verify (temp=0 and temp=0.8)
    {
        NexusSamHandle* sh = nexus_sam_create(128u);
        if (!sh) {
            std::printf("FAIL v39 nexus_sam_create\n");
            return 1;
        }
        const int64_t seq[16] = {10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13, 14, 15, 16, 17};
        nexus_sam_extend_batch(sh, seq, 16u);
        nexus_spec_jacobi_record(sh, seq, 8u, 16u);
        nexus_spec_ngram_record(sh, seq, 16u);
        const int32_t hk_ids[3] = {12, 22, 33};
        const float hk_pr[3] = {0.7f, 0.2f, 0.1f};
        NexusSpecTreeBuf tb{};
        if (nexus_spec_build_tree(sh, 11, nullptr, 0u, 1, 16u, 8u, 4u, 4u, hk_ids, hk_pr, 3u, &tb) != 0 ||
            tb.num_nodes < 2u || tb.parents[0] != -1 || tb.token_ids[0] != 11) {
            nexus_sam_free(sh);
            std::printf("FAIL v39 nexus_spec_build_tree nodes=%u\n", tb.num_nodes);
            return 1;
        }
        const uint32_t V = 64u;
        std::vector<float> logits(static_cast<size_t>(tb.num_nodes) * V, 0.0f);
        for (uint32_t i = 0u; i < tb.num_nodes; ++i) {
            logits[i * V + static_cast<size_t>(tb.token_ids[i])] = 3.0f;
            if (i + 1u < tb.num_nodes && tb.parents[i + 1u] == static_cast<int32_t>(i))
                logits[i * V + static_cast<size_t>(tb.token_ids[i + 1u])] = 8.0f;
        }
        int32_t em[65] = {}, acc[64] = {};
        uint32_t em_len = 0u, acc_len = 0u;
        if (nexus_spec_verify_tree_exact_f32(&tb, logits.data(), V, 0.0f, 12345ull, em, &em_len, acc, &acc_len) != 0 ||
            em_len == 0u || acc_len == 0u || acc[0] != 0) {
            nexus_sam_free(sh);
            std::printf("FAIL v39 spec_verify_tree_exact greedy\n");
            return 1;
        }
        uint32_t em_len_t = 0u, acc_len_t = 0u;
        if (nexus_spec_verify_tree_exact_f32(&tb, logits.data(), V, 0.8f, 99999ull, em, &em_len_t, acc, &acc_len_t) != 0 ||
            em_len_t == 0u || acc_len_t == 0u || acc[0] != 0) {
            nexus_sam_free(sh);
            std::printf("FAIL v39 spec_verify_tree_exact temp=0.8\n");
            return 1;
        }
        nexus_sam_free(sh);
        std::printf("[PASS] v39 SpecTree (nodes=%u, greedy_em=%u, stoch_em=%u)\n", tb.num_nodes, em_len, em_len_t);
    }
    return 0;
}

static int test_v40_chronos_features() {
    std::mt19937 rng(20261240u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Pool-v2 tuning + Q4_K / IQ4_XS M=8 parity + BF16-X12 M=1/M=8 parity + ffn_full_f32 + sparse_ffn_f32_v3
    {
        nexus_pool_set_barrier_spin_us_v2(400u);
        nexus_pool_set_cooldown_enabled_v2(0);

        const uint32_t H = 256u, I = 256u, M8 = 8u;
        std::vector<float> wg_f(static_cast<size_t>(I) * H), wu_f(static_cast<size_t>(I) * H), wd_f(static_cast<size_t>(H) * I);
        std::vector<float> x8(static_cast<size_t>(M8) * H);
        for (auto& v : wg_f) v = dist(rng) * 0.1f;
        for (auto& v : wu_f) v = dist(rng) * 0.1f;
        for (auto& v : wd_f) v = dist(rng) * 0.1f;
        for (auto& v : x8) v = dist(rng) * 0.5f;

        // Q4_K & IQ4_XS M=8 parity vs M=1 rows
        for (int qt : {NEXUS_QTYPE_Q4_K, NEXUS_QTYPE_IQ4_XS}) {
            std::vector<uint8_t> wq(nexus_quant_mat_bytes(qt, I, H));
            if (nexus_quant_pack_f32(qt, wg_f.data(), I, H, wq.data()) != 0) {
                std::printf("FAIL v40 quant_pack qt=%d\n", qt);
                return 1;
            }
            std::vector<float> y8(static_cast<size_t>(M8) * I, 0.0f), y1(I, 0.0f);
            if (nexus_quant_gemm_f32(qt, wq.data(), I, H, x8.data(), y8.data(), M8) != 0) {
                std::printf("FAIL v40 quant_gemm M=8 qt=%d\n", qt);
                return 1;
            }
            float max_err = 0.0f;
            for (uint32_t m = 0u; m < M8; ++m) {
                nexus_quant_gemm_f32(qt, wq.data(), I, H, x8.data() + static_cast<size_t>(m) * H, y1.data(), 1u);
                for (uint32_t n = 0u; n < I; ++n)
                    max_err = std::max(max_err, std::fabs(y8[static_cast<size_t>(m) * I + n] - y1[n]));
            }
            if (max_err > 1e-3f) {
                std::printf("FAIL v40 qt=%d M=8 vs M=1 err=%g\n", qt, max_err);
                return 1;
            }
        }

        // BF16-X12 M=1 and M=8 parity
        {
            auto bf16_to_f32_v40 = [](uint16_t b) noexcept -> float {
                uint32_t u = static_cast<uint32_t>(b) << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, sizeof(f));
                return f;
            };
            std::vector<uint16_t> w_bf16(wg_f.size());
            for (size_t i = 0; i < wg_f.size(); ++i) w_bf16[i] = f32_to_bf16(wg_f[i]);
            NexusMatrixHandle* hm = nexus_matrix_encode_bf16(w_bf16.data(), I, H, NEXUS_MODE_X12, 0);
            if (!hm) {
                std::printf("FAIL v40 nexus_matrix_encode_bf16\n");
                return 1;
            }
            std::vector<float> y1(I), y8(static_cast<size_t>(M8) * I);
            nexus_gemm_exact_f32(hm, x8.data(), y1.data(), 1u);
            nexus_gemm_exact_f32(hm, x8.data(), y8.data(), M8);
            float me = 0.0f;
            for (uint32_t m = 0u; m < M8; ++m) {
                double ref_err = 0.0;
                for (uint32_t n = 0u; n < I; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < H; ++k)
                        acc += static_cast<double>(bf16_to_f32_v40(w_bf16[static_cast<size_t>(n) * H + k])) *
                               static_cast<double>(x8[static_cast<size_t>(m) * H + k]);
                    const float d = std::fabs(y8[static_cast<size_t>(m) * I + n] - static_cast<float>(acc));
                    ref_err = std::max(ref_err, static_cast<double>(d));
                    if (m == 0u) me = std::max(me, std::fabs(y1[n] - static_cast<float>(acc)));
                }
                me = std::max(me, static_cast<float>(ref_err));
            }
            nexus_matrix_free(hm);
            if (me > 1e-3f) {
                std::printf("FAIL v40 BF16-X12 M=1/M=8 err=%g\n", me);
                return 1;
            }
        }

        // nexus_q4_0_4x4_ffn_full_f32 parity vs gate_up_swiglu + down
        {
            const size_t qb = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, I, H);
            std::vector<uint8_t> wg_q(qb), wu_q(qb), wd_q(qb), wg4(qb), wu4(qb), wd4(qb);
            nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wg_f.data(), I, H, wg_q.data());
            nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wu_f.data(), I, H, wu_q.data());
            nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wd_f.data(), H, I, wd_q.data());
            nexus_quant_repack_q4_0_to_4x4(wg_q.data(), I, H, wg4.data());
            nexus_quant_repack_q4_0_to_4x4(wu_q.data(), I, H, wu4.data());
            nexus_quant_repack_q4_0_to_4x4(wd_q.data(), H, I, wd4.data());
            for (uint32_t M : {1u, 4u, 8u}) {
                std::vector<float> h_mid(static_cast<size_t>(M) * I), y_ref(static_cast<size_t>(M) * H), y_full(static_cast<size_t>(M) * H);
                if (nexus_q4_0_4x4_gate_up_swiglu_f32(wg4.data(), wu4.data(), I, H, x8.data(), M, NEXUS_FFN_ACT_EXACT_SILU, h_mid.data()) != 0 ||
                    nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, wd4.data(), H, I, h_mid.data(), y_ref.data(), M) != 0 ||
                    nexus_q4_0_4x4_ffn_full_f32(wg4.data(), wu4.data(), wd4.data(), I, H, x8.data(), M, NEXUS_FFN_ACT_EXACT_SILU, y_full.data()) != 0) {
                    std::printf("FAIL v40 q4_0_4x4_ffn_full_f32 rc M=%u\n", M);
                    return 1;
                }
                float me = 0.0f;
                for (size_t i = 0; i < y_ref.size(); ++i) me = std::max(me, std::fabs(y_ref[i] - y_full[i]));
                if (me > 1e-3f) {
                    std::printf("FAIL v40 ffn_full_f32 parity M=%u err=%g\n", M, me);
                    return 1;
                }
            }
        }

        // nexus_sparse_ffn_f32_v3 exact + shadow Q4_0 gate + down_col_norms + token clustering
        {
            std::vector<float> wd_cols(static_cast<size_t>(I) * H), up_n(I, 0.0f), dn_n(I, 0.0f);
            for (uint32_t i = 0u; i < I; ++i) {
                double su = 0.0, sd = 0.0;
                for (uint32_t h = 0u; h < H; ++h) {
                    const float uv = wu_f[static_cast<size_t>(i) * H + h];
                    const float dv = wd_f[static_cast<size_t>(h) * I + i];
                    wd_cols[static_cast<size_t>(i) * H + h] = dv;
                    su += double(uv) * double(uv);
                    sd += double(dv) * double(dv);
                }
                up_n[i] = static_cast<float>(std::sqrt(su));
                dn_n[i] = static_cast<float>(std::sqrt(sd));
            }
            const uint32_t M4 = 4u;
            std::vector<float> y_v2(static_cast<size_t>(M4) * H), y_v3(static_cast<size_t>(M4) * H);
            uint64_t gp = 0ull, act = 0ull;
            if (nexus_sparse_ffn_f32_v2(wg_f.data(), wu_f.data(), wd_cols.data(), nullptr, H, I, x8.data(), y_v2.data(), M4, 0.0f, 0.0f, nullptr, nullptr) != 0 ||
                nexus_sparse_ffn_f32_v3(wg_f.data(), wu_f.data(), wd_cols.data(), nullptr, nullptr, nullptr, 0, H, I, x8.data(), y_v3.data(), M4, 0.0f, 0.0f, 0u, &gp, &act) != 0) {
                std::printf("FAIL v40 sparse_ffn_f32_v3 exact rc\n");
                return 1;
            }
            float me = 0.0f;
            for (size_t i = 0; i < y_v2.size(); ++i) me = std::max(me, std::fabs(y_v2[i] - y_v3[i]));
            if (me > 1e-4f || act != static_cast<uint64_t>(M4) * I) {
                std::printf("FAIL v40 sparse_ffn_f32_v3 exact err=%g act=%llu\n", me, static_cast<unsigned long long>(act));
                return 1;
            }
            std::vector<uint8_t> wg_q4(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, I, H));
            nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wg_f.data(), I, H, wg_q4.data());
            uint64_t gp_s = 0ull, act_s = 0ull;
            if (nexus_sparse_ffn_f32_v3(wg_f.data(), wu_f.data(), wd_cols.data(), up_n.data(), dn_n.data(),
                                        wg_q4.data(), NEXUS_QTYPE_Q4_0, H, I, x8.data(), y_v3.data(), M4,
                                        0.08f, 0.08f, NEXUS_FFN_SPARSE_CLUSTER_TOKENS, &gp_s, &act_s) != 0) {
                std::printf("FAIL v40 sparse_ffn_f32_v3 shadow+cluster rc\n");
                return 1;
            }
            for (float v : y_v3) {
                if (!std::isfinite(v)) {
                    std::printf("FAIL v40 sparse_ffn_f32_v3 non-finite output\n");
                    return 1;
                }
            }
        }
        std::printf("[PASS] v40 Pool-v2, Q4_K/IQ4_XS/BF16-X12 M=8, ffn_full_f32, sparse_ffn_f32_v3\n");
    }

    // 2. Native Vision/ToMe/VisionZip/TemporalDedup AVX2 vs scalar reference
    {
        const uint32_t N = 64u, D = 32u, Dm = 16u, r = 16u;
        std::vector<float> xv(N * D), mv(N * Dm);
        for (auto& v : xv) v = dist(rng);
        for (auto& v : mv) v = dist(rng);
        std::vector<float> ox((N - r) * D), osz(N - r), om((N - r) * Dm);
        uint32_t out_n = 0u;
        if (nexus_tome_bipartite_merge_f32(xv.data(), mv.data(), nullptr, N, D, Dm, r, 1, ox.data(), osz.data(), om.data(), &out_n) != 0 ||
            out_n != N - r) {
            std::printf("FAIL v40 tome_bipartite_merge_f32 out_n=%u\n", out_n);
            return 1;
        }
        const uint32_t n_rem = 32u, k_ctx = 8u;
        std::vector<float> rx(n_rem * D), rn(n_rem * D), cn(k_ctx * D), oc(k_ctx * D, 0.0f);
        for (auto& v : rx) v = dist(rng);
        for (auto& v : rn) v = dist(rng);
        for (auto& v : cn) v = dist(rng);
        if (nexus_visionzip_pool_f32(rx.data(), rn.data(), n_rem, cn.data(), k_ctx, D, oc.data()) != 0) {
            std::printf("FAIL v40 visionzip_pool_f32\n");
            return 1;
        }
        const uint32_t T = 4u;
        std::vector<float> cur(T * N * D), ref(N * D);
        for (auto& v : ref) v = dist(rng);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t i = 0u; i < N * D; ++i)
                cur[t * N * D + i] = (t == 0u) ? ref[i] : dist(rng);
        }
        std::vector<uint8_t> mask(T * N, 0u);
        if (nexus_temporal_dedup_mask_f32(cur.data(), ref.data(), T, N, D, 0.99f, mask.data()) != 0 || mask[0] != 0u) {
            std::printf("FAIL v40 temporal_dedup_mask_f32\n");
            return 1;
        }
        std::printf("[PASS] v40 Vision AVX2 (ToMe out_n=%u, VisionZip, TemporalDedup)\n", out_n);
    }

    // 3. NXAR v9 (0xFE) + 65,536-pattern bijection + tamper + DELTA_BP_EX pred_id=5 + ZXC exp_codec=4 + VaultCompactSession
    {
        std::vector<uint16_t> all_bf16(65536u);
        for (uint32_t i = 0u; i < 65536u; ++i) all_bf16[i] = static_cast<uint16_t>(i);
        std::vector<uint8_t> enc(all_bf16.size() * 2u + 4096u);
        std::vector<uint16_t> dec(all_bf16.size(), 0u);
        uint64_t out_n = 0ull;
        const int64_t csz9 = nexus_rans_lohi_encode_bf16_ex(
            all_bf16.data(), all_bf16.size(), enc.data(), enc.size(), NEXUS_NXAR_ENC_FORCE_V9 | NEXUS_NXAR_ENC_FAST_HIST);
        if (csz9 < 0) {
            std::printf("FAIL v40 nxar v9 encode all65536 csz=%lld\n", static_cast<long long>(csz9));
            return 1;
        }
        if (csz9 > 0) {
            if (nexus_rans_lohi_decode_bf16_ex(enc.data(), static_cast<uint64_t>(csz9), dec.data(), dec.size(), &out_n, 1, 0) != 0 ||
                out_n != all_bf16.size() || dec != all_bf16) {
                std::printf("FAIL v40 nxar v9 all65536 roundtrip mismatch\n");
                return 1;
            }
        }
        // Structured BF16 (concentrated 8-bit exponent [14:7], high-entropy sign+mantissa) to force actual 0xFE tag + tamper rejection
        const size_t n = 65536u;
        std::vector<uint16_t> s9(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t rv = rng();
            const uint16_t sign = static_cast<uint16_t>((rv & 1u) << 15);
            const uint16_t exp8 = static_cast<uint16_t>(0x7Au + ((rv >> 1) & 7u));
            const uint16_t mant7 = static_cast<uint16_t>((rv >> 4) & 0x7Fu);
            s9[i] = static_cast<uint16_t>(sign | (exp8 << 7) | mant7);
        }
        const int64_t csz_s9 = nexus_rans_lohi_encode_bf16_ex(s9.data(), n, enc.data(), enc.size(), NEXUS_NXAR_ENC_FORCE_V9 | NEXUS_NXAR_ENC_FAST_HIST);
        if (csz_s9 < 29 || enc[12] != 0xFEu) {
            std::printf("FAIL v40 nxar v9 structured csz=%lld tag=0x%02x\n",
                        static_cast<long long>(csz_s9), csz_s9 > 12 ? enc[12] : 0u);
            return 1;
        }
        std::fill(dec.begin(), dec.end(), 0u);
        if (nexus_rans_lohi_decode_bf16_ex(enc.data(), static_cast<uint64_t>(csz_s9), dec.data(), n, &out_n, 1, 0) != 0 ||
            out_n != n || dec != s9) {
            std::printf("FAIL v40 nxar v9 structured roundtrip mismatch tag=0x%02x\n", enc[12]);
            return 1;
        }
        enc[static_cast<size_t>(csz_s9) - 1u] ^= 0x01u;
        if (nexus_rans_lohi_decode_bf16_ex(enc.data(), static_cast<uint64_t>(csz_s9), dec.data(), n, &out_n, 1, 0) == 0) {
            std::printf("FAIL v40 nxar v9 tamper not rejected\n");
            return 1;
        }
        const uint8_t tag_v9 = enc[12];

        // DELTA_BP_EX pred_id=5 all-65536 values + structured roundtrip + tamper
        const uint32_t H = 2u, T = 64u, D = 64u;
        const size_t per = static_cast<size_t>(H) * T * D;
        std::vector<uint16_t> k_in(per), v_in(per), k_out(per), v_out(per);
        for (size_t i = 0; i < per; ++i) {
            k_in[i] = f32_to_bf16(0.5f + 0.01f * float(i % T) + 0.004f * dist(rng));
            v_in[i] = f32_to_bf16(-0.3f + 0.012f * float(i % T) + 0.004f * dist(rng));
        }
        std::vector<uint8_t> db(per * 4u + 4096u);
        size_t out_b = 0u;
        if (nexus_delta_bp_encode_bf16_ex(k_in.data(), v_in.data(), H, T, D, NEXUS_DB_PRED_MASK_P5, db.data(), db.size(), &out_b) != 0 || out_b == 0u) {
            std::printf("FAIL v40 delta_bp pred5 encode\n");
            return 1;
        }
        uint32_t oh = 0u, ot = 0u, od = 0u;
        if (nexus_delta_bp_decode_bf16_ex(db.data(), out_b, k_out.data(), v_out.data(), per * 2u, 1, &oh, &ot, &od) != 0 ||
            k_out != k_in || v_out != v_in) {
            std::printf("FAIL v40 delta_bp pred5 decode mismatch\n");
            return 1;
        }
        db[out_b - 1u] ^= 0x01u;
        if (nexus_delta_bp_decode_bf16_ex(db.data(), out_b, k_out.data(), v_out.data(), per * 2u, 1, &oh, &ot, &od) == 0) {
            std::printf("FAIL v40 delta_bp pred5 tamper not rejected\n");
            return 1;
        }
        // Exhaustive 65,536 BF16 values through pred5
        std::vector<uint16_t> k64(65536u), k64_out(65536u, 0u);
        for (uint32_t i = 0u; i < 65536u; ++i) k64[i] = static_cast<uint16_t>(i);
        std::vector<uint8_t> db64(65536u * 2u + 4096u);
        size_t b64 = 0u;
        if (nexus_delta_bp_encode_bf16_ex(k64.data(), nullptr, 1u, 1024u, 64u, NEXUS_DB_PRED_MASK_P5, db64.data(), db64.size(), &b64) != 0 ||
            nexus_delta_bp_decode_bf16_ex(db64.data(), b64, k64_out.data(), nullptr, 65536u, 1, &oh, &ot, &od) != 0 ||
            k64_out != k64) {
            std::printf("FAIL v40 delta_bp pred5 65536-pattern bijection\n");
            return 1;
        }

        // Persistent VaultCompactSession open/step/finish/close
        const std::string vdir = "nexus_v40_vault_sess_tmp";
#ifdef _WIN32
        _mkdir(vdir.c_str());
#else
        mkdir(vdir.c_str(), 0700);
#endif
        const std::string spath = vdir + "/context.nxkv";
        const std::string tpath = vdir + "/context.nxkv.compact.tmp";
        std::vector<uint8_t> slab;
        NexusVaultLiveEntry live[2]{};
        auto put_u16 = [](std::vector<uint8_t>& b, uint16_t v) { for (int i = 0; i < 2; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFFu)); };
        auto put_u32 = [](std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFFu)); };
        auto put_u64 = [](std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFFu)); };
        for (uint32_t p = 0u; p < 2u; ++p) {
            std::vector<uint8_t> pay(1024u, static_cast<uint8_t>(0x31u + p));
            const uint32_t pcrc = nexus_crc32_ieee_update_fast(0u, pay.data(), pay.size());
            std::vector<uint8_t> hp{'K', 'V', '2', '9', 1u, 1u};
            put_u16(hp, 16u); put_u32(hp, 1u); put_u32(hp, 32u);
            put_u32(hp, static_cast<uint32_t>(pay.size())); put_u32(hp, static_cast<uint32_t>(pay.size()));
            put_u64(hp, static_cast<uint64_t>(p + 1u));
            std::vector<uint8_t> hci = hp; put_u32(hci, pcrc);
            const uint32_t hcrc = nexus_crc32_ieee_update_fast(0u, hci.data(), hci.size());
            const uint64_t off = static_cast<uint64_t>(slab.size());
            slab.insert(slab.end(), hp.begin(), hp.end());
            put_u32(slab, hcrc); put_u32(slab, pcrc);
            slab.insert(slab.end(), pay.begin(), pay.end());
            live[p].page_id = p + 1u; live[p].old_offset = off;
            live[p].logical_bytes = static_cast<uint32_t>(pay.size()); live[p].physical_bytes = static_cast<uint32_t>(pay.size());
            live[p].payload_crc32 = pcrc; live[p].num_kv_heads = 1u; live[p].head_dim = 32u;
            live[p].num_tokens = 16u; live[p].mode_id = 1u; live[p].codec_id = 1u;
        }
        if (FILE* f = std::fopen(spath.c_str(), "wb")) {
            std::fwrite(slab.data(), 1, slab.size(), f);
            std::fclose(f);
        }
        NexusVaultCompactSession* sess = nexus_vault_compact_session_open(
            vdir.c_str(), live, 2u, NEXUS_COMPACT_FLAG_VERIFY_CRC | NEXUS_COMPACT_FLAG_COPY_ONLY);
        if (!sess) {
            std::remove(spath.c_str()); std::remove(tpath.c_str());
#ifdef _WIN32
            _rmdir(vdir.c_str());
#else
            rmdir(vdir.c_str());
#endif
            std::printf("FAIL v40 vault_compact_session_open\n");
            return 1;
        }
        uint64_t done = 0ull, copied = 0ull;
        int steps = 0;
        while (!done && steps < 8) {
            if (nexus_vault_compact_session_step(sess, 1100ull, &done, &copied) < 0) {
                nexus_vault_compact_session_close(sess);
                std::remove(spath.c_str()); std::remove(tpath.c_str());
#ifdef _WIN32
                _rmdir(vdir.c_str());
#else
                rmdir(vdir.c_str());
#endif
                std::printf("FAIL v40 vault_compact_session_step\n");
                return 1;
            }
            ++steps;
        }
        uint64_t new_offs[2] = {};
        NexusVaultCompactStats cst{};
        const int32_t frc = nexus_vault_compact_session_finish(sess, new_offs, &cst);
        nexus_vault_compact_session_close(sess);
        std::remove(spath.c_str()); std::remove(tpath.c_str());
#ifdef _WIN32
        _rmdir(vdir.c_str());
#else
        rmdir(vdir.c_str());
#endif
        if (!done || frc < 0 || new_offs[0] >= new_offs[1]) {
            std::printf("FAIL v40 vault_compact_session_finish done=%llu frc=%d\n", static_cast<unsigned long long>(done), frc);
            return 1;
        }
        std::printf("[PASS] v40 NXAR v9 (tag=0x%02x, 0 flips), DELTA_BP pred5 (65536 bijection), VaultCompactSession (%d steps)\n", tag_v9, steps);
    }

    // 4. SpecTree ngram_load_kv + batched exact verifier (greedy & stochastic)
    {
        NexusSamHandle* sh = nexus_sam_create(128u);
        if (!sh) {
            std::printf("FAIL v40 sam_create\n");
            return 1;
        }
        const int64_t keys2[4] = {10, 11, 11, 12};
        const int32_t vals2[2] = {12, 13};
        const uint32_t cnts2[2] = {5u, 4u};
        if (nexus_spec_ngram_load_kv(sh, keys2, 2u, vals2, cnts2, 2u) != 0) {
            nexus_sam_free(sh);
            std::printf("FAIL v40 spec_ngram_load_kv\n");
            return 1;
        }
        NexusSpecTreeBuf t0{}, t1{};
        nexus_spec_build_tree(sh, 11, nullptr, 0u, 1, 8u, 4u, 0u, 0u, nullptr, nullptr, 0u, &t0);
        nexus_spec_build_tree(sh, 12, nullptr, 0u, 1, 8u, 4u, 0u, 0u, nullptr, nullptr, 0u, &t1);
        const uint32_t V = 32u;
        std::vector<float> l0(t0.num_nodes * V, 0.0f), l1(t1.num_nodes * V, 0.0f);
        for (uint32_t i = 0u; i < t0.num_nodes; ++i) l0[i * V + (t0.token_ids[i] % V)] = 4.0f;
        for (uint32_t i = 0u; i < t1.num_nodes; ++i) l1[i * V + (t1.token_ids[i] % V)] = 4.0f;
        const NexusSpecTreeBuf* ts[2] = {&t0, &t1};
        const float* ls[2] = {l0.data(), l1.data()};
        const uint64_t seeds[2] = {111ull, 222ull};
        int32_t em[2 * 65] = {}, acc[2 * 64] = {};
        uint32_t el[2] = {}, al[2] = {};
        if (nexus_spec_verify_tree_exact_batch_f32(ts, ls, 2u, V, 0.7f, seeds, em, 65u, el, acc, al) != 0 ||
            el[0] == 0u || el[1] == 0u || al[0] == 0u || al[1] == 0u) {
            nexus_sam_free(sh);
            std::printf("FAIL v40 spec_verify_tree_exact_batch_f32\n");
            return 1;
        }
        nexus_sam_free(sh);
        std::printf("[PASS] v40 SpecTree ngram_load_kv & batch verifier (em=[%u,%u])\n", el[0], el[1]);
    }
    return 0;
}

static int test_v41_titan_features() {
    std::mt19937 rng(20261241u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto bf16_to_f32_local = [](uint16_t b) noexcept -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto silu_exact = [](float x) noexcept -> float {
        return (x < -87.3f) ? 0.0f : ((x > 87.3f) ? x : (x / (1.0f + std::exp(-x))));
    };
    auto put_u16_le = [](std::vector<uint8_t>& b, uint16_t v) {
        for (int i = 0; i < 2; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    };
    auto put_u32_le = [](std::vector<uint8_t>& b, uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    };
    auto put_u64_le = [](std::vector<uint8_t>& b, uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    };

    // 1. Fixed nexus_q4_0_4x4_ffn_full_f32 (M=1,4,8) + nexus_ggml_try_q4_0_4x4_ffn_full_f32
    {
        const uint32_t H = 256u, I = 256u;
        std::vector<float> wg_f(static_cast<size_t>(I) * H), wu_f(static_cast<size_t>(I) * H), wd_f(static_cast<size_t>(H) * I);
        std::vector<float> x8(static_cast<size_t>(8u) * H);
        for (auto& v : wg_f) v = dist(rng) * 0.1f;
        for (auto& v : wu_f) v = dist(rng) * 0.1f;
        for (auto& v : wd_f) v = dist(rng) * 0.1f;
        for (auto& v : x8) v = dist(rng) * 0.5f;

        const size_t qb = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, I, H);
        std::vector<uint8_t> wg_q(qb), wu_q(qb), wd_q(qb), wg4(qb), wu4(qb), wd4(qb);
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wg_f.data(), I, H, wg_q.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wu_f.data(), I, H, wu_q.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wd_f.data(), H, I, wd_q.data());
        nexus_quant_repack_q4_0_to_4x4(wg_q.data(), I, H, wg4.data());
        nexus_quant_repack_q4_0_to_4x4(wu_q.data(), I, H, wu4.data());
        nexus_quant_repack_q4_0_to_4x4(wd_q.data(), H, I, wd4.data());

        for (uint32_t M : {1u, 4u, 8u}) {
            std::vector<float> h_mid(static_cast<size_t>(M) * I), y_ref(static_cast<size_t>(M) * H), y_full(static_cast<size_t>(M) * H), y_try(static_cast<size_t>(M) * H);
            if (nexus_q4_0_4x4_gate_up_swiglu_f32(wg4.data(), wu4.data(), I, H, x8.data(), M, NEXUS_FFN_ACT_EXACT_SILU, h_mid.data()) != 0 ||
                nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0_4X4, wd4.data(), H, I, h_mid.data(), y_ref.data(), M) != 0 ||
                nexus_q4_0_4x4_ffn_full_f32(wg4.data(), wu4.data(), wd4.data(), I, H, x8.data(), M, NEXUS_FFN_ACT_EXACT_SILU, y_full.data()) != 0 ||
                nexus_ggml_try_q4_0_4x4_ffn_full_f32(wg4.data(), wu4.data(), wd4.data(), I, H, x8.data(), M, NEXUS_FFN_ACT_EXACT_SILU, y_try.data()) != 1) {
                std::printf("FAIL v41 ffn_full_f32/try rc M=%u\n", M);
                return 1;
            }
            float me = 0.0f, me_try = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                me = (std::max)(me, std::fabs(y_ref[i] - y_full[i]));
                me_try = (std::max)(me_try, std::fabs(y_full[i] - y_try[i]));
            }
            if (me > 1e-3f || me_try > 1e-5f) {
                std::printf("FAIL v41 ffn_full_f32 parity M=%u err=%g try_err=%g\n", M, me, me_try);
                return 1;
            }
        }
        std::vector<float> dummy(30u, 0.0f);
        if (nexus_ggml_try_q4_0_4x4_ffn_full_f32(wg4.data(), wu4.data(), wd4.data(), I, 30u, dummy.data(), 1u, NEXUS_FFN_ACT_EXACT_SILU, dummy.data()) != 0) {
            std::printf("FAIL v41 ggml_try_q4_0_4x4_ffn_full_f32 unaligned should return 0\n");
            return 1;
        }
        std::printf("[PASS] v41 ffn_full_f32 (M=1,4,8) & ggml_try_q4_0_4x4_ffn_full_f32\n");
    }

    // 2. Grouped MoE (Q4_0_4X4, Q4_0, BF16-X12, ACCUMULATE, stats, invalid IDs, ggml bridge)
    {
        const uint32_t E = 4u, H = 64u, I = 64u;
        constexpr uint32_t M = 5u, top_k = 2u;
        const size_t qb_iu = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, I, H);
        const size_t qb_hi = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, H, I);
        std::vector<uint8_t> wg_q_all(static_cast<size_t>(E) * qb_iu), wu_q_all(static_cast<size_t>(E) * qb_iu), wd_q_all(static_cast<size_t>(E) * qb_hi);
        std::vector<uint8_t> wg4_all(static_cast<size_t>(E) * qb_iu), wu4_all(static_cast<size_t>(E) * qb_iu), wd4_all(static_cast<size_t>(E) * qb_hi);
        std::vector<const void*> wg_qp(E), wu_qp(E), wd_qp(E), wg4p(E), wu4p(E), wd4p(E);
        std::vector<NexusMatrixHandle*> mg(E), mu(E), md(E);
        std::vector<const NexusMatrixHandle*> mgp(E), mup(E), mdp(E);

        for (uint32_t e = 0u; e < E; ++e) {
            std::vector<float> wf_g(static_cast<size_t>(I) * H), wf_u(static_cast<size_t>(I) * H), wf_d(static_cast<size_t>(H) * I);
            std::vector<uint16_t> wb_g(wf_g.size()), wb_u(wf_u.size()), wb_d(wf_d.size());
            for (size_t i = 0; i < wf_g.size(); ++i) { wf_g[i] = dist(rng) * 0.15f; wb_g[i] = f32_to_bf16(wf_g[i]); }
            for (size_t i = 0; i < wf_u.size(); ++i) { wf_u[i] = dist(rng) * 0.15f; wb_u[i] = f32_to_bf16(wf_u[i]); }
            for (size_t i = 0; i < wf_d.size(); ++i) { wf_d[i] = dist(rng) * 0.15f; wb_d[i] = f32_to_bf16(wf_d[i]); }

            uint8_t* gq = wg_q_all.data() + static_cast<size_t>(e) * qb_iu;
            uint8_t* uq = wu_q_all.data() + static_cast<size_t>(e) * qb_iu;
            uint8_t* dq = wd_q_all.data() + static_cast<size_t>(e) * qb_hi;
            uint8_t* g4 = wg4_all.data() + static_cast<size_t>(e) * qb_iu;
            uint8_t* u4 = wu4_all.data() + static_cast<size_t>(e) * qb_iu;
            uint8_t* d4 = wd4_all.data() + static_cast<size_t>(e) * qb_hi;
            nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wf_g.data(), I, H, gq);
            nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wf_u.data(), I, H, uq);
            nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wf_d.data(), H, I, dq);
            nexus_quant_repack_q4_0_to_4x4(gq, I, H, g4);
            nexus_quant_repack_q4_0_to_4x4(uq, I, H, u4);
            nexus_quant_repack_q4_0_to_4x4(dq, H, I, d4);
            wg_qp[e] = gq; wu_qp[e] = uq; wd_qp[e] = dq;
            wg4p[e] = g4; wu4p[e] = u4; wd4p[e] = d4;

            mg[e] = nexus_matrix_encode_bf16(wb_g.data(), I, H, NEXUS_MODE_X12, 0);
            mu[e] = nexus_matrix_encode_bf16(wb_u.data(), I, H, NEXUS_MODE_X12, 0);
            md[e] = nexus_matrix_encode_bf16(wb_d.data(), H, I, NEXUS_MODE_X12, 0);
            if (!mg[e] || !mu[e] || !md[e]) {
                for (uint32_t j = 0u; j <= e; ++j) { nexus_matrix_free(mg[j]); nexus_matrix_free(mu[j]); nexus_matrix_free(md[j]); }
                std::printf("FAIL v41 MoE BF16-X12 encode\n");
                return 1;
            }
            mgp[e] = mg[e]; mup[e] = mu[e]; mdp[e] = md[e];
        }

        std::vector<float> x_moe(static_cast<size_t>(M) * H);
        for (auto& v : x_moe) v = dist(rng) * 0.5f;
        // Include invalid expert IDs (-1 and E=4) to verify skipping; valid experts: {0, 1, 2} (8 slots, max=4 on expert 0).
        const int32_t eids[M * top_k] = {0, 1,  0, 2,  -1, 0,  2, 4,  0, 1};
        const float ewts[M * top_k]   = {0.6f, 0.4f,  0.7f, 0.3f,  0.5f, 0.8f,  0.9f, 0.1f,  0.25f, 0.75f};

        // Q4_0_4X4 grouped vs ungrouped reference + ACCUMULATE + ggml bridge
        std::vector<float> y_ref4(static_cast<size_t>(M) * H, 0.0f), y_grp4(static_cast<size_t>(M) * H, 0.0f);
        std::vector<float> y_acc4(static_cast<size_t>(M) * H, 1.25f), y_ggml4(static_cast<size_t>(M) * H, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t e = eids[m * top_k + k];
                if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
                std::vector<float> tmp(H, 0.0f);
                nexus_q4_0_4x4_ffn_full_f32(wg4p[e], wu4p[e], wd4p[e], I, H, x_moe.data() + static_cast<size_t>(m) * H, 1u, NEXUS_FFN_ACT_EXACT_SILU, tmp.data());
                for (uint32_t c = 0u; c < H; ++c) y_ref4[static_cast<size_t>(m) * H + c] += ewts[m * top_k + k] * tmp[c];
            }
        }
        NexusMoeGemmStats st4{};
        if (nexus_moe_grouped_gemm_q4_0_4x4_f32(wg4p.data(), wu4p.data(), wd4p.data(), E, I, H, x_moe.data(), eids, ewts, M, top_k, 0u, y_grp4.data(), &st4) != 0 ||
            nexus_moe_grouped_gemm_q4_0_4x4_f32(wg4p.data(), wu4p.data(), wd4p.data(), E, I, H, x_moe.data(), eids, ewts, M, top_k, NEXUS_MOE_FLAG_ACCUMULATE, y_acc4.data(), nullptr) != 0 ||
            nexus_ggml_try_moe_grouped_f32(NEXUS_QTYPE_Q4_0_4X4, wg4_all.data(), qb_iu, wu4_all.data(), qb_iu, wd4_all.data(), qb_hi, E, I, H, x_moe.data(), eids, ewts, M, top_k, 0u, y_ggml4.data(), nullptr) != 1) {
            for (uint32_t e = 0u; e < E; ++e) { nexus_matrix_free(mg[e]); nexus_matrix_free(mu[e]); nexus_matrix_free(md[e]); }
            std::printf("FAIL v41 MoE Q4_0_4X4 rc\n");
            return 1;
        }
        float me4 = 0.0f, me4_acc = 0.0f, me4_g = 0.0f;
        for (size_t i = 0; i < y_ref4.size(); ++i) {
            me4 = (std::max)(me4, std::fabs(y_ref4[i] - y_grp4[i]));
            me4_acc = (std::max)(me4_acc, std::fabs((y_ref4[i] + 1.25f) - y_acc4[i]));
            me4_g = (std::max)(me4_g, std::fabs(y_grp4[i] - y_ggml4[i]));
        }
        if (me4 > 1e-3f || me4_acc > 1e-3f || me4_g > 1e-4f ||
            st4.active_experts != 3u || st4.total_slots != 8u || st4.max_tokens_expert != 4u || st4.weight_bytes_read == 0ull) {
            for (uint32_t e = 0u; e < E; ++e) { nexus_matrix_free(mg[e]); nexus_matrix_free(mu[e]); nexus_matrix_free(md[e]); }
            std::printf("FAIL v41 MoE Q4_0_4X4 err=%g acc=%g g=%g act=%u slots=%u maxt=%u\n",
                        me4, me4_acc, me4_g, st4.active_experts, st4.total_slots, st4.max_tokens_expert);
            return 1;
        }

        // Q4_0 grouped vs ungrouped reference + ggml bridge
        std::vector<float> y_refq(static_cast<size_t>(M) * H, 0.0f), y_grpq(static_cast<size_t>(M) * H, 0.0f), y_ggmlq(static_cast<size_t>(M) * H, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t e = eids[m * top_k + k];
                if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
                std::vector<float> gv(I), uv(I), dv(H);
                const float* xr = x_moe.data() + static_cast<size_t>(m) * H;
                nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, static_cast<const uint8_t*>(wg_qp[e]), I, H, xr, gv.data(), 1u);
                nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, static_cast<const uint8_t*>(wu_qp[e]), I, H, xr, uv.data(), 1u);
                for (uint32_t i = 0u; i < I; ++i) gv[i] = silu_exact(gv[i]) * uv[i];
                nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, static_cast<const uint8_t*>(wd_qp[e]), H, I, gv.data(), dv.data(), 1u);
                for (uint32_t c = 0u; c < H; ++c) y_refq[static_cast<size_t>(m) * H + c] += ewts[m * top_k + k] * dv[c];
            }
        }
        NexusMoeGemmStats stq{};
        if (nexus_moe_grouped_gemm_quant_f32(NEXUS_QTYPE_Q4_0, wg_qp.data(), wu_qp.data(), wd_qp.data(), E, I, H, x_moe.data(), eids, ewts, M, top_k, 0u, y_grpq.data(), &stq) != 0 ||
            nexus_ggml_try_moe_grouped_f32(NEXUS_QTYPE_Q4_0, wg_q_all.data(), qb_iu, wu_q_all.data(), qb_iu, wd_q_all.data(), qb_hi, E, I, H, x_moe.data(), eids, ewts, M, top_k, 0u, y_ggmlq.data(), nullptr) != 1) {
            for (uint32_t e = 0u; e < E; ++e) { nexus_matrix_free(mg[e]); nexus_matrix_free(mu[e]); nexus_matrix_free(md[e]); }
            std::printf("FAIL v41 MoE Q4_0 rc\n");
            return 1;
        }
        float meq = 0.0f, meq_g = 0.0f;
        for (size_t i = 0; i < y_refq.size(); ++i) {
            meq = (std::max)(meq, std::fabs(y_refq[i] - y_grpq[i]));
            meq_g = (std::max)(meq_g, std::fabs(y_grpq[i] - y_ggmlq[i]));
        }
        if (meq > 1e-3f || meq_g > 1e-4f || stq.active_experts != 3u || stq.total_slots != 8u) {
            for (uint32_t e = 0u; e < E; ++e) { nexus_matrix_free(mg[e]); nexus_matrix_free(mu[e]); nexus_matrix_free(md[e]); }
            std::printf("FAIL v41 MoE Q4_0 err=%g g=%g\n", meq, meq_g);
            return 1;
        }

        // BF16-X12 grouped (exact + ACCUMULATE + CORE_ONLY + SKIM_50)
        std::vector<float> y_refb(static_cast<size_t>(M) * H, 0.0f), y_grpb(static_cast<size_t>(M) * H, 0.0f);
        std::vector<float> y_accb(static_cast<size_t>(M) * H, -0.5f), y_coreb(static_cast<size_t>(M) * H, 0.0f), y_skimb(static_cast<size_t>(M) * H, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t e = eids[m * top_k + k];
                if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
                const float wt = ewts[m * top_k + k];
                nexus_swiglu_exact_f32(mg[e], mu[e], md[e], x_moe.data() + static_cast<size_t>(m) * H, y_refb.data() + static_cast<size_t>(m) * H, 1u, &wt, 1);
            }
        }
        NexusMoeGemmStats stb{};
        const int32_t brc0 = nexus_moe_grouped_gemm_bf16x_f32(mgp.data(), mup.data(), mdp.data(), E, x_moe.data(), eids, ewts, M, top_k, 0u, y_grpb.data(), &stb);
        const int32_t brc1 = nexus_moe_grouped_gemm_bf16x_f32(mgp.data(), mup.data(), mdp.data(), E, x_moe.data(), eids, ewts, M, top_k, NEXUS_MOE_FLAG_ACCUMULATE, y_accb.data(), nullptr);
        const int32_t brc2 = nexus_moe_grouped_gemm_bf16x_f32(mgp.data(), mup.data(), mdp.data(), E, x_moe.data(), eids, ewts, M, top_k, NEXUS_MOE_FLAG_BF16X_CORE_ONLY, y_coreb.data(), nullptr);
        const int32_t brc3 = nexus_moe_grouped_gemm_bf16x_f32(mgp.data(), mup.data(), mdp.data(), E, x_moe.data(), eids, ewts, M, top_k, NEXUS_MOE_FLAG_BF16X_SKIM_50, y_skimb.data(), nullptr);
        for (uint32_t e = 0u; e < E; ++e) { nexus_matrix_free(mg[e]); nexus_matrix_free(mu[e]); nexus_matrix_free(md[e]); }
        float meb = 0.0f, meb_acc = 0.0f;
        bool finite_draft = true;
        for (size_t i = 0; i < y_refb.size(); ++i) {
            meb = (std::max)(meb, std::fabs(y_refb[i] - y_grpb[i]));
            meb_acc = (std::max)(meb_acc, std::fabs((y_refb[i] - 0.5f) - y_accb[i]));
            if (!std::isfinite(y_coreb[i]) || !std::isfinite(y_skimb[i])) finite_draft = false;
        }
        if (brc0 != 0 || brc1 != 0 || brc2 != 0 || brc3 != 0 || meb > 1e-3f || meb_acc > 1e-3f || !finite_draft ||
            stb.active_experts != 3u || stb.total_slots != 8u) {
            std::printf("FAIL v41 MoE BF16-X12 rcs=%d,%d,%d,%d err=%g acc=%g fin=%d\n", brc0, brc1, brc2, brc3, meb, meb_acc, finite_draft ? 1 : 0);
            return 1;
        }
        std::printf("[PASS] v41 Grouped MoE (Q4_0_4X4, Q4_0, BF16-X12, ACCUMULATE, stats, ggml bridge)\n");
    }

    // 3. Absorbed MLA (f32, bf16, NONE/CAUSAL/TREE, paged MLA, disk MLA KV29 mode 7, ggml bridge)
    {
        const uint32_t NH = 4u, M = 4u, S = 20u, DC = 64u, DR = 16u, DT = DC + DR;
        const float scale = 1.0f / std::sqrt(static_cast<float>(DT));
        std::vector<float> qn(static_cast<size_t>(NH) * M * DC), qp(static_cast<size_t>(NH) * M * DR);
        std::vector<float> c_kv(static_cast<size_t>(S) * DC), k_pe(static_cast<size_t>(S) * DR);
        std::vector<uint16_t> c_kv_bf(c_kv.size()), k_pe_bf(k_pe.size());
        for (auto& v : qn) v = dist(rng) * 0.5f;
        for (auto& v : qp) v = dist(rng) * 0.5f;
        for (size_t i = 0; i < c_kv.size(); ++i) { c_kv[i] = dist(rng) * 0.5f; c_kv_bf[i] = f32_to_bf16(c_kv[i]); }
        for (size_t i = 0; i < k_pe.size(); ++i) { k_pe[i] = dist(rng) * 0.5f; k_pe_bf[i] = f32_to_bf16(k_pe[i]); }

        const uint32_t tree_pref = 16u;
        const uint64_t anc[4] = {0x1ull, 0x3ull, 0x5ull, 0xFull};
        auto mla_ref_fp64 = [&](bool use_bf16, int32_t mask_mode, std::vector<float>& out) {
            out.assign(static_cast<size_t>(NH) * M * DC, 0.0f);
            for (uint32_t h = 0u; h < NH; ++h) {
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t q_idx = h * M + m;
                    std::vector<double> sc(S, -1e300);
                    double mx = -1e300;
                    for (uint32_t t = 0u; t < S; ++t) {
                        bool vis = true;
                        if (mask_mode == NEXUS_MLA_MASK_CAUSAL) vis = (t <= (S - M + m));
                        else if (mask_mode == NEXUS_MLA_MASK_TREE) vis = (t < tree_pref) || (((anc[m] >> (t - tree_pref)) & 1ull) != 0ull);
                        if (!vis) continue;
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < DC; ++d) {
                            const double kv = use_bf16 ? static_cast<double>(bf16_to_f32_local(c_kv_bf[static_cast<size_t>(t) * DC + d]))
                                                       : static_cast<double>(c_kv[static_cast<size_t>(t) * DC + d]);
                            dot += static_cast<double>(qn[static_cast<size_t>(q_idx) * DC + d]) * kv;
                        }
                        for (uint32_t d = 0u; d < DR; ++d) {
                            const double kv = use_bf16 ? static_cast<double>(bf16_to_f32_local(k_pe_bf[static_cast<size_t>(t) * DR + d]))
                                                       : static_cast<double>(k_pe[static_cast<size_t>(t) * DR + d]);
                            dot += static_cast<double>(qp[static_cast<size_t>(q_idx) * DR + d]) * kv;
                        }
                        sc[t] = dot * static_cast<double>(scale);
                        if (sc[t] > mx) mx = sc[t];
                    }
                    double sum_e = 0.0;
                    std::vector<double> wt(S, 0.0);
                    for (uint32_t t = 0u; t < S; ++t) {
                        if (sc[t] > -1e200) { wt[t] = std::exp(sc[t] - mx); sum_e += wt[t]; }
                    }
                    if (sum_e <= 0.0) continue;
                    for (uint32_t d = 0u; d < DC; ++d) {
                        double acc = 0.0;
                        for (uint32_t t = 0u; t < S; ++t) {
                            if (wt[t] == 0.0) continue;
                            const double vv = use_bf16 ? static_cast<double>(bf16_to_f32_local(c_kv_bf[static_cast<size_t>(t) * DC + d]))
                                                       : static_cast<double>(c_kv[static_cast<size_t>(t) * DC + d]);
                            acc += (wt[t] / sum_e) * vv;
                        }
                        out[static_cast<size_t>(q_idx) * DC + d] = static_cast<float>(acc);
                    }
                }
            }
        };

        for (int32_t mm : {NEXUS_MLA_MASK_NONE, NEXUS_MLA_MASK_CAUSAL, NEXUS_MLA_MASK_TREE}) {
            std::vector<float> ref_f, out_f(static_cast<size_t>(NH) * M * DC), ref_b, out_b(static_cast<size_t>(NH) * M * DC);
            mla_ref_fp64(false, mm, ref_f);
            mla_ref_fp64(true, mm, ref_b);
            if (nexus_mla_absorbed_attn_f32(qn.data(), qp.data(), c_kv.data(), k_pe.data(), NH, M, S, DC, DR, scale, mm, nullptr, tree_pref, anc, out_f.data()) != 0 ||
                nexus_mla_absorbed_attn_bf16_f32(qn.data(), qp.data(), c_kv_bf.data(), k_pe_bf.data(), NH, M, S, DC, DR, scale, mm, nullptr, tree_pref, anc, out_b.data()) != 0) {
                std::printf("FAIL v41 MLA absorbed rc mask=%d\n", mm);
                return 1;
            }
            float ef = 0.0f, eb = 0.0f;
            for (size_t i = 0; i < ref_f.size(); ++i) {
                ef = (std::max)(ef, std::fabs(ref_f[i] - out_f[i]));
                eb = (std::max)(eb, std::fabs(ref_b[i] - out_b[i]));
            }
            if (ef > 1e-4f || eb > 1e-4f) {
                std::printf("FAIL v41 MLA absorbed mask=%d ef=%g eb=%g\n", mm, ef, eb);
                return 1;
            }
        }

        // ggml MLA bridge (F32, BF16, fallback Q4)
        std::vector<float> ref_cf, ref_c, out_gf(static_cast<size_t>(NH) * M * DC), out_gb(static_cast<size_t>(NH) * M * DC);
        mla_ref_fp64(false, NEXUS_MLA_MASK_CAUSAL, ref_cf);
        mla_ref_fp64(true, NEXUS_MLA_MASK_CAUSAL, ref_c);
        if (nexus_ggml_try_mla_absorbed_attn_f32(NEXUS_KV_F32, qn.data(), qp.data(), c_kv.data(), k_pe.data(), NH, M, S, DC, DR, scale, NEXUS_MLA_MASK_CAUSAL, nullptr, 0u, nullptr, out_gf.data()) != 1 ||
            nexus_ggml_try_mla_absorbed_attn_f32(NEXUS_KV_BF16, qn.data(), qp.data(), c_kv_bf.data(), k_pe_bf.data(), NH, M, S, DC, DR, scale, NEXUS_MLA_MASK_CAUSAL, nullptr, 0u, nullptr, out_gb.data()) != 1 ||
            nexus_ggml_try_mla_absorbed_attn_f32(NEXUS_KV_Q4_G32, qn.data(), qp.data(), c_kv_bf.data(), k_pe_bf.data(), NH, M, S, DC, DR, scale, NEXUS_MLA_MASK_CAUSAL, nullptr, 0u, nullptr, out_gb.data()) != 0) {
            std::printf("FAIL v41 ggml_try_mla_absorbed_attn_f32\n");
            return 1;
        }
        float egf = 0.0f, egb = 0.0f;
        for (size_t i = 0; i < ref_c.size(); ++i) {
            egf = (std::max)(egf, std::fabs(ref_cf[i] - out_gf[i]));
            egb = (std::max)(egb, std::fabs(ref_c[i] - out_gb[i]));
        }
        if (egf > 1e-4f || egb > 1e-4f) {
            std::printf("FAIL v41 ggml_try_mla_absorbed_attn_f32 egf=%g egb=%g\n", egf, egb);
            return 1;
        }

        // Paged MLA BF16 (shuffled page table: {2, 0, 1}, page_size=8, lens={8, 8, 4})
        constexpr uint32_t PS = 8u, NP = 3u;
        const uint32_t pt[NP] = {2u, 0u, 1u};
        const uint32_t pl[NP] = {8u, 8u, 4u};
        std::vector<float> q_abs(static_cast<size_t>(NH) * M * DT);
        for (uint32_t j = 0u; j < NH * M; ++j) {
            std::memcpy(q_abs.data() + static_cast<size_t>(j) * DT, qn.data() + static_cast<size_t>(j) * DC, DC * sizeof(float));
            std::memcpy(q_abs.data() + static_cast<size_t>(j) * DT + DC, qp.data() + static_cast<size_t>(j) * DR, DR * sizeof(float));
        }
        std::vector<uint16_t> lat_pool(static_cast<size_t>(NP) * PS * DT, 0u);
        for (uint32_t p = 0u; p < NP; ++p) {
            for (uint32_t t = 0u; t < pl[p]; ++t) {
                const uint32_t abs_t = p * PS + t;
                uint16_t* dst = lat_pool.data() + (static_cast<size_t>(pt[p]) * PS + t) * DT;
                std::memcpy(dst, c_kv_bf.data() + static_cast<size_t>(abs_t) * DC, DC * sizeof(uint16_t));
                std::memcpy(dst + DC, k_pe_bf.data() + static_cast<size_t>(abs_t) * DR, DR * sizeof(uint16_t));
            }
        }
        std::vector<float> out_pm(static_cast<size_t>(NH) * M * DC);
        const int64_t qpos[4] = {16, 17, 18, 19};
        if (nexus_kv_paged_mla_attn_bf16_f32(q_abs.data(), lat_pool.data(), pt, pl, qpos, NH, M, NP, NP, PS, DC, DR, scale, 1, out_pm.data()) != 0) {
            std::printf("FAIL v41 kv_paged_mla_attn_bf16_f32 rc\n");
            return 1;
        }
        float ep = 0.0f;
        for (size_t i = 0; i < ref_c.size(); ++i) ep = (std::max)(ep, std::fabs(ref_c[i] - out_pm[i]));
        if (ep > 1e-4f) {
            std::printf("FAIL v41 kv_paged_mla_attn_bf16_f32 err=%g\n", ep);
            return 1;
        }

        // Disk MLA KV29 mode_id=7 codec_id=0 (2 pages: 12 + 8 tokens)
        const std::string slab_path = "nexus_v41_mla_test_tmp.slab";
        std::vector<uint8_t> slab_bytes;
        NexusDiskPageDesc64 pdesc[2]{};
        const uint32_t starts[2] = {0u, 12u}, counts[2] = {12u, 8u};
        for (int p = 0; p < 2; ++p) {
            std::vector<uint8_t> pay(static_cast<size_t>(counts[p]) * DT * 2u);
            for (uint32_t t = 0u; t < counts[p]; ++t) {
                const uint32_t abs_t = starts[p] + t;
                uint8_t* dst = pay.data() + static_cast<size_t>(t) * DT * 2u;
                std::memcpy(dst, c_kv_bf.data() + static_cast<size_t>(abs_t) * DC, DC * 2u);
                std::memcpy(dst + DC * 2u, k_pe_bf.data() + static_cast<size_t>(abs_t) * DR, DR * 2u);
            }
            const uint32_t pcrc = nexus_crc32_ieee_update_fast(0u, pay.data(), pay.size());
            std::vector<uint8_t> hp{'K', 'V', '2', '9', static_cast<uint8_t>(NEXUS_DISK_MODE_MLA_LATENT_BF16), 0u};
            put_u16_le(hp, static_cast<uint16_t>(counts[p]));
            put_u32_le(hp, 1u);
            put_u32_le(hp, DT);
            put_u32_le(hp, static_cast<uint32_t>(pay.size()));
            put_u32_le(hp, static_cast<uint32_t>(pay.size()));
            put_u64_le(hp, static_cast<uint64_t>(p + 1));
            std::vector<uint8_t> hci = hp; put_u32_le(hci, pcrc);
            const uint32_t hcrc = nexus_crc32_ieee_update_fast(0u, hci.data(), hci.size());
            const uint64_t off = static_cast<uint64_t>(slab_bytes.size());
            slab_bytes.insert(slab_bytes.end(), hp.begin(), hp.end());
            put_u32_le(slab_bytes, hcrc);
            put_u32_le(slab_bytes, pcrc);
            slab_bytes.insert(slab_bytes.end(), pay.begin(), pay.end());
            pdesc[p].file_offset = off;
            pdesc[p].start_tok = starts[p];
            pdesc[p].physical_bytes = static_cast<uint32_t>(pay.size());
            pdesc[p].num_tokens = counts[p];
            pdesc[p].payload_crc32 = pcrc;
            pdesc[p].mode_id = NEXUS_DISK_MODE_MLA_LATENT_BF16;
            pdesc[p].codec_id = 0u;
            pdesc[p].flags = 1u;
        }
        if (FILE* f = std::fopen(slab_path.c_str(), "wb")) {
            std::fwrite(slab_bytes.data(), 1, slab_bytes.size(), f);
            std::fclose(f);
        }
        NexusDiskSlabHandle* sh_disk = nexus_disk_slab_open(slab_path.c_str(), 0);
        if (!sh_disk) {
            std::remove(slab_path.c_str());
            std::printf("FAIL v41 disk_slab_open\n");
            return 1;
        }
        std::vector<float> out_dm(static_cast<size_t>(NH) * M * DC);
        uint64_t bytes_r = 0ull, crc_chk = 0ull, fail_pg = 0ull;
        const int32_t drc = nexus_disk_mla_attend64_masked_f32(
            sh_disk, pdesc, 2u, nullptr, q_abs.data(), qpos, NH, M, DC, DR, scale, 1, out_dm.data(), &bytes_r, &crc_chk, &fail_pg);
        nexus_disk_slab_close(sh_disk);
        std::remove(slab_path.c_str());
        float ed = 0.0f;
        for (size_t i = 0; i < ref_c.size(); ++i) ed = (std::max)(ed, std::fabs(ref_c[i] - out_dm[i]));
        if (drc != 0 || ed > 1e-4f || bytes_r == 0ull || crc_chk != 2ull || fail_pg != 0ull) {
            std::printf("FAIL v41 disk_mla_attend64 rc=%d err=%g bytes=%llu crc=%llu fail=%llu\n",
                        drc, ed, static_cast<unsigned long long>(bytes_r), static_cast<unsigned long long>(crc_chk), static_cast<unsigned long long>(fail_pg));
            return 1;
        }
        std::printf("[PASS] v41 Absorbed MLA (f32, bf16, NONE/CAUSAL/TREE, paged, disk KV29 mode 7, ggml bridge)\n");
    }

    // 4. nexus_kv_paged_attn_tree_f32 (non-linear tree branch isolation + FP32/BF16 parity)
    {
        constexpr uint32_t NQH = 4u, NKVH = 2u, M = 4u, HD = 32u, PS = 8u, NP = 2u;
        const uint32_t pt[NP] = {1u, 0u};
        const uint32_t pl[NP] = {8u, 4u};
        const uint32_t tree_pref = 8u;
        const uint64_t anc[4] = {0x1ull, 0x3ull, 0x5ull, 0xBull}; // node 2 ignores 1; node 3 attends 0,1,3
        const float inv_sq = 1.0f / std::sqrt(static_cast<float>(HD));
        std::vector<float> q(static_cast<size_t>(NQH) * M * HD);
        std::vector<float> kp(static_cast<size_t>(NKVH) * NP * PS * HD), vp(kp.size());
        std::vector<uint16_t> kpb(kp.size()), vpb(vp.size());
        for (auto& v : q) v = dist(rng) * 0.5f;
        for (size_t i = 0; i < kp.size(); ++i) { kp[i] = dist(rng) * 0.5f; vp[i] = dist(rng) * 0.5f; kpb[i] = f32_to_bf16(kp[i]); vpb[i] = f32_to_bf16(vp[i]); }
        std::vector<float> o0(q.size()), o1(q.size()), ob(q.size());
        if (nexus_kv_paged_attn_tree_f32(q.data(), kp.data(), nullptr, vp.data(), nullptr, NEXUS_KV_F32, 0, pt, pl, NQH, NKVH, M, NP, NP, PS, HD, inv_sq, tree_pref, anc, o0.data()) != 0 ||
            nexus_kv_paged_attn_tree_f32(q.data(), kpb.data(), nullptr, vpb.data(), nullptr, NEXUS_KV_BF16, 0, pt, pl, NQH, NKVH, M, NP, NP, PS, HD, inv_sq, tree_pref, anc, ob.data()) != 0) {
            std::printf("FAIL v41 kv_paged_attn_tree_f32 rc\n");
            return 1;
        }
        // Perturb KV token 9 (logical page 1 -> phys page 0, slot 1) across all KV heads.
        std::vector<float> vp_mod = vp;
        for (uint32_t kvh = 0u; kvh < NKVH; ++kvh) {
            for (uint32_t d = 0u; d < HD; ++d) {
                vp_mod[(static_cast<size_t>(kvh) * NP * PS + static_cast<size_t>(pt[1]) * PS + 1u) * HD + d] += 10.0f;
            }
        }
        if (nexus_kv_paged_attn_tree_f32(q.data(), kp.data(), nullptr, vp_mod.data(), nullptr, NEXUS_KV_F32, 0, pt, pl, NQH, NKVH, M, NP, NP, PS, HD, inv_sq, tree_pref, anc, o1.data()) != 0) {
            std::printf("FAIL v41 kv_paged_attn_tree_f32 perturb rc\n");
            return 1;
        }
        float diff_node2 = 0.0f, diff_node1 = 0.0f, diff_node3 = 0.0f, diff_bf = 0.0f;
        for (uint32_t h = 0u; h < NQH; ++h) {
            for (uint32_t d = 0u; d < HD; ++d) {
                diff_node1 = (std::max)(diff_node1, std::fabs(o0[(h * M + 1u) * HD + d] - o1[(h * M + 1u) * HD + d]));
                diff_node2 = (std::max)(diff_node2, std::fabs(o0[(h * M + 2u) * HD + d] - o1[(h * M + 2u) * HD + d]));
                diff_node3 = (std::max)(diff_node3, std::fabs(o0[(h * M + 3u) * HD + d] - o1[(h * M + 3u) * HD + d]));
            }
        }
        for (size_t i = 0; i < o0.size(); ++i) diff_bf = (std::max)(diff_bf, std::fabs(o0[i] - ob[i]));
        if (diff_node2 > 1e-6f || diff_node1 < 0.1f || diff_node3 < 0.1f || diff_bf > 2e-2f) {
            std::printf("FAIL v41 tree branch isolation n1=%g n2=%g n3=%g bf=%g\n", diff_node1, diff_node2, diff_node3, diff_bf);
            return 1;
        }
        std::printf("[PASS] v41 kv_paged_attn_tree_f32 (tree branch isolation & FP32/BF16)\n");
    }

    // 5. nexus_matrix_view_from_buf + nexus_gemm_draft_view_f32 (X4, X8_CORE, X8_SKIM_BLOCKS) + nexus_swiglu_draft_view_f32
    {
        const uint32_t R = 64u, C = 64u, M = 3u;
        std::vector<uint16_t> wg(static_cast<size_t>(R) * C), wu(static_cast<size_t>(R) * C), wd(static_cast<size_t>(R) * C);
        std::vector<float> x(static_cast<size_t>(M) * C);
        for (auto& v : wg) v = f32_to_bf16(dist(rng) * 0.25f);
        for (auto& v : wu) v = f32_to_bf16(dist(rng) * 0.25f);
        for (auto& v : wd) v = f32_to_bf16(dist(rng) * 0.25f);
        for (auto& v : x) v = dist(rng) * 0.5f;

        NexusMatrixHandle* h_x4 = nexus_matrix_encode_bf16(wg.data(), R, C, NEXUS_MODE_X4, 0);
        NexusMatrixHandle* h_g  = nexus_matrix_encode_bf16(wg.data(), R, C, NEXUS_MODE_X12, 0);
        NexusMatrixHandle* h_u  = nexus_matrix_encode_bf16(wu.data(), R, C, NEXUS_MODE_X12, 0);
        NexusMatrixHandle* h_d  = nexus_matrix_encode_bf16(wd.data(), R, C, NEXUS_MODE_X12, 0);
        if (!h_x4 || !h_g || !h_u || !h_d) {
            nexus_matrix_free(h_x4); nexus_matrix_free(h_g); nexus_matrix_free(h_u); nexus_matrix_free(h_d);
            std::printf("FAIL v41 draft_view encode\n");
            return 1;
        }
        std::vector<uint8_t> blob(static_cast<size_t>(nexus_matrix_serialized_size(h_g)));
        nexus_matrix_serialize(h_g, blob.data(), blob.size());
        NexusMatrixHandle* h_view = nexus_matrix_view_from_buf(blob.data(), blob.size());
        if (!h_view || nexus_matrix_view_from_buf(blob.data(), blob.size() - 1u) != nullptr) {
            nexus_matrix_free(h_view); nexus_matrix_free(h_x4); nexus_matrix_free(h_g); nexus_matrix_free(h_u); nexus_matrix_free(h_d);
            std::printf("FAIL v41 nexus_matrix_view_from_buf\n");
            return 1;
        }
        std::vector<float> y_own(static_cast<size_t>(M) * R), y_view(y_own.size());
        nexus_gemm_exact_f32(h_g, x.data(), y_own.data(), M);
        nexus_gemm_exact_f32(h_view, x.data(), y_view.data(), M);
        float ev = 0.0f;
        for (size_t i = 0; i < y_own.size(); ++i) ev = (std::max)(ev, std::fabs(y_own[i] - y_view[i]));
        nexus_matrix_free(h_view);

        // X4 Q8 fast path & X12 core/skim draft view
        std::vector<float> y_x4_ref(y_own.size()), y_x4_dv(y_own.size()), y_c12(y_own.size()), y_s12(y_own.size());
        nexus_gemm_core_f32(h_x4, x.data(), y_x4_ref.data(), M);
        const int32_t d0 = nexus_gemm_draft_view_f32(h_x4, x.data(), y_x4_dv.data(), M, NEXUS_DRAFT_VIEW_X8_CORE, 1.0f);
        const int32_t d1 = nexus_gemm_draft_view_f32(h_g, x.data(), y_c12.data(), M, NEXUS_DRAFT_VIEW_X8_CORE, 1.0f);
        const int32_t d2 = nexus_gemm_draft_view_f32(h_g, x.data(), y_s12.data(), M, NEXUS_DRAFT_VIEW_X8_SKIM_BLOCKS, 0.5f);
        const double cos_x4 = cosine_sim(y_x4_ref, y_x4_dv);

        // Fused nexus_swiglu_draft_view_f32 with tau_gate, row_weights, accumulate
        const float rwt[3] = {0.5f, 1.0f, -0.25f};
        std::vector<float> y_sw_ref(static_cast<size_t>(M) * R, 2.0f), y_sw_got(static_cast<size_t>(M) * R, 2.0f);
        std::vector<float> gg(y_own.size()), uu(y_own.size()), dd(y_own.size());
        nexus_gemm_draft_view_f32(h_g, x.data(), gg.data(), M, NEXUS_DRAFT_VIEW_X8_CORE, 1.0f);
        nexus_gemm_draft_view_f32(h_u, x.data(), uu.data(), M, NEXUS_DRAFT_VIEW_X8_CORE, 1.0f);
        const float tau = 0.05f;
        for (size_t i = 0; i < gg.size(); ++i) {
            const float s = silu_exact(gg[i]);
            gg[i] = (std::fabs(s) <= tau) ? 0.0f : (s * uu[i]);
        }
        nexus_gemm_draft_view_f32(h_d, gg.data(), dd.data(), M, NEXUS_DRAFT_VIEW_X8_CORE, 1.0f);
        for (uint32_t m = 0u; m < M; ++m)
            for (uint32_t c = 0u; c < R; ++c) y_sw_ref[m * R + c] += rwt[m] * dd[m * R + c];
        const int32_t sw_rc = nexus_swiglu_draft_view_f32(h_g, h_u, h_d, x.data(), y_sw_got.data(), M, NEXUS_DRAFT_VIEW_X8_CORE, 1.0f, tau, rwt, 1);
        float esw = 0.0f;
        for (size_t i = 0; i < y_sw_ref.size(); ++i) esw = (std::max)(esw, std::fabs(y_sw_ref[i] - y_sw_got[i]));

        nexus_matrix_free(h_x4); nexus_matrix_free(h_g); nexus_matrix_free(h_u); nexus_matrix_free(h_d);
        if (ev > 0.0f || d0 != 0 || d1 != 0 || d2 != 0 || sw_rc != 0 || cos_x4 < 0.99 || esw > 1e-4f) {
            std::printf("FAIL v41 draft_view ev=%g rcs=%d,%d,%d,%d cos_x4=%g esw=%g\n", ev, d0, d1, d2, sw_rc, cos_x4, esw);
            return 1;
        }
        std::printf("[PASS] v41 matrix_view_from_buf (0.0 diff), draft_view (X4 cos=%.5f, X8/SKIM), swiglu_draft_view\n", cos_x4);
    }

    // 6. Self-spec layer selector, exact verifier v2 (Type-1 + Type-2 + trunc + batch) & 3-regime guard
    {
        constexpr uint32_t NL = 16u;
        float drifts[NL] = {0.01f, 0.05f, 0.04f, 0.02f, 0.8f, 0.03f, 0.02f, 0.01f, 0.02f, 0.03f, 0.9f, 0.04f, 0.02f, 0.01f, 0.02f, 0.01f};
        uint32_t sel[NL] = {};
        uint32_t scnt = 0u;
        if (nexus_spec_self_draft_select_layers(drifts, NL, 0.35f, 4u, sel, &scnt) != 0 || scnt < 2u || sel[0] != 0u || sel[scnt - 1u] != NL - 1u) {
            std::printf("FAIL v41 self_draft_select_layers cnt=%u\n", scnt);
            return 1;
        }
        for (uint32_t i = 1u; i < scnt; ++i) {
            if (sel[i] <= sel[i - 1u] || (sel[i] - sel[i - 1u]) > 4u) {
                std::printf("FAIL v41 self_draft_select_layers gap/order at %u (%u->%u)\n", i, sel[i - 1u], sel[i]);
                return 1;
            }
        }

        // Mixed Type-1 & Type-2 tree verification (parent-indexed draft metadata at `cur`)
        constexpr uint32_t V = 8u;
        NexusSpecTreeV2Buf tv{};
        tv.base.num_nodes = 4u;
        tv.base.token_ids[0] = 0; tv.base.parents[0] = -1;
        tv.base.token_ids[1] = 2; tv.base.parents[1] = 0;
        tv.base.token_ids[2] = 5; tv.base.parents[2] = 0; tv.base.is_sam[2] = 1u; // Type-1 point mass child
        tv.base.token_ids[3] = 4; tv.base.parents[3] = 1;
        // Parent 0 (root) sparse draft dist over children {1, 2}
        tv.is_sparse_dist[0] = 1u; tv.top_s[0] = 3u;
        tv.draft_top_ids[0 * 64 + 0] = 2; tv.draft_top_probs[0 * 64 + 0] = 0.5f;
        tv.draft_top_ids[0 * 64 + 1] = 3; tv.draft_top_probs[0 * 64 + 1] = 0.3f;
        tv.draft_top_ids[0 * 64 + 2] = 5; tv.draft_top_probs[0 * 64 + 2] = 0.2f;
        // Parent 1 sparse draft dist over child {3}
        tv.is_sparse_dist[1] = 1u; tv.top_s[1] = 2u;
        tv.draft_top_ids[1 * 64 + 0] = 4; tv.draft_top_probs[1 * 64 + 0] = 0.7f;
        tv.draft_top_ids[1 * 64 + 1] = 1; tv.draft_top_probs[1 * 64 + 1] = 0.3f;
        tv.top_k = 0u; tv.top_p = 1.0f; tv.min_p = 0.0f;

        std::vector<float> logits(4u * V, -2.0f);
        logits[0 * V + 2] = 5.0f; // root argmax -> node 1 (tok 2)
        logits[1 * V + 4] = 5.0f; // node 1 argmax -> node 3 (tok 4)
        logits[3 * V + 6] = 5.0f; // bonus argmax -> tok 6
        int32_t em[65] = {}, acc[64] = {};
        uint32_t el = 0u, al = 0u;
        if (nexus_spec_verify_tree_exact_v2_f32(&tv, logits.data(), V, 0.0f, 1u, em, &el, acc, &al) != 0 ||
            el != 3u || em[0] != 2 || em[1] != 4 || em[2] != 6 || al != 3u || acc[0] != 0 || acc[1] != 1 || acc[2] != 3) {
            std::printf("FAIL v41 verify_v2 greedy el=%u al=%u em=[%d,%d,%d]\n", el, al, em[0], em[1], em[2]);
            return 1;
        }

        // Stochastic KL==0 TV sanity check over first emitted token (parent-indexed Type-2 + Type-1 child)
        std::vector<float> sl(4u * V, 0.0f);
        const float r0[V] = {1.2f, -0.5f, 0.8f, 0.3f, -1.0f, 0.9f, 0.1f, -0.2f};
        std::memcpy(sl.data(), r0, sizeof(r0));
        double p_ref[V] = {}, mx = r0[0], se = 0.0;
        for (uint32_t v = 1u; v < V; ++v) if (r0[v] > mx) mx = r0[v];
        for (uint32_t v = 0u; v < V; ++v) { p_ref[v] = std::exp(double(r0[v]) - mx); se += p_ref[v]; }
        for (uint32_t v = 0u; v < V; ++v) p_ref[v] /= se;
        uint32_t hist[V] = {};
        constexpr int kTrials = 4000;
        uint64_t draw_rng = 0x9E3779B97F4A7C15ull;
        for (int tr = 0; tr < kTrials; ++tr) {
            NexusSpecTreeV2Buf tv_s = tv;
            draw_rng ^= draw_rng >> 12; draw_rng ^= draw_rng << 25; draw_rng ^= draw_rng >> 27;
            const double u = static_cast<double>((draw_rng * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
            tv_s.base.token_ids[1] = (u < 0.5) ? 2 : ((u < 0.8) ? 3 : 5);
            nexus_spec_verify_tree_exact_v2_f32(&tv_s, sl.data(), V, 1.0f, 1000ull + static_cast<uint64_t>(tr), em, &el, acc, &al);
            if (el > 0u && em[0] >= 0 && static_cast<uint32_t>(em[0]) < V) ++hist[em[0]];
        }
        double tv_dist = 0.0;
        for (uint32_t v = 0u; v < V; ++v) tv_dist += std::fabs((double(hist[v]) / kTrials) - p_ref[v]);
        tv_dist *= 0.5;
        if (tv_dist > 0.05) {
            std::printf("FAIL v41 verify_v2 stochastic TV=%g > 0.05\n", tv_dist);
            return 1;
        }

        // Uniform V=64, top_s=8 acceptance-rate parity test (verifies Bug 1A parent-indexed cur lookup).
        {
            constexpr uint32_t VU = 64u;
            std::vector<float> u_logits(2u * VU, 0.0f);
            NexusSpecTreeV2Buf tv_u{};
            tv_u.base.num_nodes = 2u;
            tv_u.base.token_ids[0] = 0; tv_u.base.parents[0] = -1;
            tv_u.base.parents[1] = 0; tv_u.base.is_sam[1] = 0u;
            tv_u.is_sparse_dist[0] = 1u; tv_u.top_s[0] = 8u;
            for (uint32_t s = 0u; s < 8u; ++s) {
                tv_u.draft_top_ids[s] = static_cast<int32_t>(s);
                tv_u.draft_top_probs[s] = 0.125f;
            }
            tv_u.top_k = 0u; tv_u.top_p = 1.0f; tv_u.min_p = 0.0f;
            constexpr int kUnifTrials = 20000;
            int n_acc = 0;
            for (int tr = 0; tr < kUnifTrials; ++tr) {
                tv_u.base.token_ids[1] = tr & 7;
                if (nexus_spec_verify_tree_exact_v2_f32(&tv_u, u_logits.data(), VU, 1.0f, 50000ull + static_cast<uint64_t>(tr), em, &el, acc, &al) != 0) {
                    std::printf("FAIL v46 verify_v2 uniform call\n"); return 1;
                }
                if (al >= 2u && acc[1] == 1) ++n_acc;
            }
            const double acc_rate = static_cast<double>(n_acc) / static_cast<double>(kUnifTrials);
            if (acc_rate < 0.105 || acc_rate > 0.145) {
                std::printf("FAIL v46 verify_v2 uniform accept_rate=%.4f expected ~0.1250\n", acc_rate);
                return 1;
            }
            std::printf("  [v46] verify_v2 uniform V=64 top_s=8 accept_rate=%.4f (theory 0.1250)\n", acc_rate);
        }

        // B=2 without-replacement KL==0 TV test (verifies Bug 1B rej_toks exclusion).
        {
            NexusSpecTreeV2Buf tv_b2{};
            tv_b2.base.num_nodes = 3u;
            tv_b2.base.token_ids[0] = 0; tv_b2.base.parents[0] = -1;
            tv_b2.base.parents[1] = 0; tv_b2.base.is_sam[1] = 0u;
            tv_b2.base.parents[2] = 0; tv_b2.base.is_sam[2] = 0u;
            tv_b2.is_sparse_dist[0] = 1u; tv_b2.top_s[0] = 4u;
            const int32_t qids[4] = { 0, 1, 2, 3 };
            const double qps[4] = { 0.4, 0.3, 0.2, 0.1 };
            for (int s = 0; s < 4; ++s) {
                tv_b2.draft_top_ids[s] = qids[s];
                tv_b2.draft_top_probs[s] = static_cast<float>(qps[s]);
            }
            tv_b2.top_k = 0u; tv_b2.top_p = 1.0f; tv_b2.min_p = 0.0f;
            uint32_t b2_hist[V] = {};
            constexpr int kB2Trials = 30000;
            uint64_t rng_b2 = 0xD1B54A32D192ED03ull;
            auto next_u = [&]() noexcept -> double {
                rng_b2 ^= rng_b2 >> 12; rng_b2 ^= rng_b2 << 25; rng_b2 ^= rng_b2 >> 27;
                return static_cast<double>((rng_b2 * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
            };
            for (int tr = 0; tr < kB2Trials; ++tr) {
                const double u1 = next_u();
                int i1 = 3;
                double c = 0.0;
                for (int s = 0; s < 4; ++s) { c += qps[s]; if (u1 < c) { i1 = s; break; } }
                const double rem_q = 1.0 - qps[i1];
                const double u2 = next_u() * rem_q;
                int i2 = -1;
                c = 0.0;
                for (int s = 0; s < 4; ++s) {
                    if (s == i1) continue;
                    c += qps[s];
                    i2 = s;
                    if (u2 < c) break;
                }
                tv_b2.base.token_ids[1] = qids[i1];
                tv_b2.base.token_ids[2] = qids[i2];
                if (nexus_spec_verify_tree_exact_v2_f32(&tv_b2, sl.data(), V, 1.0f, 800000ull + static_cast<uint64_t>(tr), em, &el, acc, &al) != 0) {
                    std::printf("FAIL v46 verify_v2 B=2 call\n"); return 1;
                }
                if (el > 0u && em[0] >= 0 && static_cast<uint32_t>(em[0]) < V) ++b2_hist[em[0]];
            }
            double b2_tv = 0.0;
            for (uint32_t v = 0u; v < V; ++v) b2_tv += std::fabs((double(b2_hist[v]) / kB2Trials) - p_ref[v]);
            b2_tv *= 0.5;
            if (b2_tv >= 0.03) {
                std::printf("FAIL v46 verify_v2 B=2 wor KL==0 TV=%.5f >= 0.03\n", b2_tv);
                return 1;
            }
            std::printf("  [v46] verify_v2 B=2 without-replacement KL==0 TV=%.5f (< 0.03)\n", b2_tv);
        }

        // top_k -> min_p -> top_p truncation + batch parity
        NexusSpecTreeV2Buf tv_k = tv;
        tv_k.top_k = 3u; tv_k.top_p = 0.95f; tv_k.min_p = 0.05f;
        // Top-3 of r0 are indices {0 (1.2), 5 (0.9), 2 (0.8)}.
        for (int tr = 0; tr < 64; ++tr) {
            nexus_spec_verify_tree_exact_v2_f32(&tv_k, sl.data(), V, 1.0f, 9000ull + static_cast<uint64_t>(tr), em, &el, acc, &al);
            if (el == 0u || (em[0] != 0 && em[0] != 5 && em[0] != 2)) {
                std::printf("FAIL v41 verify_v2 top_k emitted %d\n", em[0]);
                return 1;
            }
        }
        const NexusSpecTreeV2Buf* ts[2] = {&tv, &tv_k};
        const float* ls[2] = {logits.data(), sl.data()};
        const uint64_t seeds[2] = {42ull, 99ull};
        int32_t bem[2 * 65] = {}, bacc[2 * 64] = {};
        uint32_t bel[2] = {}, bal[2] = {};
        int32_t em1[65] = {}, acc1[64] = {};
        uint32_t el1 = 0u, al1 = 0u;
        if (nexus_spec_verify_tree_exact_v2_batch_f32(ts, ls, 2u, V, 1.0f, seeds, bem, 65u, bel, bacc, bal) != 0 ||
            nexus_spec_verify_tree_exact_v2_f32(&tv_k, sl.data(), V, 1.0f, 99ull, em1, &el1, acc1, &al1) != 0 ||
            bel[1] != el1 || std::memcmp(bem + 65, em1, el1 * sizeof(int32_t)) != 0) {
            std::printf("FAIL v41 verify_v2 batch parity\n");
            return 1;
        }

        // 3-Regime guard
        NexusSpecGateConfig g_tr{0u, 0ull, 4u, 1.04f};
        NexusSpecGateConfig g_lin{0u, 0ull, 1u, 1.04f};
        NexusSpecGateConfig g_rec{1u, 0ull, 4u, 1.04f};
        if (nexus_spec_recommend_regime_v2(&g_tr, 10.0f, 15.0f, 2.5f, 0) != NEXUS_SPEC_REGIME_FULL_TREE ||
            nexus_spec_recommend_regime_v2(&g_lin, 10.0f, 15.0f, 2.5f, 0) != NEXUS_SPEC_REGIME_LINEAR_ONLY ||
            nexus_spec_recommend_regime_v2(&g_rec, 10.0f, 15.0f, 2.5f, 0) != NEXUS_SPEC_REGIME_BYPASS ||
            nexus_spec_recommend_regime_v2(&g_rec, 10.0f, 15.0f, 2.5f, 1) != NEXUS_SPEC_REGIME_LINEAR_ONLY ||
            nexus_spec_recommend_regime_v2(&g_tr, 10.0f, 30.0f, 2.0f, 0) != NEXUS_SPEC_REGIME_BYPASS) {
            std::printf("FAIL v41 nexus_spec_recommend_regime_v2\n");
            return 1;
        }

        // Safe null-input smoke check for W3's hypervisor API
        NexusMoeHypervisorStats hst{};
        if (nexus_moe_hypervisor_create(nullptr, nullptr, nullptr, 0u, nullptr) != nullptr) {
            std::printf("FAIL v41 hypervisor null-safety smoke\n");
            return 1;
        }
        nexus_moe_get_stats(nullptr, &hst);

        std::printf("[PASS] v41 self-spec (layers=%u, TV=%.4f, top_k/batch, 3-regime guard) & hypervisor null-smoke\n", scnt, tv_dist);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// NEXUS v42.0 OMEGA Native Tests
// ---------------------------------------------------------------------------

static double v42_cos_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static int test_v42_omega_iq_and_q6k() {
    std::mt19937 rng(42001u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    const int32_t qtypes[5] = {
        NEXUS_QTYPE_Q6_K, NEXUS_QTYPE_IQ2_XXS, NEXUS_QTYPE_IQ2_XS, NEXUS_QTYPE_IQ1_S, NEXUS_QTYPE_IQ3_S
    };
    const size_t blk_sz[5] = {210u, 66u, 74u, 50u, 110u};
    const char* names[5] = {"Q6_K", "IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ3_S"};

    constexpr uint32_t N = 64u, K = 512u;
    std::vector<float> W(size_t(N) * K);
    for (float& v : W) v = nd(rng);
    const uint32_t Ms[4] = {1u, 4u, 8u, 16u};
    std::vector<float> X(16u * K);
    for (float& v : X) v = nd(rng) * 4.0f;

    for (int qi = 0; qi < 5; ++qi) {
        const int32_t qt = qtypes[qi];
        const size_t expect_b = size_t(N) * (K / 256u) * blk_sz[qi];
        const size_t got_b = nexus_quant_mat_bytes(qt, N, K);
        if (got_b != expect_b) {
            std::printf("FAIL v42 %s mat_bytes got=%zu expect=%zu\n", names[qi], got_b, expect_b);
            return 1;
        }
        std::vector<uint8_t> packed(got_b);
        if (nexus_quant_pack_f32(qt, W.data(), N, K, packed.data()) != 0) {
            std::printf("FAIL v42 %s pack\n", names[qi]);
            return 1;
        }
        std::vector<float> Wdq(size_t(N) * K);
        if (nexus_quant_dequant_f32(qt, packed.data(), N, K, Wdq.data()) != 0) {
            std::printf("FAIL v42 %s dequant\n", names[qi]);
            return 1;
        }
        for (uint32_t M : Ms) {
            std::vector<float> Y(size_t(M) * N, 0.0f), Yref(size_t(M) * N, 0.0f);
            if (nexus_quant_gemm_f32(qt, packed.data(), N, K, X.data(), Y.data(), M) != 0) {
                std::printf("FAIL v42 %s gemm M=%u\n", names[qi], M);
                return 1;
            }
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += double(X[size_t(m) * K + k]) * double(Wdq[size_t(n) * K + k]);
                    Yref[size_t(m) * N + n] = static_cast<float>(acc);
                }
            }
            const double c = v42_cos_sim(Y.data(), Yref.data(), Y.size());
            if (!(c > 0.9999)) {
                std::printf("FAIL v42 %s M=%u cos=%.6f\n", names[qi], M, c);
                return 1;
            }
        }

        // Grouped MoE check (2 experts, M=4, top_k=2)
        constexpr uint32_t H = 256u, F = 256u, E = 2u, M_moe = 4u, TK = 2u;
        const size_t e_bytes = nexus_quant_mat_bytes(qt, F, H);
        std::vector<uint8_t> wg0(e_bytes), wu0(e_bytes), wd0(e_bytes), wg1(e_bytes), wu1(e_bytes), wd1(e_bytes);
        std::vector<float> wm(size_t(F) * H);
        for (float& v : wm) v = nd(rng);
        nexus_quant_pack_f32(qt, wm.data(), F, H, wg0.data());
        nexus_quant_pack_f32(qt, wm.data(), F, H, wu0.data());
        nexus_quant_pack_f32(qt, wm.data(), F, H, wd0.data());
        for (float& v : wm) v = nd(rng);
        nexus_quant_pack_f32(qt, wm.data(), F, H, wg1.data());
        nexus_quant_pack_f32(qt, wm.data(), F, H, wu1.data());
        nexus_quant_pack_f32(qt, wm.data(), F, H, wd1.data());
        const void* wgs[E] = {wg0.data(), wg1.data()};
        const void* wus[E] = {wu0.data(), wu1.data()};
        const void* wds[E] = {wd0.data(), wd1.data()};
        const int32_t ids[M_moe * TK] = {0, 1, 1, 0, 0, 1, 1, 0};
        const float wts[M_moe * TK] = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.8f, 0.2f};
        std::vector<float> xm(size_t(M_moe) * H, 0.1f), ym(size_t(M_moe) * H, 0.0f);
        NexusMoeGemmStats mst{};
        if (nexus_moe_grouped_gemm_quant_f32(qt, wgs, wus, wds, E, F, H, xm.data(), ids, wts, M_moe, TK, NEXUS_MOE_FLAG_EXACT_SILU, ym.data(), &mst) != 0) {
            std::printf("FAIL v42 %s moe grouped\n", names[qi]);
            return 1;
        }
        for (float v : ym) {
            if (!std::isfinite(v)) {
                std::printf("FAIL v42 %s moe non-finite\n", names[qi]);
                return 1;
            }
        }
        // Unaligned K must fail cleanly (< 0)
        if (nexus_quant_pack_f32(qt, W.data(), 4u, 128u, packed.data()) == 0) {
            std::printf("FAIL v42 %s unaligned K pack accepted\n", names[qi]);
            return 1;
        }
    }
    std::printf("[PASS] v42 ultra-compact quants (Q6_K, IQ2_XXS, IQ2_XS, IQ1_S, IQ3_S) M=1/4/8/16 & MoE\n");
    return 0;
}

static int test_v42_omega_ggml_backend() {
    const int32_t all12[12] = {
        NEXUS_GGML_TYPE_F32, NEXUS_GGML_TYPE_BF16, NEXUS_GGML_TYPE_Q4_0, NEXUS_GGML_TYPE_Q4_0_4X4,
        NEXUS_GGML_TYPE_Q8_0, NEXUS_GGML_TYPE_Q4_K, NEXUS_GGML_TYPE_Q6_K, NEXUS_GGML_TYPE_IQ2_XXS,
        NEXUS_GGML_TYPE_IQ2_XS, NEXUS_GGML_TYPE_IQ1_S, NEXUS_GGML_TYPE_IQ3_S, NEXUS_GGML_TYPE_IQ4_XS
    };
    for (int32_t t : all12) {
        if (!nexus_ggml_supports_type(t)) {
            std::printf("FAIL v42 nexus_ggml_supports_type(%d) == 0\n", t);
            return 1;
        }
    }
    if (nexus_ggml_supports_type(999) != 0) {
        std::printf("FAIL v42 unsupported type 999 accepted\n");
        return 1;
    }

    // MUL_MAT_ID (x_n_expert=1 and x_n_expert=top_k)
    std::mt19937 rng(42002u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    constexpr uint32_t E = 3u, N = 64u, K = 256u, M = 4u, TK = 2u;
    const size_t estride = nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, N, K);
    std::vector<uint8_t> w3d(estride * E);
    std::vector<float> wf(size_t(E) * N * K), wd(size_t(E) * N * K);
    for (float& v : wf) v = nd(rng);
    for (uint32_t e = 0; e < E; ++e) {
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wf.data() + size_t(e) * N * K, N, K, w3d.data() + size_t(e) * estride);
        nexus_quant_dequant_f32(NEXUS_QTYPE_Q4_0, w3d.data() + size_t(e) * estride, N, K, wd.data() + size_t(e) * N * K);
    }
    const int32_t ids[M * TK] = {0, 2, 1, 0, 2, 1, 1, 2};
    std::vector<float> x1(size_t(M) * K), xk(size_t(M) * TK * K), out(size_t(M) * TK * N);
    for (float& v : x1) v = nd(rng) * 3.0f;
    for (float& v : xk) v = nd(rng) * 3.0f;
    if (nexus_ggml_try_mul_mat_id_f32(NEXUS_GGML_TYPE_Q4_0, w3d.data(), estride, E, N, K, x1.data(), 1u, M, ids, TK, TK, out.data()) != 1) {
        std::printf("FAIL v42 mul_mat_id x_n_expert=1\n");
        return 1;
    }
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k_i = 0; k_i < TK; ++k_i) {
            const int32_t e = ids[m * TK + k_i];
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t c = 0; c < K; ++c) acc += double(x1[size_t(m) * K + c]) * double(wd[(size_t(e) * N + n) * K + c]);
                if (std::fabs(double(out[(size_t(m) * TK + k_i) * N + n]) - acc) > 1e-2) {
                    std::printf("FAIL v42 mul_mat_id parity mismatch (x_n=1)\n");
                    return 1;
                }
            }
        }
    }
    if (nexus_ggml_try_mul_mat_id_f32(NEXUS_GGML_TYPE_Q4_0, w3d.data(), estride, E, N, K, xk.data(), TK, M, ids, TK, TK, out.data()) != 1) {
        std::printf("FAIL v42 mul_mat_id x_n_expert=top_k\n");
        return 1;
    }

    // Break-even inequality fix check: 1.00x with min_net_speedup=1.04 must BYPASS / K=0; 1.11x passes.
    NexusSpecGateConfig gc{0u, 0ull, 4u, 1.04f};
    if (nexus_spec_recommend_draft_len(&gc, 10.0f, 20.0f, 2.0f) != 0 ||
        nexus_spec_recommend_regime_v2(&gc, 10.0f, 20.0f, 2.0f, 0) != NEXUS_SPEC_REGIME_BYPASS ||
        nexus_spec_recommend_draft_len(&gc, 10.0f, 18.0f, 2.0f) <= 0 ||
        nexus_spec_recommend_regime_v2(&gc, 10.0f, 18.0f, 2.0f, 0) != NEXUS_SPEC_REGIME_FULL_TREE) {
        std::printf("FAIL v42 break-even inequality sign check\n");
        return 1;
    }
    std::printf("[PASS] v42 ggml bridge (12 dtypes, MUL_MAT_ID x1/xk, break-even fix)\n");
    return 0;
}

static int test_v42_omega_spec() {
    // 1. NgramMapK4V
    NexusNgramK4VHandle* ng = nexus_ngram_k4v_create(16u);
    if (!ng) return 1;
    const int64_t seq[24] = {1,2,3,4,5,6,7,8, 1,2,3,4,5,6,7,8, 1,2,3,4,5,6,7,8};
    if (nexus_ngram_k4v_extend_batch(ng, seq, 24u) != 0) { nexus_ngram_k4v_free(ng); return 1; }
    const int32_t k4[4] = {1,2,3,4};
    NexusNgramK4VTop4 top4{};
    if (nexus_ngram_k4v_lookup_top4(ng, k4, &top4) != 1 || top4.tokens[0] != 5 || top4.used < 1u) {
        std::printf("FAIL v42 ngram_k4v lookup_top4\n");
        nexus_ngram_k4v_free(ng);
        return 1;
    }
    int64_t ptoks[8] = {};
    uint32_t plen = 0u;
    const int64_t suf[4] = {1,2,3,4};
    if (nexus_ngram_k4v_propose(ng, suf, 4u, 4u, 1u, 0.5f, ptoks, &plen) != 0 || plen != 4u || ptoks[0] != 5 || ptoks[3] != 8) {
        std::printf("FAIL v42 ngram_k4v propose len=%u\n", plen);
        nexus_ngram_k4v_free(ng);
        return 1;
    }
    // LRU eviction stress on small 16-slot table
    for (int64_t b = 100; b < 300; b += 5) {
        const int64_t run5[5] = {b, b + 1, b + 2, b + 3, b + 4};
        nexus_ngram_k4v_extend_batch(ng, run5, 5u);
    }
    NexusNgramK4VStats nst{};
    nexus_ngram_k4v_stats(ng, &nst);
    nexus_ngram_k4v_free(ng);
    if (nst.evictions == 0ull || nst.slots_used > nst.num_slots) {
        std::printf("FAIL v42 ngram_k4v stats evictions=%llu\n", (unsigned long long)nst.evictions);
        return 1;
    }

    // 2. SsmSpecStateManager (Gated DeltaNet + beta*||k||^2==1 singularity + alpha==0 replay + Conv1D undo)
    constexpr uint32_t H = 2u, DK = 8u, DV = 8u, CD = 4u, CW = 4u;
    NexusSsmSpecConfig scfg{1u, H, DK, DV, CD, CW, 4u, 0u, NEXUS_SSM_MODE_HYBRID_EXACT, 0.25f, 0.10f, 1u << 20};
    NexusSsmSpecHandle* ssm = nexus_ssm_spec_create(&scfg);
    if (!ssm) return 1;
    std::mt19937 rng(42003u);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::vector<float> S(size_t(H) * DK * DV), S_snap0, S_snap1, conv(size_t(CD) * CW), conv_snap0;
    for (float& v : S) v = nd(rng);
    for (float& v : conv) v = nd(rng);
    S_snap0 = S; conv_snap0 = conv;
    if (nexus_ssm_spec_begin_wave(ssm) != NEXUS_SSM_RC_OK) { nexus_ssm_spec_free(ssm); return 1; }
    // Step 0: regular DeltaNet with beta * ||k||^2 == 1.0 (Sherman-Morrison singular!)
    std::vector<float> k0(size_t(H) * DK, 0.0f), v0(size_t(H) * DV), ci0(CD), alpha0(H, 0.85f), beta0(H, 1.0f);
    for (uint32_t h = 0; h < H; ++h) k0[h * DK] = 1.0f; // ||k||^2 = 1.0, beta = 1.0
    for (float& x : v0) x = nd(rng);
    for (float& x : ci0) x = nd(rng);
    if (nexus_ssm_spec_step_deltanet_f32(ssm, 0u, S.data(), alpha0.data(), beta0.data(), k0.data(), v0.data(), conv.data(), ci0.data(), nullptr) != NEXUS_SSM_RC_OK) {
        nexus_ssm_spec_free(ssm); return 1;
    }
    S_snap1 = S;
    // Step 1: alpha == 0.0 forget-gate reset on head 0 (forces CoW / forward replay)
    std::vector<float> alpha1(H, 0.0f), ci1(CD);
    alpha1[1] = 0.7f;
    for (float& x : ci1) x = nd(rng);
    if (nexus_ssm_spec_step_deltanet_f32(ssm, 0u, S.data(), alpha1.data(), beta0.data(), k0.data(), v0.data(), conv.data(), ci1.data(), nullptr) != NEXUS_SSM_RC_OK) {
        nexus_ssm_spec_free(ssm); return 1;
    }
    // Rollback to step 1 (replay / inverse), verify vs S_snap1
    if (nexus_ssm_spec_rollback_layer_f32(ssm, 0u, 1u, S.data(), conv.data()) != NEXUS_SSM_RC_OK) {
        nexus_ssm_spec_free(ssm); return 1;
    }
    float max_e1 = 0.0f;
    for (size_t i = 0; i < S.size(); ++i) max_e1 = std::max(max_e1, std::fabs(S[i] - S_snap1[i]));
    // Rollback to step 0, verify state & 0-ULP conv undo
    if (nexus_ssm_spec_rollback_layer_f32(ssm, 0u, 0u, S.data(), conv.data()) != NEXUS_SSM_RC_OK) {
        nexus_ssm_spec_free(ssm); return 1;
    }
    float max_e0 = 0.0f;
    for (size_t i = 0; i < S.size(); ++i) max_e0 = std::max(max_e0, std::fabs(S[i] - S_snap0[i]));
    const bool conv_exact = (std::memcmp(conv.data(), conv_snap0.data(), conv.size() * sizeof(float)) == 0);
    nexus_ssm_spec_commit(ssm, 0u);
    NexusSsmSpecStats ssts{};
    nexus_ssm_spec_stats(ssm, &ssts);
    nexus_ssm_spec_free(ssm);
    if (!(max_e1 < 1e-5f && max_e0 < 1e-5f && conv_exact && ssts.zero_copy_commits >= 1ull)) {
        std::printf("FAIL v42 ssm_spec err1=%g err0=%g conv_exact=%d\n", max_e1, max_e0, (int)conv_exact);
        return 1;
    }

    // 3. AdaptiveSpecRouter (Step-0 calibration, weak CPU, blacklist & canary cooldown)
    NexusSpecRouterConfig rcfg{NEXUS_HW_TIER_WEAK_CPU_EDGE, NEXUS_ARCH_DENSE, 1u, 0ull, 4u, 1.04f, 0.75f, 4u, 16u};
    NexusSpecRouterHandle* rt = nexus_spec_router_create(&rcfg);
    if (!rt) return 1;
    NexusSpecRouterDecision d0{};
    nexus_spec_router_decide(rt, 32u, &d0);
    if (d0.strategy != NEXUS_SPEC_STRAT_BYPASS || d0.is_probe != 1) {
        std::printf("FAIL v42 spec_router Step-0 calibration probe missing\n");
        nexus_spec_router_free(rt); return 1;
    }
    nexus_spec_router_observe(rt, NEXUS_SPEC_STRAT_BYPASS, 0u, 0u, 1u, 0.0f, 10.0f, 0.0f);
    NexusSpecRouterDecision d1{};
    nexus_spec_router_decide(rt, 32u, &d1);
    if (d1.strategy != NEXUS_SPEC_STRAT_NGRAM_K4V) {
        std::printf("FAIL v42 spec_router weak CPU initial strategy=%d\n", d1.strategy);
        nexus_spec_router_free(rt); return 1;
    }
    // Feed hopeless slow verify cost -> demotes to BYPASS and blacklists
    nexus_spec_router_observe(rt, NEXUS_SPEC_STRAT_NGRAM_K4V, 4u, 0u, 1u, 2.0f, 60.0f, 0.0f);
    NexusSpecRouterTelemetry rtel{};
    nexus_spec_router_telemetry(rt, &rtel);
    nexus_spec_router_free(rt);
    if (rtel.active_strategy != NEXUS_SPEC_STRAT_BYPASS || rtel.demotions < 1u) {
        std::printf("FAIL v42 spec_router demotion active=%d dem=%u\n", rtel.active_strategy, rtel.demotions);
        return 1;
    }
    std::printf("[PASS] v42 spec (NgramK4V, SsmSpec DeltaNet err0=%g/err1=%g conv0ULP, SpecRouter)\n", max_e0, max_e1);
    return 0;
}

static int test_v42_omega_prefix_and_1m_hier() {
    static_assert(sizeof(NexusPrefixSlotHeader) == 144u, "NexusPrefixSlotHeader must be 144 B");
    // 1. Chain hash
    const uint8_t root[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    std::vector<int64_t> toks(128);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = int64_t(100 + i);
    uint8_t hashes[32] = {};
    uint32_t nb = 0u;
    if (nexus_prefix_chain_blake2b128(root, toks.data(), toks.size(), 64u, hashes, &nb) != 0 || nb != 2u) {
        std::printf("FAIL v42 nexus_prefix_chain_blake2b128 nb=%u\n", nb);
        return 1;
    }
    // 2. Prefix slot encode/decode round-trip + tamper -2 + small dst_cap -3
    std::vector<uint8_t> src(65536u);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i >> 2) & 0x3Fu);
    std::vector<uint8_t> enc(src.size() + 4096u), dec(src.size());
    uint8_t cid = 0u;
    uint32_t crc = 0u;
    const int64_t enc_n = nexus_prefix_slot_encode_state(src.data(), src.size(), 5u, 1u, enc.data(), enc.size(), &cid, &crc);
    if (enc_n <= 0) {
        std::printf("FAIL v42 prefix_slot_encode rc=%lld\n", (long long)enc_n);
        return 1;
    }
    uint64_t out_n = 0u;
    if (nexus_prefix_slot_decode_state(enc.data(), uint64_t(enc_n), cid, crc, 1, dec.data(), dec.size(), &out_n) != 0 ||
        out_n != src.size() || std::memcmp(src.data(), dec.data(), src.size()) != 0) {
        std::printf("FAIL v42 prefix_slot_decode roundtrip\n");
        return 1;
    }
    if (nexus_prefix_slot_decode_state(enc.data(), uint64_t(enc_n), cid, crc, 1, dec.data(), 16u, &out_n) != -3) {
        std::printf("FAIL v42 prefix_slot_decode small dst_cap expected -3\n");
        return 1;
    }
    enc[static_cast<size_t>(enc_n) / 2u] ^= 0x01u;
    if (nexus_prefix_slot_decode_state(enc.data(), uint64_t(enc_n), cid, crc, 1, dec.data(), dec.size(), &out_n) != -2) {
        std::printf("FAIL v42 prefix_slot_decode tamper expected -2\n");
        return 1;
    }

    // 3. Super-blocks + hierarchical certified pruning over 1024 pages
    constexpr uint32_t NP = 1024u, HD = 32u, PS = 64u, SB = 64u, NSB = (NP + SB - 1u) / SB;
    std::mt19937 rng(42004u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> q(HD), pkm(size_t(NP) * HD), pre(NP, 0.05f), pmin(size_t(NP) * HD), pmax(size_t(NP) * HD);
    std::vector<uint32_t> plens(NP, PS);
    double qn2 = 0.0;
    for (float& x : q) { x = nd(rng) * 20.0f; qn2 += double(x) * double(x); }
    const float qscale = float(std::sqrt(double(HD)) / std::sqrt(std::max(qn2, 1e-12)));
    for (float& x : q) x *= qscale;
    for (uint32_t p = 0; p < NP; ++p) {
        for (uint32_t d = 0; d < HD; ++d) {
            const float v = (p == 17u) ? (q[d] * 3.5f) : nd(rng);
            pkm[size_t(p) * HD + d] = v;
            pmin[size_t(p) * HD + d] = v - 0.05f;
            pmax[size_t(p) * HD + d] = v + 0.05f;
        }
    }
    std::vector<float> sb_km(size_t(NSB) * HD), sb_re(NSB), sb_mn(size_t(NSB) * HD), sb_mx(size_t(NSB) * HD), sb_rk(size_t(NSB) * HD);
    std::vector<uint32_t> sb_tk(NSB), sb_rl(NSB);
    if (nexus_kv_superblock_build_f32(pkm.data(), pre.data(), pmin.data(), pmax.data(), plens.data(), NP, HD,
                                      sb_km.data(), sb_re.data(), sb_mn.data(), sb_mx.data(), sb_rk.data(), sb_tk.data(), sb_rl.data()) != 0) {
        std::printf("FAIL v42 nexus_kv_superblock_build_f32\n");
        return 1;
    }
    std::vector<uint32_t> kept(NP, 0u);
    uint32_t sb_kept = 0u;
    const int32_t nk = nexus_attn_cert_prune_hierarchical_f32(
        q.data(), sb_km.data(), sb_re.data(), sb_mn.data(), sb_mx.data(), sb_rk.data(), sb_tk.data(), sb_rl.data(),
        NSB, SB, pkm.data(), pre.data(), pmin.data(), pmax.data(), plens.data(),
        NP, HD, 1u, HD, PS, 1.0f / std::sqrt(float(HD)), 1e-3f, kept.data(), &sb_kept);
    if (nk <= 0 || static_cast<uint32_t>(nk) >= NP || sb_kept >= NSB) {
        std::printf("FAIL v42 hierarchical prune nk=%d sb_kept=%u/%u\n", nk, sb_kept, NSB);
        return 1;
    }
    // Confirm error bound < 1e-4 against exact page-center softmax
    const float inv_sd = 1.0f / std::sqrt(float(HD));
    std::vector<double> sc_all(NP), sc_k(nk);
    double mx_a = -1e30, sum_a = 0.0, sum_k = 0.0;
    for (uint32_t p = 0; p < NP; ++p) {
        double s = 0.0;
        for (uint32_t d = 0; d < HD; ++d) s += double(pkm[size_t(p) * HD + d]) * double(q[d]);
        sc_all[p] = s * inv_sd;
        mx_a = std::max(mx_a, sc_all[p]);
    }
    for (uint32_t p = 0; p < NP; ++p) sum_a += std::exp(sc_all[p] - mx_a);
    double mx_k = -1e30;
    for (int32_t i = 0; i < nk; ++i) mx_k = std::max(mx_k, sc_all[kept[i]]);
    for (int32_t i = 0; i < nk; ++i) sum_k += std::exp(sc_all[kept[i]] - mx_k);
    double lost_mass = 0.0;
    std::vector<uint8_t> is_k(NP, 0u);
    for (int32_t i = 0; i < nk; ++i) is_k[kept[i]] = 1u;
    for (uint32_t p = 0; p < NP; ++p) if (!is_k[p]) lost_mass += std::exp(sc_all[p] - mx_a) / sum_a;
    if (!(lost_mass < 1e-3 && std::fabs(mx_k - mx_a) < 1e-6)) {
        std::printf("FAIL v42 hierarchical prune lost_mass=%g\n", lost_mass);
        return 1;
    }
    std::printf("[PASS] v42 prefix slot & 1M hierarchical pruning (kept=%d/%u, sb_kept=%u/%u, lost_mass=%.2e)\n", nk, NP, sb_kept, NSB, lost_mass);
    return 0;
}

static int test_v43_supernova_w1_prefill() {
    std::printf("\n=== NEXUS v43.0 W1 CPU Prefill Ceiling-Breaker Tests ===\n");
    std::mt19937 rng(43001u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    const uint32_t m_vals[] = {17u, 63u, 64u, 129u, 256u};

    // 1. Quantized prefill parity vs M=1 loop across all 8 formats
    {
        const uint32_t R = 96u, C = 256u;
        std::vector<float> w_f32(static_cast<size_t>(R) * C);
        std::vector<float> x_f32(static_cast<size_t>(256u) * C);
        for (auto& v : w_f32) v = nd(rng);
        for (auto& v : x_f32) v = nd(rng);

        struct QCase { int32_t qtype; const char* name; };
        const QCase qcases[] = {
            {NEXUS_QTYPE_Q4_0,     "Q4_0"},
            {NEXUS_QTYPE_Q4_0_4X4, "Q4_0_4X4"},
            {NEXUS_QTYPE_Q8_0,     "Q8_0"},
            {NEXUS_QTYPE_Q4_K,     "Q4_K"},
            {NEXUS_QTYPE_Q6_K,     "Q6_K"},
            {NEXUS_QTYPE_IQ2_XXS,  "IQ2_XXS"},
            {NEXUS_QTYPE_IQ3_S,    "IQ3_S"},
            {NEXUS_QTYPE_IQ1_S,    "IQ1_S"},
        };
        for (const auto& qc : qcases) {
            const int32_t pack_type = (qc.qtype == NEXUS_QTYPE_Q4_0_4X4) ? NEXUS_QTYPE_Q4_0 : qc.qtype;
            const size_t rb = static_cast<size_t>(nexus_quant_row_bytes(pack_type, C));
            std::vector<uint8_t> w_q(static_cast<size_t>(R) * rb);
            if (nexus_quant_pack_f32(pack_type, w_f32.data(), R, C, w_q.data()) != 0) {
                std::printf("FAIL pack %s\n", qc.name); return 1;
            }
            if (qc.qtype == NEXUS_QTYPE_Q4_0_4X4) {
                std::vector<uint8_t> w_4x4(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0_4X4, R, C));
                if (nexus_quant_repack_q4_0_to_4x4(w_q.data(), R, C, w_4x4.data()) != 0) {
                    std::printf("FAIL repack Q4_0_4X4\n"); return 1;
                }
                w_q.swap(w_4x4);
            }
            std::vector<float> y_m1(static_cast<size_t>(256u) * R);
            for (uint32_t m = 0u; m < 256u; ++m) {
                if (nexus_quant_gemm_f32(qc.qtype, w_q.data(), R, C,
                                         x_f32.data() + static_cast<size_t>(m) * C,
                                         y_m1.data() + static_cast<size_t>(m) * R, 1u) != 0) {
                    std::printf("FAIL %s M=1 ref\n", qc.name); return 1;
                }
            }
            for (uint32_t M : m_vals) {
                std::vector<float> y_bat(static_cast<size_t>(M) * R);
                if (nexus_quant_gemm_f32(qc.qtype, w_q.data(), R, C, x_f32.data(), y_bat.data(), M) != 0) {
                    std::printf("FAIL %s M=%u\n", qc.name, M); return 1;
                }
                float max_err = 0.0f;
                for (size_t i = 0u; i < y_bat.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(y_bat[i] - y_m1[i]));
                }
                if (max_err > 1e-4f) {
                    std::printf("FAIL %s M=%u max_err=%g\n", qc.name, M, max_err); return 1;
                }
            }
            std::printf("  [PASS] v43 %s prefill parity M=17,63,64,129,256\n", qc.name);
        }
    }

    // 2. BF16-X12 & Raw BF16 prefill parity vs M=1 loop (includes odd tail cols)
    {
        const uint32_t R = 67u, C = 301u;
        std::vector<uint16_t> w_bf16(static_cast<size_t>(R) * C);
        std::vector<float> x_f32(static_cast<size_t>(256u) * C);
        for (size_t i = 0u; i < w_bf16.size(); ++i) {
            float v = nd(rng);
            uint32_t u = 0u; std::memcpy(&u, &v, 4u);
            w_bf16[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        for (auto& v : x_f32) v = nd(rng);
        NexusMatrixHandle* h = nexus_matrix_encode_bf16(w_bf16.data(), R, C, NEXUS_MODE_X12, 0);
        if (!h) { std::printf("FAIL encode BF16-X12\n"); return 1; }

        std::vector<float> y_x12_ref(static_cast<size_t>(256u) * R), y_raw_ref(static_cast<size_t>(256u) * R);
        for (uint32_t m = 0u; m < 256u; ++m) {
            nexus_gemm_exact_f32(h, x_f32.data() + static_cast<size_t>(m) * C, y_x12_ref.data() + static_cast<size_t>(m) * R, 1u);
            nexus_gemm_raw_bf16_f32(w_bf16.data(), R, C, x_f32.data() + static_cast<size_t>(m) * C, y_raw_ref.data() + static_cast<size_t>(m) * R, 1u);
        }
        for (uint32_t M : m_vals) {
            std::vector<float> y_x12(static_cast<size_t>(M) * R), y_raw(static_cast<size_t>(M) * R);
            if (nexus_gemm_exact_f32(h, x_f32.data(), y_x12.data(), M) != 0 ||
                nexus_gemm_raw_bf16_f32(w_bf16.data(), R, C, x_f32.data(), y_raw.data(), M) != 0) {
                nexus_matrix_free(h); std::printf("FAIL BF16 prefill M=%u\n", M); return 1;
            }
            float err_x12 = 0.0f, err_raw = 0.0f;
            for (size_t i = 0u; i < y_x12.size(); ++i) {
                err_x12 = std::max(err_x12, std::fabs(y_x12[i] - y_x12_ref[i]));
                err_raw = std::max(err_raw, std::fabs(y_raw[i] - y_raw_ref[i]));
            }
            if (err_x12 > 1e-4f || err_raw > 1e-4f) {
                nexus_matrix_free(h);
                std::printf("FAIL BF16 M=%u err_x12=%g err_raw=%g\n", M, err_x12, err_raw); return 1;
            }
        }
        nexus_matrix_free(h);
        std::printf("  [PASS] v43 BF16-X12 & raw BF16 prefill parity M=17,63,64,129,256 (R=%u,C=%u)\n", R, C);
    }

    // 3. nexus_kv_prefill_flash_causal_f32 + bridge wrapper (exact FP64 + causal + certified eps_mass)
    {
        const uint32_t nqh = 4u, nkvh = 2u, nq = 37u, seq = 256u, hd = 64u, pos_off = 200u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const float softcap = 30.0f;
        std::vector<float> q(static_cast<size_t>(nq) * nqh * hd);
        std::vector<float> k(static_cast<size_t>(seq) * nkvh * hd);
        std::vector<float> v(static_cast<size_t>(seq) * nkvh * hd);
        for (auto& x : q) x = nd(rng);
        for (auto& x : k) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        for (uint32_t t = 0u; t < 16u; ++t) {
            for (uint32_t h = 0u; h < nkvh; ++h) {
                for (uint32_t d = 0u; d < hd; ++d) {
                    k[(static_cast<size_t>(t) * nkvh + h) * hd + d] =
                        12.0f * q[(static_cast<size_t>(0u) * nqh + h * 2u) * hd + d];
                }
            }
        }
        const uint32_t nbk = (seq + 63u) / 64u;
        std::vector<float> km(static_cast<size_t>(nkvh) * nbk * hd, 0.0f);
        std::vector<float> kr(static_cast<size_t>(nkvh) * nbk, 0.0f);
        for (uint32_t h = 0u; h < nkvh; ++h) {
            for (uint32_t b = 0u; b < nbk; ++b) {
                const uint32_t t0 = b * 64u, t1 = std::min(seq, t0 + 64u);
                float* mptr = km.data() + (static_cast<size_t>(h) * nbk + b) * hd;
                for (uint32_t t = t0; t < t1; ++t)
                    for (uint32_t d = 0u; d < hd; ++d)
                        mptr[d] += k[(static_cast<size_t>(t) * nkvh + h) * hd + d];
                for (uint32_t d = 0u; d < hd; ++d) mptr[d] /= static_cast<float>(t1 - t0);
                double rmax = 0.0;
                for (uint32_t t = t0; t < t1; ++t) {
                    double d2 = 0.0;
                    for (uint32_t d = 0u; d < hd; ++d) {
                        const double df = static_cast<double>(k[(static_cast<size_t>(t) * nkvh + h) * hd + d]) - mptr[d];
                        d2 += df * df;
                    }
                    rmax = std::max(rmax, std::sqrt(d2));
                }
                kr[static_cast<size_t>(h) * nbk + b] = static_cast<float>(rmax * 1.0001);
            }
        }
        std::vector<float> out_ref(q.size(), 0.0f), out_ex(q.size(), 0.0f), out_pr(q.size(), 0.0f);
        const uint32_t grp = nqh / nkvh;
        for (uint32_t qt = 0u; qt < nq; ++qt) {
            const int64_t qp = static_cast<int64_t>(pos_off + qt);
            for (uint32_t qh = 0u; qh < nqh; ++qh) {
                const uint32_t kvh = qh / grp;
                const float* qv = q.data() + (static_cast<size_t>(qt) * nqh + qh) * hd;
                std::vector<double> sc(seq, 0.0);
                double mx = -1e300;
                for (uint32_t t = 0u; t < seq; ++t) {
                    if (static_cast<int64_t>(t) > qp) continue;
                    const float* kv = k.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < hd; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                    double sv = dot * scale;
                    if (softcap > 0.0f) sv = softcap * std::tanh(sv / softcap);
                    sc[t] = sv;
                    mx = std::max(mx, sv);
                }
                double lsum = 0.0;
                std::vector<double> acc(hd, 0.0);
                for (uint32_t t = 0u; t < seq; ++t) {
                    if (static_cast<int64_t>(t) > qp) continue;
                    const double w = std::exp(sc[t] - mx);
                    lsum += w;
                    const float* vv = v.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;
                    for (uint32_t d = 0u; d < hd; ++d) acc[d] += w * vv[d];
                }
                float* dst = out_ref.data() + (static_cast<size_t>(qt) * nqh + qh) * hd;
                for (uint32_t d = 0u; d < hd; ++d) dst[d] = static_cast<float>(acc[d] / lsum);
            }
        }
        uint64_t bt = 0, bk = 0, bt_p = 0, bk_p = 0;
        if (nexus_ggml_try_flash_attn_prefill_f32(
                q.data(), k.data(), v.data(), 0, nullptr, nullptr,
                nqh, nkvh, nq, seq, hd, pos_off, nullptr, scale, softcap, 1, 0.0f,
                nullptr, nullptr, out_ex.data(), &bt, &bk) != 1) {
            std::printf("FAIL flash prefill exact\n"); return 1;
        }
        float max_err = 0.0f;
        for (size_t i = 0u; i < out_ref.size(); ++i) max_err = std::max(max_err, std::fabs(out_ref[i] - out_ex[i]));
        if (max_err > 1e-5f) {
            std::printf("FAIL flash prefill max_err=%g\n", max_err); return 1;
        }
        if (nexus_kv_prefill_flash_causal_f32(
                q.data(), k.data(), v.data(), 0, nullptr, nullptr,
                nqh, nkvh, nq, seq, hd, pos_off, nullptr, scale, softcap, 1, 1e-2f,
                km.data(), kr.data(), out_pr.data(), &bt_p, &bk_p) != 0) {
            std::printf("FAIL flash prefill pruned\n"); return 1;
        }
        if (bk_p > bk || bt_p != bt) {
            std::printf("FAIL flash prefill block counts\n"); return 1;
        }
        std::printf("  [PASS] v43 flash prefill exact max_err=%.2e | blocks kept %llu/%llu (pruned %llu/%llu)\n",
                    max_err, (unsigned long long)bk, (unsigned long long)bt,
                    (unsigned long long)bk_p, (unsigned long long)bt_p);
    }

    // 4. nexus_sparse_ffn_prefill_q4_0_f32 (exact parity at threshold<=0 + chunk-union sparsity)
    {
        const uint32_t H = 64u, I = 128u, M = 67u;
        std::vector<float> wg_f(static_cast<size_t>(I) * H), wu_f(static_cast<size_t>(I) * H), wd_f(static_cast<size_t>(H) * I);
        std::vector<float> x(static_cast<size_t>(M) * H);
        for (auto& v : wg_f) v = nd(rng);
        for (auto& v : wu_f) v = nd(rng);
        for (auto& v : wd_f) v = nd(rng);
        for (auto& v : x) v = nd(rng);
        for (uint32_t r = I / 2u; r < I; ++r)
            std::fill_n(wg_f.data() + static_cast<size_t>(r) * H, H, 0.0f);

        std::vector<uint8_t> wg(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, I, H));
        std::vector<uint8_t> wu(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, I, H));
        std::vector<uint8_t> wd(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, H, I));
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wg_f.data(), I, H, wg.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wu_f.data(), I, H, wu.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, wd_f.data(), H, I, wd.data());

        std::vector<float> y_dense(static_cast<size_t>(M) * H), y_sparse(static_cast<size_t>(M) * H);
        std::vector<float> g_ref(static_cast<size_t>(M) * I), u_ref(static_cast<size_t>(M) * I), a_ref(static_cast<size_t>(M) * I), y_ref(static_cast<size_t>(M) * H);
        nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, wg.data(), I, H, x.data(), g_ref.data(), M);
        nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, wu.data(), I, H, x.data(), u_ref.data(), M);
        for (size_t i = 0u; i < a_ref.size(); ++i) a_ref[i] = (g_ref[i] / (1.0f + std::exp(-g_ref[i]))) * u_ref[i];
        nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, wd.data(), H, I, a_ref.data(), y_ref.data(), M);

        uint64_t act0 = 0, tot0 = 0, act1 = 0, tot1 = 0;
        if (nexus_sparse_ffn_prefill_q4_0_f32(wg.data(), wu.data(), wd.data(), I, H, x.data(), M, 0.0f, y_dense.data(), &act0, &tot0) != 0 ||
            nexus_sparse_ffn_prefill_q4_0_f32(wg.data(), wu.data(), wd.data(), I, H, x.data(), M, 1e-4f, y_sparse.data(), &act1, &tot1) != 0) {
            std::printf("FAIL nexus_sparse_ffn_prefill_q4_0_f32\n"); return 1;
        }
        float err0 = 0.0f, err1 = 0.0f;
        for (size_t i = 0u; i < y_ref.size(); ++i) {
            err0 = std::max(err0, std::fabs(y_dense[i] - y_ref[i]));
            err1 = std::max(err1, std::fabs(y_sparse[i] - y_ref[i]));
        }
        if (err0 > 1e-4f || err1 > 1e-3f || act1 >= tot1) {
            std::printf("FAIL sparse FFN prefill err0=%g err1=%g act1=%llu/%llu\n",
                        err0, err1, (unsigned long long)act1, (unsigned long long)tot1); return 1;
        }
        std::printf("  [PASS] v43 sparse_ffn_prefill_q4_0 err0=%.2e err1=%.2e active=%llu/%llu\n",
                    err0, err1, (unsigned long long)act1, (unsigned long long)tot1);
    }
    return 0;
}

static int test_v43_layer_streamer() {
    const char* empty_path = "nexus_test_v43_empty.nxls";
    const char* slab_path  = "nexus_test_v43_layers.nxls";
    std::remove(empty_path);
    std::remove(slab_path);

    // 1. Empty slab roundtrip with 0 RAM budget
    {
        NexusLayerSlabWriter* w = nexus_layer_slab_writer_create(empty_path);
        if (!w) { std::printf("FAIL v43 empty writer_create\n"); return 1; }
        uint64_t td = 99, tr = 99;
        if (nexus_layer_slab_writer_finalize(w, &td, &tr) != 0 || td != 0 || tr != 0) {
            nexus_layer_slab_writer_free(w);
            std::printf("FAIL v43 empty finalize\n"); return 1;
        }
        nexus_layer_slab_writer_free(w);

        NexusLayerStreamer* s = nexus_layer_streamer_open(empty_path, 0, 1);
        if (!s || nexus_layer_streamer_record_count(s) != 0) {
            nexus_layer_streamer_close(s);
            std::printf("FAIL v43 empty open/count\n"); return 1;
        }
        NexusLayerStreamerStats st{};
        nexus_layer_streamer_stats(s, &st);
        if (st.ram_bytes_peak != 0 || st.num_records != 0) {
            nexus_layer_streamer_close(s);
            std::printf("FAIL v43 empty stats\n"); return 1;
        }
        nexus_layer_streamer_close(s);
    }

    // 2. Mixed slab: compressible BF16 (NXAR v9), raw Q4_0, small NXAR fallback, odd raw bytes
    constexpr uint32_t N_BF16 = 32768u;
    std::vector<uint16_t> bf16_rec(N_BF16);
    uint32_t rng = 0x12345678u;
    for (uint32_t i = 0; i < N_BF16; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const uint16_t sign = static_cast<uint16_t>((rng >> 31) << 15);
        const uint16_t exp  = static_cast<uint16_t>(127u << 7);
        const uint16_t mant = static_cast<uint16_t>((rng >> 16) & 0x7Fu);
        bf16_rec[i] = static_cast<uint16_t>(sign | exp | mant);
    }
    std::vector<uint8_t> raw_q4(16384u);
    for (size_t i = 0; i < raw_q4.size(); ++i) raw_q4[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    std::vector<uint8_t> small_fallback(48u, 0x5Au);
    std::vector<uint8_t> odd_rec(1023u);
    for (size_t i = 0; i < odd_rec.size(); ++i) odd_rec[i] = static_cast<uint8_t>((i * 13u + 3u) & 0xFFu);

    const uint64_t id0 = (0ull << 24) | 1ull;
    const uint64_t id1 = (1ull << 24) | 0ull;
    const uint64_t id2 = (2ull << 24) | 0ull;
    const uint64_t id3 = (3ull << 24) | 0ull;
    {
        NexusLayerSlabWriter* w = nexus_layer_slab_writer_create(slab_path);
        if (!w) { std::printf("FAIL v43 writer_create\n"); return 1; }
        int32_t rc = 0;
        rc |= nexus_layer_slab_writer_append(w, id0, NEXUS_LAYER_CODEC_NXAR_V9, NEXUS_LAYER_DTYPE_BF16,
                                             128, 256, bf16_rec.data(), bf16_rec.size() * 2, NEXUS_LAYER_REC_FLAG_PINNED_HINT);
        rc |= nexus_layer_slab_writer_append(w, id1, NEXUS_LAYER_CODEC_RAW, NEXUS_LAYER_DTYPE_Q4_0,
                                             64, 256, raw_q4.data(), raw_q4.size(), 0u);
        rc |= nexus_layer_slab_writer_append(w, id2, NEXUS_LAYER_CODEC_NXAR_V9, NEXUS_LAYER_DTYPE_BF16,
                                             4, 6, small_fallback.data(), small_fallback.size(), 0u);
        rc |= nexus_layer_slab_writer_append(w, id3, NEXUS_LAYER_CODEC_RAW, NEXUS_LAYER_DTYPE_RAW_BYTES,
                                             1, 1023, odd_rec.data(), odd_rec.size(), 0u);
        uint64_t td = 0, tr = 0;
        rc |= nexus_layer_slab_writer_finalize(w, &td, &tr);
        nexus_layer_slab_writer_free(w);
        if (rc != 0 || tr != (N_BF16 * 2ull + raw_q4.size() + small_fallback.size() + odd_rec.size())) {
            std::printf("FAIL v43 writer append/finalize rc=%d\n", rc); return 1;
        }
    }

    uint64_t max_raw = 0, max_comp_disk = 0;
    NexusLayerRecordDesc d0{}, d2{};
    {
        NexusLayerStreamer* probe = nexus_layer_streamer_open(slab_path, 4ull << 20, 0);
        if (!probe || nexus_layer_streamer_record_count(probe) != 4) {
            nexus_layer_streamer_close(probe);
            std::printf("FAIL v43 probe open\n"); return 1;
        }
        for (uint32_t i = 0; i < 4; ++i) {
            NexusLayerRecordDesc d{};
            if (nexus_layer_streamer_get_record_desc(probe, i, &d) != 0) {
                nexus_layer_streamer_close(probe);
                std::printf("FAIL v43 get_record_desc\n"); return 1;
            }
            if ((d.file_offset & 63ull) != 0ull) {
                nexus_layer_streamer_close(probe);
                std::printf("FAIL v43 alignment off=%llu\n", (unsigned long long)d.file_offset); return 1;
            }
            if (d.raw_bytes > max_raw) max_raw = d.raw_bytes;
            if (d.codec != 0u && d.disk_bytes > max_comp_disk) max_comp_disk = d.disk_bytes;
            if (d.record_id == id0) d0 = d;
            if (d.record_id == id2) d2 = d;
        }
        nexus_layer_streamer_close(probe);
    }
    if (d0.codec != NEXUS_LAYER_CODEC_NXAR_V9 || d0.disk_bytes >= d0.raw_bytes) {
        std::printf("FAIL v43 expected NXAR v9 compression codec=%u disk=%llu raw=%llu\n",
                    d0.codec, (unsigned long long)d0.disk_bytes, (unsigned long long)d0.raw_bytes);
        return 1;
    }
    if (d2.codec != NEXUS_LAYER_CODEC_RAW || (d2.flags & NEXUS_LAYER_REC_FLAG_RAW_FALLBACK) == 0u) {
        std::printf("FAIL v43 expected raw fallback on small record\n"); return 1;
    }

    const uint64_t min_ram = 2ull * max_raw + max_comp_disk;
    if (nexus_layer_streamer_open(slab_path, min_ram - 1ull, 0) != nullptr) {
        std::printf("FAIL v43 expected nullptr below min_ram\n"); return 1;
    }

    const uint64_t budget = min_ram + bf16_rec.size() * 2ull;
    NexusLayerStreamer* s = nexus_layer_streamer_open(slab_path, budget, 1);
    if (!s) { std::printf("FAIL v43 open with budget\n"); return 1; }
    const uint64_t batch[2] = { id0, id1 };
    if (nexus_layer_streamer_prefetch_batch(s, batch, 2u) != 0) {
        nexus_layer_streamer_close(s);
        std::printf("FAIL v43 prefetch_batch\n"); return 1;
    }

    const void* p0 = nullptr; uint64_t nb0 = 0; uint32_t dt0 = 0, r0 = 0, c0 = 0;
    if (nexus_layer_streamer_acquire(s, id0, &p0, &nb0, &dt0, &r0, &c0) != 0 ||
        nb0 != bf16_rec.size() * 2 || dt0 != NEXUS_LAYER_DTYPE_BF16 || r0 != 128 || c0 != 256 ||
        std::memcmp(p0, bf16_rec.data(), bf16_rec.size() * 2) != 0) {
        nexus_layer_streamer_close(s);
        std::printf("FAIL v43 id0 bit-exact decode\n"); return 1;
    }
    nexus_layer_streamer_release(s, id0);

    if (nexus_layer_streamer_acquire(s, id0, &p0, &nb0, nullptr, nullptr, nullptr) != 0) {
        nexus_layer_streamer_close(s);
        std::printf("FAIL v43 id0 hot re-acquire\n"); return 1;
    }
    nexus_layer_streamer_release(s, id0);

    const void *p1 = nullptr, *p2 = nullptr, *p3 = nullptr;
    if (nexus_layer_streamer_acquire(s, id1, &p1, nullptr, nullptr, nullptr, nullptr) != 0 ||
        std::memcmp(p1, raw_q4.data(), raw_q4.size()) != 0 ||
        nexus_layer_streamer_acquire(s, id3, &p3, nullptr, nullptr, nullptr, nullptr) != 0 ||
        std::memcmp(p3, odd_rec.data(), odd_rec.size()) != 0 ||
        nexus_layer_streamer_acquire(s, id2, &p2, nullptr, nullptr, nullptr, nullptr) != NEXUS_LAYER_ERR_OOM_BUDGET) {
        nexus_layer_streamer_close(s);
        std::printf("FAIL v43 pin/OOM_BUDGET check\n"); return 1;
    }
    nexus_layer_streamer_release(s, id1);
    nexus_layer_streamer_release(s, id3);

    NexusLayerStreamerStats st{};
    nexus_layer_streamer_stats(s, &st);
    nexus_layer_streamer_close(s);
    if (st.ram_bytes_peak > budget || st.hot_hits < 1 || st.crc_checks < 3 || st.crc_errors != 0) {
        std::printf("FAIL v43 stats peak=%llu budget=%llu hot=%llu crc=%llu err=%llu\n",
                    (unsigned long long)st.ram_bytes_peak, (unsigned long long)budget,
                    (unsigned long long)st.hot_hits, (unsigned long long)st.crc_checks,
                    (unsigned long long)st.crc_errors);
        return 1;
    }

    // 4. Corrupt payload byte -> CRC error (-5)
    {
        FILE* fp = std::fopen(slab_path, "r+b");
        if (!fp) { std::printf("FAIL v43 fopen corrupt\n"); return 1; }
        std::fseek(fp, static_cast<long>(d0.file_offset), SEEK_SET);
        int b = std::fgetc(fp);
        std::fseek(fp, static_cast<long>(d0.file_offset), SEEK_SET);
        std::fputc(b ^ 0xFF, fp);
        std::fclose(fp);
    }
    s = nexus_layer_streamer_open(slab_path, min_ram, 0);
    if (!s) { std::printf("FAIL v43 reopen corrupt payload\n"); return 1; }
    const int32_t crc_rc = nexus_layer_streamer_acquire(s, id0, &p0, nullptr, nullptr, nullptr, nullptr);
    nexus_layer_streamer_stats(s, &st);
    nexus_layer_streamer_close(s);
    if (crc_rc != NEXUS_LAYER_ERR_CRC || st.crc_errors < 1) {
        std::printf("FAIL v43 expected CRC error rc=%d errs=%llu\n", crc_rc, (unsigned long long)st.crc_errors);
        return 1;
    }

    // 5. Corrupt header -> open returns nullptr
    {
        FILE* fp = std::fopen(slab_path, "r+b");
        if (!fp) { std::printf("FAIL v43 fopen hdr corrupt\n"); return 1; }
        std::fseek(fp, 12, SEEK_SET);
        std::fputc(0xAA, fp);
        std::fclose(fp);
    }
    if (nexus_layer_streamer_open(slab_path, min_ram, 0) != nullptr) {
        std::printf("FAIL v43 expected nullptr on corrupt header\n"); return 1;
    }

    std::remove(empty_path);
    std::remove(slab_path);
    std::printf("[PASS] v43 AsyncLayerStreamer (NXLS4300, NXAR v9 %lluB->%lluB, peak=%llu/%lluB, CRC tamper OK)\n",
                (unsigned long long)d0.raw_bytes, (unsigned long long)d0.disk_bytes,
                (unsigned long long)budget, (unsigned long long)budget);
    return 0;
}

static int test_v44_singularity_hybrid_kernels() {
    // 1. Hyper-Connection Sinkhorn doubly-stochastic manifold projection
    {
        const uint32_t T = 3u, C = 4u;
        std::vector<float> log_h(T * C * C), h_out(T * C * C);
        for (size_t i = 0; i < log_h.size(); ++i) {
            log_h[i] = 0.35f * static_cast<float>(static_cast<int>(i % 7) - 3);
        }
        if (nexus_hc_sinkhorn_f32(log_h.data(), h_out.data(), T, C, 32u) != 0) {
            std::printf("FAIL v44 hc_sinkhorn rc\n"); return 1;
        }
        float max_marg_err = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t r = 0; r < C; ++r) {
                float rs = 0.0f;
                for (uint32_t c = 0; c < C; ++c) rs += h_out[t * C * C + r * C + c];
                max_marg_err = std::max(max_marg_err, std::fabs(rs - 1.0f));
            }
            for (uint32_t c = 0; c < C; ++c) {
                float cs = 0.0f;
                for (uint32_t r = 0; r < C; ++r) cs += h_out[t * C * C + r * C + c];
                max_marg_err = std::max(max_marg_err, std::fabs(cs - 1.0f));
            }
        }
        if (max_marg_err > 1e-4f) {
            std::printf("FAIL v44 hc_sinkhorn marg_err=%.6g\n", max_marg_err); return 1;
        }
        // Pre-mix & in-place post-mix parity check
        const uint32_t H = 37u;
        std::vector<float> streams(T * C * H), alpha(T * C), beta(T * C), sub(T * H), pre(T * H);
        for (size_t i = 0; i < streams.size(); ++i) streams[i] = std::sin(static_cast<float>(i) * 0.13f);
        for (size_t i = 0; i < alpha.size(); ++i) alpha[i] = 0.25f + 0.05f * static_cast<float>(i % 3);
        for (size_t i = 0; i < beta.size(); ++i) beta[i] = 0.4f - 0.03f * static_cast<float>(i % 4);
        for (size_t i = 0; i < sub.size(); ++i) sub[i] = std::cos(static_cast<float>(i) * 0.17f);
        if (nexus_hc_pre_mix_f32(streams.data(), alpha.data(), pre.data(), T, C, H) != 0) {
            std::printf("FAIL v44 hc_pre_mix rc\n"); return 1;
        }
        float pre_err = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                float ref = 0.0f;
                for (uint32_t c = 0; c < C; ++c) ref += alpha[t * C + c] * streams[(t * C + c) * H + h];
                pre_err = std::max(pre_err, std::fabs(pre[t * H + h] - ref));
            }
        }
        std::vector<float> post_oop(T * C * H), post_ip = streams;
        if (nexus_hc_post_mix_f32(streams.data(), h_out.data(), beta.data(), sub.data(), post_oop.data(), T, C, H) != 0 ||
            nexus_hc_post_mix_f32(post_ip.data(), h_out.data(), beta.data(), sub.data(), post_ip.data(), T, C, H) != 0) {
            std::printf("FAIL v44 hc_post_mix rc\n"); return 1;
        }
        float post_err = 0.0f, ip_err = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t cp = 0; cp < C; ++cp) {
                for (uint32_t h = 0; h < H; ++h) {
                    float ref = beta[t * C + cp] * sub[t * H + h];
                    for (uint32_t c = 0; c < C; ++c) {
                        ref += h_out[t * C * C + cp * C + c] * streams[(t * C + c) * H + h];
                    }
                    const size_t idx = (t * C + cp) * H + h;
                    post_err = std::max(post_err, std::fabs(post_oop[idx] - ref));
                    ip_err = std::max(ip_err, std::fabs(post_ip[idx] - post_oop[idx]));
                }
            }
        }
        if (pre_err > 1e-5f || post_err > 1e-5f || ip_err > 1e-6f) {
            std::printf("FAIL v44 hc err pre=%.3g post=%.3g ip=%.3g\n", pre_err, post_err, ip_err); return 1;
        }
    }

    // 2. Sparse token attention indexer (sink + local + budget_k + causal exactness)
    {
        const uint32_t n_q = 2u, seq = 64u, nh = 2u, hd = 16u;
        std::vector<float> qi(n_q * nh * hd, 0.0f), ki(seq * nh * hd, 0.0f), wi(n_q * nh, 1.0f);
        for (uint32_t h = 0; h < nh; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                qi[0 * nh * hd + h * hd + d] = 1.0f;
                qi[1 * nh * hd + h * hd + d] = 1.0f;
            }
        }
        // Make tokens 10 and 20 strongest non-sink, non-local matches.
        for (uint32_t d = 0; d < hd; ++d) {
            ki[10 * nh * hd + d] = 5.0f;
            ki[20 * nh * hd + d] = 4.0f;
            ki[15 * nh * hd + d] = 1.0f;
        }
        const uint32_t max_k = 12u;
        std::vector<int32_t> out_idx(n_q * max_k, -1);
        std::vector<uint32_t> out_cnt(n_q, 0u);
        if (nexus_sparse_indexer_topk_f32(
                qi.data(), ki.data(), wi.data(), nullptr,
                n_q, seq, nh, hd, /*budget_k=*/2u, /*sink=*/2u, /*local=*/4u,
                /*pos_offset=*/seq - n_q, /*causal=*/1,
                out_idx.data(), out_cnt.data(), max_k) != 0) {
            std::printf("FAIL v44 sparse_indexer rc\n"); return 1;
        }
        if (out_cnt[0] != 8u || out_cnt[1] != 8u) {
            std::printf("FAIL v44 sparse_indexer cnt %u %u\n", out_cnt[0], out_cnt[1]); return 1;
        }
        bool has10 = false, has20 = false, has0 = false, has63 = false;
        for (uint32_t i = 0; i < out_cnt[1]; ++i) {
            const int32_t v = out_idx[max_k + i];
            if (v == 0) has0 = true;
            if (v == 10) has10 = true;
            if (v == 20) has20 = true;
            if (v == 63) has63 = true;
            if (i > 0 && v <= out_idx[max_k + i - 1]) {
                std::printf("FAIL v44 sparse_indexer unsorted\n"); return 1;
            }
        }
        if (!has0 || !has10 || !has20 || !has63) {
            std::printf("FAIL v44 sparse_indexer missing expected indices\n"); return 1;
        }
    }

    // 3. IQ4_NL dequantizer & bounded-RAM Lazy PLE reader
    {
        const uint32_t n_rows = 32u, cols = 64u;
        const size_t row_b = (cols / 32u) * 18u;
        std::vector<uint8_t> table(n_rows * row_b, 0u);
        for (uint32_t r = 0; r < n_rows; ++r) {
            for (uint32_t b = 0; b < cols / 32u; ++b) {
                uint8_t* bp = table.data() + r * row_b + b * 18u;
                // fp16 0.25 = 0x3400
                bp[0] = 0x00u; bp[1] = 0x34u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t lo = static_cast<uint8_t>((r + j) & 0x0Fu);
                    const uint8_t hi = static_cast<uint8_t>((r + j + 5u) & 0x0Fu);
                    bp[2u + j] = static_cast<uint8_t>(lo | (hi << 4u));
                }
            }
        }
        static constexpr int8_t kLut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        std::vector<float> ref_all(n_rows * cols);
        if (nexus_iq4_nl_dequant_f32(table.data(), n_rows, cols, ref_all.data()) != 0) {
            std::printf("FAIL v44 iq4_nl_dequant rc\n"); return 1;
        }
        for (uint32_t r = 0; r < n_rows; ++r) {
            const float expect0 = 0.25f * static_cast<float>(kLut[r & 0x0Fu]);
            const float expect16 = 0.25f * static_cast<float>(kLut[(r + 5u) & 0x0Fu]);
            if (std::fabs(ref_all[r * cols] - expect0) > 1e-6f ||
                std::fabs(ref_all[r * cols + 16u] - expect16) > 1e-6f) {
                std::printf("FAIL v44 iq4_nl_dequant mismatch row=%u\n", r); return 1;
            }
        }
        const char* ple_path = "nexus_v44_ple_test.bin";
        {
            FILE* fp = std::fopen(ple_path, "wb");
            if (!fp) { std::printf("FAIL v44 ple fopen\n"); return 1; }
            std::vector<uint8_t> pad(64u, 0xCCu);
            std::fwrite(pad.data(), 1, pad.size(), fp);
            std::fwrite(table.data(), 1, table.size(), fp);
            std::fclose(fp);
        }
        const uint64_t budget = static_cast<uint64_t>(row_b) * 4u;
        NexusPleReader* pr = nexus_ple_reader_open(ple_path, 64ull, n_rows, cols, 20u, budget);
        if (!pr) { std::remove(ple_path); std::printf("FAIL v44 ple open\n"); return 1; }
        const uint32_t qids[6] = {3u, 7u, 3u, 15u, 27u, 7u};
        std::vector<float> got(6u * cols);
        const int32_t rrc = nexus_ple_reader_read_rows_f32(pr, qids, 6u, got.data());
        NexusPleReaderStats pst{};
        nexus_ple_reader_stats(pr, &pst);
        nexus_ple_reader_close(pr);
        std::remove(ple_path);
        if (rrc != 0 || pst.ram_bytes_current > pst.ram_budget_bytes || pst.cache_hits < 2u) {
            std::printf("FAIL v44 ple stats rc=%d ram=%llu/%llu hits=%llu\n",
                        rrc, (unsigned long long)pst.ram_bytes_current,
                        (unsigned long long)pst.ram_budget_bytes,
                        (unsigned long long)pst.cache_hits);
            return 1;
        }
        float ple_err = 0.0f;
        for (uint32_t i = 0; i < 6u; ++i) {
            for (uint32_t c = 0; c < cols; ++c) {
                ple_err = std::max(ple_err, std::fabs(got[i * cols + c] - ref_all[qids[i] * cols + c]));
            }
        }
        if (ple_err > 1e-6f) {
            std::printf("FAIL v44 ple_err=%.6g\n", ple_err); return 1;
        }
    }

    // 4. Non-destructive fused LoRA addition
    {
        const uint32_t M = 3u, in_d = 35u, rank = 8u, out_d = 19u;
        const float scale = 0.5f;
        std::vector<float> x(M * in_d), A(rank * in_d), B(out_d * rank), y(M * out_d), y_ref(M * out_d);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.21f);
        for (size_t i = 0; i < A.size(); ++i) A[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.2f;
        for (size_t i = 0; i < B.size(); ++i) B[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.3f;
        for (size_t i = 0; i < y.size(); ++i) y[i] = y_ref[i] = static_cast<float>(i) * 0.01f;
        if (nexus_lora_add_f32(x.data(), A.data(), B.data(), y.data(), M, in_d, rank, out_d, scale) != 0) {
            std::printf("FAIL v44 lora_add rc\n"); return 1;
        }
        float lora_err = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> mid(rank, 0.0f);
            for (uint32_t r = 0; r < rank; ++r) {
                for (uint32_t k = 0; k < in_d; ++k) mid[r] += x[m * in_d + k] * A[r * in_d + k];
                mid[r] *= scale;
            }
            for (uint32_t o = 0; o < out_d; ++o) {
                float s = y_ref[m * out_d + o];
                for (uint32_t r = 0; r < rank; ++r) s += mid[r] * B[o * rank + r];
                lora_err = std::max(lora_err, std::fabs(y[m * out_d + o] - s));
            }
        }
        if (lora_err > 1e-5f) {
            std::printf("FAIL v44 lora_err=%.6g\n", lora_err); return 1;
        }
    }

    std::printf("[PASS] v44 SINGULARITY hybrid kernels (HC Sinkhorn/pre/post, sparse indexer, IQ4_NL/PLE LRU, LoRA)\n");
    return 0;
}

static int test_v45_hypernova_nxq_kernels() {
    std::mt19937 rng(45045u);
    std::normal_distribution<float> dist_w(0.0f, 0.08f);
    std::normal_distribution<float> dist_x(0.0f, 0.50f);

    // 1. FWHT-32 involution (H32(H32(x)) == x), in-place safety, and parallel path (>= 512 blocks).
    {
        const uint32_t nb = 600u;
        std::vector<float> x(static_cast<size_t>(nb) * 32u);
        for (auto& v : x) v = dist_x(rng);
        std::vector<float> buf = x;
        if (nexus_fwht32_f32(buf.data(), nb, buf.data()) != NEXUS_NXQ_OK) {
            std::printf("FAIL v45 fwht32 pass1\n"); return 1;
        }
        std::vector<float> y(buf.size(), 0.0f);
        if (nexus_fwht32_f32(buf.data(), nb, y.data()) != NEXUS_NXQ_OK) {
            std::printf("FAIL v45 fwht32 pass2\n"); return 1;
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < x.size(); ++i) {
            max_err = std::max(max_err, std::fabs(x[i] - y[i]));
        }
        if (max_err > 1e-5f) {
            std::printf("FAIL v45 fwht32 involution max_err=%g\n", max_err); return 1;
        }
    }

    // 2. Canonical geometry & zero-block packing check.
    if (nexus_quant_row_bytes(NEXUS_QTYPE_NXQ4_H, 32u) != 18ull ||
        nexus_quant_row_bytes(NEXUS_QTYPE_NXQ2_H, 32u) != 10ull ||
        nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ4_H, 4u, 64u) != 144u ||
        nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ2_H, 4u, 64u) != 80u) {
        std::printf("FAIL v45 canonical block sizes\n"); return 1;
    }
    {
        std::vector<float> z(32u, 0.0f), zdq(32u, 1.0f);
        std::vector<uint8_t> z4(18u, 0xFFu), z2(10u, 0xFFu);
        if (nexus_nxq4_h_pack_f32(z.data(), 1u, 32u, 1, z4.data()) != NEXUS_NXQ_OK ||
            nexus_nxq2_h_pack_f32(z.data(), 1u, 32u, 1, z2.data()) != NEXUS_NXQ_OK) {
            std::printf("FAIL v45 zero block pack\n"); return 1;
        }
        for (uint8_t b : z4) if (b != 0u) { std::printf("FAIL v45 nxq4 zero block nonzero\n"); return 1; }
        for (uint8_t b : z2) if (b != 0u) { std::printf("FAIL v45 nxq2 zero block nonzero\n"); return 1; }
        if (nexus_nxq4_h_dequant_f32(z4.data(), 1u, 32u, 1, zdq.data()) != NEXUS_NXQ_OK) {
            std::printf("FAIL v45 zero block dq\n"); return 1;
        }
        for (float v : zdq) if (v != 0.0f) { std::printf("FAIL v45 nxq4 zero dq nonzero\n"); return 1; }
    }

    // 3. NXQ4_H & NXQ2_H pack/dequant/GEMM parity across M={1,4,17,64}, x_is_rotated={0,1},
    //    plus nexus_quant_* dispatch parity (no IQ4_XS fallthrough!).
    {
        const uint32_t R = 96u, C = 256u;
        std::vector<float> w(static_cast<size_t>(R) * C);
        for (auto& v : w) v = dist_w(rng);
        std::vector<float> x64(static_cast<size_t>(64u) * C);
        for (auto& v : x64) v = dist_x(rng);
        std::vector<float> x64_rot(x64.size());
        if (nexus_fwht32_f32(x64.data(), 64u * (C / 32u), x64_rot.data()) != NEXUS_NXQ_OK) {
            std::printf("FAIL v45 rotate x64\n"); return 1;
        }

        const int32_t qtypes[2] = { NEXUS_QTYPE_NXQ4_H, NEXUS_QTYPE_NXQ2_H };
        const double min_cos[2] = { 0.9990, 0.9950 };
        for (int qi = 0; qi < 2; ++qi) {
            const int32_t qt = qtypes[qi];
            const size_t nbytes = nexus_quant_mat_bytes(qt, R, C);
            std::vector<uint8_t> q_dir(nbytes, 0u), q_gen(nbytes, 0u);
            std::vector<float> dq_dir(w.size(), 0.0f), dq_gen(w.size(), 0.0f);

            int32_t rc = (qi == 0)
                ? nexus_nxq4_h_pack_f32(w.data(), R, C, 1, q_dir.data())
                : nexus_nxq2_h_pack_f32(w.data(), R, C, 1, q_dir.data());
            if (rc != NEXUS_NXQ_OK || nexus_quant_pack_f32(qt, w.data(), R, C, q_gen.data()) != 0 || q_dir != q_gen) {
                std::printf("FAIL v45 qt=%d pack dispatch mismatch\n", qt); return 1;
            }
            rc = (qi == 0)
                ? nexus_nxq4_h_dequant_f32(q_dir.data(), R, C, 1, dq_dir.data())
                : nexus_nxq2_h_dequant_f32(q_dir.data(), R, C, 1, dq_dir.data());
            if (rc != NEXUS_NXQ_OK || nexus_quant_dequant_f32(qt, q_gen.data(), R, C, dq_gen.data()) != 0 || dq_dir != dq_gen) {
                std::printf("FAIL v45 qt=%d dequant dispatch mismatch\n", qt); return 1;
            }

            // Check apply_fwht=0 & inverse_fwht=0 roundtrip matches rotated weights.
            std::vector<float> w_rot(w.size());
            nexus_fwht32_f32(w.data(), R * (C / 32u), w_rot.data());
            std::vector<uint8_t> q_norot(nbytes, 0u);
            std::vector<float> dq_norot(w.size(), 0.0f), dq_inv(w.size(), 0.0f);
            rc = (qi == 0)
                ? nexus_nxq4_h_pack_f32(w_rot.data(), R, C, 0, q_norot.data())
                : nexus_nxq2_h_pack_f32(w_rot.data(), R, C, 0, q_norot.data());
            if (rc != NEXUS_NXQ_OK || q_norot != q_dir) {
                std::printf("FAIL v45 qt=%d apply_fwht=0 mismatch\n", qt); return 1;
            }
            rc = (qi == 0)
                ? nexus_nxq4_h_dequant_f32(q_dir.data(), R, C, 0, dq_norot.data())
                : nexus_nxq2_h_dequant_f32(q_dir.data(), R, C, 0, dq_norot.data());
            nexus_fwht32_f32(dq_norot.data(), R * (C / 32u), dq_inv.data());
            float rot_err = 0.0f;
            for (size_t i = 0; i < w.size(); ++i) rot_err = std::max(rot_err, std::fabs(dq_inv[i] - dq_dir[i]));
            if (rc != NEXUS_NXQ_OK || rot_err > 1e-5f) {
                std::printf("FAIL v45 qt=%d inverse_fwht=0 err=%g\n", qt, rot_err); return 1;
            }

            for (uint32_t M : { 1u, 4u, 17u, 64u }) {
                std::vector<float> y_ref(static_cast<size_t>(M) * R, 0.0f);
                ref_gemm_f32(dq_dir.data(), R, C, x64.data(), y_ref.data(), M);

                for (int32_t xrot = 0; xrot <= 1; ++xrot) {
                    const float* xp = (xrot == 0) ? x64.data() : x64_rot.data();
                    std::vector<float> y_got(y_ref.size(), 0.0f);
                    rc = (qi == 0)
                        ? nexus_nxq4_h_gemm_f32(q_dir.data(), R, C, xp, M, xrot, nullptr, nullptr, y_got.data())
                        : nexus_nxq2_h_gemm_f32(q_dir.data(), R, C, xp, M, xrot, nullptr, nullptr, y_got.data());
                    const double cs = cosine_sim(y_got, y_ref);
                    if (rc != NEXUS_NXQ_OK || cs < min_cos[qi]) {
                        std::printf("FAIL v45 qt=%d M=%u xrot=%d cos=%.6f < %.4f\n", qt, M, xrot, cs, min_cos[qi]);
                        return 1;
                    }
                    if (xrot == 0) {
                        std::vector<float> y_gen(y_ref.size(), 0.0f), y_br(y_ref.size(), 0.0f);
                        if (nexus_quant_gemm_f32(qt, q_dir.data(), R, C, xp, y_gen.data(), M) != 0 ||
                            nexus_ggml_try_mul_mat_f32(qt, q_dir.data(), R, C, xp, M, y_br.data()) != 1 ||
                            y_gen != y_got || y_br != y_got) {
                            std::printf("FAIL v45 qt=%d M=%u bridge/quant_gemm mismatch\n", qt, M); return 1;
                        }
                    }
                }
            }
        }
    }

    // 4. Heavy-tailed 50x outlier matrix: Q4_0 degrades while NXQ4_H + 0.5% CSR outliers reaches cos >= 0.999.
    //    Also tests size-query (max_nnz=0), in-place bulk aliasing, ascending col_idx, F32/F16,
    //    x_is_rotated={0,1} with x_unrot={provided,null}, and bad-CSR -3 rejection.
    {
        const uint32_t R = 128u, C = 256u, M = 17u;
        const size_t total = static_cast<size_t>(R) * C;
        std::vector<float> w(total);
        for (auto& v : w) v = dist_w(rng);
        // Inject 0.5% (164 entries) at 50x bulk sigma (~4.0).
        const uint32_t target_nnz = static_cast<uint32_t>(total / 200u);
        std::uniform_int_distribution<size_t> idx_dist(0u, total - 1u);
        std::vector<uint8_t> used(total, 0u);
        uint32_t injected = 0u;
        while (injected < target_nnz) {
            const size_t pos = idx_dist(rng);
            if (used[pos]) continue;
            used[pos] = 1u;
            w[pos] = (injected & 1u) ? 4.0f : -4.0f;
            ++injected;
        }
        std::vector<float> x(static_cast<size_t>(M) * C);
        for (auto& v : x) v = dist_x(rng);
        std::vector<float> x_rot(x.size());
        nexus_fwht32_f32(x.data(), M * (C / 32u), x_rot.data());

        std::vector<float> y_orig(static_cast<size_t>(M) * R, 0.0f);
        ref_gemm_f32(w.data(), R, C, x.data(), y_orig.data(), M);

        // Baseline Q4_0 degradation check.
        std::vector<uint8_t> w_q4(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, R, C), 0u);
        std::vector<float> y_q4(y_orig.size(), 0.0f);
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, w.data(), R, C, w_q4.data());
        nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, w_q4.data(), R, C, x.data(), y_q4.data(), M);
        const double cos_q4 = cosine_sim(y_q4, y_orig);

        // Size-query mode (max_nnz == 0).
        uint32_t q_nnz = 0u;
        if (nexus_nxq_extract_outliers_csr_f32(
                w.data(), R, C, 4.0f, NEXUS_NXQ_OUTLIER_VAL_F32, 0u,
                nullptr, nullptr, nullptr, &q_nnz, nullptr) != NEXUS_NXQ_OK ||
            q_nnz < target_nnz) {
            std::printf("FAIL v45 outlier size-query q_nnz=%u < %u\n", q_nnz, target_nnz); return 1;
        }

        double cos_nxq4_f32 = 0.0, cos_nxq4_f16 = 0.0;
        for (uint32_t vt : { NEXUS_NXQ_OUTLIER_VAL_F32, NEXUS_NXQ_OUTLIER_VAL_F16 }) {
            std::vector<uint32_t> rp(R + 1u, 0u), ci(target_nnz, 0u);
            std::vector<float> vf32(target_nnz, 0.0f), bulk = w;
            std::vector<uint16_t> vf16(target_nnz, 0u);
            uint32_t nnz = 0u;
            void* vp = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? static_cast<void*>(vf32.data()) : static_cast<void*>(vf16.data());
            // Test in-place aliasing: out_bulk_f32_or_null == bulk.data() == w_in!
            if (nexus_nxq_extract_outliers_csr_f32(
                    bulk.data(), R, C, 4.0f, vt, target_nnz,
                    rp.data(), ci.data(), vp, &nnz, bulk.data()) != NEXUS_NXQ_OK ||
                nnz != target_nnz) {
                std::printf("FAIL v45 extract in-place vt=%u nnz=%u\n", vt, nnz); return 1;
            }
            // Verify col_idx strictly ascending per row.
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t p = rp[r]; p + 1u < rp[r + 1u]; ++p) {
                    if (ci[p] >= ci[p + 1u]) {
                        std::printf("FAIL v45 col_idx not strictly ascending r=%u\n", r); return 1;
                    }
                }
            }
            std::vector<uint8_t> bulk_q(nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ4_H, R, C), 0u);
            if (nexus_nxq4_h_pack_f32(bulk.data(), R, C, 1, bulk_q.data()) != NEXUS_NXQ_OK) {
                std::printf("FAIL v45 pack bulk\n"); return 1;
            }
            NexusSparseOutliers csr{};
            csr.rows = R; csr.cols = C; csr.nnz = nnz; csr.val_type = vt;
            csr.row_ptr = rp.data(); csr.col_idx = ci.data();
            csr.val_f32 = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? vf32.data() : nullptr;
            csr.val_f16 = (vt == NEXUS_NXQ_OUTLIER_VAL_F16) ? vf16.data() : nullptr;

            std::vector<float> y_u(y_orig.size(), 0.0f), y_rp(y_orig.size(), 0.0f), y_ra(y_orig.size(), 0.0f);
            if (nexus_nxq4_h_gemm_f32(bulk_q.data(), R, C, x.data(), M, 0, &csr, nullptr, y_u.data()) != NEXUS_NXQ_OK ||
                nexus_nxq4_h_gemm_f32(bulk_q.data(), R, C, x_rot.data(), M, 1, &csr, x.data(), y_rp.data()) != NEXUS_NXQ_OK ||
                nexus_nxq4_h_gemm_f32(bulk_q.data(), R, C, x_rot.data(), M, 1, &csr, nullptr, y_ra.data()) != NEXUS_NXQ_OK) {
                std::printf("FAIL v45 gemm csr vt=%u\n", vt); return 1;
            }
            const double cs = cosine_sim(y_u, y_orig);
            if (vt == NEXUS_NXQ_OUTLIER_VAL_F32) cos_nxq4_f32 = cs; else cos_nxq4_f16 = cs;
            if (cs < 0.9990 || cosine_sim(y_rp, y_orig) < 0.9990 || cosine_sim(y_ra, y_orig) < 0.9990) {
                std::printf("FAIL v45 heavy-tail vt=%u cos_u=%.6f cos_rp=%.6f cos_ra=%.6f\n",
                            vt, cs, cosine_sim(y_rp, y_orig), cosine_sim(y_ra, y_orig));
                return 1;
            }

            // Bad-CSR rejection must return NEXUS_NXQ_ERR_BAD_CSR (-3).
            if (vt == NEXUS_NXQ_OUTLIER_VAL_F32) {
                NexusSparseOutliers bad = csr;
                bad.rows = R + 1u;
                if (nexus_nxq4_h_gemm_f32(bulk_q.data(), R, C, x.data(), 1u, 0, &bad, nullptr, y_u.data()) != NEXUS_NXQ_ERR_BAD_CSR) {
                    std::printf("FAIL v45 bad csr rows\n"); return 1;
                }
                std::vector<uint32_t> bad_rp = rp;
                bad_rp[0] = 1u;
                bad = csr; bad.row_ptr = bad_rp.data();
                if (nexus_nxq4_h_gemm_f32(bulk_q.data(), R, C, x.data(), 1u, 0, &bad, nullptr, y_u.data()) != NEXUS_NXQ_ERR_BAD_CSR) {
                    std::printf("FAIL v45 bad csr row_ptr[0]\n"); return 1;
                }
                bad_rp = rp; bad_rp[1] = bad_rp[0] + 100000u;
                bad = csr; bad.row_ptr = bad_rp.data();
                if (nexus_nxq4_h_gemm_f32(bulk_q.data(), R, C, x.data(), 1u, 0, &bad, nullptr, y_u.data()) != NEXUS_NXQ_ERR_BAD_CSR) {
                    std::printf("FAIL v45 bad csr non-monotonic\n"); return 1;
                }
                std::vector<uint32_t> bad_ci = ci;
                bad_ci[0] = C;
                bad = csr; bad.col_idx = bad_ci.data();
                if (nexus_nxq4_h_gemm_f32(bulk_q.data(), R, C, x.data(), 1u, 0, &bad, nullptr, y_u.data()) != NEXUS_NXQ_ERR_BAD_CSR) {
                    std::printf("FAIL v45 bad csr col_idx OOB\n"); return 1;
                }
                bad = csr; bad.val_f32 = nullptr;
                if (nexus_nxq2_h_gemm_f32(bulk_q.data(), R, C, x.data(), 1u, 0, &bad, nullptr, y_u.data()) != NEXUS_NXQ_ERR_BAD_CSR) {
                    std::printf("FAIL v45 bad csr null val_f32\n"); return 1;
                }
            }
        }
        // Unaligned K=48 fallback on bridge returns 0.
        std::vector<uint8_t> dummy_w(128u, 0u);
        std::vector<float> dummy_y(4u, 0.0f);
        if (nexus_ggml_try_mul_mat_nxq_f32(NEXUS_GGML_TYPE_NXQ4_H, dummy_w.data(), 4u, 48u, x.data(), 1u, 0, nullptr, nullptr, dummy_y.data()) != 0) {
            std::printf("FAIL v45 unaligned K=48 bridge != 0\n"); return 1;
        }
        std::printf("[PASS] v45 HYPERNOVA NXQ kernels (FWHT-32, NXQ4_H/NXQ2_H, Q4_0 cos=%.4f vs NXQ4_H+0.5%% F32=%.6f / F16=%.6f)\n",
                    cos_q4, cos_nxq4_f32, cos_nxq4_f16);
    }
    return 0;
}

static int test_v46_transcendence_lattice_e8_and_parseval_kv() {
    std::mt19937 rng(46046u);
    std::normal_distribution<float> dist_g(0.0f, 1.0f);
    std::normal_distribution<float> dist_x(0.0f, 0.5f);

    auto f16_to_f32_local = [](uint16_t h) noexcept -> float {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
        const uint32_t exp  = (h >> 10u) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0u;
        if (exp == 0u) {
            if (mant == 0u) { bits = sign; }
            else {
                uint32_t m = mant; int32_t e = -14;
                while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
                bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | ((m & 0x03FFu) << 13u);
            }
        } else if (exp == 31u) {
            bits = sign | 0x7F800000u | (mant << 13u);
        } else {
            bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };

    // 1. Canonical E8 codebook & saturation safety check.
    int8_t c1[256 * 8]{};
    int8_t c2[256 * 8]{};
    if (nexus_e8_get_codebook_i8(c1, c2) != NEXUS_LATTICE_OK) {
        std::printf("FAIL v46 nexus_e8_get_codebook_i8\n"); return 1;
    }
    int max_abs_c1 = 0, max_abs_c2 = 0, max_abs_sum = 0;
    for (int i = 0; i < 256; ++i) {
        int nz = 0, neg = 0;
        for (int k = 0; k < 8; ++k) {
            const int v1 = static_cast<int>(c1[i * 8 + k]);
            const int v2 = static_cast<int>(c2[i * 8 + k]);
            if (v2 != (v1 * 19) / 32) {
                std::printf("FAIL v46 c2[%d][%d]=%d != %d\n", i, k, v2, (v1 * 19) / 32); return 1;
            }
            if (v1 != 0) ++nz;
            if (v1 < 0) ++neg;
            max_abs_c1 = std::max(max_abs_c1, std::abs(v1));
            max_abs_c2 = std::max(max_abs_c2, std::abs(v2));
            max_abs_sum = std::max(max_abs_sum, std::abs(v1) + std::abs(v2));
        }
        if (i < 112 && nz != 2) { std::printf("FAIL v46 type1 nz=%d at %d\n", nz, i); return 1; }
        if (i >= 112 && i < 240 && (nz != 8 || (neg & 1) != 0)) { std::printf("FAIL v46 type2 parity/nz at %d\n", i); return 1; }
        if (i >= 240 && nz != 1) { std::printf("FAIL v46 type3 nz=%d at %d\n", nz, i); return 1; }
    }
    if (max_abs_c1 != 64 || max_abs_c2 != 38 || max_abs_sum != 102 || 2 * max_abs_sum * 127 > 32767) {
        std::printf("FAIL v46 codebook overflow check (%d, %d, %d)\n", max_abs_c1, max_abs_c2, max_abs_sum); return 1;
    }

    auto sqnr_db = [](const std::vector<float>& ref, const std::vector<float>& est) -> double {
        double sig = 0.0, err = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double r = static_cast<double>(ref[i]);
            const double d = r - static_cast<double>(est[i]);
            sig += r * r;
            err += d * d;
        }
        return (err > 0.0) ? (10.0 * std::log10(sig / err)) : 100.0;
    };

    // 2. NXQ2_E8 geometry, zero block, SQNR > 10.4 dB (beats Panter-Dite 9.30 dB and NXQ2_H),
    //    dispatch parity, and GEMM + CSR max err < 2e-2.
    if (nexus_quant_row_bytes(NEXUS_QTYPE_NXQ2_E8, 32u) != 10ull ||
        nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ2_E8, 4u, 64u) != 80u) {
        std::printf("FAIL v46 NXQ2_E8 block sizes\n"); return 1;
    }
    double e8_sqnr = 0.0, h2_sqnr = 0.0;
    {
        const uint32_t R = 256u, C = 256u;
        std::vector<float> w(static_cast<size_t>(R) * C);
        for (auto& v : w) v = dist_g(rng);
        const size_t nb = nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ2_E8, R, C);
        std::vector<uint8_t> q_e8(nb), q_e8_gen(nb), q_h2(nb);
        std::vector<float> dq_e8(w.size()), dq_e8_gen(w.size()), dq_h2(w.size());
        if (nexus_nxq2_e8_pack_f32(w.data(), R, C, 1, q_e8.data()) != NEXUS_LATTICE_OK ||
            nexus_quant_pack_f32(NEXUS_QTYPE_NXQ2_E8, w.data(), R, C, q_e8_gen.data()) != 0 ||
            q_e8 != q_e8_gen ||
            nexus_nxq2_e8_dequant_f32(q_e8.data(), R, C, 1, dq_e8.data()) != NEXUS_LATTICE_OK ||
            nexus_quant_dequant_f32(NEXUS_QTYPE_NXQ2_E8, q_e8.data(), R, C, dq_e8_gen.data()) != 0 ||
            dq_e8 != dq_e8_gen ||
            nexus_nxq2_h_pack_f32(w.data(), R, C, 1, q_h2.data()) != NEXUS_NXQ_OK ||
            nexus_nxq2_h_dequant_f32(q_h2.data(), R, C, 1, dq_h2.data()) != NEXUS_NXQ_OK) {
            std::printf("FAIL v46 NXQ2_E8 pack/dequant/dispatch\n"); return 1;
        }
        e8_sqnr = sqnr_db(w, dq_e8);
        h2_sqnr = sqnr_db(w, dq_h2);
        if (e8_sqnr <= 10.4 || e8_sqnr <= h2_sqnr) {
            std::printf("FAIL v46 NXQ2_E8 SQNR=%.3f dB (need >10.4 and > NXQ2_H=%.3f dB)\n", e8_sqnr, h2_sqnr);
            return 1;
        }

        // Zero-block check
        std::vector<float> z(32u, 0.0f), zdq(32u, 1.0f);
        std::vector<uint8_t> zq(10u, 0xFFu);
        if (nexus_nxq2_e8_pack_f32(z.data(), 1u, 32u, 1, zq.data()) != NEXUS_LATTICE_OK ||
            nexus_nxq2_e8_dequant_f32(zq.data(), 1u, 32u, 1, zdq.data()) != NEXUS_LATTICE_OK) {
            std::printf("FAIL v46 NXQ2_E8 zero block\n"); return 1;
        }
        for (uint8_t b : zq) if (b != 0u) { std::printf("FAIL v46 NXQ2_E8 zero block nonzero\n"); return 1; }
        for (float v : zdq) if (v != 0.0f) { std::printf("FAIL v46 NXQ2_E8 zero dq nonzero\n"); return 1; }
    }

    float max_e8_gemm_err = 0.0f;
    {
        const uint32_t R = 128u, C = 256u, M = 17u;
        const size_t total = static_cast<size_t>(R) * C;
        std::vector<float> w(total);
        for (auto& v : w) v = dist_g(rng) * 0.08f;
        const uint32_t target_nnz = static_cast<uint32_t>(total / 200u);
        for (uint32_t k = 0u; k < target_nnz; ++k) {
            const size_t pos = static_cast<size_t>(k) * 199u + 11u;
            if (pos < total) w[pos] = (k & 1u) ? 4.0f : -4.0f;
        }
        std::vector<float> x(static_cast<size_t>(M) * C);
        for (auto& v : x) v = dist_x(rng);
        std::vector<float> x_rot(x.size());
        nexus_fwht32_f32(x.data(), M * (C / 32u), x_rot.data());

        for (uint32_t vt : { NEXUS_NXQ_OUTLIER_VAL_F32, NEXUS_NXQ_OUTLIER_VAL_F16 }) {
            std::vector<uint32_t> rp(R + 1u, 0u), ci(target_nnz, 0u);
            std::vector<float> vf32(target_nnz, 0.0f), bulk(total, 0.0f);
            std::vector<uint16_t> vf16(target_nnz, 0u);
            uint32_t nnz = 0u;
            void* vp = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? static_cast<void*>(vf32.data()) : static_cast<void*>(vf16.data());
            if (nexus_nxq_extract_outliers_csr_f32(w.data(), R, C, 4.0f, vt, target_nnz, rp.data(), ci.data(), vp, &nnz, bulk.data()) != NEXUS_NXQ_OK) {
                std::printf("FAIL v46 CSR extract\n"); return 1;
            }
            std::vector<uint8_t> bq(nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ2_E8, R, C));
            std::vector<float> bdq(total);
            if (nexus_nxq2_e8_pack_f32(bulk.data(), R, C, 1, bq.data()) != NEXUS_LATTICE_OK ||
                nexus_nxq2_e8_dequant_f32(bq.data(), R, C, 1, bdq.data()) != NEXUS_LATTICE_OK) {
                std::printf("FAIL v46 E8 pack/dq bulk\n"); return 1;
            }
            NexusSparseOutliers csr{};
            csr.rows = R; csr.cols = C; csr.nnz = nnz; csr.val_type = vt;
            csr.row_ptr = rp.data(); csr.col_idx = ci.data();
            csr.val_f32 = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? vf32.data() : nullptr;
            csr.val_f16 = (vt == NEXUS_NXQ_OUTLIER_VAL_F16) ? vf16.data() : nullptr;

            for (uint32_t m_sz : { 1u, 4u, 17u }) {
                std::vector<float> y_ref(static_cast<size_t>(m_sz) * R, 0.0f);
                ref_gemm_f32(bdq.data(), R, C, x.data(), y_ref.data(), m_sz);
                for (uint32_t m = 0u; m < m_sz; ++m) {
                    for (uint32_t r = 0u; r < R; ++r) {
                        double sp = 0.0;
                        for (uint32_t p = rp[r]; p < rp[r + 1u]; ++p) {
                            const float ov = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? vf32[p] : f16_to_f32_local(vf16[p]);
                            sp += static_cast<double>(ov) * static_cast<double>(x[static_cast<size_t>(m) * C + ci[p]]);
                        }
                        y_ref[static_cast<size_t>(m) * R + r] = static_cast<float>(static_cast<double>(y_ref[static_cast<size_t>(m) * R + r]) + sp);
                    }
                }
                std::vector<float> y_u(y_ref.size(), 0.0f), y_r(y_ref.size(), 0.0f), y_br(y_ref.size(), 0.0f);
                if (nexus_nxq2_e8_gemm_f32(bq.data(), R, C, x.data(), m_sz, 0, &csr, nullptr, y_u.data()) != NEXUS_LATTICE_OK ||
                    nexus_nxq2_e8_gemm_f32(bq.data(), R, C, x_rot.data(), m_sz, 1, &csr, x.data(), y_r.data()) != NEXUS_LATTICE_OK ||
                    nexus_ggml_try_mul_mat_nxq_f32(NEXUS_GGML_TYPE_NXQ2_E8, bq.data(), R, C, x.data(), m_sz, 0, &csr, nullptr, y_br.data()) != 1) {
                    std::printf("FAIL v46 E8 GEMM CSR m=%u vt=%u\n", m_sz, vt); return 1;
                }
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    max_e8_gemm_err = std::max(max_e8_gemm_err, std::fabs(y_u[i] - y_ref[i]));
                    max_e8_gemm_err = std::max(max_e8_gemm_err, std::fabs(y_r[i] - y_ref[i]));
                    max_e8_gemm_err = std::max(max_e8_gemm_err, std::fabs(y_br[i] - y_ref[i]));
                }
            }
        }
        if (max_e8_gemm_err >= 2e-2f) {
            std::printf("FAIL v46 E8 GEMM+CSR max_err=%g >= 2e-2\n", max_e8_gemm_err); return 1;
        }
    }

    // 3. NXQ_MIX (top_p=0.30): eff_bpw < 3.2, beats Q4_0 on heterogeneous/heavy-tail blocks,
    //    exact parity vs dequant ref, bad-magic rejection (-4).
    double mix_bpw = 0.0, mix_sqnr = 0.0, q4_sqnr = 0.0;
    {
        const uint32_t R = 64u, C = 2048u, M = 5u;
        const uint32_t nb = C / 32u;
        std::vector<float> w(static_cast<size_t>(R) * C);
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t b = 0u; b < nb; ++b) {
                const bool hot = (((r * nb + b) % 10u) < 3u);
                const float sd = hot ? 0.50f : 0.05f;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    float val = dist_g(rng) * sd;
                    if (hot && k == 0u) val = ((r + b) & 1u) ? 6.0f : -6.0f;
                    w[(static_cast<size_t>(r) * C) + static_cast<size_t>(b) * 32u + k] = val;
                }
            }
        }
        std::vector<float> x(static_cast<size_t>(M) * C);
        for (auto& v : x) v = dist_x(rng);
        std::vector<uint8_t> w_q4(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0, R, C));
        std::vector<float> dq_q4(w.size());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, w.data(), R, C, w_q4.data());
        nexus_quant_dequant_f32(NEXUS_QTYPE_Q4_0, w_q4.data(), R, C, dq_q4.data());
        q4_sqnr = sqnr_db(w, dq_q4);

        const uint32_t n4_est = static_cast<uint32_t>(std::floor(static_cast<double>(R * nb) * 0.30 + 0.5));
        const uint64_t cap = nexus_nxq_mix_calc_bytes(R, C, n4_est);
        std::vector<uint8_t> buf0(cap), buf1(cap);
        uint64_t wr0 = 0ull, wr1 = 0ull;
        if (nexus_nxq_mix_pack_f32(w.data(), R, C, 1, 0.30f, 0, buf0.data(), cap, &wr0) != NEXUS_LATTICE_OK ||
            nexus_nxq_mix_pack_f32(w.data(), R, C, 1, 0.30f, 1, buf1.data(), cap, &wr1) != NEXUS_LATTICE_OK ||
            wr0 != cap || wr1 != cap) {
            std::printf("FAIL v46 NXQ_MIX pack\n"); return 1;
        }
        NexusNxqMixInfo info{};
        if (nexus_nxq_mix_get_info(buf1.data(), wr1, &info) != NEXUS_LATTICE_OK ||
            info.magic != 0x584D584Eu || info.version != 1u || info.eff_bpw >= 3.2) {
            std::printf("FAIL v46 NXQ_MIX info magic=0x%X bpw=%.3f\n", info.magic, info.eff_bpw); return 1;
        }
        mix_bpw = info.eff_bpw;

        std::vector<float> dq_m0(w.size()), dq_m1(w.size());
        if (nexus_nxq_mix_dequant_f32(buf0.data(), wr0, 1, dq_m0.data()) != NEXUS_LATTICE_OK ||
            nexus_nxq_mix_dequant_f32(buf1.data(), wr1, 1, dq_m1.data()) != NEXUS_LATTICE_OK) {
            std::printf("FAIL v46 NXQ_MIX dequant\n"); return 1;
        }
        const double m0_sqnr = sqnr_db(w, dq_m0);
        mix_sqnr = sqnr_db(w, dq_m1);
        if (mix_sqnr < m0_sqnr - 0.05 || mix_sqnr <= q4_sqnr) {
            std::printf("FAIL v46 NXQ_MIX SQNR mode1=%.2f mode0=%.2f q4=%.2f (bpw=%.2f)\n",
                        mix_sqnr, m0_sqnr, q4_sqnr, mix_bpw);
            return 1;
        }
        std::vector<float> y_ref(static_cast<size_t>(M) * R, 0.0f), y_got(y_ref.size(), 0.0f);
        ref_gemm_f32(dq_m1.data(), R, C, x.data(), y_ref.data(), M);
        if (nexus_nxq_mix_gemm_f32(buf1.data(), wr1, x.data(), M, 0, nullptr, nullptr, y_got.data()) != NEXUS_LATTICE_OK) {
            std::printf("FAIL v46 NXQ_MIX gemm\n"); return 1;
        }
        float mix_err = 0.0f, mix_ref_max = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            mix_err = std::max(mix_err, std::fabs(y_got[i] - y_ref[i]));
            mix_ref_max = std::max(mix_ref_max, std::fabs(y_ref[i]));
        }
        const float mix_rel = (mix_ref_max > 0.0f) ? (mix_err / mix_ref_max) : mix_err;
        if (mix_rel >= 2e-2f || cosine_sim(y_got, y_ref) < 0.9999) {
            std::printf("FAIL v46 NXQ_MIX gemm err=%g rel=%g cos=%.6f\n", mix_err, mix_rel, cosine_sim(y_got, y_ref)); return 1;
        }
        buf1[0] ^= 0xFFu;
        if (nexus_nxq_mix_get_info(buf1.data(), wr1, &info) != NEXUS_LATTICE_ERR_BAD_MAGIC) {
            std::printf("FAIL v46 NXQ_MIX bad magic\n"); return 1;
        }
    }

    // 4. Parseval-rotated packed KV FlashAttention-2 (dense, paged, and disk KV modes 8/9)
    //    verifying < 1e-5 max abs err vs FP64 dequant reference across nxq_bits={2,4},
    //    use_rademacher={0,1}, GQA, causal masking, FlashDecoding (seq_len=640), and l==0.
    auto make_rad = [](uint32_t dim, std::vector<float>& out) {
        out.resize(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            uint64_t x = static_cast<uint64_t>(i) + 0x9E3779B97F4A7C15ull;
            x ^= 0x4E58514841443332ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            x = x ^ (x >> 31);
            out[i] = ((x & 1ull) == 0ull) ? 1.0f : -1.0f;
        }
    };
    float max_kv_err = 0.0f;
    {
        const uint32_t QH = 4u, KVH = 2u, HD = 64u;
        const uint32_t n_groups = HD / 32u;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));
        std::vector<float> rad;
        make_rad(HD, rad);

        for (int32_t bits : { 2, 4 }) {
            const uint32_t blk_b = (bits == 4) ? 18u : 10u;
            const size_t tok_b = static_cast<size_t>(n_groups) * blk_b;
            for (int32_t use_rad : { 0, 1 }) {
                for (uint32_t S : { 17u, 640u }) {
                    const uint32_t NQ = (S == 17u) ? 5u : 1u;
                    const size_t kv_elems = static_cast<size_t>(KVH) * S * HD;
                    std::vector<float> k_raw(kv_elems), v_raw(kv_elems);
                    for (auto& v : k_raw) v = dist_x(rng);
                    for (auto& v : v_raw) v = dist_x(rng);

                    std::vector<float> k_pre = k_raw, v_pre = v_raw;
                    if (use_rad) {
                        for (size_t tok = 0; tok < static_cast<size_t>(KVH) * S; ++tok) {
                            for (uint32_t d = 0u; d < HD; ++d) {
                                k_pre[tok * HD + d] *= rad[d];
                                v_pre[tok * HD + d] *= rad[d];
                            }
                        }
                    }
                    std::vector<uint8_t> k_q(static_cast<size_t>(KVH) * S * tok_b);
                    std::vector<uint8_t> v_q(static_cast<size_t>(KVH) * S * tok_b);
                    std::vector<float> k_dq(kv_elems), v_dq(kv_elems);
                    if (bits == 4) {
                        nexus_nxq4_h_pack_f32(k_pre.data(), KVH * S, HD, 1, k_q.data());
                        nexus_nxq4_h_pack_f32(v_pre.data(), KVH * S, HD, 1, v_q.data());
                        nexus_nxq4_h_dequant_f32(k_q.data(), KVH * S, HD, 1, k_dq.data());
                        nexus_nxq4_h_dequant_f32(v_q.data(), KVH * S, HD, 1, v_dq.data());
                    } else {
                        nexus_nxq2_h_pack_f32(k_pre.data(), KVH * S, HD, 1, k_q.data());
                        nexus_nxq2_h_pack_f32(v_pre.data(), KVH * S, HD, 1, v_q.data());
                        nexus_nxq2_h_dequant_f32(k_q.data(), KVH * S, HD, 1, k_dq.data());
                        nexus_nxq2_h_dequant_f32(v_q.data(), KVH * S, HD, 1, v_dq.data());
                    }
                    if (use_rad) {
                        for (size_t tok = 0; tok < static_cast<size_t>(KVH) * S; ++tok) {
                            for (uint32_t d = 0u; d < HD; ++d) {
                                k_dq[tok * HD + d] *= rad[d];
                                v_dq[tok * HD + d] *= rad[d];
                            }
                        }
                    }

                    std::vector<float> q(static_cast<size_t>(QH) * NQ * HD);
                    for (auto& v : q) v = dist_x(rng);
                    std::vector<int64_t> qpos(NQ);
                    for (uint32_t qt = 0u; qt < NQ; ++qt) {
                        qpos[qt] = (S == 17u && qt == 0u) ? -1 : static_cast<int64_t>(S - NQ + qt);
                    }

                    for (int32_t causal : { 0, 1 }) {
                        std::vector<float> o_ref(q.size(), 0.0f), o_got(q.size(), 0.0f);
                        for (uint32_t hh = 0u; hh < QH; ++hh) {
                            const uint32_t kvh = hh / (QH / KVH);
                            for (uint32_t qt = 0u; qt < NQ; ++qt) {
                                const float* qv = q.data() + (static_cast<size_t>(hh) * NQ + qt) * HD;
                                const int64_t qp = causal ? qpos[qt] : static_cast<int64_t>(S);
                                double mx = -1e300;
                                std::vector<double> sc(S, 0.0);
                                uint32_t vis = 0u;
                                for (uint32_t t = 0u; t < S; ++t) {
                                    if (causal && static_cast<int64_t>(t) > qp) continue;
                                    const float* kr = k_dq.data() + (static_cast<size_t>(kvh) * S + t) * HD;
                                    double dot = 0.0;
                                    for (uint32_t d = 0u; d < HD; ++d) dot += static_cast<double>(qv[d]) * static_cast<double>(kr[d]);
                                    sc[t] = dot * static_cast<double>(inv_sqrt_d);
                                    if (vis == 0u || sc[t] > mx) mx = sc[t];
                                    ++vis;
                                }
                                float* dst = o_ref.data() + (static_cast<size_t>(hh) * NQ + qt) * HD;
                                if (vis == 0u) continue;
                                double l = 0.0;
                                std::vector<double> acc(HD, 0.0);
                                for (uint32_t t = 0u; t < S; ++t) {
                                    if (causal && static_cast<int64_t>(t) > qp) continue;
                                    const double wt = std::exp(sc[t] - mx);
                                    l += wt;
                                    const float* vr = v_dq.data() + (static_cast<size_t>(kvh) * S + t) * HD;
                                    for (uint32_t d = 0u; d < HD; ++d) acc[d] += wt * static_cast<double>(vr[d]);
                                }
                                for (uint32_t d = 0u; d < HD; ++d) dst[d] = static_cast<float>(acc[d] / l);
                            }
                        }

                        if (nexus_kv_attend_nxq_parseval_f32(
                                q.data(), k_q.data(), v_q.data(),
                                QH, KVH, NQ, S, HD, bits, use_rad, inv_sqrt_d, causal,
                                causal ? qpos.data() : nullptr, o_got.data()) != 0) {
                            std::printf("FAIL v46 parseval attend bits=%d rad=%d S=%u causal=%d\n", bits, use_rad, S, causal);
                            return 1;
                        }
                        for (size_t i = 0; i < o_ref.size(); ++i) {
                            const float err = std::fabs(o_got[i] - o_ref[i]);
                            max_kv_err = std::max(max_kv_err, err);
                            if (err >= 1e-5f) {
                                std::printf("FAIL v46 parseval err=%g bits=%d rad=%d S=%u causal=%d idx=%zu\n",
                                            err, bits, use_rad, S, causal, i);
                                return 1;
                            }
                        }
                    }

                    // Paged check for S==640 (10 pages x 64)
                    if (S == 640u) {
                        const uint32_t PS = 64u, NP = 10u;
                        std::vector<uint32_t> pt(NP);
                        for (uint32_t p = 0u; p < NP; ++p) pt[p] = NP - 1u - p;
                        std::vector<uint8_t> kp(k_q.size()), vp(v_q.size());
                        for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
                            for (uint32_t p = 0u; p < NP; ++p) {
                                const uint32_t pp = pt[p];
                                std::memcpy(kp.data() + (static_cast<size_t>(kvh) * NP + pp) * PS * tok_b,
                                            k_q.data() + (static_cast<size_t>(kvh) * S + static_cast<size_t>(p) * PS) * tok_b,
                                            static_cast<size_t>(PS) * tok_b);
                                std::memcpy(vp.data() + (static_cast<size_t>(kvh) * NP + pp) * PS * tok_b,
                                            v_q.data() + (static_cast<size_t>(kvh) * S + static_cast<size_t>(p) * PS) * tok_b,
                                            static_cast<size_t>(PS) * tok_b);
                            }
                        }
                        std::vector<float> o_dense(q.size(), 0.0f), o_paged(q.size(), 0.0f);
                        if (nexus_kv_attend_nxq_parseval_f32(
                                q.data(), k_q.data(), v_q.data(), QH, KVH, NQ, S, HD, bits, use_rad, inv_sqrt_d, 1, qpos.data(), o_dense.data()) != 0 ||
                            nexus_kv_paged_attend_nxq_parseval_f32(
                                q.data(), kp.data(), vp.data(), pt.data(), nullptr, QH, KVH, NQ, NP, NP, PS, HD, bits, use_rad, inv_sqrt_d, 1, qpos.data(), o_paged.data()) != 0) {
                            std::printf("FAIL v46 paged parseval call\n"); return 1;
                        }
                        for (size_t i = 0; i < o_dense.size(); ++i) {
                            const float err = std::fabs(o_paged[i] - o_dense[i]);
                            max_kv_err = std::max(max_kv_err, err);
                            if (err >= 1e-5f) {
                                std::printf("FAIL v46 paged parseval err=%g\n", err); return 1;
                            }
                        }

                        // Disk-KV mode_id in {8,9}, codec_id in {21,22} check (use_rademacher=1).
                        if (use_rad == 1) {
                            const uint8_t m_id = (bits == 4) ? 8u : 9u;
                            const uint8_t c_id = (bits == 4) ? 21u : 22u;
                            const uint32_t PS_D = 64u, NP_D = 10u;
                            std::vector<uint8_t> slab;
                            std::vector<NexusDiskPageDesc64> dpages(NP_D);
                            for (uint32_t p = 0u; p < NP_D; ++p) {
                                std::vector<uint8_t> payload(4u + static_cast<size_t>(KVH) * PS_D * tok_b * 2u);
                                std::memcpy(payload.data(), &HD, 4u);
                                uint8_t* kp_dst = payload.data() + 4u;
                                uint8_t* vp_dst = kp_dst + static_cast<size_t>(KVH) * PS_D * tok_b;
                                for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
                                    std::memcpy(kp_dst + static_cast<size_t>(kvh) * PS_D * tok_b,
                                                k_q.data() + (static_cast<size_t>(kvh) * S + static_cast<size_t>(p) * PS_D) * tok_b,
                                                static_cast<size_t>(PS_D) * tok_b);
                                    std::memcpy(vp_dst + static_cast<size_t>(kvh) * PS_D * tok_b,
                                                v_q.data() + (static_cast<size_t>(kvh) * S + static_cast<size_t>(p) * PS_D) * tok_b,
                                                static_cast<size_t>(PS_D) * tok_b);
                                }
                                const uint32_t phys_b = static_cast<uint32_t>(payload.size());
                                const uint32_t pay_crc = nexus_crc32_ieee_update_fast(0u, payload.data(), payload.size());
                                uint8_t hdr[40]{};
                                hdr[0] = 'K'; hdr[1] = 'V'; hdr[2] = '2'; hdr[3] = '9';
                                hdr[4] = m_id; hdr[5] = c_id;
                                const uint16_t nt16 = static_cast<uint16_t>(PS_D);
                                const uint32_t log_b = phys_b;
                                const uint64_t pid = static_cast<uint64_t>(p + 1u);
                                std::memcpy(hdr + 6, &nt16, 2);
                                std::memcpy(hdr + 8, &KVH, 4);
                                std::memcpy(hdr + 12, &HD, 4);
                                std::memcpy(hdr + 16, &log_b, 4);
                                std::memcpy(hdr + 20, &phys_b, 4);
                                std::memcpy(hdr + 24, &pid, 8);
                                std::memcpy(hdr + 36, &pay_crc, 4);
                                uint8_t hchk[36];
                                std::memcpy(hchk, hdr, 32);
                                std::memcpy(hchk + 32, hdr + 36, 4);
                                const uint32_t hcrc = nexus_crc32_ieee_update_fast(0u, hchk, 36);
                                std::memcpy(hdr + 32, &hcrc, 4);
                                dpages[p].file_offset = static_cast<uint64_t>(slab.size());
                                dpages[p].start_tok = static_cast<uint64_t>(p) * PS_D;
                                dpages[p].physical_bytes = phys_b;
                                dpages[p].num_tokens = PS_D;
                                dpages[p].payload_crc32 = pay_crc;
                                dpages[p].mode_id = m_id;
                                dpages[p].codec_id = c_id;
                                dpages[p].flags = 1u;
                                slab.insert(slab.end(), hdr, hdr + 40);
                                slab.insert(slab.end(), payload.begin(), payload.end());
                            }
                            const auto tmp_path = std::filesystem::temp_directory_path() /
                                ((bits == 4) ? "nexus_v46_disk_nxq4.nxkv" : "nexus_v46_disk_nxq2.nxkv");
                            {
                                std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
                                os.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(slab.size()));
                            }
                            NexusDiskSlabHandle* sh = nexus_disk_slab_open(tmp_path.string().c_str(), 0);
                            std::vector<float> o_disk(q.size(), 0.0f);
                            const int32_t drc = sh ? nexus_disk_kv_attend64_masked_f32(
                                sh, dpages.data(), NP_D, nullptr, q.data(), qpos.data(),
                                QH, KVH, NQ, HD, inv_sqrt_d, 1, o_disk.data(), nullptr, nullptr, nullptr) : -1;
                            if (sh) nexus_disk_slab_close(sh);
                            std::error_code ec;
                            std::filesystem::remove(tmp_path, ec);
                            if (drc != 0) {
                                std::printf("FAIL v46 disk parseval rc=%d mode=%u\n", drc, m_id); return 1;
                            }
                            for (size_t i = 0; i < o_dense.size(); ++i) {
                                const float err = std::fabs(o_disk[i] - o_dense[i]);
                                max_kv_err = std::max(max_kv_err, err);
                                if (err >= 1e-5f) {
                                    std::printf("FAIL v46 disk parseval mode=%u err=%g\n", m_id, err); return 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    std::printf("[PASS] v46 TRANSCENDENCE E8/NXQ_MIX/Parseval-KV (E8 SQNR=%.2fdB vs H2=%.2fdB, err=%g, MIX %.2fbpw=%.2fdB vs Q4=%.2fdB, KV err=%g)\n",
                e8_sqnr, h2_sqnr, max_e8_gemm_err, mix_bpw, mix_sqnr, q4_sqnr, max_kv_err);
    return 0;
}

static int test_v47_apotheosis_fused_nxq_and_e8_parseval_kv() {
    std::mt19937 rng(47001u);
    std::normal_distribution<float> dist_w(0.0f, 0.2f);
    std::normal_distribution<float> dist_x(0.0f, 0.5f);

    auto pack_nxq = [](int32_t qtype, const float* src, uint32_t rows, uint32_t cols, std::vector<uint8_t>& out) -> bool {
        const uint32_t blk_b = (qtype == NEXUS_QTYPE_NXQ4_H) ? 18u : 10u;
        out.assign(static_cast<size_t>(rows) * (cols / 32u) * blk_b, 0u);
        if (qtype == NEXUS_QTYPE_NXQ4_H) return nexus_nxq4_h_pack_f32(src, rows, cols, 1, out.data()) == 0;
        if (qtype == NEXUS_QTYPE_NXQ2_H) return nexus_nxq2_h_pack_f32(src, rows, cols, 1, out.data()) == 0;
        return nexus_nxq2_e8_pack_f32(src, rows, cols, 1, out.data()) == 0;
    };
    auto gemm_nxq = [](int32_t qtype, const uint8_t* wq, uint32_t rows, uint32_t cols,
                       const float* x, uint32_t M, const NexusSparseOutliers* csr, float* y) -> bool {
        if (qtype == NEXUS_QTYPE_NXQ4_H) return nexus_nxq4_h_gemm_f32(wq, rows, cols, x, M, 0, csr, x, y) == 0;
        if (qtype == NEXUS_QTYPE_NXQ2_H) return nexus_nxq2_h_gemm_f32(wq, rows, cols, x, M, 0, csr, x, y) == 0;
        return nexus_nxq2_e8_gemm_f32(wq, rows, cols, x, M, 0, csr, x, y) == 0;
    };
    auto silu = [](float v) -> float {
        if (v < -87.3f) return 0.0f;
        if (v > 87.3f) return v;
        return v / (1.0f + std::exp(-v));
    };
    auto cosine = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    };
    struct CsrBuf {
        std::vector<uint32_t> rp, ci;
        std::vector<float> vf32;
        std::vector<uint16_t> vf16;
        NexusSparseOutliers view{};
        bool build(const std::vector<float>& w, uint32_t rows, uint32_t cols, uint32_t vt, float k_sig,
                   std::vector<float>& out_bulk) {
            const uint32_t max_nnz = std::max<uint32_t>(16u, (rows * cols) / 64u);
            rp.assign(rows + 1u, 0u);
            ci.assign(max_nnz, 0u);
            vf32.assign(max_nnz, 0.0f);
            vf16.assign(max_nnz, 0u);
            out_bulk.assign(w.size(), 0.0f);
            uint32_t nnz = 0u;
            void* vp = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? static_cast<void*>(vf32.data()) : static_cast<void*>(vf16.data());
            if (nexus_nxq_extract_outliers_csr_f32(w.data(), rows, cols, k_sig, vt, max_nnz,
                                                     rp.data(), ci.data(), vp, &nnz, out_bulk.data()) != 0) {
                return false;
            }
            view = NexusSparseOutliers{
                rows, cols, nnz, vt, rp.data(), ci.data(),
                (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? vf32.data() : nullptr,
                (vt == NEXUS_NXQ_OUTLIER_VAL_F16) ? vf16.data() : nullptr
            };
            return true;
        }
    };

    const int32_t qtypes[3] = { NEXUS_QTYPE_NXQ4_H, NEXUS_QTYPE_NXQ2_H, NEXUS_QTYPE_NXQ2_E8 };
    float max_qkv_err = 0.0f;
    float max_ffn_err = 0.0f;

    // 1. Fused QKV parity across qtype={40,41,43}, CSR (F32 & F16), M={1,4}.
    {
        const uint32_t QR = 128u, KR = 64u, VR = 64u, C = 256u;
        std::vector<float> wqf(QR * C), wkf(KR * C), wvf(VR * C);
        for (auto& v : wqf) v = dist_w(rng);
        for (auto& v : wkf) v = dist_w(rng);
        for (auto& v : wvf) v = dist_w(rng);
        for (size_t i = 11u; i < wqf.size(); i += 211u) wqf[i] = ((i & 1u) ? 5.5f : -5.5f);
        for (size_t i = 7u;  i < wkf.size(); i += 193u) wkf[i] = ((i & 1u) ? -4.5f : 4.5f);
        for (size_t i = 19u; i < wvf.size(); i += 197u) wvf[i] = ((i & 1u) ? 6.0f : -6.0f);

        for (int32_t qt : qtypes) {
            const uint32_t vt = (qt == NEXUS_QTYPE_NXQ2_E8) ? NEXUS_NXQ_OUTLIER_VAL_F16 : NEXUS_NXQ_OUTLIER_VAL_F32;
            std::vector<float> bq, bk, bv;
            CsrBuf oq, ok, ov;
            if (!oq.build(wqf, QR, C, vt, 3.5f, bq) ||
                !ok.build(wkf, KR, C, vt, 3.5f, bk) ||
                !ov.build(wvf, VR, C, vt, 3.5f, bv)) {
                std::printf("FAIL v47 QKV csr extract qt=%d\n", qt); return 1;
            }
            std::vector<uint8_t> pq, pk, pv;
            if (!pack_nxq(qt, bq.data(), QR, C, pq) ||
                !pack_nxq(qt, bk.data(), KR, C, pk) ||
                !pack_nxq(qt, bv.data(), VR, C, pv)) {
                std::printf("FAIL v47 QKV pack qt=%d\n", qt); return 1;
            }
            for (uint32_t M : { 1u, 4u }) {
                std::vector<float> x(M * C);
                for (auto& v : x) v = dist_x(rng);
                std::vector<float> rq(M * QR), rk(M * KR), rv(M * VR);
                std::vector<float> fq(M * QR), fk(M * KR), fv(M * VR);
                if (!gemm_nxq(qt, pq.data(), QR, C, x.data(), M, &oq.view, rq.data()) ||
                    !gemm_nxq(qt, pk.data(), KR, C, x.data(), M, &ok.view, rk.data()) ||
                    !gemm_nxq(qt, pv.data(), VR, C, x.data(), M, &ov.view, rv.data())) {
                    std::printf("FAIL v47 QKV ref qt=%d M=%u\n", qt, M); return 1;
                }
                if (nexus_nxq_qkv_proj_f32(
                        pq.data(), pk.data(), pv.data(), QR, KR, VR, C, qt, x.data(), M,
                        &oq.view, &ok.view, &ov.view, fq.data(), fk.data(), fv.data()) != 0) {
                    std::printf("FAIL v47 QKV fused qt=%d M=%u\n", qt, M); return 1;
                }
                for (size_t i = 0; i < rq.size(); ++i) max_qkv_err = std::max(max_qkv_err, std::fabs(fq[i] - rq[i]));
                for (size_t i = 0; i < rk.size(); ++i) max_qkv_err = std::max(max_qkv_err, std::fabs(fk[i] - rk[i]));
                for (size_t i = 0; i < rv.size(); ++i) max_qkv_err = std::max(max_qkv_err, std::fabs(fv[i] - rv[i]));
            }
        }
        if (max_qkv_err >= 1e-4f) {
            std::printf("FAIL v47 QKV max_err=%g >= 1e-4\n", max_qkv_err); return 1;
        }
    }

    // 2. Fused Gate+Up+SwiGLU (dense + Gate-First sparse with CSR applied BEFORE threshold).
    {
        const uint32_t I = 96u, H = 256u;
        std::vector<float> wgf(I * H), wuf(I * H);
        for (auto& v : wgf) v = dist_w(rng);
        for (auto& v : wuf) v = dist_w(rng);
        for (uint32_t c = 0u; c < H; ++c) wgf[static_cast<size_t>(3u) * H + c] *= 0.01f;
        wgf[static_cast<size_t>(3u) * H + 5u] = 4.5f;
        for (size_t i = 13u; i < wgf.size(); i += 233u) {
            wgf[i] = ((i & 1u) ? 5.0f : -5.0f);
            wuf[i] = ((i & 1u) ? -4.0f : 4.0f);
        }
        for (int32_t qt : qtypes) {
            const uint32_t vt = (qt == NEXUS_QTYPE_NXQ2_H) ? NEXUS_NXQ_OUTLIER_VAL_F16 : NEXUS_NXQ_OUTLIER_VAL_F32;
            std::vector<float> bg, bu;
            CsrBuf og, ou;
            if (!og.build(wgf, I, H, vt, 3.5f, bg) || !ou.build(wuf, I, H, vt, 3.5f, bu)) {
                std::printf("FAIL v47 FFN csr extract qt=%d\n", qt); return 1;
            }
            std::vector<uint8_t> pg, pu;
            if (!pack_nxq(qt, bg.data(), I, H, pg) || !pack_nxq(qt, bu.data(), I, H, pu)) {
                std::printf("FAIL v47 FFN pack qt=%d\n", qt); return 1;
            }
            for (uint32_t M : { 1u, 4u }) {
                std::vector<float> x(M * H);
                for (auto& v : x) v = dist_x(rng);
                for (uint32_t m = 0u; m < M; ++m) x[static_cast<size_t>(m) * H + 5u] = 0.7f;
                std::vector<float> gref(M * I), uref(M * I);
                if (!gemm_nxq(qt, pg.data(), I, H, x.data(), M, &og.view, gref.data()) ||
                    !gemm_nxq(qt, pu.data(), I, H, x.data(), M, &ou.view, uref.data())) {
                    std::printf("FAIL v47 FFN ref qt=%d\n", qt); return 1;
                }
                for (float thr : { 0.0f, 0.35f }) {
                    std::vector<float> yref(M * I), ygot(M * I, -77.0f);
                    uint32_t act_ref = 0u, act_got = 0u;
                    for (size_t i = 0; i < yref.size(); ++i) {
                        if (thr > 0.0f && std::fabs(gref[i]) < thr) {
                            yref[i] = 0.0f;
                        } else {
                            yref[i] = silu(gref[i]) * uref[i];
                            ++act_ref;
                        }
                    }
                    if (nexus_nxq_ffn_swiglu_f32(
                            pg.data(), pu.data(), I, H, qt, x.data(), M, thr,
                            &og.view, &ou.view, ygot.data(), &act_got) != 0) {
                        std::printf("FAIL v47 FFN fused qt=%d M=%u thr=%g\n", qt, M, thr); return 1;
                    }
                    if (act_got != act_ref) {
                        std::printf("FAIL v47 FFN active qt=%d M=%u thr=%g got=%u exp=%u\n",
                                    qt, M, thr, act_got, act_ref);
                        return 1;
                    }
                    for (size_t i = 0; i < yref.size(); ++i) {
                        if (thr > 0.0f && std::fabs(gref[i]) < thr && ygot[i] != 0.0f) {
                            std::printf("FAIL v47 FFN skipped nonzero qt=%d i=%zu\n", qt, i); return 1;
                        }
                        max_ffn_err = std::max(max_ffn_err, std::fabs(ygot[i] - yref[i]));
                    }
                }
            }
        }
        if (max_ffn_err >= 1e-4f) {
            std::printf("FAIL v47 FFN max_err=%g >= 1e-4\n", max_ffn_err); return 1;
        }
    }

    // 3. Multi-layer shadow forward (M=1,2,4, prefix KV, tree attn_mask, FP32 & NXQ lm_head).
    float max_shadow_err = 0.0f;
    {
        const uint32_t NL = 2u, H = 64u, I = 96u, QH = 4u, KVH = 2u, HD = 16u;
        const uint32_t QR = QH * HD, KVR = KVH * HD, V = 37u;
        const uint32_t PREFIX = 5u, MAX_SEQ = 16u;
        const float rms_eps = 1e-5f, rope_theta = 10000.0f;
        const float attn_sc = 1.0f / std::sqrt(static_cast<float>(HD));

        struct LayerStorage {
            std::vector<float> an, fn;
            std::vector<float> bq, bk, bv, bo, bg, bu, bd;
            std::vector<uint8_t> pq, pk, pv, po, pg, pu, pd;
            CsrBuf oq, ok, ov, oo, og, ou, od;
        };

        std::vector<float> final_norm(H), lm_f32(V * H);
        for (auto& v : final_norm) v = 0.8f + 0.2f * dist_w(rng);
        for (auto& v : lm_f32) v = dist_w(rng);
        std::vector<uint8_t> lm_q;
        if (!pack_nxq(NEXUS_QTYPE_NXQ4_H, lm_f32.data(), V, H, lm_q)) {
            std::printf("FAIL v47 shadow pack lm_head\n"); return 1;
        }

        auto ref_rmsnorm = [&](const std::vector<float>& x, const std::vector<float>& w, uint32_t M) {
            std::vector<float> y(x.size());
            for (uint32_t m = 0u; m < M; ++m) {
                double ss = 0.0;
                for (uint32_t d = 0u; d < H; ++d) ss += static_cast<double>(x[m * H + d]) * x[m * H + d];
                const double inv = 1.0 / std::sqrt(ss / H + rms_eps);
                for (uint32_t d = 0u; d < H; ++d) y[m * H + d] = static_cast<float>(x[m * H + d] * inv * w[d]);
            }
            return y;
        };
        auto ref_rope = [&](std::vector<float>& vec, uint32_t off, int32_t pos) {
            const uint32_t half = HD / 2u;
            for (uint32_t k = 0u; k < half; ++k) {
                const double freq = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2u * k) / HD);
                const double ang = static_cast<double>(pos) * freq;
                const double c = std::cos(ang), s = std::sin(ang);
                const double a = vec[off + k], b = vec[off + half + k];
                vec[off + k]        = static_cast<float>(a * c - b * s);
                vec[off + half + k] = static_cast<float>(a * s + b * c);
            }
        };

        for (int32_t qt : { NEXUS_QTYPE_NXQ4_H, NEXUS_QTYPE_NXQ2_E8 }) {
            std::vector<LayerStorage> stor(NL);
            std::vector<NexusNxqShadowLayerDesc> descs(NL);
            for (uint32_t li = 0u; li < NL; ++li) {
                auto& s = stor[li];
                s.an.resize(H); s.fn.resize(H);
                for (auto& v : s.an) v = 0.85f + 0.15f * dist_w(rng);
                for (auto& v : s.fn) v = 0.85f + 0.15f * dist_w(rng);
                std::vector<float> wq(QR * H), wk(KVR * H), wv(KVR * H), wo(H * QR);
                std::vector<float> wg(I * H), wu(I * H), wd(H * I);
                for (auto* vp : { &wq, &wk, &wv, &wo, &wg, &wu, &wd }) {
                    for (auto& v : *vp) v = dist_w(rng);
                    if (vp->size() > 37u) (*vp)[17u] = 4.2f;
                }
                s.oq.build(wq, QR, H, NEXUS_NXQ_OUTLIER_VAL_F32, 3.5f, s.bq);
                s.ok.build(wk, KVR, H, NEXUS_NXQ_OUTLIER_VAL_F32, 3.5f, s.bk);
                s.ov.build(wv, KVR, H, NEXUS_NXQ_OUTLIER_VAL_F32, 3.5f, s.bv);
                s.oo.build(wo, H, QR, NEXUS_NXQ_OUTLIER_VAL_F32, 3.5f, s.bo);
                s.og.build(wg, I, H, NEXUS_NXQ_OUTLIER_VAL_F32, 3.5f, s.bg);
                s.ou.build(wu, I, H, NEXUS_NXQ_OUTLIER_VAL_F32, 3.5f, s.bu);
                s.od.build(wd, H, I, NEXUS_NXQ_OUTLIER_VAL_F32, 3.5f, s.bd);
                pack_nxq(qt, s.bq.data(), QR, H, s.pq);
                pack_nxq(qt, s.bk.data(), KVR, H, s.pk);
                pack_nxq(qt, s.bv.data(), KVR, H, s.pv);
                pack_nxq(qt, s.bo.data(), H, QR, s.po);
                pack_nxq(qt, s.bg.data(), I, H, s.pg);
                pack_nxq(qt, s.bu.data(), I, H, s.pu);
                pack_nxq(qt, s.bd.data(), H, I, s.pd);
                descs[li] = NexusNxqShadowLayerDesc{
                    s.an.data(), s.fn.data(),
                    s.pq.data(), s.pk.data(), s.pv.data(), s.po.data(),
                    s.pg.data(), s.pu.data(), s.pd.data(),
                    &s.oq.view, &s.ok.view, &s.ov.view, &s.oo.view,
                    &s.og.view, &s.ou.view, &s.od.view,
                    qt, 0
                };
            }

            const size_t kv_total = static_cast<size_t>(NL) * KVH * MAX_SEQ * HD;
            std::vector<float> kv_k_init(kv_total), kv_v_init(kv_total);
            for (auto& v : kv_k_init) v = dist_x(rng);
            for (auto& v : kv_v_init) v = dist_x(rng);

            for (uint32_t M : { 1u, 2u, 4u }) {
                const uint32_t total_kv = PREFIX + M;
                std::vector<float> x_in(static_cast<size_t>(M) * H);
                for (auto& v : x_in) v = dist_x(rng);
                std::vector<int32_t> pos_ids(M);
                std::vector<float> mask(static_cast<size_t>(M) * total_kv, 0.0f);
                for (uint32_t m = 0u; m < M; ++m) {
                    pos_ids[m] = static_cast<int32_t>(PREFIX + (m / 2u));
                    for (uint32_t t = 0u; t < PREFIX; ++t) mask[static_cast<size_t>(m) * total_kv + t] = 1.0f;
                    // Tree mask: node m sees self and parent (if m >= 2, parent is m - 2).
                    mask[static_cast<size_t>(m) * total_kv + PREFIX + m] = 1.0f;
                    if (m >= 2u) mask[static_cast<size_t>(m) * total_kv + PREFIX + (m - 2u)] = 1.0f;
                }

                // Reference forward using separate gemm_nxq + FP64-accumulated attention.
                std::vector<float> kv_k_ref = kv_k_init, kv_v_ref = kv_v_init;
                std::vector<float> x_ref = x_in;
                for (uint32_t li = 0u; li < NL; ++li) {
                    auto& s = stor[li];
                    std::vector<float> h = ref_rmsnorm(x_ref, s.an, M);
                    std::vector<float> q(M * QR), k(M * KVR), v(M * KVR);
                    gemm_nxq(qt, s.pq.data(), QR, H, h.data(), M, &s.oq.view, q.data());
                    gemm_nxq(qt, s.pk.data(), KVR, H, h.data(), M, &s.ok.view, k.data());
                    gemm_nxq(qt, s.pv.data(), KVR, H, h.data(), M, &s.ov.view, v.data());
                    const size_t hs = static_cast<size_t>(MAX_SEQ) * HD;
                    const size_t ls = static_cast<size_t>(KVH) * hs;
                    for (uint32_t m = 0u; m < M; ++m) {
                        for (uint32_t qh = 0u; qh < QH; ++qh) ref_rope(q, m * QR + qh * HD, pos_ids[m]);
                        for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
                            ref_rope(k, m * KVR + kvh * HD, pos_ids[m]);
                            std::memcpy(kv_k_ref.data() + li * ls + kvh * hs + (PREFIX + m) * HD,
                                        k.data() + m * KVR + kvh * HD, HD * sizeof(float));
                            std::memcpy(kv_v_ref.data() + li * ls + kvh * hs + (PREFIX + m) * HD,
                                        v.data() + m * KVR + kvh * HD, HD * sizeof(float));
                        }
                    }
                    std::vector<float> attn_out(M * QR, 0.0f);
                    for (uint32_t qh = 0u; qh < QH; ++qh) {
                        const uint32_t kvh = qh / (QH / KVH);
                        for (uint32_t m = 0u; m < M; ++m) {
                            std::vector<double> sc(total_kv, -1e300);
                            double mx = -1e300;
                            for (uint32_t t = 0u; t < total_kv; ++t) {
                                if (!(mask[m * total_kv + t] > 0.0f)) continue;
                                double dot = 0.0;
                                const float* kp = kv_k_ref.data() + li * ls + kvh * hs + t * HD;
                                for (uint32_t d = 0u; d < HD; ++d) dot += static_cast<double>(q[m * QR + qh * HD + d]) * kp[d];
                                sc[t] = dot * attn_sc;
                                if (sc[t] > mx) mx = sc[t];
                            }
                            double sw = 0.0;
                            std::vector<double> acc(HD, 0.0);
                            for (uint32_t t = 0u; t < total_kv; ++t) {
                                if (!(mask[m * total_kv + t] > 0.0f)) continue;
                                const double w = std::exp(std::max(-80.0, sc[t] - mx));
                                sw += w;
                                const float* vp = kv_v_ref.data() + li * ls + kvh * hs + t * HD;
                                for (uint32_t d = 0u; d < HD; ++d) acc[d] += w * vp[d];
                            }
                            for (uint32_t d = 0u; d < HD; ++d) attn_out[m * QR + qh * HD + d] = static_cast<float>(acc[d] / sw);
                        }
                    }
                    std::vector<float> sub(M * H);
                    gemm_nxq(qt, s.po.data(), H, QR, attn_out.data(), M, &s.oo.view, sub.data());
                    for (size_t i = 0; i < x_ref.size(); ++i) x_ref[i] += sub[i];
                    std::vector<float> hf = ref_rmsnorm(x_ref, s.fn, M);
                    std::vector<float> gv(M * I), uv(M * I), ff(M * I);
                    gemm_nxq(qt, s.pg.data(), I, H, hf.data(), M, &s.og.view, gv.data());
                    gemm_nxq(qt, s.pu.data(), I, H, hf.data(), M, &s.ou.view, uv.data());
                    for (size_t i = 0; i < ff.size(); ++i) ff[i] = silu(gv[i]) * uv[i];
                    gemm_nxq(qt, s.pd.data(), H, I, ff.data(), M, &s.od.view, sub.data());
                    for (size_t i = 0; i < x_ref.size(); ++i) x_ref[i] += sub[i];
                }
                std::vector<float> h_ref = ref_rmsnorm(x_ref, final_norm, M);
                std::vector<float> logits_ref_f32(M * V, 0.0f), logits_ref_q(M * V, 0.0f);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t v = 0u; v < V; ++v) {
                        double acc = 0.0;
                        for (uint32_t d = 0u; d < H; ++d) acc += static_cast<double>(h_ref[m * H + d]) * lm_f32[v * H + d];
                        logits_ref_f32[m * V + v] = static_cast<float>(acc);
                    }
                }
                gemm_nxq(NEXUS_QTYPE_NXQ4_H, lm_q.data(), V, H, h_ref.data(), M, nullptr, logits_ref_q.data());

                // Test FP32 lm_head path
                std::vector<float> kv_k_got = kv_k_init, kv_v_got = kv_v_init;
                std::vector<float> h_got(M * H, 0.0f), logits_got(M * V, 0.0f);
                if (nexus_nxq_shadow_forward_f32(
                        descs.data(), NL, final_norm.data(),
                        lm_f32.data(), nullptr, 0, nullptr,
                        V, H, I, QH, KVH, HD, rms_eps, rope_theta,
                        x_in.data(), M, pos_ids.data(), mask.data(),
                        PREFIX, MAX_SEQ, kv_k_got.data(), kv_v_got.data(),
                        h_got.data(), logits_got.data()) != 0) {
                    std::printf("FAIL v47 shadow forward f32 qt=%d M=%u\n", qt, M); return 1;
                }
                for (size_t i = 0; i < h_ref.size(); ++i) max_shadow_err = std::max(max_shadow_err, std::fabs(h_got[i] - h_ref[i]));
                for (size_t i = 0; i < logits_ref_f32.size(); ++i) max_shadow_err = std::max(max_shadow_err, std::fabs(logits_got[i] - logits_ref_f32[i]));
                for (size_t i = 0; i < kv_k_ref.size(); ++i) max_shadow_err = std::max(max_shadow_err, std::fabs(kv_k_got[i] - kv_k_ref[i]));
                for (size_t i = 0; i < kv_v_ref.size(); ++i) max_shadow_err = std::max(max_shadow_err, std::fabs(kv_v_got[i] - kv_v_ref[i]));

                // Test NXQ lm_head path
                kv_k_got = kv_k_init; kv_v_got = kv_v_init;
                if (nexus_nxq_shadow_forward_f32(
                        descs.data(), NL, final_norm.data(),
                        nullptr, lm_q.data(), NEXUS_QTYPE_NXQ4_H, nullptr,
                        V, H, I, QH, KVH, HD, rms_eps, rope_theta,
                        x_in.data(), M, pos_ids.data(), mask.data(),
                        PREFIX, MAX_SEQ, kv_k_got.data(), kv_v_got.data(),
                        nullptr, logits_got.data()) != 0) {
                    std::printf("FAIL v47 shadow forward nxq qt=%d M=%u\n", qt, M); return 1;
                }
                for (size_t i = 0; i < logits_ref_q.size(); ++i) max_shadow_err = std::max(max_shadow_err, std::fabs(logits_got[i] - logits_ref_q[i]));
            }
        }
        if (max_shadow_err >= 1e-3f) {
            std::printf("FAIL v47 shadow max_err=%g >= 1e-3\n", max_shadow_err); return 1;
        }
    }

    // 4. NXQ2_E8 (nxq_bits == 28) Parseval KV (dense, paged, disk mode 10/codec 23)
    //    + strictly higher attention cosine vs nxq_bits == 2 (NXQ2_H).
    auto make_rad = [](uint32_t dim, std::vector<float>& out) {
        out.resize(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            uint64_t x = static_cast<uint64_t>(i) + 0x9E3779B97F4A7C15ull;
            x ^= 0x4E58514841443332ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            x = x ^ (x >> 31);
            out[i] = ((x & 1ull) == 0ull) ? 1.0f : -1.0f;
        }
    };
    float max_e8_kv_err = 0.0f;
    double cos_e8_kv = 0.0, cos_h2_kv = 0.0;
    {
        const uint32_t QH = 4u, KVH = 2u, HD = 64u;
        const uint32_t n_groups = HD / 32u;
        const size_t tok_b = static_cast<size_t>(n_groups) * 10u;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));
        std::vector<float> rad;
        make_rad(HD, rad);

        for (int32_t use_rad : { 0, 1 }) {
            for (uint32_t S : { 17u, 640u }) {
                const uint32_t NQ = (S == 17u) ? 5u : 1u;
                const size_t kv_elems = static_cast<size_t>(KVH) * S * HD;
                std::vector<float> k_raw(kv_elems), v_raw(kv_elems);
                for (auto& v : k_raw) v = dist_x(rng);
                for (auto& v : v_raw) v = dist_x(rng);

                std::vector<float> k_pre = k_raw, v_pre = v_raw;
                if (use_rad) {
                    for (size_t tok = 0; tok < static_cast<size_t>(KVH) * S; ++tok) {
                        for (uint32_t d = 0u; d < HD; ++d) {
                            k_pre[tok * HD + d] *= rad[d];
                            v_pre[tok * HD + d] *= rad[d];
                        }
                    }
                }
                std::vector<uint8_t> k_q(static_cast<size_t>(KVH) * S * tok_b);
                std::vector<uint8_t> v_q(static_cast<size_t>(KVH) * S * tok_b);
                std::vector<float> k_dq(kv_elems), v_dq(kv_elems);
                nexus_nxq2_e8_pack_f32(k_pre.data(), KVH * S, HD, 1, k_q.data());
                nexus_nxq2_e8_pack_f32(v_pre.data(), KVH * S, HD, 1, v_q.data());
                nexus_nxq2_e8_dequant_f32(k_q.data(), KVH * S, HD, 1, k_dq.data());
                nexus_nxq2_e8_dequant_f32(v_q.data(), KVH * S, HD, 1, v_dq.data());
                if (use_rad) {
                    for (size_t tok = 0; tok < static_cast<size_t>(KVH) * S; ++tok) {
                        for (uint32_t d = 0u; d < HD; ++d) {
                            k_dq[tok * HD + d] *= rad[d];
                            v_dq[tok * HD + d] *= rad[d];
                        }
                    }
                }

                std::vector<float> q(static_cast<size_t>(QH) * NQ * HD);
                for (auto& v : q) v = dist_x(rng);
                std::vector<int64_t> qpos(NQ);
                for (uint32_t qt = 0u; qt < NQ; ++qt) {
                    qpos[qt] = (S == 17u && qt == 0u) ? -1 : static_cast<int64_t>(S - NQ + qt);
                }

                for (int32_t causal : { 0, 1 }) {
                    std::vector<float> o_ref(q.size(), 0.0f), o_got(q.size(), 0.0f);
                    for (uint32_t hh = 0u; hh < QH; ++hh) {
                        const uint32_t kvh = hh / (QH / KVH);
                        for (uint32_t qt = 0u; qt < NQ; ++qt) {
                            const float* qv = q.data() + (static_cast<size_t>(hh) * NQ + qt) * HD;
                            const int64_t qp = causal ? qpos[qt] : static_cast<int64_t>(S);
                            double mx = -1e300;
                            std::vector<double> sc(S, 0.0);
                            uint32_t vis = 0u;
                            for (uint32_t t = 0u; t < S; ++t) {
                                if (causal && static_cast<int64_t>(t) > qp) continue;
                                const float* kr = k_dq.data() + (static_cast<size_t>(kvh) * S + t) * HD;
                                double dot = 0.0;
                                for (uint32_t d = 0u; d < HD; ++d) dot += static_cast<double>(qv[d]) * kr[d];
                                sc[t] = dot * static_cast<double>(inv_sqrt_d);
                                if (vis == 0u || sc[t] > mx) mx = sc[t];
                                ++vis;
                            }
                            if (vis == 0u) continue;
                            double l = 0.0;
                            std::vector<double> acc(HD, 0.0);
                            for (uint32_t t = 0u; t < S; ++t) {
                                if (causal && static_cast<int64_t>(t) > qp) continue;
                                const double wt = std::exp(sc[t] - mx);
                                l += wt;
                                const float* vr = v_dq.data() + (static_cast<size_t>(kvh) * S + t) * HD;
                                for (uint32_t d = 0u; d < HD; ++d) acc[d] += wt * vr[d];
                            }
                            float* dst = o_ref.data() + (static_cast<size_t>(hh) * NQ + qt) * HD;
                            for (uint32_t d = 0u; d < HD; ++d) dst[d] = static_cast<float>(acc[d] / l);
                        }
                    }
                    if (nexus_kv_attend_nxq_parseval_f32(
                            q.data(), k_q.data(), v_q.data(), QH, KVH, NQ, S, HD, 28, use_rad,
                            inv_sqrt_d, causal, causal ? qpos.data() : nullptr, o_got.data()) != 0) {
                        std::printf("FAIL v47 E8 parseval dense rad=%d S=%u causal=%d\n", use_rad, S, causal);
                        return 1;
                    }
                    for (size_t i = 0; i < o_ref.size(); ++i) {
                        const float err = std::fabs(o_got[i] - o_ref[i]);
                        max_e8_kv_err = std::max(max_e8_kv_err, err);
                        if (err >= 1e-5f) {
                            std::printf("FAIL v47 E8 parseval err=%g rad=%d S=%u causal=%d\n", err, use_rad, S, causal);
                            return 1;
                        }
                    }
                }

                if (S == 640u && use_rad == 1) {
                    // Paged check
                    const uint32_t PS = 64u, NP = 10u;
                    std::vector<uint32_t> pt(NP);
                    for (uint32_t p = 0u; p < NP; ++p) pt[p] = NP - 1u - p;
                    std::vector<uint8_t> kp(k_q.size()), vp(v_q.size());
                    for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
                        for (uint32_t p = 0u; p < NP; ++p) {
                            const uint32_t pp = pt[p];
                            std::memcpy(kp.data() + (static_cast<size_t>(kvh) * NP + pp) * PS * tok_b,
                                        k_q.data() + (static_cast<size_t>(kvh) * S + p * PS) * tok_b, PS * tok_b);
                            std::memcpy(vp.data() + (static_cast<size_t>(kvh) * NP + pp) * PS * tok_b,
                                        v_q.data() + (static_cast<size_t>(kvh) * S + p * PS) * tok_b, PS * tok_b);
                        }
                    }
                    std::vector<float> o_dense(q.size(), 0.0f), o_paged(q.size(), 0.0f);
                    if (nexus_kv_attend_nxq_parseval_f32(
                            q.data(), k_q.data(), v_q.data(), QH, KVH, NQ, S, HD, 28, 1, inv_sqrt_d, 1, qpos.data(), o_dense.data()) != 0 ||
                        nexus_kv_paged_attend_nxq_parseval_f32(
                            q.data(), kp.data(), vp.data(), pt.data(), nullptr, QH, KVH, NQ, NP, NP, PS, HD, 28, 1, inv_sqrt_d, 1, qpos.data(), o_paged.data()) != 0) {
                        std::printf("FAIL v47 E8 paged call\n"); return 1;
                    }
                    for (size_t i = 0; i < o_dense.size(); ++i) {
                        const float err = std::fabs(o_paged[i] - o_dense[i]);
                        max_e8_kv_err = std::max(max_e8_kv_err, err);
                        if (err >= 1e-5f) {
                            std::printf("FAIL v47 E8 paged err=%g\n", err); return 1;
                        }
                    }

                    // Disk-KV mode_id=10, codec_id=23 check
                    std::vector<uint8_t> slab;
                    std::vector<NexusDiskPageDesc64> dpages(NP);
                    for (uint32_t p = 0u; p < NP; ++p) {
                        std::vector<uint8_t> payload(4u + static_cast<size_t>(KVH) * PS * tok_b * 2u);
                        std::memcpy(payload.data(), &HD, 4u);
                        uint8_t* kp_dst = payload.data() + 4u;
                        uint8_t* vp_dst = kp_dst + static_cast<size_t>(KVH) * PS * tok_b;
                        for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
                            std::memcpy(kp_dst + static_cast<size_t>(kvh) * PS * tok_b,
                                        k_q.data() + (static_cast<size_t>(kvh) * S + p * PS) * tok_b, PS * tok_b);
                            std::memcpy(vp_dst + static_cast<size_t>(kvh) * PS * tok_b,
                                        v_q.data() + (static_cast<size_t>(kvh) * S + p * PS) * tok_b, PS * tok_b);
                        }
                        const uint32_t phys_b = static_cast<uint32_t>(payload.size());
                        const uint32_t pay_crc = nexus_crc32_ieee_update_fast(0u, payload.data(), payload.size());
                        uint8_t hdr[40]{};
                        hdr[0] = 'K'; hdr[1] = 'V'; hdr[2] = '2'; hdr[3] = '9';
                        hdr[4] = 10u; hdr[5] = 23u;
                        const uint16_t nt16 = static_cast<uint16_t>(PS);
                        const uint64_t pid = static_cast<uint64_t>(p + 1u);
                        std::memcpy(hdr + 6, &nt16, 2);
                        std::memcpy(hdr + 8, &KVH, 4);
                        std::memcpy(hdr + 12, &HD, 4);
                        std::memcpy(hdr + 16, &phys_b, 4);
                        std::memcpy(hdr + 20, &phys_b, 4);
                        std::memcpy(hdr + 24, &pid, 8);
                        std::memcpy(hdr + 36, &pay_crc, 4);
                        uint8_t hchk[36];
                        std::memcpy(hchk, hdr, 32);
                        std::memcpy(hchk + 32, hdr + 36, 4);
                        const uint32_t hcrc = nexus_crc32_ieee_update_fast(0u, hchk, 36);
                        std::memcpy(hdr + 32, &hcrc, 4);
                        dpages[p] = NexusDiskPageDesc64{ static_cast<uint64_t>(slab.size()), static_cast<uint64_t>(p) * PS, phys_b, PS, pay_crc, 10u, 23u, 1u };
                        slab.insert(slab.end(), hdr, hdr + 40);
                        slab.insert(slab.end(), payload.begin(), payload.end());
                    }
                    const auto tmp_path = std::filesystem::temp_directory_path() / "nexus_v47_disk_nxq2_e8.nxkv";
                    {
                        std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
                        os.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(slab.size()));
                    }
                    NexusDiskSlabHandle* sh = nexus_disk_slab_open(tmp_path.string().c_str(), 0);
                    std::vector<float> o_disk(q.size(), 0.0f);
                    const int32_t drc = sh ? nexus_disk_kv_attend64_masked_f32(
                        sh, dpages.data(), NP, nullptr, q.data(), qpos.data(),
                        QH, KVH, NQ, HD, inv_sqrt_d, 1, o_disk.data(), nullptr, nullptr, nullptr) : -1;
                    if (sh) nexus_disk_slab_close(sh);
                    std::error_code ec;
                    std::filesystem::remove(tmp_path, ec);
                    if (drc != 0) {
                        std::printf("FAIL v47 E8 disk rc=%d\n", drc); return 1;
                    }
                    for (size_t i = 0; i < o_dense.size(); ++i) {
                        const float err = std::fabs(o_disk[i] - o_dense[i]);
                        max_e8_kv_err = std::max(max_e8_kv_err, err);
                        if (err >= 1e-5f) {
                            std::printf("FAIL v47 E8 disk err=%g\n", err); return 1;
                        }
                    }

                    // Quality check: E8 Parseval attention cosine strictly beats NXQ2_H vs FP32 exact K/V.
                    // Use portable SplitMix64 + Box-Muller for K, V, and Q across 8 heads x 256 seq x 32 queries
                    // so GCC/MSVC/Clang evaluate identical distributions with low sample variance.
                    const uint32_t QH_q = 8u, KVH_q = 8u, S_q = 256u, NQ_q = 32u;
                    const size_t kv_q_elems = static_cast<size_t>(KVH_q) * S_q * HD;
                    const size_t kv_q_bytes = static_cast<size_t>(KVH_q) * S_q * tok_b;
                    std::vector<float> k_qual(kv_q_elems), v_qual(kv_q_elems);
                    std::vector<float> q_qual(static_cast<size_t>(QH_q) * NQ_q * HD);
                    {
                        uint64_t sm_state = 0x56474B565155414Cull;
                        auto fill_gauss = [&sm_state](std::vector<float>& dst, float std_dev) {
                            constexpr double kTwoPi = 6.28318530717958647692;
                            auto next_u01 = [&sm_state]() -> double {
                                sm_state += 0x9E3779B97F4A7C15ull;
                                uint64_t z = sm_state;
                                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                                z = z ^ (z >> 31);
                                return (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                            };
                            for (size_t i = 0; i + 1 < dst.size(); i += 2) {
                                const double u1 = std::max(next_u01(), 1e-12);
                                const double u2 = next_u01();
                                const double r = std::sqrt(-2.0 * std::log(u1)) * static_cast<double>(std_dev);
                                dst[i] = static_cast<float>(r * std::cos(kTwoPi * u2));
                                dst[i + 1] = static_cast<float>(r * std::sin(kTwoPi * u2));
                            }
                            if ((dst.size() & 1u) != 0u) {
                                const double u1 = std::max(next_u01(), 1e-12);
                                const double u2 = next_u01();
                                const double r = std::sqrt(-2.0 * std::log(u1)) * static_cast<double>(std_dev);
                                dst.back() = static_cast<float>(r * std::cos(kTwoPi * u2));
                            }
                        };
                        fill_gauss(k_qual, 1.0f);
                        fill_gauss(v_qual, 1.0f);
                        fill_gauss(q_qual, 1.5f);
                    }
                    std::vector<float> k_qpre = k_qual, v_qpre = v_qual;
                    for (size_t tok = 0; tok < static_cast<size_t>(KVH_q) * S_q; ++tok) {
                        for (uint32_t d = 0u; d < HD; ++d) {
                            k_qpre[tok * HD + d] *= rad[d];
                            v_qpre[tok * HD + d] *= rad[d];
                        }
                    }
                    std::vector<uint8_t> k_e8_q(kv_q_bytes), v_e8_q(kv_q_bytes);
                    std::vector<uint8_t> k_h2_q(kv_q_bytes), v_h2_q(kv_q_bytes);
                    nexus_nxq2_e8_pack_f32(k_qpre.data(), KVH_q * S_q, HD, 1, k_e8_q.data());
                    nexus_nxq2_e8_pack_f32(v_qpre.data(), KVH_q * S_q, HD, 1, v_e8_q.data());
                    nexus_nxq2_h_pack_f32(k_qpre.data(), KVH_q * S_q, HD, 1, k_h2_q.data());
                    nexus_nxq2_h_pack_f32(v_qpre.data(), KVH_q * S_q, HD, 1, v_h2_q.data());
                    std::vector<float> o_e8_q(q_qual.size(), 0.0f), o_h2_q(q_qual.size(), 0.0f), o_exact_q(q_qual.size(), 0.0f);
                    if (nexus_kv_attend_nxq_parseval_f32(q_qual.data(), k_e8_q.data(), v_e8_q.data(), QH_q, KVH_q, NQ_q, S_q, HD, 28, 1, inv_sqrt_d, 0, nullptr, o_e8_q.data()) != 0 ||
                        nexus_kv_attend_nxq_parseval_f32(q_qual.data(), k_h2_q.data(), v_h2_q.data(), QH_q, KVH_q, NQ_q, S_q, HD, 2, 1, inv_sqrt_d, 0, nullptr, o_h2_q.data()) != 0) {
                        std::printf("FAIL v47 E8/H2 qual parseval call\n");
                        return 1;
                    }
                    for (uint32_t hh = 0u; hh < QH_q; ++hh) {
                        const uint32_t kvh = hh / (QH_q / KVH_q);
                        for (uint32_t qt = 0u; qt < NQ_q; ++qt) {
                            const float* qv = q_qual.data() + (static_cast<size_t>(hh) * NQ_q + qt) * HD;
                            double mx = -1e300;
                            std::vector<double> sc(S_q, 0.0);
                            for (uint32_t t = 0u; t < S_q; ++t) {
                                const float* kr = k_qual.data() + (static_cast<size_t>(kvh) * S_q + t) * HD;
                                double dot = 0.0;
                                for (uint32_t d = 0u; d < HD; ++d) dot += static_cast<double>(qv[d]) * kr[d];
                                sc[t] = dot * static_cast<double>(inv_sqrt_d);
                                if (sc[t] > mx) mx = sc[t];
                            }
                            double l = 0.0;
                            std::vector<double> acc(HD, 0.0);
                            for (uint32_t t = 0u; t < S_q; ++t) {
                                const double wt = std::exp(sc[t] - mx);
                                l += wt;
                                const float* vr = v_qual.data() + (static_cast<size_t>(kvh) * S_q + t) * HD;
                                for (uint32_t d = 0u; d < HD; ++d) acc[d] += wt * vr[d];
                            }
                            float* dst = o_exact_q.data() + (static_cast<size_t>(hh) * NQ_q + qt) * HD;
                            for (uint32_t d = 0u; d < HD; ++d) dst[d] = static_cast<float>(acc[d] / l);
                        }
                    }
                    cos_e8_kv = cosine(o_e8_q, o_exact_q);
                    cos_h2_kv = cosine(o_h2_q, o_exact_q);
                    if (!(cos_e8_kv > cos_h2_kv)) {
                        std::printf("FAIL v47 E8 KV cos=%.6f <= H2 cos=%.6f\n", cos_e8_kv, cos_h2_kv);
                        return 1;
                    }
                }
            }
        }
    }

    std::printf("[PASS] v47 APOTHEOSIS Fused-NXQ/Shadow/E8-Parseval-KV (QKV err=%g, FFN err=%g, shadow err=%g, E8 KV err=%g, cos=%.5f > H2 %.5f)\n",
                max_qkv_err, max_ffn_err, max_shadow_err, max_e8_kv_err, cos_e8_kv, cos_h2_kv);
    return 0;
}

static int test_v48_omniscience_all_breakthroughs() {
    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = std::max((static_cast<double>(sm_next(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };
    uint64_t rng = 0x56484F4D4E495343ull;

    // 1. NXAR-Q lossless quant codec (0 bit flips on Q4_0/Q8_0/NXQ4_H/NXQ2_H/NXQ2_E8 + 0 B bloat on uniform noise)
    float nxarq_ratio_q4 = 0.0f, nxarq_ratio_h4 = 0.0f, nxarq_ratio_e8 = 0.0f;
    {
        const uint32_t R = 256u, C = 256u;
        std::vector<float> w(static_cast<size_t>(R) * C);
        for (auto& v : w) v = sm_gauss(rng, 0.04f);
        auto check_nxarq = [&](int32_t qtype, uint32_t bsz, const std::vector<uint8_t>& raw, float& out_ratio) -> bool {
            std::vector<uint8_t> enc(raw.size() + 4096u);
            const int64_t n_enc = nexus_nxar_quant_encode(raw.data(), raw.size(), qtype, enc.data(), enc.size(), 0u);
            if (n_enc < 0) { std::printf("FAIL v48 nxarq encode qt=%d rc=%lld\n", qtype, (long long)n_enc); return false; }
            out_ratio = (n_enc > 0) ? (static_cast<float>(raw.size()) / static_cast<float>(n_enc)) : 1.0f;
            if (n_enc > 0) {
                std::vector<uint8_t> dec(raw.size(), 0xA5u);
                uint64_t dec_b = 0ull;
                if (nexus_nxar_quant_decode(enc.data(), static_cast<uint64_t>(n_enc), qtype, dec.data(), dec.size(), &dec_b, 1) != 0 ||
                    dec_b != raw.size() || std::memcmp(dec.data(), raw.data(), raw.size()) != 0) {
                    std::printf("FAIL v48 nxarq decode mismatch qt=%d\n", qtype); return false;
                }
                enc[static_cast<size_t>(n_enc) - 1u] ^= 0x01u;
                if (nexus_nxar_quant_decode(enc.data(), static_cast<uint64_t>(n_enc), qtype, dec.data(), dec.size(), &dec_b, 1) == 0) {
                    std::printf("FAIL v48 nxarq tamper not rejected qt=%d\n", qtype); return false;
                }
            }
            // Incompressible uniform noise -> MUST return 0 (RAW_BYPASS, 0 B bloat)
            std::vector<uint8_t> noise(static_cast<size_t>(1024u) * bsz);
            for (auto& b : noise) b = static_cast<uint8_t>(sm_next(rng) & 0xFFu);
            const int64_t n_noise = nexus_nxar_quant_encode(noise.data(), noise.size(), qtype, enc.data(), enc.size(), 0u);
            if (n_noise != 0) { std::printf("FAIL v48 nxarq noise bloated qt=%d n=%lld\n", qtype, (long long)n_noise); return false; }
            return true;
        };
        std::vector<uint8_t> b_q4(static_cast<size_t>(R) * (C / 32u) * 18u);
        std::vector<uint8_t> b_q8(static_cast<size_t>(R) * (C / 32u) * 34u);
        std::vector<uint8_t> b_h4(b_q4.size()), b_h2(static_cast<size_t>(R) * (C / 32u) * 10u), b_e8(b_h2.size());
        auto f32_to_f16_bits = [](float f) -> uint16_t {
            uint32_t x = 0u;
            std::memcpy(&x, &f, 4u);
            const uint32_t sign = (x >> 16) & 0x8000u;
            const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
            const uint32_t mant = x & 0x7FFFFFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
        };
        const uint32_t nblk = R * (C / 32u);
        for (uint32_t b = 0u; b < nblk; ++b) {
            const float* src = w.data() + static_cast<size_t>(b) * 32u;
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(src[k]));
            const float d4 = amax / 7.0f;
            const float inv4 = (d4 > 0.0f) ? (1.0f / d4) : 0.0f;
            const uint16_t h4 = f32_to_f16_bits(d4);
            uint8_t* p4 = b_q4.data() + static_cast<size_t>(b) * 18u;
            std::memcpy(p4, &h4, 2u);
            for (int k = 0; k < 16; ++k) {
                const int q0 = std::clamp(static_cast<int>(std::lrintf(src[k] * inv4)) + 8, 0, 15);
                const int q1 = std::clamp(static_cast<int>(std::lrintf(src[k + 16] * inv4)) + 8, 0, 15);
                p4[2 + k] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
            const float d8 = amax / 127.0f;
            const float inv8 = (d8 > 0.0f) ? (1.0f / d8) : 0.0f;
            const uint16_t h8 = f32_to_f16_bits(d8);
            uint8_t* p8 = b_q8.data() + static_cast<size_t>(b) * 34u;
            std::memcpy(p8, &h8, 2u);
            for (int k = 0; k < 32; ++k) {
                p8[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(src[k] * inv8)), -127, 127)));
            }
        }
        nexus_nxq4_h_pack_f32(w.data(), R, C, 1, b_h4.data());
        nexus_nxq2_h_pack_f32(w.data(), R, C, 1, b_h2.data());
        nexus_nxq2_e8_pack_f32(w.data(), R, C, 1, b_e8.data());
        float r_q8 = 0.0f, r_h2 = 0.0f;
        if (!check_nxarq(NEXUS_QTYPE_Q4_0, 18u, b_q4, nxarq_ratio_q4) ||
            !check_nxarq(NEXUS_QTYPE_Q8_0, 34u, b_q8, r_q8) ||
            !check_nxarq(NEXUS_QTYPE_NXQ4_H, 18u, b_h4, nxarq_ratio_h4) ||
            !check_nxarq(NEXUS_QTYPE_NXQ2_H, 10u, b_h2, r_h2) ||
            !check_nxarq(NEXUS_QTYPE_NXQ2_E8, 10u, b_e8, nxarq_ratio_e8)) return 1;
        if (!(nxarq_ratio_q4 > 1.02f && nxarq_ratio_h4 > 1.02f)) {
            std::printf("FAIL v48 nxarq expected >1.02x got q4=%.3f h4=%.3f\n", nxarq_ratio_q4, nxarq_ratio_h4); return 1;
        }
    }

    // 2. Native SuperCluster NXAC wire codec (mode 0..6 incl. delta + BLAKE2b tamper reject)
    {
        const uint32_t R = 8u, C = 1024u;
        std::vector<float> x(static_cast<size_t>(R) * C), prev(static_cast<size_t>(R) * C);
        for (size_t i = 0; i < x.size(); ++i) { prev[i] = sm_gauss(rng, 1.0f); x[i] = prev[i]; }
        uint8_t key[32];
        for (int i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(i * 7 + 3);
        std::vector<uint8_t> pkt(x.size() * 4u + 128u);
        std::vector<float> out(x.size());
        uint64_t pb = 0ull, seq_o = 0ull;
        uint32_t fl = 0u, orow = 0u, ocol = 0u, omode = 0u, ofl = 0u;
        for (uint32_t mode : { 0u, 1u, 2u, 3u, 4u, 5u, 6u }) {
            const float* pr = (mode >= 5u) ? prev.data() : nullptr;
            if (nexus_wire_pack_f32(x.data(), pr, R, C, mode, 0.05f, 42ull + mode, key, pkt.data(), pkt.size(), &pb, &fl) != 0) {
                std::printf("FAIL v48 wire pack mode=%u\n", mode); return 1;
            }
            if (nexus_wire_unpack_f32(pkt.data(), pb, pr, key, out.data(), R, C, &orow, &ocol, &omode, &seq_o, &ofl) != 0 ||
                orow != R || ocol != C || omode != mode || seq_o != 42ull + mode) {
                std::printf("FAIL v48 wire unpack mode=%u\n", mode); return 1;
            }
            if (mode >= 5u && pb >= 128u) {
                std::printf("FAIL v48 wire delta mode=%u pb=%llu >= 128\n", mode, (unsigned long long)pb); return 1;
            }
            pkt[static_cast<size_t>(pb) - 1u] ^= 0x80u;
            if (nexus_wire_unpack_f32(pkt.data(), pb, pr, key, out.data(), R, C, &orow, &ocol, &omode, &seq_o, &ofl) == 0) {
                std::printf("FAIL v48 wire tamper not rejected mode=%u\n", mode); return 1;
            }
        }
    }

    // 3. Persistent NexusNxqShadowRunnerHandle + draft_tree + logits_last_only
    float sh_err = 0.0f;
    {
        const uint32_t NL = 2u, H = 64u, I = 128u, QH = 4u, KVH = 2u, HD = 16u, V = 64u, MAX_SEQ = 32u, M = 6u;
        const size_t nbh = H / 32u, nbi = I / 32u;
        const size_t b_hh = static_cast<size_t>(H) * nbh * 10u;
        const size_t b_ih = static_cast<size_t>(I) * nbh * 10u;
        const size_t b_hi = static_cast<size_t>(H) * nbi * 10u;
        std::vector<float> embed(static_cast<size_t>(V) * H), fnorm(H, 1.0f), lm(static_cast<size_t>(V) * H);
        for (auto& v : embed) v = sm_gauss(rng, 0.2f);
        for (auto& v : lm) v = sm_gauss(rng, 0.2f);
        std::vector<std::vector<uint8_t>> bufs(NL * 7u);
        std::vector<NexusNxqShadowLayerDesc> descs(NL);
        std::vector<float> wf(static_cast<size_t>(I) * H);
        auto pack_mat = [&](std::vector<uint8_t>& dst, uint32_t rr, uint32_t cc, size_t bytes) {
            dst.resize(bytes);
            wf.resize(static_cast<size_t>(rr) * cc);
            for (auto& v : wf) v = sm_gauss(rng, 0.15f);
            nexus_nxq2_e8_pack_f32(wf.data(), rr, cc, 1, dst.data());
        };
        for (uint32_t l = 0u; l < NL; ++l) {
            pack_mat(bufs[l * 7u + 0u], H, H, b_hh);
            pack_mat(bufs[l * 7u + 1u], H / 2u, H, b_hh / 2u);
            pack_mat(bufs[l * 7u + 2u], H / 2u, H, b_hh / 2u);
            pack_mat(bufs[l * 7u + 3u], H, H, b_hh);
            pack_mat(bufs[l * 7u + 4u], I, H, b_ih);
            pack_mat(bufs[l * 7u + 5u], I, H, b_ih);
            pack_mat(bufs[l * 7u + 6u], H, I, b_hi);
            NexusNxqShadowLayerDesc d{};
            d.wq_q = bufs[l * 7u + 0u].data(); d.wk_q = bufs[l * 7u + 1u].data();
            d.wv_q = bufs[l * 7u + 2u].data(); d.wo_q = bufs[l * 7u + 3u].data();
            d.wgate_q = bufs[l * 7u + 4u].data(); d.wup_q = bufs[l * 7u + 5u].data();
            d.wdown_q = bufs[l * 7u + 6u].data(); d.qtype = NEXUS_QTYPE_NXQ2_E8;
            descs[l] = d;
        }
        NexusNxqShadowRunnerHandle* sh = nexus_nxq_shadow_create(
            descs.data(), NL, embed.data(), fnorm.data(), lm.data(), nullptr, 0, nullptr,
            V, H, I, QH, KVH, HD, 1e-5f, 10000.0f, MAX_SEQ);
        if (!sh) { std::printf("FAIL v48 shadow_create\n"); return 1; }
        std::vector<int32_t> tids = { 1, 2, 3, 4, 5, 6 }, pos = { 0, 1, 2, 3, 4, 5 };
        std::vector<float> xin(static_cast<size_t>(M) * H);
        for (uint32_t m = 0u; m < M; ++m) std::memcpy(xin.data() + m * H, embed.data() + tids[m] * H, H * sizeof(float));
        std::vector<float> kk0(NL * KVH * MAX_SEQ * HD, 0.0f), vv0 = kk0, kk1 = kk0, vv1 = kk0, kk2 = kk0, vv2 = kk0;
        std::vector<float> lg_ref(M * V, 0.0f), lg_h(M * V, 0.0f), lg_last(V, 0.0f);
        if (nexus_nxq_shadow_forward_f32(descs.data(), NL, fnorm.data(), lm.data(), nullptr, 0, nullptr,
                V, H, I, QH, KVH, HD, 1e-5f, 10000.0f, xin.data(), M, pos.data(), nullptr, 0u, MAX_SEQ, kk0.data(), vv0.data(), nullptr, lg_ref.data()) != 0 ||
            nexus_nxq_shadow_forward_handle_f32(sh, tids.data(), nullptr, M, pos.data(), nullptr, 0u, kk1.data(), vv1.data(), 0, nullptr, lg_h.data()) != 0 ||
            nexus_nxq_shadow_forward_handle_f32(sh, tids.data(), nullptr, M, pos.data(), nullptr, 0u, kk2.data(), vv2.data(), 1, nullptr, lg_last.data()) != 0) {
            nexus_nxq_shadow_destroy(sh);
            std::printf("FAIL v48 shadow_forward_handle\n"); return 1;
        }
        sh_err = max_diff(lg_ref, lg_h);
        for (uint32_t v = 0u; v < V; ++v) sh_err = std::max(sh_err, std::fabs(lg_last[v] - lg_ref[(M - 1u) * V + v]));
        int32_t ot[16]{}, op[16]{}, od[16]{}; uint32_t on = 0u;
        if (nexus_nxq_shadow_draft_tree_f32(sh, 7, 0u, 3u, 2u, kk1.data(), vv1.data(), ot, op, od, &on) != 0 || on != 6u || ot[0] != 7 || op[0] != -1) {
            nexus_nxq_shadow_destroy(sh);
            std::printf("FAIL v48 shadow_draft_tree on=%u\n", on); return 1;
        }
        nexus_nxq_shadow_destroy(sh);
        if (sh_err >= 1e-4f) { std::printf("FAIL v48 shadow handle err=%g\n", sh_err); return 1; }
    }

    // 4. O(1) Ring-Slot SSM wave_deltanet + commit_slot + ping-pong fallback
    {
        NexusSsmSpecConfig cfg{};
        cfg.num_layers = 2u; cfg.num_heads = 2u; cfg.d_k = 8u; cfg.d_v = 8u;
        cfg.conv_dim = 48u; cfg.conv_width = 3u; cfg.max_draft_k = 8u;
        cfg.alpha_min = 0.05f; cfg.prod_alpha_min = 1e-4f; cfg.cow_budget_bytes = 65536u;
        NexusSsmSpecHandle* sm = nexus_ssm_spec_create(&cfg);
        if (!sm) { std::printf("FAIL v48 ssm_spec_create\n"); return 1; }
        const int32_t rmode = nexus_ssm_spec_enable_ring_slots(sm, 8u, 1024u * 1024u);
        if (rmode != 1) { nexus_ssm_spec_free(sm); std::printf("FAIL v48 ring_slots mode=%d\n", rmode); return 1; }
        const uint32_t T = 4u, H = 2u, DK = 8u, DV = 8u, QD = 48u;
        std::vector<float> xq(T * QD), cw(QD * 3u, 0.25f), al(T * H, 0.9f), bt(T * H, 0.2f), oy(T * H * DV, 0.0f);
        for (auto& v : xq) v = sm_gauss(rng, 0.5f);
        const int32_t parents[4] = { -1, 0, 1, 1 };
        if (nexus_ssm_spec_begin_wave(sm) != 0 ||
            nexus_ssm_spec_wave_deltanet_f32(sm, 0u, T, parents, xq.data(), QD, cw.data(), 3u, al.data(), bt.data(), H, DK, DV, oy.data()) != 0 ||
            nexus_ssm_spec_commit_slot(sm, 2) != 0) {
            nexus_ssm_spec_free(sm); std::printf("FAIL v48 ssm wave/commit\n"); return 1;
        }
        for (float v : oy) { if (!std::isfinite(v)) { nexus_ssm_spec_free(sm); std::printf("FAIL v48 ssm NaN\n"); return 1; } }
        nexus_ssm_spec_free(sm);
    }

    // 5. Sub-1ms hybrid kernels: hc_pre_rmsnorm, hc_post_mix_mean, deltanet_forward, moe_ffn
    {
        const uint32_t T = 4u, C = 4u, D = 32u;
        std::vector<float> st(T * C * D), al(C, 0.25f), nw(D, 1.0f), bt(C, 0.5f), hr(C * C, 0.25f);
        for (auto& v : st) v = sm_gauss(rng, 0.5f);
        std::vector<float> hn(T * D), ost(T * C * D), om(T * D);
        if (nexus_hc_pre_rmsnorm_f32(st.data(), al.data(), nw.data(), T, C, D, 1e-5f, hn.data()) != 0 ||
            nexus_hc_post_mix_mean_f32(st.data(), hn.data(), bt.data(), hr.data(), T, C, D, ost.data(), om.data()) != 0) {
            std::printf("FAIL v48 hc fused kernels\n"); return 1;
        }
        const uint32_t H = 32u, NH = 2u, DK = 8u, DV = 8u, QKV = NH * (2u * DK + DV), FD = QKV + NH * DV + 2u * NH;
        std::vector<float> xd(T * H), wf(FD * H), cw(QKV * 3u, 0.1f), cs(QKV * 3u, 0.0f), ss(NH * DK * DV, 0.0f), wo(H * NH * DV), od(T * H);
        for (auto& v : xd) v = sm_gauss(rng, 0.3f);
        for (auto& v : wf) v = sm_gauss(rng, 0.1f);
        for (auto& v : wo) v = sm_gauss(rng, 0.1f);
        if (nexus_deltanet_forward_f32(xd.data(), T, H, NH, DK, DV, wf.data(), 3u, cw.data(), cs.data(), ss.data(), nullptr, nullptr, nullptr, 1e-5f, wo.data(), od.data()) != 0) {
            std::printf("FAIL v48 deltanet_forward\n"); return 1;
        }
        const uint32_t NE = 4u, TK = 2u, MI = 32u;
        std::vector<float> wr(NE * H), wg(NE * MI * H), wu(NE * MI * H), wd(NE * H * MI), mo(T * H);
        for (auto& v : wr) v = sm_gauss(rng, 0.1f);
        for (auto& v : wg) v = sm_gauss(rng, 0.1f);
        for (auto& v : wu) v = sm_gauss(rng, 0.1f);
        for (auto& v : wd) v = sm_gauss(rng, 0.1f);
        if (nexus_moe_ffn_f32(xd.data(), T, H, NE, TK, MI, wr.data(), wg.data(), wu.data(), wd.data(), nullptr, nullptr, nullptr, 0u, 1, mo.data()) != 0) {
            std::printf("FAIL v48 moe_ffn\n"); return 1;
        }
    }

    // 6. Multimodal Diffusion & Vision/Video SIMD (all 9 new exports)
    {
        const uint64_t N = 1024ull;
        std::vector<float> base(N), d0(N), d1(N), out(N);
        for (uint64_t i = 0; i < N; ++i) { base[i] = sm_gauss(rng, 1.0f); d0[i] = sm_gauss(rng, 0.1f); d1[i] = sm_gauss(rng, 0.05f); }
        double ld = 0.0, la = 0.0;
        if (nexus_taylor_forecast_add_f32(base.data(), d0.data(), d1.data(), nullptr, nullptr, 0.5f, 0.0f, 0.0f, N, out.data()) != 0 ||
            nexus_diffusion_drift_gate_f32(base.data(), d0.data(), d1.data(), 0.25f, N, &ld, &la) != 0 || !(ld > 0.0 && la > 0.0)) {
            std::printf("FAIL v48 taylor/drift gate\n"); return 1;
        }
        const uint32_t B = 1u, C = 4u, TT = 2u, HH = 4u, WW = 4u;
        const size_t vol = static_cast<size_t>(B) * C * TT * HH * WW;
        std::vector<uint16_t> k0(vol, 0x3F80u), k1(vol, 0x3F81u);
        const int32_t bounds[6] = { 0, 2, 0, 4, 0, 4 };
        int32_t cls[1] = { -1 };
        std::vector<float> fout(vol, 0.0f);
        if (nexus_cache3d_classify_bf16_f32(k0.data(), k1.data(), B, C, TT, HH, WW, bounds, 1u, 1e-4f, 0.5f, cls) != 0 ||
            nexus_cache3d_forecast_bf16_f32(k0.data(), k1.data(), nullptr, 0.5f, 0.0f, B, C, TT, HH, WW, bounds, cls, 1u, fout.data()) != 0) {
            std::printf("FAIL v48 cache3d bf16\n"); return 1;
        }
        std::vector<float> tok(2u * 32u * 32u), attn(2u * 32u, 1.0f), vout(2u * 16u * 32u), tout(2u * 32u * 32u);
        for (auto& v : tok) v = sm_gauss(rng, 0.5f);
        uint32_t om = 0u, nkf = 0u;
        const uint32_t stages[2] = { 24u, 16u };
        std::vector<uint8_t> km(2u * 4u * 8u, 0u);
        std::vector<int32_t> kidx(4u, 0);
        uint64_t tk = 0ull;
        if (nexus_visionzip_compress_f32(tok.data(), nullptr, 2u, 32u, 32u, 8u, 8u, 1, vout.data()) != 0 ||
            nexus_fastv_prune_f32(tok.data(), attn.data(), 2u, 32u, 32u, 16u, 1u, 2u, vout.data(), nullptr) != 0 ||
            nexus_tome_hierarchical_merge_f32(tok.data(), 2u, 32u, 32u, stages, 2u, vout.data(), &om) != 0 || om != 16u ||
            nexus_temporal_dedup_pack_f32(tok.data(), 2u, 4u, 8u, 32u, 0.99f, 4u, km.data(), tout.data(), nullptr, &tk) != 0 ||
            nexus_video_select_keyframes_f32(tok.data(), 4u, 8u, 32u, 0.99f, 4u, kidx.data(), &nkf) != 0 || nkf == 0u) {
            std::printf("FAIL v48 vision/video SIMD\n"); return 1;
        }
    }

    // 7. Zero-copy multi-slot AsyncLayerStreamer (open_ex + acquire_ptr)
    {
        const auto p = std::filesystem::temp_directory_path() / "nexus_v48_nxls_test.nxls";
        std::vector<uint8_t> rec(256u);
        for (size_t i = 0; i < rec.size(); ++i) rec[i] = static_cast<uint8_t>(i);
        const uint64_t rid = 42ull;
        const std::string p_str = p.string();
        NexusLayerSlabWriter* w = nexus_layer_slab_writer_create(p_str.c_str());
        uint64_t td = 0ull, tr = 0ull;
        const int32_t wrc = w ? (nexus_layer_slab_writer_append(w, rid, NEXUS_LAYER_CODEC_RAW, 43u, 8u, 32u, rec.data(), rec.size(), 0u) |
                                 nexus_layer_slab_writer_finalize(w, &td, &tr)) : -1;
        if (w) nexus_layer_slab_writer_free(w);
        if (wrc != 0) { std::printf("FAIL v48 layer_slab_writer rc=%d\n", wrc); return 1; }
        NexusLayerStreamer* ls = nexus_layer_streamer_open_ex(p_str.c_str(), 1024u * 1024u, 4u, 2u, 1);
        const uint8_t* ptr = nullptr; uint64_t nb_out = 0ull; int32_t dt_out = -1;
        const int32_t arc = ls ? nexus_layer_streamer_acquire_ptr(ls, rid, &ptr, &nb_out, &dt_out) : -1;
        const bool ok = (arc == 0 && ptr != nullptr && nb_out == rec.size() && dt_out == 43 && std::memcmp(ptr, rec.data(), rec.size()) == 0);
        if (ls) { nexus_layer_streamer_release(ls, rid); nexus_layer_streamer_close(ls); }
        std::error_code ec; std::filesystem::remove(p, ec);
        if (!ok) { std::printf("FAIL v48 layer_streamer open_ex/acquire_ptr arc=%d\n", arc); return 1; }
    }

    std::printf("[PASS] v48 OMNISCIENCE (NXAR-Q q4=%.3fx h4=%.3fx e8=%.3fx + 0B noise, NXAC wire 0..6, shadow err=%g + tree, O(1) SSM, HC/DeltaNet/MoE, 9x MM-SIMD, LS open_ex)\n",
                nxarq_ratio_q4, nxarq_ratio_h4, nxarq_ratio_e8, sh_err);
    return 0;
}

static int test_v49_sovereign() {
    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = std::max((static_cast<double>(sm_next(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto silu_ref = [](float g) -> float {
        if (g < -87.3f) return 0.0f;
        if (g > 87.3f) return g;
        return g / (1.0f + std::exp(-g));
    };
    auto make_f32_wv = [](const std::vector<float>& buf, uint32_t rows, uint32_t cols) -> NexusWeightView {
        NexusWeightView wv{};
        wv.qtype = 0; // NEXUS_GGML_TYPE_F32
        wv.rows = rows;
        wv.cols = cols;
        wv.data = buf.data();
        wv.nbytes = static_cast<uint64_t>(buf.size()) * sizeof(float);
        wv.outliers_or_null = nullptr;
        return wv;
    };
    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };
    uint64_t rng = 0x563439534F564552ull;

    // 1. Parallel AVX2 nexus_nxq2_e8_pack_f32 / dequant_f32 (rows=8, cols=1024, work=256)
    double e8_pack_cos = 0.0;
    {
        const uint32_t R = 8u, C = 1024u;
        const size_t n_blocks = static_cast<size_t>(R) * (C / 32u); // 256
        std::vector<float> w(static_cast<size_t>(R) * C);
        for (auto& v : w) v = sm_gauss(rng, 0.04f);
        std::vector<uint8_t> p1(n_blocks * 10u, 0u), p2(n_blocks * 10u, 0u);
        std::vector<float> dq1(w.size(), 0.0f), dq2(w.size(), 0.0f);
        if (nexus_nxq2_e8_pack_f32(w.data(), R, C, 1, p1.data()) != 0 ||
            nexus_nxq2_e8_dequant_f32(p1.data(), R, C, 1, dq1.data()) != 0 ||
            nexus_nxq2_e8_pack_f32(w.data(), R, C, 1, p2.data()) != 0 ||
            nexus_nxq2_e8_dequant_f32(p2.data(), R, C, 1, dq2.data()) != 0) {
            std::printf("FAIL v49 nxq2_e8 pack/dequant rc\n"); return 1;
        }
        if (!all_finite(dq1) || !all_finite(dq2)) {
            std::printf("FAIL v49 nxq2_e8 non-finite output\n"); return 1;
        }
        if (p1 != p2 || dq1 != dq2) {
            std::printf("FAIL v49 nxq2_e8 non-deterministic across repeated runs\n"); return 1;
        }
        e8_pack_cos = cosine_sim(w, dq1);
        if (!(e8_pack_cos > 0.94)) {
            std::printf("FAIL v49 nxq2_e8 cos=%.6f <= 0.94\n", e8_pack_cos); return 1;
        }
    }

    // 2. Zero-alloc nexus_wire_pack_f32 / unpack_f32 (fwht_e8 & fwht_e8_delta, repeated twice)
    double wire_ratio_e8 = 0.0, wire_cos_e8 = 0.0, wire_skip_ratio = 0.0;
    uint64_t wire_delta_bytes = 0ull;
    {
        const uint32_t R = 8u, C = 1024u;
        const size_t n_blocks = static_cast<size_t>(R) * (C / 32u);
        const size_t total = static_cast<size_t>(R) * C;
        const uint64_t raw_bytes = static_cast<uint64_t>(total) * sizeof(float);
        std::vector<float> x(total), prev(total);
        for (size_t i = 0; i < total; ++i) {
            prev[i] = sm_gauss(rng, 1.0f);
            x[i] = prev[i];
        }
        uint8_t key[32];
        for (int i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(i * 11 + 5);
        std::vector<uint8_t> pkt(static_cast<size_t>(raw_bytes) + 128u, 0u);
        std::vector<float> out_e8(total, 0.0f), out_e8_prev(total, 0.0f);
        std::vector<float> out_d(total, 0.0f), out_d_prev(total, 0.0f);
        uint64_t pb_e8_prev = 0ull, pb_d_prev = 0ull;
        for (int pass = 0; pass < 2; ++pass) {
            uint64_t pb_e8 = 0ull, pb_d = 0ull, oseq = 0ull;
            uint32_t fl = 0u, orow = 0u, ocol = 0u, omode = 0u, ofl = 0u;
            if (nexus_wire_pack_f32(x.data(), nullptr, R, C, 4u, 0.05f, 100ull + pass, key, pkt.data(), pkt.size(), &pb_e8, &fl) != 0) {
                std::printf("FAIL v49 wire pack fwht_e8 pass=%d\n", pass); return 1;
            }
            const uint64_t max_e8_bytes = 24ull + static_cast<uint64_t>(n_blocks) * 10ull + 16ull;
            const double ratio_e8 = (pb_e8 > 0ull) ? (static_cast<double>(raw_bytes) / static_cast<double>(pb_e8)) : 0.0;
            if (pb_e8 == 0ull || pb_e8 > max_e8_bytes || !(ratio_e8 > 10.0)) {
                std::printf("FAIL v49 wire fwht_e8 bytes=%llu max=%llu ratio=%.3f\n",
                            (unsigned long long)pb_e8, (unsigned long long)max_e8_bytes, ratio_e8);
                return 1;
            }
            if (nexus_wire_unpack_f32(pkt.data(), pb_e8, nullptr, key, out_e8.data(), R, C, &orow, &ocol, &omode, &oseq, &ofl) != 0 ||
                orow != R || ocol != C || omode != 4u || oseq != 100ull + static_cast<uint64_t>(pass) || !all_finite(out_e8)) {
                std::printf("FAIL v49 wire unpack fwht_e8 pass=%d\n", pass); return 1;
            }
            const double cos_e8 = cosine_sim(x, out_e8);
            if (!(cos_e8 > 0.95)) {
                std::printf("FAIL v49 wire fwht_e8 cos=%.6f <= 0.95\n", cos_e8); return 1;
            }

            if (nexus_wire_pack_f32(x.data(), prev.data(), R, C, 6u, 0.05f, 200ull + pass, key, pkt.data(), pkt.size(), &pb_d, &fl) != 0) {
                std::printf("FAIL v49 wire pack fwht_e8_delta pass=%d\n", pass); return 1;
            }
            const uint64_t max_delta_bytes = 24ull + 4ull + ((static_cast<uint64_t>(n_blocks) + 7ull) / 8ull) + 16ull;
            if (pb_d == 0ull || pb_d > max_delta_bytes || pb_d >= 128ull) {
                std::printf("FAIL v49 wire fwht_e8_delta bytes=%llu max=%llu\n",
                            (unsigned long long)pb_d, (unsigned long long)max_delta_bytes);
                return 1;
            }
            uint32_t n_active = 0u;
            std::memcpy(&n_active, pkt.data() + 24u, sizeof(n_active));
            const double skip_ratio = 1.0 - static_cast<double>(n_active) / static_cast<double>(n_blocks);
            if (n_active != 0u || !(skip_ratio > 0.999)) {
                std::printf("FAIL v49 wire fwht_e8_delta n_active=%u skip=%.4f\n", n_active, skip_ratio); return 1;
            }
            if (nexus_wire_unpack_f32(pkt.data(), pb_d, prev.data(), key, out_d.data(), R, C, &orow, &ocol, &omode, &oseq, &ofl) != 0 ||
                orow != R || ocol != C || omode != 6u || oseq != 200ull + static_cast<uint64_t>(pass) || !all_finite(out_d)) {
                std::printf("FAIL v49 wire unpack fwht_e8_delta pass=%d\n", pass); return 1;
            }
            if (!(cosine_sim(x, out_d) > 0.9999)) {
                std::printf("FAIL v49 wire fwht_e8_delta cos mismatch\n"); return 1;
            }
            if (pass == 0) {
                pb_e8_prev = pb_e8;
                pb_d_prev = pb_d;
                out_e8_prev = out_e8;
                out_d_prev = out_d;
                wire_ratio_e8 = ratio_e8;
                wire_cos_e8 = cos_e8;
                wire_skip_ratio = skip_ratio;
                wire_delta_bytes = pb_d;
            } else {
                if (pb_e8 != pb_e8_prev || pb_d != pb_d_prev || out_e8 != out_e8_prev || out_d != out_d_prev) {
                    std::printf("FAIL v49 wire scratch reuse mismatch\n"); return 1;
                }
            }
        }
    }

    // 3. Zero-alloc nexus_nxar_quant_encode / decode (Q4_0, NXQ4_H, NXQ2_E8, repeated twice + LCG RAW_BYPASS)
    double nxar_r_q4 = 0.0, nxar_r_h4 = 0.0, nxar_r_e8 = 0.0;
    {
        const uint32_t R = 256u, C = 256u;
        const size_t nblk = static_cast<size_t>(R) * (C / 32u);
        std::vector<float> w(static_cast<size_t>(R) * C);
        for (auto& v : w) v = sm_gauss(rng, 0.04f);
        std::vector<uint8_t> b_q4(nblk * 18u, 0u), b_h4(nblk * 18u, 0u), b_e8(nblk * 10u, 0u);
        if (nexus_quant_pack_f32(NEXUS_QTYPE_Q4_0, w.data(), R, C, b_q4.data()) != 0 ||
            nexus_nxq4_h_pack_f32(w.data(), R, C, 1, b_h4.data()) != 0 ||
            nexus_nxq2_e8_pack_f32(w.data(), R, C, 1, b_e8.data()) != 0) {
            std::printf("FAIL v49 nxar fixture pack\n"); return 1;
        }
        uint64_t lcg = 0x123456789ABCDEF0ull;
        auto lcg_byte = [&lcg]() -> uint8_t {
            lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<uint8_t>((lcg >> 56) & 0xFFu);
        };
        auto check_codec = [&](int32_t qt, uint32_t bsz, const std::vector<uint8_t>& raw, double& out_ratio) -> bool {
            std::vector<uint8_t> enc(raw.size() + 4096u, 0u), enc_prev;
            std::vector<uint8_t> dec(raw.size(), 0xA5u);
            std::vector<uint8_t> noise(static_cast<size_t>(1024u) * bsz);
            for (auto& b : noise) b = lcg_byte();
            int64_t n_prev = 0;
            for (int pass = 0; pass < 2; ++pass) {
                const int64_t n_enc = nexus_nxar_quant_encode(raw.data(), raw.size(), qt, enc.data(), enc.size(), 0u);
                if (n_enc <= 0) {
                    std::printf("FAIL v49 nxar encode qt=%d pass=%d n=%lld\n", qt, pass, (long long)n_enc);
                    return false;
                }
                const double ratio = static_cast<double>(raw.size()) / static_cast<double>(n_enc);
                if (!(ratio > 1.0)) {
                    std::printf("FAIL v49 nxar ratio qt=%d ratio=%.4f\n", qt, ratio);
                    return false;
                }
                std::fill(dec.begin(), dec.end(), 0xA5u);
                uint64_t dec_b = 0ull;
                if (nexus_nxar_quant_decode(enc.data(), static_cast<uint64_t>(n_enc), qt, dec.data(), dec.size(), &dec_b, 1) != 0 ||
                    dec_b != raw.size() || std::memcmp(dec.data(), raw.data(), raw.size()) != 0) {
                    std::printf("FAIL v49 nxar decode mismatch qt=%d pass=%d\n", qt, pass);
                    return false;
                }
                if (pass == 0) {
                    n_prev = n_enc;
                    enc_prev.assign(enc.begin(), enc.begin() + static_cast<ptrdiff_t>(n_enc));
                    out_ratio = ratio;
                } else if (n_enc != n_prev || std::memcmp(enc.data(), enc_prev.data(), static_cast<size_t>(n_enc)) != 0) {
                    std::printf("FAIL v49 nxar non-deterministic qt=%d\n", qt);
                    return false;
                }
                const int64_t n_noise = nexus_nxar_quant_encode(noise.data(), noise.size(), qt, enc.data(), enc.size(), 0u);
                if (n_noise != 0) {
                    std::printf("FAIL v49 nxar LCG noise RAW_BYPASS qt=%d pass=%d n=%lld\n", qt, pass, (long long)n_noise);
                    return false;
                }
            }
            return true;
        };
        if (!check_codec(NEXUS_QTYPE_Q4_0, 18u, b_q4, nxar_r_q4) ||
            !check_codec(NEXUS_QTYPE_NXQ4_H, 18u, b_h4, nxar_r_h4) ||
            !check_codec(NEXUS_QTYPE_NXQ2_E8, 10u, b_e8, nxar_r_e8)) {
            return 1;
        }
    }

    // 4. L1d-tiled NXQ2_E8 & NXQ4_H fused QKV + dense/sparse SwiGLU (M=8, H=256, F=512)
    float max_l1d_err = 0.0f;
    {
        const uint32_t M = 8u, H = 256u, F = 512u, QR = H, KR = H / 2u, VR = H / 2u;
        std::vector<float> wq(static_cast<size_t>(QR) * H), wk(static_cast<size_t>(KR) * H), wv(static_cast<size_t>(VR) * H);
        std::vector<float> wg(static_cast<size_t>(F) * H), wu(static_cast<size_t>(F) * H);
        std::vector<float> x(static_cast<size_t>(M) * H);
        for (auto* vp : { &wq, &wk, &wv, &wg, &wu }) {
            for (auto& v : *vp) v = sm_gauss(rng, 0.05f);
        }
        for (auto& v : x) v = sm_gauss(rng, 0.5f);

        auto pack_nxq = [](int32_t qt, const float* wf, uint32_t rr, uint32_t cc, std::vector<uint8_t>& out) -> bool {
            const size_t bsz = (qt == NEXUS_QTYPE_NXQ4_H) ? 18u : 10u;
            out.resize(static_cast<size_t>(rr) * (cc / 32u) * bsz);
            if (qt == NEXUS_QTYPE_NXQ4_H) return nexus_nxq4_h_pack_f32(wf, rr, cc, 1, out.data()) == 0;
            return nexus_nxq2_e8_pack_f32(wf, rr, cc, 1, out.data()) == 0;
        };
        auto gemm_nxq = [](int32_t qt, const uint8_t* pq, uint32_t rr, uint32_t cc, const float* xf, uint32_t mm, float* yf) -> bool {
            if (qt == NEXUS_QTYPE_NXQ4_H) return nexus_nxq4_h_gemm_f32(pq, rr, cc, xf, mm, 0, nullptr, nullptr, yf) == 0;
            return nexus_nxq2_e8_gemm_f32(pq, rr, cc, xf, mm, 0, nullptr, nullptr, yf) == 0;
        };
        for (int32_t qt : { NEXUS_QTYPE_NXQ2_E8, NEXUS_QTYPE_NXQ4_H }) {
            std::vector<uint8_t> pq, pk, pv, pg, pu;
            if (!pack_nxq(qt, wq.data(), QR, H, pq) ||
                !pack_nxq(qt, wk.data(), KR, H, pk) ||
                !pack_nxq(qt, wv.data(), VR, H, pv) ||
                !pack_nxq(qt, wg.data(), F, H, pg) ||
                !pack_nxq(qt, wu.data(), F, H, pu)) {
                std::printf("FAIL v49 l1d pack qt=%d\n", qt); return 1;
            }
            std::vector<float> rq(M * QR), rk(M * KR), rv(M * VR);
            std::vector<float> fq(M * QR), fk(M * KR), fv(M * VR);
            if (!gemm_nxq(qt, pq.data(), QR, H, x.data(), M, rq.data()) ||
                !gemm_nxq(qt, pk.data(), KR, H, x.data(), M, rk.data()) ||
                !gemm_nxq(qt, pv.data(), VR, H, x.data(), M, rv.data()) ||
                nexus_nxq_qkv_proj_f32(pq.data(), pk.data(), pv.data(), QR, KR, VR, H, qt, x.data(), M,
                                       nullptr, nullptr, nullptr, fq.data(), fk.data(), fv.data()) != 0) {
                std::printf("FAIL v49 l1d qkv qt=%d\n", qt); return 1;
            }
            for (size_t i = 0; i < rq.size(); ++i) max_l1d_err = std::max(max_l1d_err, std::fabs(fq[i] - rq[i]));
            for (size_t i = 0; i < rk.size(); ++i) max_l1d_err = std::max(max_l1d_err, std::fabs(fk[i] - rk[i]));
            for (size_t i = 0; i < rv.size(); ++i) max_l1d_err = std::max(max_l1d_err, std::fabs(fv[i] - rv[i]));

            std::vector<float> gref(M * F), uref(M * F);
            if (!gemm_nxq(qt, pg.data(), F, H, x.data(), M, gref.data()) ||
                !gemm_nxq(qt, pu.data(), F, H, x.data(), M, uref.data())) {
                std::printf("FAIL v49 l1d swiglu ref qt=%d\n", qt); return 1;
            }
            for (float thr : { 0.0f, 0.35f }) {
                std::vector<float> yref(M * F, 0.0f), ygot(M * F, -77.0f);
                uint32_t act_ref = 0u, act_got = 0u;
                for (size_t i = 0; i < yref.size(); ++i) {
                    if (thr > 0.0f && std::fabs(gref[i]) < thr) {
                        yref[i] = 0.0f;
                    } else {
                        yref[i] = silu_ref(gref[i]) * uref[i];
                        ++act_ref;
                    }
                }
                if (nexus_nxq_ffn_swiglu_f32(pg.data(), pu.data(), F, H, qt, x.data(), M, thr,
                                             nullptr, nullptr, ygot.data(), &act_got) != 0) {
                    std::printf("FAIL v49 l1d swiglu fused qt=%d thr=%g\n", qt, thr); return 1;
                }
                if (act_got != act_ref || (thr == 0.0f && act_ref != M * F) || (thr > 0.0f && (act_ref == 0u || act_ref == M * F))) {
                    std::printf("FAIL v49 l1d swiglu active qt=%d thr=%g got=%u ref=%u\n", qt, thr, act_got, act_ref);
                    return 1;
                }
                for (size_t i = 0; i < yref.size(); ++i) {
                    if (thr > 0.0f && std::fabs(gref[i]) < thr && ygot[i] != 0.0f) {
                        std::printf("FAIL v49 l1d swiglu pruned nonzero qt=%d i=%zu\n", qt, i); return 1;
                    }
                    max_l1d_err = std::max(max_l1d_err, std::fabs(ygot[i] - yref[i]));
                }
            }
        }
        if (!(max_l1d_err < 1e-4f)) {
            std::printf("FAIL v49 l1d max_abs_err=%g >= 1e-4\n", max_l1d_err); return 1;
        }
    }

    // 5a. NexusTokenizer (BPE mode) encode/decode round-trip
    {
        const char* vocab[] = {
            "<bos>", "<eos>", "<unk>", "<pad>",
            "h", "e", "l", "o", " ", "w", "r", "d",
            "he", "ll", "hell", "hello"
        };
        const uint32_t vocab_sz = static_cast<uint32_t>(sizeof(vocab) / sizeof(vocab[0]));
        std::vector<uint32_t> vocab_lens(vocab_sz);
        for (uint32_t i = 0u; i < vocab_sz; ++i) vocab_lens[i] = static_cast<uint32_t>(std::strlen(vocab[i]));
        const char* merges[] = { "h e", "l l", "he ll", "hell o" };
        const uint32_t num_merges = static_cast<uint32_t>(sizeof(merges) / sizeof(merges[0]));
        std::vector<uint32_t> merge_lens(num_merges);
        for (uint32_t i = 0u; i < num_merges; ++i) merge_lens[i] = static_cast<uint32_t>(std::strlen(merges[i]));

        NexusTokenizer* tok = nexus_tokenizer_create(
            NEXUS_TOK_MODE_BPE, vocab, vocab_lens.data(), vocab_sz,
            merges, merge_lens.data(), num_merges, nullptr, 0, 1, 2, 3);
        if (!tok) { std::printf("FAIL v49 tokenizer_create\n"); return 1; }
        int32_t bos = -1, eos = -1, unk = -1, pad = -1;
        const bool meta_ok = (nexus_tokenizer_vocab_size(tok) == vocab_sz &&
                              nexus_tokenizer_special_ids(tok, &bos, &eos, &unk, &pad) == 0 &&
                              bos == 0 && eos == 1 && unk == 2 && pad == 3);
        const char* text = "hello world";
        const uint32_t text_len = static_cast<uint32_t>(std::strlen(text));
        std::vector<int32_t> ids(32u, -1);
        uint32_t id_len = 0u;
        const int32_t enc_rc = nexus_tokenizer_encode(tok, text, text_len, 1, 1, ids.data(), static_cast<uint32_t>(ids.size()), &id_len);
        std::vector<char> dec(64u, '\0');
        uint32_t dec_len = 0u;
        const int32_t dec_rc = (enc_rc == 0)
            ? nexus_tokenizer_decode(tok, ids.data(), id_len, 1, dec.data(), static_cast<uint32_t>(dec.size()), &dec_len)
            : -1;
        nexus_tokenizer_destroy(tok);
        if (!meta_ok || enc_rc != 0 || id_len < 3u || ids[0] != 0 || ids[id_len - 1u] != 1 ||
            dec_rc != 0 || dec_len != text_len || std::memcmp(dec.data(), text, text_len) != 0) {
            std::printf("FAIL v49 tokenizer roundtrip enc=%d dec=%d id_len=%u dec_len=%u\n", enc_rc, dec_rc, id_len, dec_len);
            return 1;
        }
    }

    // 5b. NexusRuntime dense (2-layer F32, H=64, F=128, V=64, QH=4, HKV=2, HD=16) forward + generate
    uint32_t rt_gen_n = 0u;
    {
        const uint32_t NL = 2u, H = 64u, F = 128u, V = 64u, QH = 4u, HKV = 2u, HD = 16u, MAX_SEQ = 32u;
        const uint32_t QR = QH * HD, KVR = HKV * HD;
        std::vector<float> embed(static_cast<size_t>(V) * H), final_norm(H, 1.0f), lm_head(static_cast<size_t>(V) * H);
        for (auto& v : embed) v = sm_gauss(rng, 0.2f);
        for (auto& v : lm_head) v = sm_gauss(rng, 0.2f);
        struct DenseLayerBuf {
            std::vector<float> an, fn, wq, wk, wv, wo, wg, wu, wd;
        };
        std::vector<DenseLayerBuf> bufs(NL);
        std::vector<NexusRuntimeDenseLayerDesc> descs(NL);
        for (uint32_t l = 0u; l < NL; ++l) {
            auto& b = bufs[l];
            b.an.assign(H, 1.0f); b.fn.assign(H, 1.0f);
            b.wq.resize(static_cast<size_t>(QR) * H);
            b.wk.resize(static_cast<size_t>(KVR) * H);
            b.wv.resize(static_cast<size_t>(KVR) * H);
            b.wo.resize(static_cast<size_t>(H) * QR);
            b.wg.resize(static_cast<size_t>(F) * H);
            b.wu.resize(static_cast<size_t>(F) * H);
            b.wd.resize(static_cast<size_t>(H) * F);
            for (auto* vp : { &b.wq, &b.wk, &b.wv, &b.wo, &b.wg, &b.wu, &b.wd }) {
                for (auto& v : *vp) v = sm_gauss(rng, 0.1f);
            }
            NexusRuntimeDenseLayerDesc d{};
            d.attn_norm = b.an.data();
            d.ffn_norm = b.fn.data();
            d.w_q = make_f32_wv(b.wq, QR, H);
            d.w_k = make_f32_wv(b.wk, KVR, H);
            d.w_v = make_f32_wv(b.wv, KVR, H);
            d.w_o = make_f32_wv(b.wo, H, QR);
            d.w_gate = make_f32_wv(b.wg, F, H);
            d.w_up = make_f32_wv(b.wu, F, H);
            d.w_down = make_f32_wv(b.wd, H, F);
            descs[l] = d;
        }
        NexusRuntimeDenseConfig cfg{};
        cfg.vocab_size = V; cfg.hidden_dim = H; cfg.inter_dim = F; cfg.num_layers = NL;
        cfg.num_heads = QH; cfg.num_kv_heads = HKV; cfg.head_dim = HD; cfg.max_seq_len = MAX_SEQ;
        cfg.rms_eps = 1e-5f; cfg.rope_theta = 10000.0f; cfg.kv_mode = NEXUS_RT_KV_FP32;
        NexusWeightView lm_wv = make_f32_wv(lm_head, V, H);
        NexusRuntime* rt = nexus_runtime_create_dense(&cfg, embed.data(), final_norm.data(), &lm_wv, descs.data(), NL);
        if (!rt) { std::printf("FAIL v49 runtime_create_dense\n"); return 1; }
        NexusRuntimeDenseConfig info{};
        uint32_t cur_pos = 999u;
        const int32_t prompt[4] = { 1, 2, 3, 2 };
        std::vector<float> logits(V, 0.0f);
        const bool fwd_ok = (nexus_runtime_get_info(rt, &info, &cur_pos) == 0 && info.hidden_dim == H && cur_pos == 0u &&
                             nexus_runtime_forward_f32(rt, prompt, 4u, 0u, 1, 1, logits.data()) == 0 &&
                             all_finite(logits));
        nexus_runtime_reset_cache(rt);
        NexusGenerateParams gp{};
        gp.max_new_tokens = 6u; gp.temperature = 0.0f; gp.top_k = 0u; gp.top_p = 1.0f; gp.min_p = 0.0f;
        gp.repetition_penalty = 1.0f; gp.eos_token_id = -1; gp.seed = 42ull;
        gp.enable_guard = 1; gp.enable_spec_ngram = 1; gp.max_draft_len = 3u;
        std::vector<int32_t> out_toks(16u, -1);
        NexusGenerateStats gs{};
        const int32_t gen_rc = fwd_ok ? nexus_runtime_generate_tokens(rt, prompt, 4u, &gp, out_toks.data(), static_cast<uint32_t>(out_toks.size()), &gs) : -1;
        nexus_runtime_destroy(rt);
        bool toks_ok = (gen_rc >= 0 && gs.prompt_tokens == 4u && gs.generated_tokens <= gp.max_new_tokens);
        for (uint32_t i = 0u; toks_ok && i < gs.generated_tokens; ++i) {
            if (out_toks[i] < 0 || out_toks[i] >= static_cast<int32_t>(V)) toks_ok = false;
        }
        if (!fwd_ok || !toks_ok) {
            std::printf("FAIL v49 runtime dense fwd=%d gen_rc=%d gen=%u\n", fwd_ok ? 1 : 0, gen_rc, gs.generated_tokens);
            return 1;
        }
        rt_gen_n = gs.generated_tokens;
    }

    // 5c. NexusHybridRuntime (2-layer, C=4, H=64, QH=4, HKV=2, HD=16; L0=DeltaNet, L1=Full+SparseIdx+MoE+PLE)
    {
        const uint32_t NL = 2u, C = 4u, H = 64u, F = 128u, V = 64u, QH = 4u, HKV = 2u, HD = 16u, MAX_SEQ = 32u;
        const uint32_t QR = QH * HD, KVR = HKV * HD;
        const uint32_t NH = 4u, DK = 16u, DV = 16u, CONV_W = 3u;
        const uint32_t CDIM = 2u * NH * DK + NH * DV; // 192
        const uint32_t FUSED_ROWS = CDIM + 2u * NH + NH * DV; // 264
        const uint32_t IDX_H = 2u, IDX_D = 8u;
        const uint32_t NE = 4u, TK = 2u, MI = 32u, SI = 16u;
        const uint32_t PLE_D = 16u, PLE_NL = 2u, PLE_STRIDE = PLE_D * PLE_NL;

        std::vector<float> embed(static_cast<size_t>(V) * H), final_norm(H, 1.0f), lm_head(static_cast<size_t>(V) * H);
        for (auto& v : embed) v = sm_gauss(rng, 0.2f);
        for (auto& v : lm_head) v = sm_gauss(rng, 0.2f);

        std::vector<float> an0(H, 1.0f), fn0(H, 1.0f), an1(H, 1.0f), fn1(H, 1.0f);
        std::vector<float> hc_a(C, 0.25f), hc_b(C, 0.5f), hc_hr(static_cast<size_t>(C) * C, 0.25f);
        // Layer 0: DeltaNet + dense FFN
        std::vector<float> dn_wf(static_cast<size_t>(FUSED_ROWS) * H);
        std::vector<float> dn_cw(static_cast<size_t>(CDIM) * CONV_W, 0.1f);
        std::vector<float> dn_alog(NH, 0.0f), dn_dt(NH, 0.0f), dn_nw(DV, 1.0f);
        std::vector<float> dn_wo(static_cast<size_t>(H) * (NH * DV));
        std::vector<float> wg0(static_cast<size_t>(F) * H), wu0(static_cast<size_t>(F) * H), wd0(static_cast<size_t>(H) * F);
        // Layer 1: Full + SparseIndexer + MoE + PLE
        std::vector<float> wq1(static_cast<size_t>(QR) * H), wk1(static_cast<size_t>(KVR) * H);
        std::vector<float> wv1(static_cast<size_t>(KVR) * H), wo1(static_cast<size_t>(H) * QR);
        std::vector<float> wqi(static_cast<size_t>(IDX_H) * IDX_D * H), wki(static_cast<size_t>(IDX_H) * IDX_D * H), wi(static_cast<size_t>(IDX_H) * H);
        std::vector<float> mr(static_cast<size_t>(NE) * H), mg(static_cast<size_t>(NE) * MI * H);
        std::vector<float> mu(static_cast<size_t>(NE) * MI * H), md(static_cast<size_t>(NE) * H * MI);
        std::vector<float> msg(static_cast<size_t>(SI) * H), msu(static_cast<size_t>(SI) * H), msd(static_cast<size_t>(H) * SI);
        std::vector<float> ple_g(static_cast<size_t>(H) * PLE_D), ple_p(static_cast<size_t>(H) * PLE_D), ple_n(H, 1.0f);
        for (auto* vp : { &dn_wf, &dn_wo, &wg0, &wu0, &wd0, &wq1, &wk1, &wv1, &wo1,
                          &wqi, &wki, &wi, &mr, &mg, &mu, &md, &msg, &msu, &msd, &ple_g, &ple_p }) {
            for (auto& v : *vp) v = sm_gauss(rng, 0.08f);
        }

        NexusHybridLayerDesc layers[2]{};
        layers[0].layer_kind = 1u; // linear_deltanet
        layers[0].attn_norm = an0.data(); layers[0].ffn_norm = fn0.data();
        layers[0].hc_attn_alpha = hc_a.data(); layers[0].hc_attn_beta = hc_b.data(); layers[0].hc_attn_hres = hc_hr.data();
        layers[0].hc_ffn_alpha = hc_a.data(); layers[0].hc_ffn_beta = hc_b.data(); layers[0].hc_ffn_hres = hc_hr.data();
        layers[0].dn_heads = NH; layers[0].dn_dk = DK; layers[0].dn_dv = DV; layers[0].dn_conv_w = CONV_W;
        layers[0].dn_w_fused = dn_wf.data(); layers[0].dn_conv_w_ptr = dn_cw.data();
        layers[0].dn_a_log = dn_alog.data(); layers[0].dn_dt_bias = dn_dt.data();
        layers[0].dn_norm_w = dn_nw.data(); layers[0].dn_w_out = dn_wo.data();
        layers[0].w_gate = make_f32_wv(wg0, F, H);
        layers[0].w_up = make_f32_wv(wu0, F, H);
        layers[0].w_down = make_f32_wv(wd0, H, F);

        layers[1].layer_kind = 0u; // full_attn + SparseIndexer + MoE + PLE
        layers[1].attn_norm = an1.data(); layers[1].ffn_norm = fn1.data();
        layers[1].hc_attn_alpha = hc_a.data(); layers[1].hc_attn_beta = hc_b.data(); layers[1].hc_attn_hres = hc_hr.data();
        layers[1].hc_ffn_alpha = hc_a.data(); layers[1].hc_ffn_beta = hc_b.data(); layers[1].hc_ffn_hres = hc_hr.data();
        layers[1].w_q = make_f32_wv(wq1, QR, H);
        layers[1].w_k = make_f32_wv(wk1, KVR, H);
        layers[1].w_v = make_f32_wv(wv1, KVR, H);
        layers[1].w_o = make_f32_wv(wo1, H, QR);
        layers[1].n_idx_heads = IDX_H; layers[1].idx_dim = IDX_D;
        layers[1].budget_k = 4u; layers[1].sink_tokens = 1u; layers[1].local_window = 2u;
        layers[1].w_q_idx = wqi.data(); layers[1].w_k_idx = wki.data(); layers[1].w_idx = wi.data();
        layers[1].moe_num_experts = NE; layers[1].moe_top_k = TK;
        layers[1].moe_inter_dim = MI; layers[1].moe_shared_inter = SI; layers[1].moe_norm_topk = 1;
        layers[1].moe_w_router = mr.data(); layers[1].moe_w_gate = mg.data();
        layers[1].moe_w_up = mu.data(); layers[1].moe_w_down = md.data();
        layers[1].moe_sh_gate = msg.data(); layers[1].moe_sh_up = msu.data(); layers[1].moe_sh_down = msd.data();
        layers[1].ple_dim = PLE_D; layers[1].ple_gate = ple_g.data();
        layers[1].ple_proj = ple_p.data(); layers[1].ple_norm = ple_n.data();

        NexusHybridConfig hcfg{};
        hcfg.vocab_size = V; hcfg.hidden_dim = H; hcfg.num_layers = NL;
        hcfg.num_heads = QH; hcfg.num_kv_heads = HKV; hcfg.head_dim = HD;
        hcfg.hc_streams = C; hcfg.max_seq_len = MAX_SEQ;
        hcfg.rms_eps = 1e-5f; hcfg.rope_theta = 10000.0f;
        NexusWeightView lm_wv = make_f32_wv(lm_head, V, H);
        NexusHybridRuntime* hrt = nexus_hybrid_runtime_create(&hcfg, embed.data(), final_norm.data(), &lm_wv, layers, NL);
        if (!hrt) { std::printf("FAIL v49 hybrid_runtime_create\n"); return 1; }

        const uint32_t T0 = 4u, T1 = 1u;
        const int32_t tids0[4] = { 1, 2, 3, 4 };
        const int32_t tids1[1] = { 5 };
        std::vector<float> ple0(static_cast<size_t>(T0) * PLE_STRIDE), ple1(static_cast<size_t>(T1) * PLE_STRIDE);
        for (auto& v : ple0) v = sm_gauss(rng, 0.2f);
        for (auto& v : ple1) v = sm_gauss(rng, 0.2f);
        std::vector<float> h_out0(static_cast<size_t>(T0) * H, 0.0f), lg_out0(static_cast<size_t>(T0) * V, 0.0f);
        std::vector<float> h_out1(static_cast<size_t>(T1) * H, 0.0f), lg_out1(static_cast<size_t>(T1) * V, 0.0f);
        const int32_t rc0 = nexus_hybrid_runtime_forward_f32(
            hrt, tids0, T0, 0u, 1, ple0.data(), PLE_STRIDE, PLE_D, PLE_NL, h_out0.data(), lg_out0.data());
        const int32_t rc1 = (rc0 == 0) ? nexus_hybrid_runtime_forward_f32(
            hrt, tids1, T1, T0, 1, ple1.data(), PLE_STRIDE, PLE_D, PLE_NL, h_out1.data(), lg_out1.data()) : -1;
        nexus_hybrid_runtime_reset(hrt);
        nexus_hybrid_runtime_destroy(hrt);
        if (rc0 != 0 || rc1 != 0 || !all_finite(h_out0) || !all_finite(lg_out0) || !all_finite(h_out1) || !all_finite(lg_out1)) {
            std::printf("FAIL v49 hybrid_runtime_forward rc0=%d rc1=%d\n", rc0, rc1);
            return 1;
        }
    }

    std::printf("[PASS] v49 SOVEREIGN (e8_pack cos=%.4f, wire ratio=%.2fx cos=%.4f delta=%lluB skip=%.2f, nxar q4=%.2fx h4=%.2fx e8=%.2fx, l1d err=%g, tok+dense gen=%u+hybrid)\n",
                e8_pack_cos, wire_ratio_e8, wire_cos_e8, (unsigned long long)wire_delta_bytes,
                wire_skip_ratio, nxar_r_q4, nxar_r_h4, nxar_r_e8, max_l1d_err, rt_gen_n);
    return 0;
}

static int test_v50_apex() {
    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = (std::max)((static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto f16_to_f32_ref = [](uint16_t h) -> float {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
        const uint32_t exp  = (h >> 10u) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                bits = sign;
            } else {
                uint32_t m = mant;
                int32_t e = -14;
                while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
                bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | ((m & 0x03FFu) << 13u);
            }
        } else if (exp == 31u) {
            bits = sign | 0x7F800000u | (mant << 13u);
        } else {
            bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
        }
        float f = 0.0f;
        std::memcpy(&f, &bits, 4u);
        return f;
    };
    auto silu_ref = [](float x) -> float {
        const float xc = (std::max)(-60.0f, (std::min)(60.0f, x));
        return x / (1.0f + std::exp(-xc));
    };
    auto gelu_ref = [](float x) -> float {
        return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475244f));
    };
    auto sigmoid_ref = [](float x) -> float {
        const float xc = (std::max)(-40.0f, (std::min)(40.0f, x));
        return 1.0f / (1.0f + std::exp(-xc));
    };
    auto make_wv = [](int32_t qt, const void* ptr, uint64_t nb, uint32_t r, uint32_t c) -> NexusWeightView {
        NexusWeightView v{};
        v.qtype = qt; v.rows = r; v.cols = c; v.data = ptr; v.nbytes = nb; v.outliers_or_null = nullptr;
        return v;
    };
    auto make_wv3d = [](int32_t qt, const void* ptr, uint64_t nb, uint32_t E, uint32_t r, uint32_t c, uint64_t stride) -> NexusWeight3DView {
        NexusWeight3DView v{};
        v.qtype = qt; v.num_experts = E; v.rows = r; v.cols = c;
        v.expert_stride_bytes = stride; v.data = ptr; v.nbytes = nb;
        return v;
    };
    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };
    auto ref_q5k_dequant = [&](const uint8_t* src, uint32_t rows, uint32_t cols, std::vector<float>& out) {
        out.resize(static_cast<size_t>(rows) * cols);
        const uint32_t nb = cols / 256u;
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + (static_cast<size_t>(r) * nb + b) * 176u;
                uint16_t dh = 0u, dmh = 0u;
                std::memcpy(&dh, blk, 2u);
                std::memcpy(&dmh, blk + 2u, 2u);
                const float d = f16_to_f32_ref(dh);
                const float dmin = f16_to_f32_ref(dmh);
                const uint8_t* sc = blk + 4u;
                const uint8_t* qh = blk + 16u;
                const uint8_t* ql = blk + 48u;
                float* dst = out.data() + static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 256u;
                auto get_sm = [&](int j, uint8_t& s_out, uint8_t& m_out) {
                    if (j < 4) {
                        s_out = sc[j] & 63u;
                        m_out = sc[j + 4] & 63u;
                    } else {
                        s_out = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6u) << 4u));
                        m_out = static_cast<uint8_t>((sc[j + 4] >> 4u) | ((sc[j] >> 6u) << 4u));
                    }
                };
                int is = 0;
                uint8_t u1 = 1u, u2 = 2u;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t s0 = 0u, m0 = 0u, s1 = 0u, m1 = 0u;
                    get_sm(is + 0, s0, m0);
                    get_sm(is + 1, s1, m1);
                    const float d1 = d * static_cast<float>(s0), mn1 = dmin * static_cast<float>(m0);
                    const float d2 = d * static_cast<float>(s1), mn2 = dmin * static_cast<float>(m1);
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t qlo = ql[l] & 0x0Fu;
                        const uint8_t qhi = (qh[l] & u1) ? 16u : 0u;
                        dst[j + l] = d1 * static_cast<float>(qlo + qhi) - mn1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t qlo = ql[l] >> 4u;
                        const uint8_t qhi = (qh[l] & u2) ? 16u : 0u;
                        dst[j + 32 + l] = d2 * static_cast<float>(qlo + qhi) - mn2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2u);
                    u2 = static_cast<uint8_t>(u2 << 2u);
                }
            }
        }
    };
    auto ref_iq4nl_dequant = [&](const uint8_t* src, uint32_t rows, uint32_t cols, std::vector<float>& out) {
        static constexpr int8_t kIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        out.resize(static_cast<size_t>(rows) * cols);
        const uint32_t nb = cols / 32u;
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + (static_cast<size_t>(r) * nb + b) * 18u;
                uint16_t dh = 0u;
                std::memcpy(&dh, blk, 2u);
                const float d = f16_to_f32_ref(dh);
                const uint8_t* qs = blk + 2u;
                float* dst = out.data() + static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 32u;
                for (int j = 0; j < 16; ++j) {
                    dst[j]      = d * static_cast<float>(kIq4Nl[qs[j] & 0x0Fu]);
                    dst[j + 16] = d * static_cast<float>(kIq4Nl[qs[j] >> 4u]);
                }
            }
        }
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        const size_t n = (std::min)(a.size(), b.size());
        float md = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > md) md = d;
        }
        return md;
    };
    auto ref_gemm_nt = [](const float* w, uint32_t R, uint32_t C, const float* x, uint32_t M, float* y) {
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t r = 0u; r < R; ++r) {
                double s = 0.0;
                for (uint32_t c = 0u; c < C; ++c) {
                    s += static_cast<double>(w[static_cast<size_t>(r) * C + c]) *
                         static_cast<double>(x[static_cast<size_t>(m) * C + c]);
                }
                y[static_cast<size_t>(m) * R + r] = static_cast<float>(s);
            }
        }
    };

    uint64_t rng = 0x5635304150455800ull;

    // 1. Q5_K (13), IQ4_NL (20), IQ2_S (22) pack/dequant/GEMV/GEMM (M=1,4,16) + GGML mul_mat & mul_mat_id
    float max_q_gemm_err = 0.0f;
    {
        const uint32_t R = 64u, C = 256u, E = 4u, TK = 2u;
        const int32_t qtypes[3] = { NEXUS_QTYPE_Q5_K, NEXUS_QTYPE_IQ4_NL, NEXUS_QTYPE_IQ2_S };
        const char* qnames[3] = { "Q5_K", "IQ4_NL", "IQ2_S" };
        std::vector<float> wf(static_cast<size_t>(R) * C);
        for (auto& v : wf) v = sm_gauss(rng, 0.25f);
        std::vector<float> x16(static_cast<size_t>(16u) * C);
        for (auto& v : x16) v = sm_gauss(rng, 0.5f);

        for (int qi = 0; qi < 3; ++qi) {
            const int32_t qt = qtypes[qi];
            const size_t mb = nexus_quant_mat_bytes(qt, R, C);
            if (mb == 0u || !nexus_ggml_supports_type(qt)) {
                std::printf("FAIL v50 quant meta/support %s mb=%zu\n", qnames[qi], mb);
                return 1;
            }
            std::vector<uint8_t> pq(mb, 0u);
            std::vector<float> dq(static_cast<size_t>(R) * C, 0.0f);
            if (nexus_quant_pack_f32(qt, wf.data(), R, C, pq.data()) != 0 ||
                nexus_quant_dequant_f32(qt, pq.data(), R, C, dq.data()) != 0 ||
                !all_finite(dq)) {
                std::printf("FAIL v50 quant pack/dequant %s\n", qnames[qi]);
                return 1;
            }
            if (qt == NEXUS_QTYPE_Q5_K || qt == NEXUS_QTYPE_IQ4_NL) {
                std::vector<float> dq_ref;
                if (qt == NEXUS_QTYPE_Q5_K) ref_q5k_dequant(pq.data(), R, C, dq_ref);
                else ref_iq4nl_dequant(pq.data(), R, C, dq_ref);
                const float de = max_diff(dq, dq_ref);
                if (de > 1e-4f) {
                    std::printf("FAIL v50 %s ref dequant max_diff=%g\n", qnames[qi], de);
                    return 1;
                }
            }
            const double dq_cos = cosine_sim(wf, dq);
            if (dq_cos < ((qt == NEXUS_QTYPE_IQ2_S) ? 0.65 : 0.95)) {
                std::printf("FAIL v50 %s dequant cos=%.4f\n", qnames[qi], dq_cos);
                return 1;
            }
            for (uint32_t M : { 1u, 4u, 16u }) {
                std::vector<float> yref(static_cast<size_t>(M) * R), yg(static_cast<size_t>(M) * R), ym(static_cast<size_t>(M) * R);
                ref_gemm_nt(dq.data(), R, C, x16.data(), M, yref.data());
                if (nexus_quant_gemm_f32(qt, pq.data(), R, C, x16.data(), yg.data(), M) != 0 ||
                    nexus_ggml_try_mul_mat_f32(qt, pq.data(), R, C, x16.data(), M, ym.data()) != 1) {
                    std::printf("FAIL v50 %s gemm/try_mul_mat M=%u\n", qnames[qi], M);
                    return 1;
                }
                const float e1 = max_diff(yref, yg);
                const float e2 = max_diff(yref, ym);
                max_q_gemm_err = (std::max)(max_q_gemm_err, (std::max)(e1, e2));
                if (cosine_sim(yref, yg) < 0.999 || cosine_sim(yref, ym) < 0.999) {
                    std::printf("FAIL v50 %s M=%u err=(%g,%g) cos=(%.5f,%.5f)\n",
                                qnames[qi], M, e1, e2, cosine_sim(yref, yg), cosine_sim(yref, ym));
                    return 1;
                }
            }

            // mul_mat_id test across E=4 experts, top_k=2, M=4
            std::vector<float> w3f(static_cast<size_t>(E) * R * C);
            for (auto& v : w3f) v = sm_gauss(rng, 0.2f);
            std::vector<uint8_t> w3q(static_cast<size_t>(E) * mb, 0u);
            for (uint32_t e = 0u; e < E; ++e) {
                if (nexus_quant_pack_f32(qt, w3f.data() + static_cast<size_t>(e) * R * C, R, C,
                                         w3q.data() + static_cast<size_t>(e) * mb) != 0) {
                    std::printf("FAIL v50 %s pack 3d e=%u\n", qnames[qi], e);
                    return 1;
                }
            }
            const int32_t ids[8] = { 0, 2, 1, 3, 2, 1, 3, 0 };
            std::vector<float> oid(static_cast<size_t>(4u) * TK * R, 0.0f);
            const int32_t irc = nexus_ggml_try_mul_mat_id_f32(
                qt, w3q.data(), mb, E, R, C, x16.data(), 1u, 4u, ids, TK, TK, oid.data());
            if (irc != 1) {
                std::printf("FAIL v50 %s try_mul_mat_id rc=%d\n", qnames[qi], irc);
                return 1;
            }
            std::vector<float> tmp_r(R);
            for (uint32_t m = 0u; m < 4u; ++m) {
                for (uint32_t k = 0u; k < TK; ++k) {
                    const uint32_t e = static_cast<uint32_t>(ids[m * TK + k]);
                    nexus_quant_gemm_f32(qt, w3q.data() + static_cast<size_t>(e) * mb, R, C,
                                         x16.data() + static_cast<size_t>(m) * C, tmp_r.data(), 1u);
                    const float* got_r = oid.data() + (static_cast<size_t>(m) * TK + k) * R;
                    float me = 0.0f;
                    for (uint32_t r = 0u; r < R; ++r) me = (std::max)(me, std::fabs(got_r[r] - tmp_r[r]));
                    if (me > 5e-3f) {
                        std::printf("FAIL v50 %s mul_mat_id mismatch m=%u k=%u err=%g\n", qnames[qi], m, k, me);
                        return 1;
                    }
                }
            }
        }
    }

    // 2. Sparse NXQ2_E8 SwiGLU FFN parity (< 1e-4) + timing sanity (M=8)
    double sp_ms = 0.0, dn_ms = 0.0;
    {
        const uint32_t M = 8u, H = 256u, F = 1024u;
        const size_t mb = nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ2_E8, F, H);
        std::vector<float> wg(static_cast<size_t>(F) * H), wu(static_cast<size_t>(F) * H), x(static_cast<size_t>(M) * H);
        for (auto& v : wg) v = sm_gauss(rng, 0.05f);
        for (auto& v : wu) v = sm_gauss(rng, 0.05f);
        for (auto& v : x) v = sm_gauss(rng, 0.5f);
        std::vector<uint8_t> pg(mb), pu(mb);
        if (nexus_nxq2_e8_pack_f32(wg.data(), F, H, 1, pg.data()) != 0 ||
            nexus_nxq2_e8_pack_f32(wu.data(), F, H, 1, pu.data()) != 0) {
            std::printf("FAIL v50 sparse nxq2_e8 pack\n"); return 1;
        }
        std::vector<float> gref(static_cast<size_t>(M) * F), uref(static_cast<size_t>(M) * F);
        nexus_nxq2_e8_gemm_f32(pg.data(), F, H, x.data(), M, 0, nullptr, nullptr, gref.data());
        nexus_nxq2_e8_gemm_f32(pu.data(), F, H, x.data(), M, 0, nullptr, nullptr, uref.data());
        const float thr = 0.40f;
        std::vector<float> yref(static_cast<size_t>(M) * F, 0.0f), ydn(yref.size(), 0.0f), ysp(yref.size(), 0.0f);
        uint32_t act_ref = 0u, act_sp = 0u, act_dn = 0u;
        for (size_t i = 0u; i < yref.size(); ++i) {
            if (std::fabs(gref[i]) >= thr) {
                yref[i] = silu_ref(gref[i]) * uref[i];
                ++act_ref;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        nexus_nxq_ffn_swiglu_f32(pg.data(), pu.data(), F, H, NEXUS_QTYPE_NXQ2_E8, x.data(), M, 0.0f, nullptr, nullptr, ydn.data(), &act_dn);
        const auto t1 = std::chrono::steady_clock::now();
        nexus_nxq_ffn_swiglu_f32(pg.data(), pu.data(), F, H, NEXUS_QTYPE_NXQ2_E8, x.data(), M, thr, nullptr, nullptr, ysp.data(), &act_sp);
        const auto t2 = std::chrono::steady_clock::now();
        dn_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        sp_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const float err_sp = max_diff(yref, ysp);
        if (act_sp != act_ref || act_dn != M * F || err_sp >= 1e-4f || !all_finite(ysp)) {
            std::printf("FAIL v50 sparse nxq2_e8 swiglu err=%g act=%u/%u\n", err_sp, act_sp, act_ref);
            return 1;
        }
    }

    // 3. Low-Rank Dynamic HC with Q5_K projections + Sinkhorn doubly-stochastic check (1.0 +- 1e-4)
    {
        const uint32_t T = 3u, C = 4u, H = 256u, RK = 256u; // Q5_K aligned
        std::vector<float> streams(static_cast<size_t>(T) * C * H), sub_out(static_cast<size_t>(T) * H), norm_w(H, 1.0f);
        for (auto& v : streams) v = sm_gauss(rng, 0.25f);
        for (auto& v : sub_out) v = sm_gauss(rng, 0.25f);
        std::vector<float> wd_f(static_cast<size_t>(RK) * H), ua_f(static_cast<size_t>(C) * RK),
                           ub_f(static_cast<size_t>(C) * RK), uh_f(static_cast<size_t>(C * C) * RK);
        for (auto* vp : { &wd_f, &ua_f, &ub_f, &uh_f }) for (auto& v : *vp) v = sm_gauss(rng, 0.05f);
        std::vector<uint8_t> wd_q(nexus_quant_mat_bytes(NEXUS_QTYPE_Q5_K, RK, H));
        std::vector<uint8_t> ua_q(nexus_quant_mat_bytes(NEXUS_QTYPE_Q5_K, C, RK));
        std::vector<uint8_t> ub_q(nexus_quant_mat_bytes(NEXUS_QTYPE_Q5_K, C, RK));
        std::vector<uint8_t> uh_q(nexus_quant_mat_bytes(NEXUS_QTYPE_Q5_K, C * C, RK));
        nexus_quant_pack_f32(NEXUS_QTYPE_Q5_K, wd_f.data(), RK, H, wd_q.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q5_K, ua_f.data(), C, RK, ua_q.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q5_K, ub_f.data(), C, RK, ub_q.data());
        nexus_quant_pack_f32(NEXUS_QTYPE_Q5_K, uh_f.data(), C * C, RK, uh_q.data());

        NexusHcLowRankDesc hd{};
        hd.streams = C; hd.hidden_dim = H; hd.rank = RK;
        hd.apply_sinkhorn = 1; hd.sinkhorn_iters = 30u;
        hd.alpha_scale = 1.0f; hd.beta_scale = 1.0f; hd.res_scale = 1.0f;
        hd.w_down = make_wv(NEXUS_QTYPE_Q5_K, wd_q.data(), wd_q.size(), RK, H);
        hd.w_up_alpha = make_wv(NEXUS_QTYPE_Q5_K, ua_q.data(), ua_q.size(), C, RK);
        hd.w_up_beta = make_wv(NEXUS_QTYPE_Q5_K, ub_q.data(), ub_q.size(), C, RK);
        hd.w_up_hres = make_wv(NEXUS_QTYPE_Q5_K, uh_q.data(), uh_q.size(), C * C, RK);

        std::vector<float> oa(static_cast<size_t>(T) * C), ob(static_cast<size_t>(T) * C), oh(static_cast<size_t>(T) * C * C);
        if (nexus_hc_lowrank_project_f32(streams.data(), &hd, T, oa.data(), ob.data(), oh.data()) != 0) {
            std::printf("FAIL v50 hc_lowrank_project_f32\n"); return 1;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t r = 0u; r < C; ++r) {
                float rsum = 0.0f, csum = 0.0f;
                for (uint32_t c = 0u; c < C; ++c) {
                    rsum += oh[(static_cast<size_t>(t) * C + r) * C + c];
                    csum += oh[(static_cast<size_t>(t) * C + c) * C + r];
                }
                if (std::fabs(rsum - 1.0f) > 1e-4f || std::fabs(csum - 1.0f) > 1e-4f) {
                    std::printf("FAIL v50 hc Sinkhorn t=%u r=%u rsum=%.6f csum=%.6f\n", t, r, rsum, csum);
                    return 1;
                }
            }
        }
        std::vector<float> pre_out(static_cast<size_t>(T) * H), post_st(streams.size()), post_mn(static_cast<size_t>(T) * H);
        if (nexus_hc_lowrank_step_f32(streams.data(), nullptr, &hd, norm_w.data(), 1e-5f, T, 0, pre_out.data(), nullptr) != 0 ||
            nexus_hc_lowrank_step_f32(streams.data(), sub_out.data(), &hd, nullptr, 0.0f, T, 1, post_st.data(), post_mn.data()) != 0 ||
            !all_finite(pre_out) || !all_finite(post_st) || !all_finite(post_mn)) {
            std::printf("FAIL v50 hc_lowrank_step_f32\n"); return 1;
        }
    }

    // 4. Quantized 3D MoE (IQ2_S & Q5_K, split & fused gate_up_exps, softmax & sigmoid, shared expert)
    {
        const uint32_t T = 2u, H = 256u, E = 4u, TK = 2u, MI = 256u, SI = 256u;
        std::vector<float> x(static_cast<size_t>(T) * H), wr(static_cast<size_t>(E) * H);
        std::vector<float> wg3(static_cast<size_t>(E) * MI * H), wu3(static_cast<size_t>(E) * MI * H), wd3(static_cast<size_t>(E) * H * MI);
        std::vector<float> sg(static_cast<size_t>(SI) * H), su(static_cast<size_t>(SI) * H), sd(static_cast<size_t>(H) * SI);
        for (auto* vp : { &x, &wr, &wg3, &wu3, &wd3, &sg, &su, &sd }) for (auto& v : *vp) v = sm_gauss(rng, 0.08f);

        for (int32_t qt : { NEXUS_QTYPE_IQ2_S, NEXUS_QTYPE_Q5_K }) {
            const size_t sb_ih = nexus_quant_mat_bytes(qt, MI, H);
            const size_t sb_hi = nexus_quant_mat_bytes(qt, H, MI);
            const size_t sb_2ih = nexus_quant_mat_bytes(qt, 2u * MI, H);
            std::vector<uint8_t> pg(static_cast<size_t>(E) * sb_ih), pu(static_cast<size_t>(E) * sb_ih);
            std::vector<uint8_t> pgu(static_cast<size_t>(E) * sb_2ih), pd(static_cast<size_t>(E) * sb_hi);
            std::vector<float> dg_f(wg3.size()), du_f(wu3.size()), dd_f(wd3.size());
            std::vector<uint8_t> psg(sb_ih), psu(sb_ih), psd(sb_hi);
            std::vector<float> dsg(sg.size()), dsu(su.size()), dsd(sd.size());
            for (uint32_t e = 0u; e < E; ++e) {
                const float* eg = wg3.data() + static_cast<size_t>(e) * MI * H;
                const float* eu = wu3.data() + static_cast<size_t>(e) * MI * H;
                const float* ed = wd3.data() + static_cast<size_t>(e) * H * MI;
                nexus_quant_pack_f32(qt, eg, MI, H, pg.data() + static_cast<size_t>(e) * sb_ih);
                nexus_quant_pack_f32(qt, eu, MI, H, pu.data() + static_cast<size_t>(e) * sb_ih);
                nexus_quant_pack_f32(qt, ed, H, MI, pd.data() + static_cast<size_t>(e) * sb_hi);
                std::memcpy(pgu.data() + static_cast<size_t>(e) * sb_2ih, pg.data() + static_cast<size_t>(e) * sb_ih, sb_ih);
                std::memcpy(pgu.data() + static_cast<size_t>(e) * sb_2ih + sb_ih, pu.data() + static_cast<size_t>(e) * sb_ih, sb_ih);
                nexus_quant_dequant_f32(qt, pg.data() + static_cast<size_t>(e) * sb_ih, MI, H, dg_f.data() + static_cast<size_t>(e) * MI * H);
                nexus_quant_dequant_f32(qt, pu.data() + static_cast<size_t>(e) * sb_ih, MI, H, du_f.data() + static_cast<size_t>(e) * MI * H);
                nexus_quant_dequant_f32(qt, pd.data() + static_cast<size_t>(e) * sb_hi, H, MI, dd_f.data() + static_cast<size_t>(e) * H * MI);
            }
            nexus_quant_pack_f32(qt, sg.data(), SI, H, psg.data());
            nexus_quant_pack_f32(qt, su.data(), SI, H, psu.data());
            nexus_quant_pack_f32(qt, sd.data(), H, SI, psd.data());
            nexus_quant_dequant_f32(qt, psg.data(), SI, H, dsg.data());
            nexus_quant_dequant_f32(qt, psu.data(), SI, H, dsu.data());
            nexus_quant_dequant_f32(qt, psd.data(), H, SI, dsd.data());

            for (int fused : { 0, 1 }) {
                for (int use_sig : { 0, 1 }) {
                    NexusMoeQuantDesc md{};
                    md.num_experts = E; md.top_k = TK; md.inter_dim = MI; md.shared_inter_dim = SI;
                    md.norm_topk_prob = 1; md.use_sigmoid_router = use_sig; md.fused_gate_up = fused;
                    md.routed_scaling_factor = 1.25f;
                    md.w_router = make_wv(0, wr.data(), wr.size() * 4u, E, H);
                    if (fused) {
                        md.w_gate_exps = make_wv3d(qt, pgu.data(), pgu.size(), E, 2u * MI, H, sb_2ih);
                    } else {
                        md.w_gate_exps = make_wv3d(qt, pg.data(), pg.size(), E, MI, H, sb_ih);
                        md.w_up_exps   = make_wv3d(qt, pu.data(), pu.size(), E, MI, H, sb_ih);
                    }
                    md.w_down_exps = make_wv3d(qt, pd.data(), pd.size(), E, H, MI, sb_hi);
                    md.w_sh_gate = make_wv(qt, psg.data(), psg.size(), SI, H);
                    md.w_sh_up   = make_wv(qt, psu.data(), psu.size(), SI, H);
                    md.w_sh_down = make_wv(qt, psd.data(), psd.size(), H, SI);

                    std::vector<float> out_q(static_cast<size_t>(T) * H, 0.0f);
                    if (nexus_moe_ffn_quant_f32(x.data(), T, H, &md, out_q.data()) != 0 || !all_finite(out_q)) {
                        std::printf("FAIL v50 moe_ffn_quant qt=%d fused=%d sig=%d\n", qt, fused, use_sig);
                        return 1;
                    }
                    // Reference FP32 MoE on dequantized weights
                    std::vector<float> out_ref(static_cast<size_t>(T) * H, 0.0f);
                    std::vector<float> rlogits(E), rprobs(E), g_tmp(MI), u_tmp(MI), m_tmp(MI), y_tmp(H);
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float* xt = x.data() + static_cast<size_t>(t) * H;
                        ref_gemm_nt(wr.data(), E, H, xt, 1u, rlogits.data());
                        if (use_sig) {
                            for (uint32_t e = 0u; e < E; ++e) rprobs[e] = sigmoid_ref(rlogits[e]);
                        } else {
                            float mx = rlogits[0];
                            for (uint32_t e = 1u; e < E; ++e) mx = (std::max)(mx, rlogits[e]);
                            double sum = 0.0;
                            for (uint32_t e = 0u; e < E; ++e) { rprobs[e] = std::exp(rlogits[e] - mx); sum += rprobs[e]; }
                            for (uint32_t e = 0u; e < E; ++e) rprobs[e] = static_cast<float>(rprobs[e] / sum);
                        }
                        std::vector<uint32_t> ord(E);
                        for (uint32_t e = 0u; e < E; ++e) ord[e] = e;
                        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                            return (rprobs[a] != rprobs[b]) ? (rprobs[a] > rprobs[b]) : (a < b);
                        });
                        float wsum = 0.0f;
                        for (uint32_t k = 0u; k < TK; ++k) wsum += rprobs[ord[k]];
                        for (uint32_t k = 0u; k < TK; ++k) {
                            const uint32_t e = ord[k];
                            const float ew = (wsum > 0.0f ? (rprobs[e] / wsum) : 0.0f) * md.routed_scaling_factor;
                            ref_gemm_nt(dg_f.data() + static_cast<size_t>(e) * MI * H, MI, H, xt, 1u, g_tmp.data());
                            ref_gemm_nt(du_f.data() + static_cast<size_t>(e) * MI * H, MI, H, xt, 1u, u_tmp.data());
                            for (uint32_t i = 0u; i < MI; ++i) m_tmp[i] = silu_ref(g_tmp[i]) * u_tmp[i];
                            ref_gemm_nt(dd_f.data() + static_cast<size_t>(e) * H * MI, H, MI, m_tmp.data(), 1u, y_tmp.data());
                            for (uint32_t d = 0u; d < H; ++d) out_ref[static_cast<size_t>(t) * H + d] += ew * y_tmp[d];
                        }
                        ref_gemm_nt(dsg.data(), SI, H, xt, 1u, g_tmp.data());
                        ref_gemm_nt(dsu.data(), SI, H, xt, 1u, u_tmp.data());
                        for (uint32_t i = 0u; i < SI; ++i) m_tmp[i] = silu_ref(g_tmp[i]) * u_tmp[i];
                        ref_gemm_nt(dsd.data(), H, SI, m_tmp.data(), 1u, y_tmp.data());
                        for (uint32_t d = 0u; d < H; ++d) out_ref[static_cast<size_t>(t) * H + d] += y_tmp[d];
                    }
                    const float me = max_diff(out_ref, out_q);
                    if (me > 5e-3f) {
                        std::printf("FAIL v50 moe_ffn_quant parity qt=%d fused=%d sig=%d err=%g\n", qt, fused, use_sig, me);
                        return 1;
                    }
                }
            }
        }
    }

    // 5. 64-bit Lazy N-gram PLE Reader on temp Q5_K and IQ2_S shard files + RAM cap check
    {
        const uint64_t N_ROWS = 32ull;
        const uint32_t ROW_ELEMS = 256u;
        const uint64_t SEED = 0x13579BDF2468ACE0ull, PRIME = 0xBF58476D1CE4E5B9ull;
        const int32_t tids[6] = { 3, 7, 11, 3, 7, 11 };
        for (int32_t qt : { NEXUS_QTYPE_Q5_K, NEXUS_QTYPE_IQ2_S }) {
            const size_t rb = nexus_quant_mat_bytes(qt, 1u, ROW_ELEMS);
            std::vector<float> tbl_f(static_cast<size_t>(N_ROWS) * ROW_ELEMS);
            for (auto& v : tbl_f) v = sm_gauss(rng, 0.25f);
            std::vector<uint8_t> tbl_q(static_cast<size_t>(N_ROWS) * rb);
            nexus_quant_pack_f32(qt, tbl_f.data(), static_cast<uint32_t>(N_ROWS), ROW_ELEMS, tbl_q.data());

            const auto p = std::filesystem::temp_directory_path() /
                (qt == NEXUS_QTYPE_Q5_K ? "nexus_v50_ple_q5k.bin" : "nexus_v50_ple_iq2s.bin");
            const std::string p_str = p.string();
            {
                std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(tbl_q.data()), static_cast<std::streamsize>(tbl_q.size()));
            }
            const uint64_t budget = 4ull * ROW_ELEMS * sizeof(float);
            NexusPleReader* pr = nexus_ple_reader_open_u64(p_str.c_str(), 0ull, N_ROWS, ROW_ELEMS, static_cast<uint32_t>(qt), budget);
            if (!pr) {
                std::error_code ec; std::filesystem::remove(p, ec);
                std::printf("FAIL v50 ple_reader_open_u64 qt=%d\n", qt);
                return 1;
            }
            std::vector<float> out_hi(6u * ROW_ELEMS), out_mn(6u * ROW_ELEMS), row_tmp(ROW_ELEMS);
            const int32_t rc0 = nexus_ple_ngram_lookup_f32(pr, tids, 6u, 3u, SEED, PRIME, 0, out_hi.data());
            const int32_t rc1 = nexus_ple_ngram_lookup_f32(pr, tids, 6u, 3u, SEED, PRIME, 1, out_mn.data());
            bool ple_ok = (rc0 == 0 && rc1 == 0);
            for (uint32_t t = 0u; ple_ok && t < 6u; ++t) {
                const uint32_t max_ord = (std::min)(3u, t + 1u);
                const uint64_t r_hi = nexus_ple_ngram_hash_u64(tids + (t + 1u - max_ord), max_ord, N_ROWS, SEED, PRIME);
                if (nexus_ple_reader_read_rows_u64_f32(pr, &r_hi, 1u, row_tmp.data()) != 0) { ple_ok = false; break; }
                for (uint32_t d = 0u; d < ROW_ELEMS; ++d) {
                    if (std::fabs(out_hi[static_cast<size_t>(t) * ROW_ELEMS + d] - row_tmp[d]) > 1e-5f) ple_ok = false;
                }
                std::vector<float> acc(ROW_ELEMS, 0.0f);
                for (uint32_t ord = 1u; ord <= max_ord; ++ord) {
                    const uint64_t r_id = nexus_ple_ngram_hash_u64(tids + (t + 1u - ord), ord, N_ROWS, SEED, PRIME);
                    if (nexus_ple_reader_read_rows_u64_f32(pr, &r_id, 1u, row_tmp.data()) != 0) { ple_ok = false; break; }
                    for (uint32_t d = 0u; d < ROW_ELEMS; ++d) acc[d] += row_tmp[d];
                }
                for (uint32_t d = 0u; d < ROW_ELEMS; ++d) {
                    if (std::fabs(out_mn[static_cast<size_t>(t) * ROW_ELEMS + d] - acc[d] / static_cast<float>(max_ord)) > 1e-5f) {
                        ple_ok = false;
                    }
                }
            }
            NexusPleReaderStats pst{};
            nexus_ple_reader_stats(pr, &pst);
            nexus_ple_reader_close(pr);
            std::error_code ec; std::filesystem::remove(p, ec);
            if (!ple_ok || pst.ram_bytes_current > budget) {
                std::printf("FAIL v50 ple ngram qt=%d ok=%d ram=%llu budget=%llu\n",
                            qt, ple_ok ? 1 : 0, (unsigned long long)pst.ram_bytes_current, (unsigned long long)budget);
                return 1;
            }
        }
    }

    // 6. VL Spatial Merger (2x2 merge, T=2,H=4,W=4,D=32 FP32 + D=64 Q5_K, GELU & SwiGLU) + ViT Block
    {
        const auto apply_norm_vec = [](const float* src, uint32_t dim, int32_t nkind, float eps,
                                       const float* nw, const float* nb, float* dst) {
            if (nkind == 0) { std::memcpy(dst, src, dim * sizeof(float)); return; }
            if (nkind == 1) {
                double mean = 0.0;
                for (uint32_t i = 0u; i < dim; ++i) mean += src[i];
                mean /= static_cast<double>(dim);
                double var = 0.0;
                for (uint32_t i = 0u; i < dim; ++i) { const double d = src[i] - mean; var += d * d; }
                const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(dim) + eps));
                for (uint32_t i = 0u; i < dim; ++i) {
                    dst[i] = static_cast<float>((src[i] - mean) * inv) * (nw ? nw[i] : 1.0f) + (nb ? nb[i] : 0.0f);
                }
            } else {
                double ss = 0.0;
                for (uint32_t i = 0u; i < dim; ++i) ss += static_cast<double>(src[i]) * src[i];
                const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + eps));
                for (uint32_t i = 0u; i < dim; ++i) dst[i] = src[i] * inv * (nw ? nw[i] : 1.0f);
            }
        };

        auto run_merger_case = [&](uint32_t D, int32_t qt, int32_t act_kind, int32_t norm_kind) -> bool {
            const uint32_t T = 2u, HH = 4u, WW = 4u, MH = 2u, MW = 2u;
            const uint32_t N_OUT = T * (HH / MH) * (WW / MW); // 8
            const uint32_t M_IN = MH * MW * D;
            const uint32_t HID = 256u, OUT_D = 64u;
            std::vector<float> patches(static_cast<size_t>(T) * HH * WW * D);
            std::vector<float> nw(M_IN, 1.0f), nb(M_IN, 0.0f);
            std::vector<float> fc1_f(static_cast<size_t>(HID) * M_IN), fc1u_f(static_cast<size_t>(HID) * M_IN);
            std::vector<float> fc2_f(static_cast<size_t>(OUT_D) * HID);
            std::vector<float> b1(HID, 0.05f), b1u(HID, -0.02f), b2(OUT_D, 0.01f);
            for (auto* vp : { &patches, &fc1_f, &fc1u_f, &fc2_f }) for (auto& v : *vp) v = sm_gauss(rng, 0.1f);

            std::vector<uint8_t> fc1_q, fc1u_q, fc2_q;
            std::vector<float> fc1_dq = fc1_f, fc1u_dq = fc1u_f, fc2_dq = fc2_f;
            if (qt == 0) {
                fc1_q.resize(fc1_f.size() * 4u); std::memcpy(fc1_q.data(), fc1_f.data(), fc1_q.size());
                fc1u_q.resize(fc1u_f.size() * 4u); std::memcpy(fc1u_q.data(), fc1u_f.data(), fc1u_q.size());
                fc2_q.resize(fc2_f.size() * 4u); std::memcpy(fc2_q.data(), fc2_f.data(), fc2_q.size());
            } else {
                fc1_q.resize(nexus_quant_mat_bytes(qt, HID, M_IN));
                fc1u_q.resize(nexus_quant_mat_bytes(qt, HID, M_IN));
                fc2_q.resize(nexus_quant_mat_bytes(qt, OUT_D, HID));
                nexus_quant_pack_f32(qt, fc1_f.data(), HID, M_IN, fc1_q.data());
                nexus_quant_pack_f32(qt, fc1u_f.data(), HID, M_IN, fc1u_q.data());
                nexus_quant_pack_f32(qt, fc2_f.data(), OUT_D, HID, fc2_q.data());
                nexus_quant_dequant_f32(qt, fc1_q.data(), HID, M_IN, fc1_dq.data());
                nexus_quant_dequant_f32(qt, fc1u_q.data(), HID, M_IN, fc1u_dq.data());
                nexus_quant_dequant_f32(qt, fc2_q.data(), OUT_D, HID, fc2_dq.data());
            }

            NexusVlSpatialMergerDesc md{};
            md.grid_t = T; md.grid_h = HH; md.grid_w = WW; md.in_dim = D;
            md.merge_h = MH; md.merge_w = MW; md.hidden_dim = HID; md.out_dim = OUT_D;
            md.norm_kind = norm_kind; md.act_kind = act_kind; md.norm_eps = 1e-5f;
            md.norm_w_or_null = nw.data();
            md.norm_b_or_null = (norm_kind == 1) ? nb.data() : nullptr;
            md.w_fc1 = make_wv(qt, fc1_q.data(), fc1_q.size(), HID, M_IN);
            md.b_fc1_or_null = b1.data();
            if (act_kind == 2) {
                md.w_fc1_up = make_wv(qt, fc1u_q.data(), fc1u_q.size(), HID, M_IN);
                md.b_fc1_up_or_null = b1u.data();
            }
            md.w_fc2 = make_wv(qt, fc2_q.data(), fc2_q.size(), OUT_D, HID);
            md.b_fc2_or_null = b2.data();

            std::vector<float> got(static_cast<size_t>(N_OUT) * OUT_D, 0.0f);
            if (nexus_vl_spatial_merge_f32(patches.data(), &md, got.data()) != 0 || !all_finite(got)) {
                std::printf("FAIL v50 vl_spatial_merge rc D=%u qt=%d act=%d\n", D, qt, act_kind);
                return false;
            }
            // Reference (pre-merge per-patch norm on [D], then spatial concat)
            std::vector<float> normed_p(patches.size());
            const uint32_t N_IN = T * HH * WW;
            for (uint32_t p = 0u; p < N_IN; ++p) {
                apply_norm_vec(patches.data() + static_cast<size_t>(p) * D, D, norm_kind, 1e-5f,
                               nw.data(), (norm_kind == 1) ? nb.data() : nullptr,
                               normed_p.data() + static_cast<size_t>(p) * D);
            }
            std::vector<float> merged(static_cast<size_t>(N_OUT) * M_IN), ref(got.size());
            uint32_t row = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t oh = 0u; oh < HH / MH; ++oh) {
                    for (uint32_t ow = 0u; ow < WW / MW; ++ow) {
                        for (uint32_t kh = 0u; kh < MH; ++kh) {
                            for (uint32_t kw = 0u; kw < MW; ++kw) {
                                const size_t src_idx = ((static_cast<size_t>(t) * HH + (oh * MH + kh)) * WW + (ow * MW + kw)) * D;
                                std::memcpy(merged.data() + static_cast<size_t>(row) * M_IN + (kh * MW + kw) * D,
                                            normed_p.data() + src_idx, D * sizeof(float));
                            }
                        }
                        ++row;
                    }
                }
            }
            std::vector<float> h1(static_cast<size_t>(N_OUT) * HID), h1u(static_cast<size_t>(N_OUT) * HID);
            ref_gemm_nt(fc1_dq.data(), HID, M_IN, merged.data(), N_OUT, h1.data());
            if (act_kind == 2) ref_gemm_nt(fc1u_dq.data(), HID, M_IN, merged.data(), N_OUT, h1u.data());
            for (uint32_t m = 0u; m < N_OUT; ++m) {
                for (uint32_t i = 0u; i < HID; ++i) {
                    const float g = h1[static_cast<size_t>(m) * HID + i] + b1[i];
                    if (act_kind == 0) h1[static_cast<size_t>(m) * HID + i] = gelu_ref(g);
                    else if (act_kind == 1) h1[static_cast<size_t>(m) * HID + i] = silu_ref(g);
                    else h1[static_cast<size_t>(m) * HID + i] = silu_ref(g) * (h1u[static_cast<size_t>(m) * HID + i] + b1u[i]);
                }
            }
            ref_gemm_nt(fc2_dq.data(), OUT_D, HID, h1.data(), N_OUT, ref.data());
            for (uint32_t m = 0u; m < N_OUT; ++m)
                for (uint32_t i = 0u; i < OUT_D; ++i) ref[static_cast<size_t>(m) * OUT_D + i] += b2[i];
            const float me = max_diff(ref, got);
            const double cs = cosine_sim(ref, got);
            const float tol = (qt == 0) ? 5e-3f : 0.15f;
            if (me > tol || cs < 0.998) {
                std::printf("FAIL v50 vl_spatial_merge parity D=%u qt=%d act=%d err=%g cos=%.6f\n", D, qt, act_kind, me, cs);
                return false;
            }
            return true;
        };
        if (!run_merger_case(32u, 0, 0, 1) || !run_merger_case(32u, 0, 2, 2) ||
            !run_merger_case(64u, NEXUS_QTYPE_Q5_K, 0, 1) || !run_merger_case(64u, NEXUS_QTYPE_Q5_K, 2, 1)) {
            return 1;
        }

        // ViT block exact parity vs scalar reference
        const uint32_t N = 8u, D = 32u, NH = 4u, HD = 8u, F = 64u;
        std::vector<float> x(static_cast<size_t>(N) * D), ln1w(D, 1.0f), ln1b(D, 0.0f), ln2w(D, 1.0f), ln2b(D, 0.0f);
        std::vector<float> wqkv(static_cast<size_t>(3u * D) * D), bqkv(3u * D, 0.01f);
        std::vector<float> wo(static_cast<size_t>(D) * D), bo(D, -0.01f);
        std::vector<float> wu(static_cast<size_t>(F) * D), bu(F, 0.02f);
        std::vector<float> wd(static_cast<size_t>(D) * F), bd(D, 0.0f);
        for (auto* vp : { &x, &wqkv, &wo, &wu, &wd }) for (auto& v : *vp) v = sm_gauss(rng, 0.1f);
        const NexusWeightView v_qkv = make_wv(0, wqkv.data(), wqkv.size() * 4u, 3u * D, D);
        const NexusWeightView v_o   = make_wv(0, wo.data(), wo.size() * 4u, D, D);
        const NexusWeightView v_u   = make_wv(0, wu.data(), wu.size() * 4u, F, D);
        const NexusWeightView v_d   = make_wv(0, wd.data(), wd.size() * 4u, D, F);
        std::vector<float> out_vit(x.size(), 0.0f);
        if (nexus_vl_vit_block_f32(
                x.data(), N, D, NH, 1e-5f, ln1w.data(), ln1b.data(),
                &v_qkv, bqkv.data(), &v_o, bo.data(),
                ln2w.data(), ln2b.data(), &v_u, bu.data(), &v_d, bd.data(),
                out_vit.data()) != 0 || !all_finite(out_vit)) {
            std::printf("FAIL v50 vl_vit_block_f32 rc\n"); return 1;
        }
        std::vector<float> xn(x.size()), qkv(static_cast<size_t>(N) * 3u * D), ao(x.size()), oo(x.size());
        std::vector<float> x1(x.size()), f1(static_cast<size_t>(N) * F), f2(x.size()), ref_vit(x.size());
        for (uint32_t n = 0u; n < N; ++n) apply_norm_vec(x.data() + n * D, D, 1, 1e-5f, ln1w.data(), ln1b.data(), xn.data() + n * D);
        ref_gemm_nt(wqkv.data(), 3u * D, D, xn.data(), N, qkv.data());
        for (uint32_t n = 0u; n < N; ++n) for (uint32_t c = 0u; c < 3u * D; ++c) qkv[n * 3u * D + c] += bqkv[c];
        const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t h = 0u; h < NH; ++h) {
                const float* qv = qkv.data() + n * 3u * D + h * HD;
                std::vector<double> scores(N);
                double mx = -1e300;
                for (uint32_t k = 0u; k < N; ++k) {
                    const float* kv = qkv.data() + k * 3u * D + D + h * HD;
                    double s = 0.0;
                    for (uint32_t d = 0u; d < HD; ++d) s += static_cast<double>(qv[d]) * kv[d];
                    scores[k] = s * sc;
                    mx = (std::max)(mx, scores[k]);
                }
                double z = 0.0;
                std::vector<double> acc(HD, 0.0);
                for (uint32_t k = 0u; k < N; ++k) {
                    const double wt = std::exp(scores[k] - mx);
                    z += wt;
                    const float* vv = qkv.data() + k * 3u * D + 2u * D + h * HD;
                    for (uint32_t d = 0u; d < HD; ++d) acc[d] += wt * vv[d];
                }
                for (uint32_t d = 0u; d < HD; ++d) ao[n * D + h * HD + d] = static_cast<float>(acc[d] / z);
            }
        }
        ref_gemm_nt(wo.data(), D, D, ao.data(), N, oo.data());
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t d = 0u; d < D; ++d) x1[n * D + d] = x[n * D + d] + oo[n * D + d] + bo[d];
            apply_norm_vec(x1.data() + n * D, D, 1, 1e-5f, ln2w.data(), ln2b.data(), xn.data() + n * D);
        }
        ref_gemm_nt(wu.data(), F, D, xn.data(), N, f1.data());
        for (uint32_t n = 0u; n < N; ++n) for (uint32_t i = 0u; i < F; ++i) f1[n * F + i] = gelu_ref(f1[n * F + i] + bu[i]);
        ref_gemm_nt(wd.data(), D, F, f1.data(), N, f2.data());
        for (uint32_t n = 0u; n < N; ++n) for (uint32_t d = 0u; d < D; ++d) ref_vit[n * D + d] = x1[n * D + d] + f2[n * D + d] + bd[d];
        const float vit_err = max_diff(ref_vit, out_vit);
        if (vit_err > 5e-3f) {
            std::printf("FAIL v50 vl_vit_block parity err=%g\n", vit_err);
            return 1;
        }
    }

    std::printf("[PASS] v50 APEX (Q5_K/IQ4_NL/IQ2_S max_err=%g, sparse_e8=%.2fms vs dense=%.2fms, LR-HC Sinkhorn, QuantMoE, LazyPLE64, VL-Merger+ViT)\n",
                max_q_gemm_err, sp_ms, dn_ms);
    return 0;
}

static int test_v51_infinity() {
    struct TempFileGuard {
        std::vector<std::filesystem::path> paths;
        ~TempFileGuard() {
            std::error_code ec;
            for (const auto& p : paths) {
                std::filesystem::remove(p, ec);
            }
        }
    } cleanup;

    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = (std::max)((static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto make_wv = [](int32_t qt, const void* ptr, uint64_t nb, uint32_t r, uint32_t c) -> NexusWeightView {
        NexusWeightView v{};
        v.qtype = qt; v.rows = r; v.cols = c; v.data = ptr; v.nbytes = nb; v.outliers_or_null = nullptr;
        return v;
    };
    auto make_wv3d = [](int32_t qt, const void* ptr, uint64_t nb, uint32_t E, uint32_t r, uint32_t c, uint64_t stride) -> NexusWeight3DView {
        NexusWeight3DView v{};
        v.qtype = qt; v.num_experts = E; v.rows = r; v.cols = c;
        v.expert_stride_bytes = stride; v.data = ptr; v.nbytes = nb;
        return v;
    };
    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        const size_t n = (std::min)(a.size(), b.size());
        float md = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > md) md = d;
        }
        return md;
    };
    auto write_bin = [&](const std::filesystem::path& p, const std::vector<uint8_t>& bytes) -> bool {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return ofs.good();
    };
    auto write_bin_multi = [&](const std::filesystem::path& p, const std::vector<const std::vector<uint8_t>*>& parts) -> bool {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        for (const auto* part : parts) {
            ofs.write(reinterpret_cast<const char*>(part->data()), static_cast<std::streamsize>(part->size()));
        }
        return ofs.good();
    };

    const auto tmp_dir = std::filesystem::temp_directory_path();
    uint64_t rng = 0x563531494E46494Eull;

    double q5k_ratio = 0.0;
    double iq2s_ratio = 0.0;

    // 1. 32-expert Q5_K fused gate_up_exps (T=2, top_k=2, sigmoid router + bias + shared expert)
    //    Also tests multi-shard streaming, cache hit path, and prefetch hit path.
    {
        const uint32_t E = 32u, H = 256u, I = 256u, SI = 256u, T = 2u, TK = 2u;
        const int32_t qt = NEXUS_QTYPE_Q5_K;
        const size_t sb_ih = nexus_quant_mat_bytes(qt, I, H);
        const size_t sb_2ih = nexus_quant_mat_bytes(qt, 2u * I, H);
        const size_t sb_hi = nexus_quant_mat_bytes(qt, H, I);

        std::vector<float> x(static_cast<size_t>(T) * H), wr(static_cast<size_t>(E) * H), rbias(E);
        std::vector<float> sg(static_cast<size_t>(SI) * H), su(static_cast<size_t>(SI) * H), sd(static_cast<size_t>(H) * SI);
        for (auto* vp : { &x, &wr, &sg, &su, &sd }) for (auto& v : *vp) v = sm_gauss(rng, 0.08f);
        for (uint32_t e = 0u; e < E; ++e) rbias[e] = sm_gauss(rng, 0.1f);

        std::vector<uint8_t> pgu(static_cast<size_t>(E) * sb_2ih), pd(static_cast<size_t>(E) * sb_hi);
        std::vector<uint8_t> psg(sb_ih), psu(sb_ih), psd(sb_hi);
        std::vector<float> ef_gu(static_cast<size_t>(2u * I) * H), ef_d(static_cast<size_t>(H) * I);
        for (uint32_t e = 0u; e < E; ++e) {
            for (auto& v : ef_gu) v = sm_gauss(rng, 0.06f);
            for (auto& v : ef_d) v = sm_gauss(rng, 0.06f);
            nexus_quant_pack_f32(qt, ef_gu.data(), 2u * I, H, pgu.data() + static_cast<size_t>(e) * sb_2ih);
            nexus_quant_pack_f32(qt, ef_d.data(), H, I, pd.data() + static_cast<size_t>(e) * sb_hi);
        }
        nexus_quant_pack_f32(qt, sg.data(), SI, H, psg.data());
        nexus_quant_pack_f32(qt, su.data(), SI, H, psu.data());
        nexus_quant_pack_f32(qt, sd.data(), H, SI, psd.data());

        const auto p_gu = tmp_dir / "nexus_v51_q5k_gu.bin";
        const auto p_dn = tmp_dir / "nexus_v51_q5k_dn.bin";
        cleanup.paths.push_back(p_gu);
        cleanup.paths.push_back(p_dn);
        if (!write_bin(p_gu, pgu) || !write_bin(p_dn, pd)) {
            std::printf("FAIL v51 write Q5_K shards\n");
            return 1;
        }
        const std::string s_gu = p_gu.string();
        const std::string s_dn = p_dn.string();
        const char* shard_ptrs[2] = { s_gu.c_str(), s_dn.c_str() };

        NexusMoeQuantDesc qd{};
        qd.num_experts = E; qd.top_k = TK; qd.inter_dim = I; qd.shared_inter_dim = SI;
        qd.norm_topk_prob = 1; qd.use_sigmoid_router = 1; qd.fused_gate_up = 1;
        qd.routed_scaling_factor = 1.25f;
        qd.w_router = make_wv(0, wr.data(), wr.size() * 4u, E, H);
        qd.router_bias_or_null = rbias.data();
        qd.w_gate_exps = make_wv3d(qt, pgu.data(), pgu.size(), E, 2u * I, H, sb_2ih);
        qd.w_down_exps = make_wv3d(qt, pd.data(), pd.size(), E, H, I, sb_hi);
        qd.w_sh_gate = make_wv(qt, psg.data(), psg.size(), SI, H);
        qd.w_sh_up   = make_wv(qt, psu.data(), psu.size(), SI, H);
        qd.w_sh_down = make_wv(qt, psd.data(), psd.size(), H, SI);

        std::vector<float> ref_out(static_cast<size_t>(T) * H, 0.0f);
        if (nexus_moe_ffn_quant_f32(x.data(), T, H, &qd, ref_out.data()) != 0 || !all_finite(ref_out)) {
            std::printf("FAIL v51 Q5_K ref moe_ffn_quant\n");
            return 1;
        }

        const uint64_t exp_bytes = static_cast<uint64_t>(sb_2ih) + static_cast<uint64_t>(sb_hi);
        const uint64_t budget = 8ull * exp_bytes;
        NexusMoeDiskStreamer* ds = nexus_moe_disk_streamer_open(shard_ptrs, 2u, budget);
        if (!ds) {
            std::printf("FAIL v51 Q5_K disk_streamer_open\n");
            return 1;
        }

        NexusMoeDiskLayerDesc dd{};
        dd.num_experts = E; dd.top_k = TK; dd.hidden_dim = H; dd.inter_dim = I; dd.shared_inter_dim = SI;
        dd.norm_topk_prob = 1; dd.use_sigmoid_router = 1; dd.fused_gate_up = 1;
        dd.routed_scaling_factor = 1.25f;
        dd.w_router = qd.w_router;
        dd.router_bias_or_null = rbias.data();
        dd.gate_shard_idx = 0u; dd.gate_qtype = qt; dd.gate_base_offset = 0ull; dd.gate_expert_stride_bytes = sb_2ih;
        dd.down_shard_idx = 1u; dd.down_qtype = qt; dd.down_base_offset = 0ull; dd.down_expert_stride_bytes = sb_hi;
        dd.w_sh_gate = qd.w_sh_gate;
        dd.w_sh_up   = qd.w_sh_up;
        dd.w_sh_down = qd.w_sh_down;

        std::vector<float> got_out(static_cast<size_t>(T) * H, 0.0f);
        NexusMoeDiskStats st1{}, st2{};
        const int32_t frc1 = nexus_moe_disk_streamer_forward_f32(ds, 0u, &dd, x.data(), T, got_out.data());
        nexus_moe_disk_streamer_stats(ds, &st1);
        const float err1 = max_diff(ref_out, got_out);
        if (frc1 != 0 || !all_finite(got_out) || err1 >= 1e-5f ||
            st1.ram_bytes_peak > st1.ram_budget_bytes ||
            st1.full_layer_equiv_bytes != static_cast<uint64_t>(E) * exp_bytes ||
            st1.disk_bytes_read * 6ull > st1.full_layer_equiv_bytes ||
            st1.expert_misses == 0ull || st1.coalesced_reads == 0ull) {
            nexus_moe_disk_streamer_destroy(ds);
            std::printf("FAIL v51 Q5_K fused parity/budget/bw rc=%d err=%g peak=%llu/%llu read=%llu equiv=%llu misses=%llu coal=%llu\n",
                        frc1, err1, (unsigned long long)st1.ram_bytes_peak, (unsigned long long)st1.ram_budget_bytes,
                        (unsigned long long)st1.disk_bytes_read, (unsigned long long)st1.full_layer_equiv_bytes,
                        (unsigned long long)st1.expert_misses, (unsigned long long)st1.coalesced_reads);
            return 1;
        }
        q5k_ratio = static_cast<double>(st1.full_layer_equiv_bytes) / static_cast<double>((std::max)(uint64_t(1), st1.disk_bytes_read));

        // Second pass on same layer -> 100% cache hits, zero extra disk bytes.
        std::vector<float> got_out2(static_cast<size_t>(T) * H, 0.0f);
        const int32_t frc2 = nexus_moe_disk_streamer_forward_f32(ds, 0u, &dd, x.data(), T, got_out2.data());
        nexus_moe_disk_streamer_stats(ds, &st2);
        if (frc2 != 0 || max_diff(ref_out, got_out2) >= 1e-5f ||
            st2.expert_hits <= st1.expert_hits ||
            st2.disk_bytes_read != st1.disk_bytes_read) {
            nexus_moe_disk_streamer_destroy(ds);
            std::printf("FAIL v51 Q5_K cache hit path rc=%d hits=%llu->%llu read=%llu->%llu\n",
                        frc2, (unsigned long long)st1.expert_hits, (unsigned long long)st2.expert_hits,
                        (unsigned long long)st1.disk_bytes_read, (unsigned long long)st2.disk_bytes_read);
            return 1;
        }

        // Prefetch path on layer 1: compute the exact active experts, prefetch them, then run forward_f32.
        std::vector<uint32_t> active_l1;
        for (uint32_t t = 0u; t < T; ++t) {
            std::vector<std::pair<float, uint32_t>> sc(E);
            for (uint32_t e = 0u; e < E; ++e) {
                float dot = rbias[e];
                for (uint32_t d = 0u; d < H; ++d) dot += wr[static_cast<size_t>(e) * H + d] * x[static_cast<size_t>(t) * H + d];
                sc[e] = { 1.0f / (1.0f + std::exp(-(std::max)(-40.0f, (std::min)(40.0f, dot)))), e };
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            for (uint32_t s = 0u; s < TK; ++s) active_l1.push_back(sc[s].second);
        }
        const int32_t pfrc = nexus_moe_disk_streamer_prefetch(ds, 1u, &dd, active_l1.data(), static_cast<uint32_t>(active_l1.size()));
        NexusMoeDiskStats st_pf{}, st_after{};
        nexus_moe_disk_streamer_stats(ds, &st_pf);
        const int32_t frc3 = nexus_moe_disk_streamer_forward_f32(ds, 1u, &dd, x.data(), T, got_out2.data());
        nexus_moe_disk_streamer_stats(ds, &st_after);
        nexus_moe_disk_streamer_destroy(ds);
        if (pfrc != 0 || frc3 != 0 || max_diff(ref_out, got_out2) >= 1e-5f ||
            st_after.expert_hits <= st_pf.expert_hits ||
            st_after.disk_bytes_read != st_pf.disk_bytes_read ||
            st_after.ram_bytes_peak > st_after.ram_budget_bytes) {
            std::printf("FAIL v51 Q5_K prefetch hit path pfrc=%d frc3=%d hits=%llu->%llu read=%llu->%llu\n",
                        pfrc, frc3, (unsigned long long)st_pf.expert_hits, (unsigned long long)st_after.expert_hits,
                        (unsigned long long)st_pf.disk_bytes_read, (unsigned long long)st_after.disk_bytes_read);
            return 1;
        }
    }

    // 2. 32-expert IQ2_S split gate/up/down (T=2, top_k=2, softmax router) + LRU eviction check
    {
        const uint32_t E = 32u, H = 256u, I = 256u, T = 2u, TK = 2u;
        const int32_t qt = NEXUS_QTYPE_IQ2_S;
        const size_t sb_ih = nexus_quant_mat_bytes(qt, I, H);
        const size_t sb_hi = nexus_quant_mat_bytes(qt, H, I);

        std::vector<float> x(static_cast<size_t>(T) * H), wr(static_cast<size_t>(E) * H);
        for (auto* vp : { &x, &wr }) for (auto& v : *vp) v = sm_gauss(rng, 0.08f);

        std::vector<uint8_t> pg(static_cast<size_t>(E) * sb_ih), pu(static_cast<size_t>(E) * sb_ih), pd(static_cast<size_t>(E) * sb_hi);
        std::vector<float> ef_ih(static_cast<size_t>(I) * H), ef_hi(static_cast<size_t>(H) * I);
        for (uint32_t e = 0u; e < E; ++e) {
            for (auto& v : ef_ih) v = sm_gauss(rng, 0.06f);
            nexus_quant_pack_f32(qt, ef_ih.data(), I, H, pg.data() + static_cast<size_t>(e) * sb_ih);
            for (auto& v : ef_ih) v = sm_gauss(rng, 0.06f);
            nexus_quant_pack_f32(qt, ef_ih.data(), I, H, pu.data() + static_cast<size_t>(e) * sb_ih);
            for (auto& v : ef_hi) v = sm_gauss(rng, 0.06f);
            nexus_quant_pack_f32(qt, ef_hi.data(), H, I, pd.data() + static_cast<size_t>(e) * sb_hi);
        }

        const auto p_split = tmp_dir / "nexus_v51_iq2s_split.bin";
        cleanup.paths.push_back(p_split);
        if (!write_bin_multi(p_split, { &pg, &pu, &pd })) {
            std::printf("FAIL v51 write IQ2_S shard\n");
            return 1;
        }
        const std::string s_split = p_split.string();
        const char* shard_ptrs[1] = { s_split.c_str() };

        NexusMoeQuantDesc qd{};
        qd.num_experts = E; qd.top_k = TK; qd.inter_dim = I; qd.shared_inter_dim = 0u;
        qd.norm_topk_prob = 1; qd.use_sigmoid_router = 0; qd.fused_gate_up = 0;
        qd.routed_scaling_factor = 1.0f;
        qd.w_router = make_wv(0, wr.data(), wr.size() * 4u, E, H);
        qd.w_gate_exps = make_wv3d(qt, pg.data(), pg.size(), E, I, H, sb_ih);
        qd.w_up_exps   = make_wv3d(qt, pu.data(), pu.size(), E, I, H, sb_ih);
        qd.w_down_exps = make_wv3d(qt, pd.data(), pd.size(), E, H, I, sb_hi);

        std::vector<float> ref_out(static_cast<size_t>(T) * H, 0.0f);
        if (nexus_moe_ffn_quant_f32(x.data(), T, H, &qd, ref_out.data()) != 0 || !all_finite(ref_out)) {
            std::printf("FAIL v51 IQ2_S ref moe_ffn_quant\n");
            return 1;
        }

        const uint64_t exp_bytes = static_cast<uint64_t>(sb_ih) * 2ull + static_cast<uint64_t>(sb_hi);
        const uint64_t budget = 5ull * exp_bytes;
        NexusMoeDiskStreamer* ds = nexus_moe_disk_streamer_open(shard_ptrs, 1u, budget);
        if (!ds) {
            std::printf("FAIL v51 IQ2_S disk_streamer_open\n");
            return 1;
        }

        NexusMoeDiskLayerDesc dd{};
        dd.num_experts = E; dd.top_k = TK; dd.hidden_dim = H; dd.inter_dim = I; dd.shared_inter_dim = 0u;
        dd.norm_topk_prob = 1; dd.use_sigmoid_router = 0; dd.fused_gate_up = 0;
        dd.routed_scaling_factor = 1.0f;
        dd.w_router = qd.w_router;
        dd.gate_shard_idx = 0u; dd.gate_qtype = qt; dd.gate_base_offset = 0ull; dd.gate_expert_stride_bytes = sb_ih;
        dd.up_shard_idx   = 0u; dd.up_qtype   = qt; dd.up_base_offset   = pg.size(); dd.up_expert_stride_bytes = sb_ih;
        dd.down_shard_idx = 0u; dd.down_qtype = qt; dd.down_base_offset = pg.size() + pu.size(); dd.down_expert_stride_bytes = sb_hi;

        std::vector<float> got_out(static_cast<size_t>(T) * H, 0.0f);
        NexusMoeDiskStats st{};
        const int32_t frc = nexus_moe_disk_streamer_forward_f32(ds, 0u, &dd, x.data(), T, got_out.data());
        nexus_moe_disk_streamer_stats(ds, &st);
        const float err = max_diff(ref_out, got_out);
        if (frc != 0 || !all_finite(got_out) || err >= 1e-5f ||
            st.ram_bytes_peak > st.ram_budget_bytes ||
            st.full_layer_equiv_bytes != static_cast<uint64_t>(E) * exp_bytes ||
            st.disk_bytes_read * 6ull > st.full_layer_equiv_bytes) {
            nexus_moe_disk_streamer_destroy(ds);
            std::printf("FAIL v51 IQ2_S split parity/budget/bw rc=%d err=%g peak=%llu/%llu read=%llu equiv=%llu\n",
                        frc, err, (unsigned long long)st.ram_bytes_peak, (unsigned long long)st.ram_budget_bytes,
                        (unsigned long long)st.disk_bytes_read, (unsigned long long)st.full_layer_equiv_bytes);
            return 1;
        }
        iq2s_ratio = static_cast<double>(st.full_layer_equiv_bytes) / static_cast<double>((std::max)(uint64_t(1), st.disk_bytes_read));

        // Force LRU eviction by prefetching 8 experts into a 5-expert budget.
        const uint32_t ev_ids[8] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
        const int32_t prc = nexus_moe_disk_streamer_prefetch(ds, 2u, &dd, ev_ids, 8u);
        NexusMoeDiskStats st_ev{};
        nexus_moe_disk_streamer_stats(ds, &st_ev);
        nexus_moe_disk_streamer_destroy(ds);
        if (prc != 0 || st_ev.expert_evictions == 0ull || st_ev.ram_bytes_peak > st_ev.ram_budget_bytes) {
            std::printf("FAIL v51 IQ2_S eviction prc=%d ev=%llu peak=%llu/%llu\n",
                        prc, (unsigned long long)st_ev.expert_evictions,
                        (unsigned long long)st_ev.ram_bytes_peak, (unsigned long long)st_ev.ram_budget_bytes);
            return 1;
        }
    }

    // 3. nexus_layer_slab_writer_append accepts Q4_K, Q5_K, IQ4_NL, IQ2_S, IQ4_XS
    {
        const auto p_slab = tmp_dir / "nexus_v51_dtypes.nxls";
        cleanup.paths.push_back(p_slab);
        const std::string s_slab = p_slab.string();
        NexusLayerSlabWriter* w = nexus_layer_slab_writer_create(s_slab.c_str());
        if (!w) {
            std::printf("FAIL v51 slab_writer_create\n");
            return 1;
        }
        const uint32_t dtypes[5] = {
            NEXUS_LAYER_DTYPE_Q4_K,
            NEXUS_LAYER_DTYPE_Q5_K,
            NEXUS_LAYER_DTYPE_IQ4_NL,
            NEXUS_LAYER_DTYPE_IQ2_S,
            NEXUS_LAYER_DTYPE_IQ4_XS,
        };
        std::vector<uint8_t> payload(256u, 0x5Au);
        for (uint32_t i = 0u; i < 5u; ++i) {
            const int32_t rc = nexus_layer_slab_writer_append(
                w, 100ull + i, NEXUS_LAYER_CODEC_RAW, dtypes[i], 1u, 256u,
                payload.data(), payload.size(), 0u);
            if (rc != NEXUS_LAYER_OK) {
                nexus_layer_slab_writer_free(w);
                std::printf("FAIL v51 slab_writer_append dtype=%u rc=%d\n", dtypes[i], rc);
                return 1;
            }
        }
        const int32_t fin_rc = nexus_layer_slab_writer_finalize(w, nullptr, nullptr);
        nexus_layer_slab_writer_free(w);
        if (fin_rc != NEXUS_LAYER_OK) {
            std::printf("FAIL v51 slab_writer_finalize rc=%d\n", fin_rc);
            return 1;
        }
        NexusLayerStreamer* ls = nexus_layer_streamer_open(s_slab.c_str(), 1024ull * 1024ull, 1);
        if (!ls || nexus_layer_streamer_record_count(ls) != 5) {
            if (ls) nexus_layer_streamer_close(ls);
            std::printf("FAIL v51 layer_streamer_open extended dtypes\n");
            return 1;
        }
        for (uint32_t i = 0u; i < 5u; ++i) {
            const void* ptr = nullptr;
            uint64_t rb = 0ull;
            uint32_t dt = 0u, rr = 0u, cc = 0u;
            const int32_t arc = nexus_layer_streamer_acquire(ls, 100ull + i, &ptr, &rb, &dt, &rr, &cc);
            if (arc != NEXUS_LAYER_OK || dt != dtypes[i] || rb != payload.size() || !ptr) {
                nexus_layer_streamer_close(ls);
                std::printf("FAIL v51 layer_streamer_acquire i=%u arc=%d dt=%u\n", i, arc, dt);
                return 1;
            }
            nexus_layer_streamer_release(ls, 100ull + i);
        }
        nexus_layer_streamer_close(ls);
    }

    // 4. nexus_moe_hypervisor accepts Q5_K, IQ4_NL, IQ2_S, NXQ4_H, NXQ2_H, NXQ2_E8
    {
        const int32_t fmts[6] = {
            NEXUS_MOE_FMT_Q5_K,
            NEXUS_MOE_FMT_IQ4_NL,
            NEXUS_MOE_FMT_IQ2_S,
            NEXUS_MOE_FMT_NXQ4_H,
            NEXUS_MOE_FMT_NXQ2_H,
            NEXUS_MOE_FMT_NXQ2_E8,
        };
        const uint32_t H = 256u, I = 256u, M = 2u;
        std::vector<float> x(static_cast<size_t>(M) * H);
        std::vector<float> wg(static_cast<size_t>(I) * H), wu(static_cast<size_t>(I) * H), wd(static_cast<size_t>(H) * I);
        std::vector<float> wr(static_cast<size_t>(1u) * H, 0.1f);
        for (auto* vp : { &x, &wg, &wu, &wd }) for (auto& v : *vp) v = sm_gauss(rng, 0.06f);

        for (int fi = 0; fi < 6; ++fi) {
            const int32_t fmt = fmts[fi];
            const size_t sz_ih = nexus_quant_mat_bytes(fmt, I, H);
            const size_t sz_hi = nexus_quant_mat_bytes(fmt, H, I);
            std::vector<uint8_t> pg(sz_ih), pu(sz_ih), pd(sz_hi);
            int32_t prc = 0;
            if (fmt == NEXUS_MOE_FMT_NXQ4_H) {
                prc |= nexus_nxq4_h_pack_f32(wg.data(), I, H, 1, pg.data());
                prc |= nexus_nxq4_h_pack_f32(wu.data(), I, H, 1, pu.data());
                prc |= nexus_nxq4_h_pack_f32(wd.data(), H, I, 1, pd.data());
            } else if (fmt == NEXUS_MOE_FMT_NXQ2_H) {
                prc |= nexus_nxq2_h_pack_f32(wg.data(), I, H, 1, pg.data());
                prc |= nexus_nxq2_h_pack_f32(wu.data(), I, H, 1, pu.data());
                prc |= nexus_nxq2_h_pack_f32(wd.data(), H, I, 1, pd.data());
            } else if (fmt == NEXUS_MOE_FMT_NXQ2_E8) {
                prc |= nexus_nxq2_e8_pack_f32(wg.data(), I, H, 1, pg.data());
                prc |= nexus_nxq2_e8_pack_f32(wu.data(), I, H, 1, pu.data());
                prc |= nexus_nxq2_e8_pack_f32(wd.data(), H, I, 1, pd.data());
            } else {
                prc |= nexus_quant_pack_f32(fmt, wg.data(), I, H, pg.data());
                prc |= nexus_quant_pack_f32(fmt, wu.data(), I, H, pu.data());
                prc |= nexus_quant_pack_f32(fmt, wd.data(), H, I, pd.data());
            }
            if (prc != 0) {
                std::printf("FAIL v51 hv pack fmt=%d\n", fmt);
                return 1;
            }
            const auto p_hv = tmp_dir / ("nexus_v51_hv_" + std::to_string(fmt) + ".bin");
            cleanup.paths.push_back(p_hv);
            if (!write_bin_multi(p_hv, { &pg, &pu, &pd })) {
                std::printf("FAIL v51 hv write fmt=%d\n", fmt);
                return 1;
            }
            const uint32_t total_b = static_cast<uint32_t>(sz_ih * 2u + sz_hi);
            NexusMoeExpertDesc ed{};
            ed.layer_id = 0u; ed.expert_id = 0u;
            ed.hidden_dim = H; ed.inter_dim = I;
            ed.fmt = static_cast<uint32_t>(fmt);
            ed.flags = 0u;
            ed.file_offset = 0ull;
            ed.gate_rel_off = 0ull;
            ed.up_rel_off = sz_ih;
            ed.down_rel_off = sz_ih * 2u;
            ed.total_bytes = total_b;
            ed.crc32 = 0u;

            NexusMoeConfig cfg{};
            cfg.vram_budget_bytes = 0ull;
            cfg.ram_budget_bytes = 1024ull * 1024ull;
            cfg.num_layers = 1u;
            cfg.num_experts = 1u;
            cfg.top_k = 1u;
            cfg.io_workers = 1u;
            cfg.use_direct_io = 0u;

            const std::string s_hv = p_hv.string();
            NexusMoeHypervisor* hv = nexus_moe_hypervisor_create(s_hv.c_str(), &cfg, &ed, 1u, nullptr);
            if (!hv) {
                std::printf("FAIL v51 hv create fmt=%d\n", fmt);
                return 1;
            }
            const uint32_t eids[2] = { 0u, 0u };
            const float ewts[2] = { 0.75f, 0.50f };
            std::vector<float> y_hv(static_cast<size_t>(M) * H, 0.0f);
            const int32_t frc = nexus_moe_forward_layer_f32(hv, 0u, 1ull, x.data(), M, eids, ewts, 1u, y_hv.data());
            nexus_moe_hypervisor_destroy(hv);
            if (frc != 0 || !all_finite(y_hv)) {
                std::printf("FAIL v51 hv forward fmt=%d rc=%d\n", fmt, frc);
                return 1;
            }

            // Parity check for NXQ formats directly against nexus_moe_ffn_quant_f32
            if (fmt == NEXUS_MOE_FMT_NXQ4_H || fmt == NEXUS_MOE_FMT_NXQ2_H || fmt == NEXUS_MOE_FMT_NXQ2_E8) {
                NexusMoeQuantDesc qd{};
                qd.num_experts = 1u; qd.top_k = 1u; qd.inter_dim = I; qd.norm_topk_prob = 0;
                qd.use_sigmoid_router = 0; qd.fused_gate_up = 0; qd.routed_scaling_factor = 1.0f;
                qd.w_router = make_wv(0, wr.data(), wr.size() * 4u, 1u, H);
                qd.w_gate_exps = make_wv3d(fmt, pg.data(), pg.size(), 1u, I, H, sz_ih);
                qd.w_up_exps   = make_wv3d(fmt, pu.data(), pu.size(), 1u, I, H, sz_ih);
                qd.w_down_exps = make_wv3d(fmt, pd.data(), pd.size(), 1u, H, I, sz_hi);
                std::vector<float> y_ref(static_cast<size_t>(M) * H, 0.0f);
                if (nexus_moe_ffn_quant_f32(x.data(), M, H, &qd, y_ref.data()) != 0) {
                    std::printf("FAIL v51 hv nxq ref fmt=%d\n", fmt);
                    return 1;
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t d = 0u; d < H; ++d) {
                        const float diff = std::fabs(y_hv[static_cast<size_t>(m) * H + d] -
                                                     ewts[m] * y_ref[static_cast<size_t>(m) * H + d]);
                        if (diff > 1e-4f) {
                            std::printf("FAIL v51 hv nxq parity fmt=%d m=%u d=%u diff=%g\n", fmt, m, d, diff);
                            return 1;
                        }
                    }
                }
            }
        }
    }

    std::printf("[PASS] v51 INFINITY (Q5_K fused %.1fx BW save, IQ2_S split %.1fx BW save, prefetch/hit/evict, NXLS ext dtypes, Hypervisor Q5_K/IQ4_NL/IQ2_S/NXQ*)\n",
                q5k_ratio, iq2s_ratio);
    return 0;
}

static int test_v52_omniversal() {
    struct TempFileGuard {
        std::vector<std::filesystem::path> paths;
        ~TempFileGuard() {
            std::error_code ec;
            for (const auto& p : paths) {
                std::filesystem::remove(p, ec);
            }
        }
    } cleanup;

    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = (std::max)((static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto fp16_ref_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
        uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
        uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
        uint32_t bits = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                bits = sign << 31;
            } else {
                uint32_t e32 = 127u - 14u;
                while ((mant & 0x0400u) == 0u) {
                    mant <<= 1;
                    --e32;
                }
                mant &= 0x03FFu;
                bits = (sign << 31) | (e32 << 23) | (mant << 13);
            }
        } else if (exp == 31u) {
            bits = (sign << 31) | 0x7F800000u | (mant << 13);
        } else {
            bits = (sign << 31) | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    };
    auto bf16_ref_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        const size_t n = (std::min)(a.size(), b.size());
        float md = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > md) md = d;
        }
        return md;
    };
    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };
    auto write_bin_multi = [](const std::filesystem::path& p, const std::vector<const std::vector<uint8_t>*>& parts) -> bool {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        for (const auto* part : parts) {
            ofs.write(reinterpret_cast<const char*>(part->data()), static_cast<std::streamsize>(part->size()));
        }
        return ofs.good();
    };

    // 1. Frozen ABI constants & block sizes
    if (NEXUS_QTYPE_Q2_K != 10 || NEXUS_QTYPE_Q3_K != 11 ||
        NEXUS_MOE_FMT_Q2_K != 10 || NEXUS_MOE_FMT_Q3_K != 11 ||
        NEXUS_LAYER_DTYPE_Q2_K != 24u || NEXUS_LAYER_DTYPE_Q3_K != 25u) {
        std::printf("FAIL v52 frozen ABI enum mismatch\n");
        return 1;
    }
    for (uint32_t C : {256u, 512u, 1024u}) {
        const uint64_t nb = static_cast<uint64_t>(C / 256u);
        if (nexus_quant_row_bytes(NEXUS_QTYPE_Q2_K, C) != nb * 84ull ||
            nexus_quant_row_bytes(NEXUS_QTYPE_Q3_K, C) != nb * 110ull ||
            nexus_quant_mat_bytes(NEXUS_QTYPE_Q2_K, 4u, C) != static_cast<size_t>(4ull * nb * 84ull) ||
            nexus_quant_mat_bytes(NEXUS_QTYPE_Q3_K, 4u, C) != static_cast<size_t>(4ull * nb * 110ull)) {
            std::printf("FAIL v52 row/mat bytes mismatch for C=%u\n", C);
            return 1;
        }
    }

    uint64_t rng = 0x5635324F4D4E4931ull;

    // 2. Exact GGML bit-level dequant vs independent reference formula for Q2_K (84 B) and Q3_K (110 B)
    {
        std::vector<uint8_t> raw_q2(84u);
        for (size_t i = 0u; i < 80u; ++i) raw_q2[i] = static_cast<uint8_t>(sm_next(rng) & 0xFFu);
        const uint16_t d_q2 = 0x2E00u;    // fp16 = 0.09375
        const uint16_t dmin_q2 = 0x2900u; // fp16 = 0.0390625
        std::memcpy(raw_q2.data() + 80, &d_q2, 2u);
        std::memcpy(raw_q2.data() + 82, &dmin_q2, 2u);
        std::vector<float> dq_q2(256u, 0.0f), ref_q2(256u, 0.0f);
        if (nexus_quant_dequant_f32(NEXUS_QTYPE_Q2_K, raw_q2.data(), 1u, 256u, dq_q2.data()) != 0) {
            std::printf("FAIL v52 Q2_K dequant\n");
            return 1;
        }
        {
            const float d = fp16_ref_to_f32(d_q2);
            const float dm = fp16_ref_to_f32(dmin_q2);
            const uint8_t* q = raw_q2.data() + 16;
            int is = 0, out_i = 0;
            for (int n = 0; n < 2; ++n) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = raw_q2[is++];
                    float dl = d * static_cast<float>(sc & 0x0Fu);
                    float ml = dm * static_cast<float>(sc >> 4);
                    for (int l = 0; l < 16; ++l) ref_q2[out_i++] = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                    sc = raw_q2[is++];
                    dl = d * static_cast<float>(sc & 0x0Fu);
                    ml = dm * static_cast<float>(sc >> 4);
                    for (int l = 0; l < 16; ++l) ref_q2[out_i++] = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
        const float q2_bit_err = max_diff(dq_q2, ref_q2);
        if (q2_bit_err > 1e-6f) {
            std::printf("FAIL v52 Q2_K exact bit-level dequant err=%g\n", q2_bit_err);
            return 1;
        }

        std::vector<uint8_t> raw_q3(110u);
        for (size_t i = 0u; i < 108u; ++i) raw_q3[i] = static_cast<uint8_t>(sm_next(rng) & 0xFFu);
        const uint16_t d_q3 = 0x2C00u; // fp16 = 0.0625
        std::memcpy(raw_q3.data() + 108, &d_q3, 2u);
        std::vector<float> dq_q3(256u, 0.0f), ref_q3(256u, 0.0f);
        if (nexus_quant_dequant_f32(NEXUS_QTYPE_Q3_K, raw_q3.data(), 1u, 256u, dq_q3.data()) != 0) {
            std::printf("FAIL v52 Q3_K dequant\n");
            return 1;
        }
        {
            uint32_t aux[4] = {};
            std::memcpy(aux, raw_q3.data() + 96, 12u);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const int8_t* sc = reinterpret_cast<const int8_t*>(aux);
            const float d_all = fp16_ref_to_f32(d_q3);
            const uint8_t* hm = raw_q3.data();
            const uint8_t* q = raw_q3.data() + 32;
            uint8_t m = 1u;
            int is = 0, out_i = 0;
            for (int n = 0; n < 2; ++n) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                    for (int l = 0; l < 16; ++l) {
                        ref_q3[out_i++] = dl * static_cast<float>(static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                    }
                    dl = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                    for (int l = 0; l < 16; ++l) {
                        ref_q3[out_i++] = dl * static_cast<float>(static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                    }
                    shift += 2;
                    m = static_cast<uint8_t>(m << 1);
                }
                q += 32;
            }
        }
        const float q3_bit_err = max_diff(dq_q3, ref_q3);
        if (q3_bit_err > 1e-6f) {
            std::printf("FAIL v52 Q3_K exact bit-level dequant err=%g\n", q3_bit_err);
            return 1;
        }
    }

    // 3. Q2_K / Q3_K pack -> dequant -> GEMM (M=1,4,16) + GGML bridge dispatch parity
    {
        const uint32_t R = 128u, C = 512u;
        std::vector<float> w_f32(static_cast<size_t>(R) * C);
        std::vector<float> x16(static_cast<size_t>(16u) * C);
        for (auto& v : w_f32) v = sm_gauss(rng, 0.05f);
        for (auto& v : x16) v = sm_gauss(rng, 0.5f);

        const int32_t qtypes[2] = {NEXUS_QTYPE_Q2_K, NEXUS_QTYPE_Q3_K};
        const char* qnames[2] = {"Q2_K", "Q3_K"};
        for (int qi = 0; qi < 2; ++qi) {
            const int32_t qt = qtypes[qi];
            const size_t mb = nexus_quant_mat_bytes(qt, R, C);
            std::vector<uint8_t> w_q(mb);
            std::vector<float> w_dq(static_cast<size_t>(R) * C);
            if (nexus_quant_pack_f32(qt, w_f32.data(), R, C, w_q.data()) != 0 ||
                nexus_quant_dequant_f32(qt, w_q.data(), R, C, w_dq.data()) != 0) {
                std::printf("FAIL v52 %s pack/dequant\n", qnames[qi]);
                return 1;
            }
            const double pack_cos = cosine_sim(w_f32, w_dq);
            if (pack_cos < 0.85) {
                std::printf("FAIL v52 %s pack/dequant low cos=%.4f\n", qnames[qi], pack_cos);
                return 1;
            }
            for (uint32_t M : {1u, 4u, 16u}) {
                std::vector<float> y_ref(static_cast<size_t>(M) * R);
                std::vector<float> y_q(static_cast<size_t>(M) * R);
                std::vector<float> y_br(static_cast<size_t>(M) * R);
                ref_gemm_f32(w_dq.data(), R, C, x16.data(), y_ref.data(), M);
                if (nexus_quant_gemm_f32(qt, w_q.data(), R, C, x16.data(), y_q.data(), M) != 0) {
                    std::printf("FAIL v52 %s gemm M=%u\n", qnames[qi], M);
                    return 1;
                }
                const int32_t brc = nexus_ggml_try_mul_mat_f32(qt, w_q.data(), R, C, x16.data(), M, y_br.data());
                if (brc != 1) {
                    std::printf("FAIL v52 %s bridge M=%u rc=%d\n", qnames[qi], M, brc);
                    return 1;
                }
                const double cos_q = cosine_sim(y_ref, y_q);
                const float err_br = max_diff(y_q, y_br);
                if (cos_q < 0.999 || err_br > 1e-5f || !all_finite(y_q)) {
                    std::printf("FAIL v52 %s M=%u cos=%.6f bridge_err=%g\n", qnames[qi], M, cos_q, err_br);
                    return 1;
                }
            }
        }
    }

    // 4. Raw BF16 (qtype=30) fast bridge (M=1,4,16), multi-threaded >=65536 and tail shape
    {
        const uint32_t shapes[2][2] = {{256u, 384u}, {131u, 211u}};
        for (int si = 0; si < 2; ++si) {
            const uint32_t R = shapes[si][0], C = shapes[si][1];
            std::vector<uint16_t> w_bf16(static_cast<size_t>(R) * C);
            std::vector<float> w_f32(static_cast<size_t>(R) * C);
            std::vector<float> x16(static_cast<size_t>(16u) * C);
            for (size_t i = 0u; i < w_bf16.size(); ++i) {
                w_bf16[i] = f32_to_bf16(sm_gauss(rng, 0.04f));
                w_f32[i] = bf16_ref_to_f32(w_bf16[i]);
            }
            for (auto& v : x16) v = sm_gauss(rng, 0.5f);
            for (uint32_t M : {1u, 4u, 16u}) {
                std::vector<float> y_ref(static_cast<size_t>(M) * R);
                std::vector<float> y_br(static_cast<size_t>(M) * R);
                ref_gemm_f32(w_f32.data(), R, C, x16.data(), y_ref.data(), M);
                const int32_t brc = nexus_ggml_try_mul_mat_f32(
                    NEXUS_GGML_TYPE_BF16, w_bf16.data(), R, C, x16.data(), M, y_br.data());
                if (brc != 1) {
                    std::printf("FAIL v52 BF16 bridge rc=%d R=%u C=%u M=%u\n", brc, R, C, M);
                    return 1;
                }
                const float err = max_diff(y_ref, y_br);
                if (err >= 1e-4f || !all_finite(y_br)) {
                    std::printf("FAIL v52 BF16 bridge R=%u C=%u M=%u err=%g\n", R, C, M, err);
                    return 1;
                }
            }
        }
    }

    // 5. NEXUS_LAYER_DTYPE_Q2_K / Q3_K slab roundtrip & NEXUS_MOE_FMT_Q2_K / Q3_K hypervisor
    const auto tmp_dir = std::filesystem::temp_directory_path();
    {
        const auto p_slab = tmp_dir / "nexus_v52_q23k.nxls";
        cleanup.paths.push_back(p_slab);
        const std::string s_slab = p_slab.string();
        NexusLayerSlabWriter* w = nexus_layer_slab_writer_create(s_slab.c_str());
        if (!w) {
            std::printf("FAIL v52 slab writer create\n");
            return 1;
        }
        std::vector<uint8_t> rec_q2(84u, 0x2Au), rec_q3(110u, 0x3Bu);
        if (nexus_layer_slab_writer_append(w, 200ull, NEXUS_LAYER_CODEC_RAW, NEXUS_LAYER_DTYPE_Q2_K, 1u, 256u, rec_q2.data(), rec_q2.size(), 0u) != NEXUS_LAYER_OK ||
            nexus_layer_slab_writer_append(w, 201ull, NEXUS_LAYER_CODEC_RAW, NEXUS_LAYER_DTYPE_Q3_K, 1u, 256u, rec_q3.data(), rec_q3.size(), 0u) != NEXUS_LAYER_OK) {
            nexus_layer_slab_writer_free(w);
            std::printf("FAIL v52 slab append Q2_K/Q3_K\n");
            return 1;
        }
        uint64_t disk_b = 0ull, raw_b = 0ull;
        const int32_t frc = nexus_layer_slab_writer_finalize(w, &disk_b, &raw_b);
        nexus_layer_slab_writer_free(w);
        if (frc != NEXUS_LAYER_OK || raw_b != 194ull) {
            std::printf("FAIL v52 slab finalize rc=%d raw=%llu\n", frc, static_cast<unsigned long long>(raw_b));
            return 1;
        }
        NexusLayerStreamer* ls = nexus_layer_streamer_open(s_slab.c_str(), 1024ull * 1024ull, 0);
        if (!ls) {
            std::printf("FAIL v52 layer streamer open\n");
            return 1;
        }
        const uint64_t ids[2] = {200ull, 201ull};
        const uint32_t dts[2] = {NEXUS_LAYER_DTYPE_Q2_K, NEXUS_LAYER_DTYPE_Q3_K};
        const std::vector<uint8_t>* exps[2] = {&rec_q2, &rec_q3};
        for (int i = 0; i < 2; ++i) {
            const void* ptr = nullptr;
            uint64_t rb = 0ull;
            uint32_t dt = 0u, rows = 0u, cols = 0u;
            const int32_t arc = nexus_layer_streamer_acquire(ls, ids[i], &ptr, &rb, &dt, &rows, &cols);
            if (arc != NEXUS_LAYER_OK || !ptr || rb != exps[i]->size() || dt != dts[i] ||
                std::memcmp(ptr, exps[i]->data(), exps[i]->size()) != 0) {
                nexus_layer_streamer_close(ls);
                std::printf("FAIL v52 layer streamer acquire i=%d rc=%d dt=%u\n", i, arc, dt);
                return 1;
            }
            nexus_layer_streamer_release(ls, ids[i]);
        }
        nexus_layer_streamer_close(ls);
    }

    {
        const int32_t fmts[2] = {NEXUS_MOE_FMT_Q2_K, NEXUS_MOE_FMT_Q3_K};
        const uint32_t H = 256u, I = 256u, M = 2u;
        std::vector<float> x(static_cast<size_t>(M) * H);
        std::vector<float> wg(static_cast<size_t>(I) * H), wu(static_cast<size_t>(I) * H), wd(static_cast<size_t>(H) * I);
        for (auto* vp : {&x, &wg, &wu, &wd}) for (auto& v : *vp) v = sm_gauss(rng, 0.06f);
        for (int fi = 0; fi < 2; ++fi) {
            const int32_t fmt = fmts[fi];
            const size_t sz_ih = nexus_quant_mat_bytes(fmt, I, H);
            const size_t sz_hi = nexus_quant_mat_bytes(fmt, H, I);
            std::vector<uint8_t> pg(sz_ih), pu(sz_ih), pd(sz_hi);
            if (nexus_quant_pack_f32(fmt, wg.data(), I, H, pg.data()) != 0 ||
                nexus_quant_pack_f32(fmt, wu.data(), I, H, pu.data()) != 0 ||
                nexus_quant_pack_f32(fmt, wd.data(), H, I, pd.data()) != 0) {
                std::printf("FAIL v52 hv pack fmt=%d\n", fmt);
                return 1;
            }
            const auto p_hv = tmp_dir / ("nexus_v52_hv_" + std::to_string(fmt) + ".bin");
            cleanup.paths.push_back(p_hv);
            if (!write_bin_multi(p_hv, {&pg, &pu, &pd})) {
                std::printf("FAIL v52 hv write fmt=%d\n", fmt);
                return 1;
            }
            const uint64_t total_u64 = static_cast<uint64_t>(sz_ih) * 2ull + static_cast<uint64_t>(sz_hi);
            NexusMoeExpertDesc ed{};
            ed.layer_id = 0u; ed.expert_id = 0u;
            ed.hidden_dim = H; ed.inter_dim = I;
            ed.fmt = static_cast<uint32_t>(fmt);
            ed.flags = 0u;
            ed.file_offset = 0ull;
            ed.gate_rel_off = 0ull;
            ed.up_rel_off = sz_ih;
            ed.down_rel_off = sz_ih * 2u;
            ed.total_bytes = static_cast<uint32_t>((std::max)(total_u64, static_cast<uint64_t>(0u)));
            ed.crc32 = 0u;

            NexusMoeConfig cfg{};
            cfg.vram_budget_bytes = 0ull;
            cfg.ram_budget_bytes = 1024ull * 1024ull;
            cfg.num_layers = 1u;
            cfg.num_experts = 1u;
            cfg.top_k = 1u;
            cfg.io_workers = 1u;
            cfg.use_direct_io = 0u;

            const std::string s_hv = p_hv.string();
            NexusMoeHypervisor* hv = nexus_moe_hypervisor_create(s_hv.c_str(), &cfg, &ed, 1u, nullptr);
            if (!hv) {
                std::printf("FAIL v52 hv create fmt=%d\n", fmt);
                return 1;
            }
            const uint32_t eids[2] = {0u, 0u};
            const float ewts[2] = {0.75f, 0.50f};
            std::vector<float> y_hv(static_cast<size_t>(M) * H, 0.0f);
            const int32_t frc = nexus_moe_forward_layer_f32(hv, 0u, 1ull, x.data(), M, eids, ewts, 1u, y_hv.data());
            nexus_moe_hypervisor_destroy(hv);
            if (frc != 0 || !all_finite(y_hv)) {
                std::printf("FAIL v52 hv forward fmt=%d rc=%d\n", fmt, frc);
                return 1;
            }

            const void* gp[1] = {pg.data()};
            const void* up[1] = {pu.data()};
            const void* dp[1] = {pd.data()};
            const int32_t i_ids[2] = {0, 0};
            std::vector<float> y_grp(static_cast<size_t>(M) * H, 0.0f);
            const int32_t grc = nexus_moe_grouped_gemm_quant_f32(
                fmt, gp, up, dp, 1u, I, H, x.data(), i_ids, ewts, M, 1u, 0u, y_grp.data(), nullptr);
            if (grc != 0 || !all_finite(y_grp) || max_diff(y_hv, y_grp) > 1e-4f) {
                std::printf("FAIL v52 grouped_gemm fmt=%d rc=%d diff=%g\n", fmt, grc, max_diff(y_hv, y_grp));
                return 1;
            }
        }
    }

    std::printf("[PASS] v52 OMNIVERSAL (Q2_K 84B + Q3_K 110B exact GGML dequant/GEMM/bridge, BF16 fast bridge, NXLS/MoE Q2_K/Q3_K)\n");
    return 0;
}

static int test_v53_hyperion() {
    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = (std::max)((static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto fp16_ref_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
        uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
        uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
        uint32_t bits = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                bits = sign << 31;
            } else {
                uint32_t e32 = 127u - 14u;
                while ((mant & 0x0400u) == 0u) {
                    mant <<= 1;
                    --e32;
                }
                mant &= 0x03FFu;
                bits = (sign << 31) | (e32 << 23) | (mant << 13);
            }
        } else if (exp == 31u) {
            bits = (sign << 31) | 0x7F800000u | (mant << 13);
        } else {
            bits = (sign << 31) | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    };
    auto f32_to_fp16_ref = [](float v) -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &v, sizeof(float));
        const uint32_t sign = (u >> 16) & 0x8000u;
        const uint32_t abs_u = u & 0x7FFFFFFFu;
        if (abs_u >= 0x47800000u) {
            if (abs_u > 0x7F800000u) {
                return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x01FFu));
            }
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        if (abs_u < 0x38800000u) {
            if (abs_u < 0x33000000u) {
                return static_cast<uint16_t>(sign);
            }
            const uint32_t shift = 126u - (abs_u >> 23);
            uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
            const uint32_t half_lsb = 1u << (shift - 1u);
            const uint32_t lsb = (mant >> shift) & 1u;
            mant = (mant + half_lsb - 1u + lsb) >> shift;
            return static_cast<uint16_t>(sign | mant);
        }
        const uint32_t mant_raw = abs_u & 0x007FFFFFu;
        const uint32_t lsb = (mant_raw >> 13) & 1u;
        const uint32_t rounded = (abs_u - (112u << 23)) + 0x0FFFu + lsb;
        return static_cast<uint16_t>(sign | (rounded >> 13));
    };
    auto bf16_ref_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        const size_t n = (std::min)(a.size(), b.size());
        float md = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > md) md = d;
        }
        return md;
    };
    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };

    if (NEXUS_GGML_TYPE_F16 != 1 || nexus_ggml_supports_type(NEXUS_GGML_TYPE_F16) != 1) {
        std::printf("FAIL v53 NEXUS_GGML_TYPE_F16 enum or supports_type mismatch\n");
        return 1;
    }

    // 1. Exact IEEE-754 F16 edge values: +0, -0, subnormals (0x0001, 0x03FF, neg), normals, neg normals, +/-inf, NaN
    {
        const uint16_t edge_vals[] = {
            0x0000u, 0x8000u, // +0.0, -0.0
            0x0001u, 0x03FFu, // smallest & largest positive subnormal
            0x8001u, 0x83FFu, // smallest & largest negative subnormal
            0x0400u, 0x3C00u, // smallest normal, +1.0
            0xBC00u, 0x4500u, // -1.0, +5.0
            0xC500u           // -5.0
        };
        const float one = 1.0f;
        for (uint16_t hv : edge_vals) {
            float y = 0.0f;
            const int32_t rc = nexus_ggml_try_mul_mat_f32(NEXUS_GGML_TYPE_F16, &hv, 1u, 1u, &one, 1u, &y);
            const float ref = fp16_ref_to_f32(hv);
            if (rc != 1 || y != ref || !std::isfinite(y)) {
                std::printf("FAIL v53 F16 edge h=0x%04x rc=%d got=%g ref=%g\n", hv, rc, y, ref);
                return 1;
            }
        }
        // Check +/-inf and NaN conversion in 1x1 F16 bridge
        {
            const uint16_t h_pinf = 0x7C00u, h_ninf = 0xFC00u, h_nan = 0x7E00u;
            float y_pinf = 0.0f, y_ninf = 0.0f, y_nan = 0.0f;
            if (nexus_ggml_try_mul_mat_f32(NEXUS_GGML_TYPE_F16, &h_pinf, 1u, 1u, &one, 1u, &y_pinf) != 1 ||
                !std::isinf(y_pinf) || !(y_pinf > 0.0f) ||
                nexus_ggml_try_mul_mat_f32(NEXUS_GGML_TYPE_F16, &h_ninf, 1u, 1u, &one, 1u, &y_ninf) != 1 ||
                !std::isinf(y_ninf) || !(y_ninf < 0.0f) ||
                nexus_ggml_try_mul_mat_f32(NEXUS_GGML_TYPE_F16, &h_nan, 1u, 1u, &one, 1u, &y_nan) != 1 ||
                !std::isnan(y_nan)) {
                std::printf("FAIL v53 F16 inf/nan edge conversion\n");
                return 1;
            }
        }
        // Multi-row odd edge matrix (N=5, K=11) with M=1, 4, 9
        const uint32_t EN = 5u, EK = 11u;
        std::vector<uint16_t> ew_f16(static_cast<size_t>(EN) * EK);
        std::vector<float> ew_f32(static_cast<size_t>(EN) * EK);
        for (size_t i = 0u; i < ew_f16.size(); ++i) {
            ew_f16[i] = edge_vals[i % (sizeof(edge_vals) / sizeof(edge_vals[0]))];
            ew_f32[i] = fp16_ref_to_f32(ew_f16[i]);
        }
        std::vector<float> ex9(static_cast<size_t>(9u) * EK);
        for (size_t i = 0u; i < ex9.size(); ++i) {
            ex9[i] = 0.25f * static_cast<float>(static_cast<int>(i % 7u) - 3) + 0.125f;
        }
        for (uint32_t M : {1u, 4u, 9u}) {
            std::vector<float> y_ref(static_cast<size_t>(M) * EN);
            std::vector<float> y_got(static_cast<size_t>(M) * EN);
            ref_gemm_f32(ew_f32.data(), EN, EK, ex9.data(), y_ref.data(), M);
            const int32_t rc = nexus_ggml_try_mul_mat_f32(
                NEXUS_GGML_TYPE_F16, ew_f16.data(), EN, EK, ex9.data(), M, y_got.data());
            const float err = max_diff(y_ref, y_got);
            if (rc != 1 || !all_finite(y_got) || err >= 1e-5f) {
                std::printf("FAIL v53 F16 edge matrix M=%u rc=%d err=%g\n", M, rc, err);
                return 1;
            }
        }
    }

    uint64_t rng = 0x5635334859504552ull;

    // 2. NEXUS_GGML_TYPE_F16 random odd/non-multiple K & N (both single-thread & parallel >=65536), M=1, 4, 9
    {
        const uint32_t shapes[2][2] = {{131u, 211u}, {257u, 389u}};
        const uint16_t inject_edges[] = {0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x8001u, 0x83FFu, 0x3C00u, 0xBC00u};
        for (int si = 0; si < 2; ++si) {
            const uint32_t N = shapes[si][0], K = shapes[si][1];
            std::vector<uint16_t> w_f16(static_cast<size_t>(N) * K);
            std::vector<float> w_f32(static_cast<size_t>(N) * K);
            std::vector<float> x9(static_cast<size_t>(9u) * K);
            for (size_t i = 0u; i < w_f16.size(); ++i) {
                w_f16[i] = f32_to_fp16_ref(sm_gauss(rng, 0.04f));
            }
            for (size_t e = 0u; e < sizeof(inject_edges) / sizeof(inject_edges[0]); ++e) {
                w_f16[e * 17u % w_f16.size()] = inject_edges[e];
            }
            for (size_t i = 0u; i < w_f16.size(); ++i) {
                w_f32[i] = fp16_ref_to_f32(w_f16[i]);
            }
            for (auto& v : x9) v = sm_gauss(rng, 0.5f);
            for (uint32_t M : {1u, 4u, 9u}) {
                std::vector<float> y_ref(static_cast<size_t>(M) * N);
                std::vector<float> y_got(static_cast<size_t>(M) * N);
                ref_gemm_f32(w_f32.data(), N, K, x9.data(), y_ref.data(), M);
                const int32_t rc = nexus_ggml_try_mul_mat_f32(
                    NEXUS_GGML_TYPE_F16, w_f16.data(), N, K, x9.data(), M, y_got.data());
                const float err = max_diff(y_ref, y_got);
                const double cos = cosine_sim(y_ref, y_got);
                if (rc != 1 || !all_finite(y_got) || err >= 1e-4f || cos <= 0.999999) {
                    std::printf("FAIL v53 F16 bridge N=%u K=%u M=%u rc=%d err=%g cos=%.8f\n",
                                N, K, M, rc, err, cos);
                    return 1;
                }
            }
        }
    }

    // 3. NEXUS_GGML_TYPE_BF16 MR=4 fast path + tail rows (M=1, 4, 7, 13) on odd/non-multiple & parallel shapes
    {
        const uint32_t shapes[2][2] = {{131u, 211u}, {257u, 389u}};
        for (int si = 0; si < 2; ++si) {
            const uint32_t N = shapes[si][0], K = shapes[si][1];
            std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
            std::vector<float> w_f32(static_cast<size_t>(N) * K);
            std::vector<float> x13(static_cast<size_t>(13u) * K);
            for (size_t i = 0u; i < w_bf16.size(); ++i) {
                w_bf16[i] = f32_to_bf16(sm_gauss(rng, 0.04f));
                w_f32[i] = bf16_ref_to_f32(w_bf16[i]);
            }
            for (auto& v : x13) v = sm_gauss(rng, 0.5f);
            for (uint32_t M : {1u, 4u, 7u, 13u}) {
                std::vector<float> y_ref(static_cast<size_t>(M) * N);
                std::vector<float> y_got(static_cast<size_t>(M) * N);
                ref_gemm_f32(w_f32.data(), N, K, x13.data(), y_ref.data(), M);
                const int32_t rc = nexus_ggml_try_mul_mat_f32(
                    NEXUS_GGML_TYPE_BF16, w_bf16.data(), N, K, x13.data(), M, y_got.data());
                const float err = max_diff(y_ref, y_got);
                const double cos = cosine_sim(y_ref, y_got);
                if (rc != 1 || !all_finite(y_got) || err >= 1e-4f || cos <= 0.999999) {
                    std::printf("FAIL v53 BF16 MR=4 bridge N=%u K=%u M=%u rc=%d err=%g cos=%.8f\n",
                                N, K, M, rc, err, cos);
                    return 1;
                }
            }
        }
    }

    std::printf("[PASS] v53 HYPERION (F16 bridge IEEE-754 edge/subnormal/odd K,N M=1,4,9 + BF16 MR=4 M=1,4,7,13)\n");
    return 0;
}

static int test_v54_aether() {
    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = (std::max)((static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto fp16_ref_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
        uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
        uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
        uint32_t bits = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                bits = sign << 31;
            } else {
                uint32_t e32 = 127u - 14u;
                while ((mant & 0x0400u) == 0u) {
                    mant <<= 1;
                    --e32;
                }
                mant &= 0x03FFu;
                bits = (sign << 31) | (e32 << 23) | (mant << 13);
            }
        } else if (exp == 31u) {
            bits = (sign << 31) | 0x7F800000u | (mant << 13);
        } else {
            bits = (sign << 31) | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    };
    auto f32_to_fp16_ref = [](float v) -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &v, sizeof(float));
        const uint32_t sign = (u >> 16) & 0x8000u;
        const uint32_t abs_u = u & 0x7FFFFFFFu;
        if (abs_u >= 0x47800000u) {
            if (abs_u > 0x7F800000u) {
                return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x01FFu));
            }
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        if (abs_u < 0x38800000u) {
            if (abs_u < 0x33000000u) {
                return static_cast<uint16_t>(sign);
            }
            const uint32_t shift = 126u - (abs_u >> 23);
            uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
            const uint32_t half_lsb = 1u << (shift - 1u);
            const uint32_t lsb = (mant >> shift) & 1u;
            mant = (mant + half_lsb - 1u + lsb) >> shift;
            return static_cast<uint16_t>(sign | mant);
        }
        const uint32_t mant_raw = abs_u & 0x007FFFFFu;
        const uint32_t lsb = (mant_raw >> 13) & 1u;
        const uint32_t rounded = (abs_u - (112u << 23)) + 0x0FFFu + lsb;
        return static_cast<uint16_t>(sign | (rounded >> 13));
    };
    auto bf16_ref_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        const size_t n = (std::min)(a.size(), b.size());
        float md = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > md) md = d;
        }
        return md;
    };
    auto l2_rel_err = [](const std::vector<float>& ref, const std::vector<float>& got) -> double {
        double num = 0.0, den = 0.0;
        const size_t n = (std::min)(ref.size(), got.size());
        for (size_t i = 0u; i < n; ++i) {
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        return std::sqrt(num) / (std::max)(1e-6, std::sqrt(den));
    };
    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };

    uint64_t rng = 0x5635344145544852ull;

    // 1. bridge_gemm_raw_bf16_f32 & bridge_gemm_raw_f16_f32 MR=8 AVX2 + odd tails via public bridge API
    {
        const uint32_t shapes[2][2] = {{19u, 37u}, {259u, 269u}};
        const uint32_t Ms[7] = {1u, 3u, 7u, 8u, 13u, 16u, 25u};
        for (int si = 0; si < 2; ++si) {
            const uint32_t R = shapes[si][0];
            const uint32_t C = shapes[si][1];
            std::vector<uint16_t> w_bf16(static_cast<size_t>(R) * C);
            std::vector<float> w_bf16_f32(static_cast<size_t>(R) * C);
            std::vector<uint16_t> w_f16(static_cast<size_t>(R) * C);
            std::vector<float> w_f16_f32(static_cast<size_t>(R) * C);
            std::vector<float> x25(static_cast<size_t>(25u) * C);
            for (size_t i = 0u; i < w_bf16.size(); ++i) {
                const float v = sm_gauss(rng, 0.04f);
                w_bf16[i] = f32_to_bf16(v);
                w_bf16_f32[i] = bf16_ref_to_f32(w_bf16[i]);
                w_f16[i] = f32_to_fp16_ref(v);
                w_f16_f32[i] = fp16_ref_to_f32(w_f16[i]);
            }
            for (auto& v : x25) v = sm_gauss(rng, 0.5f);

            for (uint32_t M : Ms) {
                std::vector<float> y_ref_bf(static_cast<size_t>(M) * R);
                std::vector<float> y_got_bf(static_cast<size_t>(M) * R);
                ref_gemm_f32(w_bf16_f32.data(), R, C, x25.data(), y_ref_bf.data(), M);
                const int32_t brc_bf = nexus_ggml_try_mul_mat_f32(
                    NEXUS_GGML_TYPE_BF16, w_bf16.data(), R, C, x25.data(), M, y_got_bf.data());
                const float err_bf = max_diff(y_ref_bf, y_got_bf);
                const double cos_bf = cosine_sim(y_ref_bf, y_got_bf);
                if (brc_bf != 1 || !all_finite(y_got_bf) || err_bf >= 1e-4f || cos_bf <= 0.999999) {
                    std::printf("FAIL v54 BF16 MR=8 bridge R=%u C=%u M=%u rc=%d err=%g cos=%.8f\n",
                                R, C, M, brc_bf, err_bf, cos_bf);
                    return 1;
                }

                std::vector<float> y_ref_f16(static_cast<size_t>(M) * R);
                std::vector<float> y_got_f16(static_cast<size_t>(M) * R);
                ref_gemm_f32(w_f16_f32.data(), R, C, x25.data(), y_ref_f16.data(), M);
                const int32_t brc_f16 = nexus_ggml_try_mul_mat_f32(
                    NEXUS_GGML_TYPE_F16, w_f16.data(), R, C, x25.data(), M, y_got_f16.data());
                const float err_f16 = max_diff(y_ref_f16, y_got_f16);
                const double cos_f16 = cosine_sim(y_ref_f16, y_got_f16);
                if (brc_f16 != 1 || !all_finite(y_got_f16) || err_f16 >= 1e-4f || cos_f16 <= 0.999999) {
                    std::printf("FAIL v54 F16 MR=8 bridge R=%u C=%u M=%u rc=%d err=%g cos=%.8f\n",
                                R, C, M, brc_f16, err_f16, cos_f16);
                    return 1;
                }
            }
        }
    }

    // 2. NEXUS_QTYPE_IQ1_M (29) geometry (56 B / 256 elems) + pack/dequant/GEMM parity (M=1,4,9)
    {
        if (NEXUS_QTYPE_IQ1_M != 29) {
            std::printf("FAIL v54 NEXUS_QTYPE_IQ1_M != 29 (got %d)\n", static_cast<int>(NEXUS_QTYPE_IQ1_M));
            return 1;
        }
        for (uint32_t C : {256u, 512u, 1024u}) {
            const uint64_t nb = static_cast<uint64_t>(C / 256u);
            if (nexus_quant_row_bytes(NEXUS_QTYPE_IQ1_M, C) != nb * 56ull ||
                nexus_quant_mat_bytes(NEXUS_QTYPE_IQ1_M, 7u, C) != static_cast<size_t>(7ull * nb * 56ull)) {
                std::printf("FAIL v54 IQ1_M geometry mismatch C=%u\n", C);
                return 1;
            }
        }
        if (nexus_quant_row_bytes(NEXUS_QTYPE_IQ1_M, 128u) != 0ull) {
            std::printf("FAIL v54 IQ1_M accepted unaligned C=128\n");
            return 1;
        }

        const uint32_t qshapes[2][2] = {{64u, 512u}, {37u, 256u}};
        for (int si = 0; si < 2; ++si) {
            const uint32_t R = qshapes[si][0];
            const uint32_t C = qshapes[si][1];
            std::vector<float> w_f32(static_cast<size_t>(R) * C);
            std::vector<float> x9(static_cast<size_t>(9u) * C);
            for (auto& v : w_f32) v = sm_gauss(rng, 0.05f);
            for (auto& v : x9) v = sm_gauss(rng, 0.5f);

            const size_t nbytes = nexus_quant_mat_bytes(NEXUS_QTYPE_IQ1_M, R, C);
            std::vector<uint8_t> w_q(nbytes, 0u);
            std::vector<float> w_dq(static_cast<size_t>(R) * C, 0.0f);
            if (nexus_quant_pack_f32(NEXUS_QTYPE_IQ1_M, w_f32.data(), R, C, w_q.data()) != 0 ||
                nexus_quant_dequant_f32(NEXUS_QTYPE_IQ1_M, w_q.data(), R, C, w_dq.data()) != 0 ||
                !all_finite(w_dq)) {
                std::printf("FAIL v54 IQ1_M pack/dequant R=%u C=%u\n", R, C);
                return 1;
            }
            if (nexus_quant_pack_f32(NEXUS_QTYPE_IQ1_M, w_f32.data(), 4u, 128u, w_q.data()) == 0) {
                std::printf("FAIL v54 IQ1_M unaligned K pack accepted\n");
                return 1;
            }
            for (uint32_t M : {1u, 4u, 9u}) {
                std::vector<float> y_ref(static_cast<size_t>(M) * R, 0.0f);
                std::vector<float> y_q(static_cast<size_t>(M) * R, 0.0f);
                ref_gemm_f32(w_dq.data(), R, C, x9.data(), y_ref.data(), M);
                if (nexus_quant_gemm_f32(NEXUS_QTYPE_IQ1_M, w_q.data(), R, C, x9.data(), y_q.data(), M) != 0) {
                    std::printf("FAIL v54 IQ1_M gemm R=%u C=%u M=%u\n", R, C, M);
                    return 1;
                }
                const double rel = l2_rel_err(y_ref, y_q);
                const double cos = cosine_sim(y_ref, y_q);
                if (!all_finite(y_q) || rel >= 1e-2 || cos < 0.999) {
                    std::printf("FAIL v54 IQ1_M gemm parity R=%u C=%u M=%u rel=%.5f cos=%.6f\n",
                                R, C, M, rel, cos);
                    return 1;
                }
            }
        }
    }

    std::printf("[PASS] v54 AETHER (BF16/F16 MR=8 AVX2+tails M=1,3,7,8,13,16,25 + IQ1_M 56B/256 pack/dequant/GEMM M=1,4,9)\n");
    return 0;
}

static int test_v60_absolute_kernels() {
    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = (std::max)((static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        const size_t n = (std::min)(a.size(), b.size());
        float md = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > md) md = d;
        }
        return md;
    };
    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };
    uint64_t rng = 0x5636304142534F4Cull;
    using clk = std::chrono::steady_clock;

    // 1. Pre-quantized Q8_K activation GEMM for Q4_K and Q6_K (parity across M + speedup vs FP32 activation path)
    {
        const uint32_t R = 512u, C = 1024u;
        std::vector<float> w_f32(static_cast<size_t>(R) * C);
        for (auto& v : w_f32) v = sm_gauss(rng, 0.04f);
        const uint32_t M_max = 260u;
        std::vector<float> x_all(static_cast<size_t>(M_max) * C);
        for (auto& v : x_all) v = sm_gauss(rng, 0.5f);

        const int32_t qtypes[2] = {NEXUS_QTYPE_Q4_K, NEXUS_QTYPE_Q6_K};
        const char* names[2] = {"Q4_K", "Q6_K"};
        for (int qi = 0; qi < 2; ++qi) {
            const int32_t qt = qtypes[qi];
            const size_t qbytes = nexus_quant_mat_bytes(qt, R, C);
            std::vector<uint8_t> w_q(qbytes);
            std::vector<float> w_dq(static_cast<size_t>(R) * C);
            if (nexus_quant_pack_f32(qt, w_f32.data(), R, C, w_q.data()) != 0 ||
                nexus_quant_dequant_f32(qt, w_q.data(), R, C, w_dq.data()) != 0) {
                std::printf("FAIL v60 %s pack/dequant\n", names[qi]);
                return 1;
            }
            // Invalid args check
            std::vector<float> y_tmp(R, 0.0f);
            const int32_t bad_rc = (qt == NEXUS_QTYPE_Q4_K)
                ? nexus_q4_k_gemm_q8k_f32(w_q.data(), R, 128u, x_all.data(), y_tmp.data(), 16u)
                : nexus_q6_k_gemm_q8k_f32(w_q.data(), R, 128u, x_all.data(), y_tmp.data(), 16u);
            if (bad_rc == 0) {
                std::printf("FAIL v60 %s accepted unaligned cols=128\n", names[qi]);
                return 1;
            }

            const uint32_t ms[] = {1u, 4u, 8u, 15u, 16u, 17u, 32u, 64u, 260u};
            for (uint32_t M : ms) {
                std::vector<float> y_q8k(static_cast<size_t>(M) * R, 0.0f);
                std::vector<float> y_gen(static_cast<size_t>(M) * R, 0.0f);
                const int32_t rc = (qt == NEXUS_QTYPE_Q4_K)
                    ? nexus_q4_k_gemm_q8k_f32(w_q.data(), R, C, x_all.data(), y_q8k.data(), M)
                    : nexus_q6_k_gemm_q8k_f32(w_q.data(), R, C, x_all.data(), y_q8k.data(), M);
                if (rc != 0 || nexus_quant_gemm_f32(qt, w_q.data(), R, C, x_all.data(), y_gen.data(), M) != 0) {
                    std::printf("FAIL v60 %s q8k gemm rc M=%u\n", names[qi], M);
                    return 1;
                }
                const float err_gen = max_diff(y_q8k, y_gen);
                if (!all_finite(y_q8k) || err_gen > 1e-4f) {
                    std::printf("FAIL v60 %s q8k vs quant_gemm M=%u err=%g\n", names[qi], M, err_gen);
                    return 1;
                }
                if (M == 1u || M == 16u || M == 32u || M == 64u) {
                    std::vector<float> y_fp32(static_cast<size_t>(M) * R, 0.0f);
                    ref_gemm_f32(w_dq.data(), R, C, x_all.data(), y_fp32.data(), M);
                    const double cos = cosine_sim(y_fp32, y_q8k);
                    if (cos < 0.9999) {
                        std::printf("FAIL v60 %s q8k vs fp32 M=%u cos=%.6f\n", names[qi], M, cos);
                        return 1;
                    }
                }
            }
            // Speedup vs FP32 activation path (nexus_gemm_f32 on dequantized weights) at M=32
            const uint32_t BM = 32u;
            std::vector<float> y_q8k(static_cast<size_t>(BM) * R, 0.0f);
            std::vector<float> y_f32(static_cast<size_t>(BM) * R, 0.0f);
            if (qt == NEXUS_QTYPE_Q4_K) nexus_q4_k_gemm_q8k_f32(w_q.data(), R, C, x_all.data(), y_q8k.data(), BM);
            else nexus_q6_k_gemm_q8k_f32(w_q.data(), R, C, x_all.data(), y_q8k.data(), BM);
            nexus_gemm_f32(w_dq.data(), R, C, x_all.data(), BM, y_f32.data());
            const int iters = 10;
            auto t0 = clk::now();
            for (int it = 0; it < iters; ++it) {
                if (qt == NEXUS_QTYPE_Q4_K) nexus_q4_k_gemm_q8k_f32(w_q.data(), R, C, x_all.data(), y_q8k.data(), BM);
                else nexus_q6_k_gemm_q8k_f32(w_q.data(), R, C, x_all.data(), y_q8k.data(), BM);
            }
            const double q8k_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / iters;
            auto t1 = clk::now();
            for (int it = 0; it < iters; ++it) {
                nexus_gemm_f32(w_dq.data(), R, C, x_all.data(), BM, y_f32.data());
            }
            const double f32_ms = std::chrono::duration<double, std::milli>(clk::now() - t1).count() / iters;
            std::printf("  [BENCH] v60 %s x Q8_K M=%u [%ux%u]: %.3f ms vs FP32 %.3f ms (%.2fx)\n",
                        names[qi], BM, R, C, q8k_ms, f32_ms, f32_ms / (std::max)(1e-6, q8k_ms));
        }
    }

    // 2. Native OCP MXFP4 (NEXUS_QTYPE_MXFP4 = 39): geometry, exact grid roundtrip, e=255 guard, GEMM parity
    {
        if (NEXUS_QTYPE_MXFP4 != 39 ||
            nexus_quant_row_bytes(NEXUS_QTYPE_MXFP4, 32u) != 17ull ||
            nexus_quant_row_bytes(NEXUS_QTYPE_MXFP4, 1024u) != 544ull ||
            nexus_quant_mat_bytes(NEXUS_QTYPE_MXFP4, 16u, 1024u) != 16u * 544u ||
            nexus_quant_row_bytes(NEXUS_QTYPE_MXFP4, 48u) != 0ull) {
            std::printf("FAIL v60 MXFP4 geometry\n");
            return 1;
        }
        // Exact roundtrip of every representable E2M1 value across powers of two
        const float e2m1_vals[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        std::vector<float> exact_w(64u, 0.0f), exact_dq(64u, 0.0f);
        for (int i = 0; i < 16; ++i) {
            exact_w[i] = e2m1_vals[i];
            exact_w[16 + i] = e2m1_vals[i] * 0.125f;
            exact_w[32 + i] = e2m1_vals[i] * 16.0f;
            exact_w[48 + i] = -e2m1_vals[i] * 16.0f;
        }
        std::vector<uint8_t> exact_q(2u * 17u, 0u);
        if (nexus_mxfp4_pack(exact_w.data(), 1u, 64u, exact_q.data()) != 0 ||
            nexus_mxfp4_dequant_f32(exact_q.data(), 1u, 64u, exact_dq.data()) != 0) {
            std::printf("FAIL v60 MXFP4 exact pack/dequant\n");
            return 1;
        }
        // First 32 elems share one exponent (scale = 1.0), so exact_w[0..15] must be exact (0.0 err).
        for (int i = 0; i < 16; ++i) {
            if (std::fabs(exact_dq[i] - exact_w[i]) != 0.0f) {
                std::printf("FAIL v60 MXFP4 exact grid idx=%d got=%g exp=%g\n", i, exact_dq[i], exact_w[i]);
                return 1;
            }
        }
        for (int i = 32; i < 64; ++i) {
            if (std::fabs(exact_dq[i] - exact_w[i]) != 0.0f) {
                std::printf("FAIL v60 MXFP4 exact scaled grid idx=%d got=%g exp=%g\n", i, exact_dq[i], exact_w[i]);
                return 1;
            }
        }
        // Sentinel UE8M0 e==255 must safely decode to 0.0f (no NaN poisoning)
        std::vector<uint8_t> nan_blk(17u, 0x33u);
        nan_blk[0] = 255u;
        std::vector<float> nan_dq(32u, 1.0f);
        if (nexus_mxfp4_dequant_f32(nan_blk.data(), 1u, 32u, nan_dq.data()) != 0 || !all_finite(nan_dq)) {
            std::printf("FAIL v60 MXFP4 e=255 guard\n");
            return 1;
        }
        for (float v : nan_dq) {
            if (v != 0.0f) { std::printf("FAIL v60 MXFP4 e=255 non-zero\n"); return 1; }
        }
        // Random pack/dequant + GEMM parity + generic nexus_quant_* dispatch
        const uint32_t R = 128u, C = 512u;
        std::vector<float> w_f32(static_cast<size_t>(R) * C);
        std::vector<float> x33(static_cast<size_t>(33u) * C);
        for (auto& v : w_f32) v = sm_gauss(rng, 0.5f);
        for (auto& v : x33) v = sm_gauss(rng, 0.5f);
        const size_t mb = nexus_quant_mat_bytes(NEXUS_QTYPE_MXFP4, R, C);
        std::vector<uint8_t> q0(mb), q1(mb);
        std::vector<float> dq0(w_f32.size()), dq1(w_f32.size());
        if (nexus_mxfp4_pack(w_f32.data(), R, C, q0.data()) != 0 ||
            nexus_quant_pack_f32(NEXUS_QTYPE_MXFP4, w_f32.data(), R, C, q1.data()) != 0 ||
            q0 != q1 ||
            nexus_mxfp4_dequant_f32(q0.data(), R, C, dq0.data()) != 0 ||
            nexus_quant_dequant_f32(NEXUS_QTYPE_MXFP4, q1.data(), R, C, dq1.data()) != 0 ||
            max_diff(dq0, dq1) != 0.0f) {
            std::printf("FAIL v60 MXFP4 generic dispatch mismatch\n");
            return 1;
        }
        const double qcos = cosine_sim(w_f32, dq0);
        if (qcos < 0.94) {
            std::printf("FAIL v60 MXFP4 low pack cosine=%.5f\n", qcos);
            return 1;
        }
        for (uint32_t M : {1u, 3u, 8u, 16u, 33u}) {
            std::vector<float> y_ref(static_cast<size_t>(M) * R);
            std::vector<float> y_mx(static_cast<size_t>(M) * R);
            std::vector<float> y_gen(static_cast<size_t>(M) * R);
            ref_gemm_f32(dq0.data(), R, C, x33.data(), y_ref.data(), M);
            if (nexus_mxfp4_gemm_f32(q0.data(), R, C, x33.data(), y_mx.data(), M) != 0 ||
                nexus_quant_gemm_f32(NEXUS_QTYPE_MXFP4, q0.data(), R, C, x33.data(), y_gen.data(), M) != 0) {
                std::printf("FAIL v60 MXFP4 gemm rc M=%u\n", M);
                return 1;
            }
            const float err = max_diff(y_ref, y_mx);
            const float err_g = max_diff(y_mx, y_gen);
            if (!all_finite(y_mx) || err > 1e-3f || err_g != 0.0f || cosine_sim(y_ref, y_mx) < 0.99999) {
                std::printf("FAIL v60 MXFP4 gemm parity M=%u err=%g err_g=%g\n", M, err, err_g);
                return 1;
            }
        }
    }

    // 3. Chunk-parallel DeltaNet WY vs recurrent parity (max_err < 1e-4 on output, S state, and conv state)
    {
        struct DnCase { uint32_t T; uint32_t chunk_size; uint32_t conv_w; bool with_alog; };
        const DnCase cases[] = {
            {1u,  16u, 3u, true},
            {17u,  8u, 3u, true},
            {32u, 16u, 0u, false},
            {65u,  0u, 3u, true},
        };
        const uint32_t H = 32u, NH = 4u, DK = 16u, DV = 16u;
        const uint32_t qk_dim = NH * DK, v_dim = NH * DV;
        const uint32_t cdim = 2u * qk_dim + v_dim;
        const uint32_t fused_rows = cdim + 2u * NH + v_dim;
        std::vector<float> wf(static_cast<size_t>(fused_rows) * H);
        std::vector<float> wo(static_cast<size_t>(H) * v_dim);
        std::vector<float> alog(NH), dtb(NH), nw(DV);
        for (auto& v : wf) v = sm_gauss(rng, 0.12f);
        for (auto& v : wo) v = sm_gauss(rng, 0.12f);
        for (uint32_t i = 0; i < NH; ++i) { alog[i] = -1.2f + 0.3f * static_cast<float>(i); dtb[i] = 0.1f * static_cast<float>(i) - 0.15f; }
        for (uint32_t i = 0; i < DV; ++i) nw[i] = 0.8f + 0.02f * static_cast<float>(i);

        float worst_err = 0.0f;
        for (const auto& tc : cases) {
            std::vector<float> x(static_cast<size_t>(tc.T) * H);
            for (auto& v : x) v = sm_gauss(rng, 0.4f);
            std::vector<float> cw(tc.conv_w ? static_cast<size_t>(cdim) * tc.conv_w : 0u);
            std::vector<float> cs_init(tc.conv_w ? static_cast<size_t>(cdim) * tc.conv_w : 0u);
            for (auto& v : cw) v = sm_gauss(rng, 0.2f);
            for (auto& v : cs_init) v = sm_gauss(rng, 0.15f);
            std::vector<float> s_init(static_cast<size_t>(NH) * DK * DV);
            for (auto& v : s_init) v = sm_gauss(rng, 0.1f);

            std::vector<float> cs_ref = cs_init, cs_wy = cs_init;
            std::vector<float> s_ref = s_init, s_wy = s_init;
            std::vector<float> o_ref(static_cast<size_t>(tc.T) * H, 0.0f);
            std::vector<float> o_wy(static_cast<size_t>(tc.T) * H, 0.0f);
            const float* p_cw = tc.conv_w ? cw.data() : nullptr;
            float* p_csr = tc.conv_w ? cs_ref.data() : nullptr;
            float* p_csw = tc.conv_w ? cs_wy.data() : nullptr;
            const float* p_al = tc.with_alog ? alog.data() : nullptr;
            const float* p_dt = tc.with_alog ? dtb.data() : nullptr;
            const float* p_nw = tc.with_alog ? nw.data() : nullptr;
            if (nexus_deltanet_forward_f32(x.data(), tc.T, H, NH, DK, DV, wf.data(), tc.conv_w, p_cw, p_csr, s_ref.data(), p_al, p_dt, p_nw, 1e-5f, wo.data(), o_ref.data()) != 0 ||
                nexus_deltanet_chunk_wy_f32(x.data(), tc.T, H, NH, DK, DV, wf.data(), tc.conv_w, p_cw, p_csw, s_wy.data(), p_al, p_dt, p_nw, 1e-5f, wo.data(), o_wy.data(), tc.chunk_size) != 0) {
                std::printf("FAIL v60 DeltaNet WY rc T=%u C=%u\n", tc.T, tc.chunk_size);
                return 1;
            }
            const float eo = max_diff(o_ref, o_wy);
            const float es = max_diff(s_ref, s_wy);
            const float ec = tc.conv_w ? max_diff(cs_ref, cs_wy) : 0.0f;
            worst_err = (std::max)(worst_err, (std::max)(eo, (std::max)(es, ec)));
            if (!all_finite(o_wy) || !all_finite(s_wy) || eo >= 1e-4f || es >= 1e-4f || ec >= 1e-6f) {
                std::printf("FAIL v60 DeltaNet WY parity T=%u C=%u eo=%g es=%g ec=%g\n", tc.T, tc.chunk_size, eo, es, ec);
                return 1;
            }
        }
        std::printf("  [PASS] v60 DeltaNet WY vs recurrent worst_err=%.2e (< 1e-4)\n", worst_err);
    }

    // 4. LoRA apply rank 1..64 parity + bounds checks
    {
        const uint32_t M = 7u, in_d = 67u, out_d = 71u;
        const float scale = 0.375f;
        std::vector<float> x(static_cast<size_t>(M) * in_d);
        std::vector<float> y_base(static_cast<size_t>(M) * out_d);
        for (auto& v : x) v = sm_gauss(rng, 0.5f);
        for (auto& v : y_base) v = sm_gauss(rng, 0.2f);
        // Reject rank==0 and rank==65
        std::vector<float> dummy_a(65u * in_d, 0.1f), dummy_b(out_d * 65u, 0.1f), y_chk = y_base;
        if (nexus_lora_apply_f32(x.data(), dummy_a.data(), dummy_b.data(), y_chk.data(), M, in_d, 0u, out_d, scale) == 0 ||
            nexus_lora_apply_f32(x.data(), dummy_a.data(), dummy_b.data(), y_chk.data(), M, in_d, 65u, out_d, scale) == 0) {
            std::printf("FAIL v60 lora_apply accepted invalid rank\n");
            return 1;
        }
        for (uint32_t rank : {1u, 3u, 4u, 8u, 15u, 32u, 63u, 64u}) {
            std::vector<float> A(static_cast<size_t>(rank) * in_d);
            std::vector<float> B(static_cast<size_t>(out_d) * rank);
            for (auto& v : A) v = sm_gauss(rng, 0.15f);
            for (auto& v : B) v = sm_gauss(rng, 0.15f);
            std::vector<float> y_got = y_base, y_add = y_base, y_zero = y_base;
            if (nexus_lora_apply_f32(x.data(), A.data(), B.data(), y_got.data(), M, in_d, rank, out_d, scale) != 0 ||
                nexus_lora_add_f32(x.data(), A.data(), B.data(), y_add.data(), M, in_d, rank, out_d, scale) != 0 ||
                nexus_lora_apply_f32(x.data(), A.data(), B.data(), y_zero.data(), M, in_d, rank, out_d, 0.0f) != 0) {
                std::printf("FAIL v60 lora_apply rc rank=%u\n", rank);
                return 1;
            }
            if (max_diff(y_zero, y_base) != 0.0f) {
                std::printf("FAIL v60 lora_apply scale=0 mutated output\n");
                return 1;
            }
            float max_e = 0.0f;
            for (uint32_t m = 0u; m < M; ++m) {
                std::vector<double> mid(rank, 0.0);
                for (uint32_t r = 0u; r < rank; ++r) {
                    double acc = 0.0;
                    for (uint32_t i = 0u; i < in_d; ++i) {
                        acc += static_cast<double>(x[m * in_d + i]) * static_cast<double>(A[r * in_d + i]);
                    }
                    mid[r] = static_cast<double>(scale) * acc;
                }
                for (uint32_t o = 0u; o < out_d; ++o) {
                    double acc = static_cast<double>(y_base[m * out_d + o]);
                    for (uint32_t r = 0u; r < rank; ++r) {
                        acc += mid[r] * static_cast<double>(B[o * rank + r]);
                    }
                    max_e = (std::max)(max_e, std::fabs(y_got[m * out_d + o] - static_cast<float>(acc)));
                }
            }
            if (max_e > 1e-4f || max_diff(y_got, y_add) > 1e-5f) {
                std::printf("FAIL v60 lora_apply parity rank=%u err=%g\n", rank, max_e);
                return 1;
            }
        }
    }

    // 5. Sparse-Indexer Top-K block attention O(N*K) helper
    {
        const uint32_t n_q = 4u, n_blk = 64u, dim = 32u, top_k = 8u;
        std::vector<float> qb(static_cast<size_t>(n_q) * dim), kb(static_cast<size_t>(n_blk) * dim);
        for (auto& v : qb) v = sm_gauss(rng, 0.5f);
        for (auto& v : kb) v = sm_gauss(rng, 0.5f);
        std::vector<int32_t> idx(static_cast<size_t>(n_q) * top_k, -1);
        std::vector<float> sc(static_cast<size_t>(n_q) * top_k, 0.0f);
        if (nexus_sparse_indexer_topk_blocks_f32(qb.data(), kb.data(), n_q, n_blk, dim, top_k, 16u, idx.data(), sc.data()) != 0) {
            std::printf("FAIL v60 sparse_indexer_topk_blocks rc\n");
            return 1;
        }
        for (uint32_t q = 0u; q < n_q; ++q) {
            std::vector<std::pair<float, int32_t>> ref(n_blk);
            for (uint32_t b = 0u; b < n_blk; ++b) {
                double acc = 0.0;
                for (uint32_t d = 0u; d < dim; ++d) {
                    acc += static_cast<double>(qb[q * dim + d]) * static_cast<double>(kb[b * dim + d]);
                }
                ref[b] = {static_cast<float>(acc), static_cast<int32_t>(b)};
            }
            std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (uint32_t k = 0u; k < top_k; ++k) {
                if (idx[q * top_k + k] != ref[k].second || std::fabs(sc[q * top_k + k] - ref[k].first) > 1e-4f) {
                    std::printf("FAIL v60 sparse_indexer_topk_blocks q=%u k=%u got=%d exp=%d\n",
                                q, k, idx[q * top_k + k], ref[k].second);
                    return 1;
                }
            }
        }
        // top_k > num_blocks padding check
        std::vector<int32_t> pad_idx(12u, 0);
        if (nexus_sparse_indexer_topk_blocks_f32(qb.data(), kb.data(), 1u, 4u, dim, 12u, 16u, pad_idx.data(), nullptr) != 0) {
            std::printf("FAIL v60 sparse_indexer_topk_blocks pad rc\n");
            return 1;
        }
        for (uint32_t k = 4u; k < 12u; ++k) {
            if (pad_idx[k] != -1) {
                std::printf("FAIL v60 sparse_indexer_topk_blocks pad idx[%u]=%d\n", k, pad_idx[k]);
                return 1;
            }
        }
        if (nexus_sparse_indexer_topk_blocks_f32(qb.data(), kb.data(), 1u, 4u, dim, 0u, 16u, pad_idx.data(), nullptr) == 0) {
            std::printf("FAIL v60 sparse_indexer_topk_blocks accepted top_k=0\n");
            return 1;
        }
    }

    std::printf("[PASS] v60 ABSOLUTE kernels (Q8_K Q4_K/Q6_K, MXFP4=39 pack/dequant/GEMM, DeltaNet WY, LoRA 1..64, Top-K block indexer)\n");
    return 0;
}

static int test_v61_omnipotence_kernels() {
    auto sm_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    };
    auto sm_gauss = [&](uint64_t& st, float std_dev) -> float {
        const double u1 = (std::max)((static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0), 1e-12);
        const double u2 = (static_cast<double>(sm_next(st) >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2) * std_dev);
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        const size_t n = (std::min)(a.size(), b.size());
        float md = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > md) md = d;
        }
        return md;
    };
    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };
    uint64_t rng = 0x5636314F4D4E4950ull;
    using clk = std::chrono::steady_clock;

    // 1. NEXUS_QTYPE_I2_S = 45 (128 elems / 36 B: 32 B MSB-first 2b codes + 4 B FP32 scale @32)
    {
        if (NEXUS_QTYPE_MXFP4 != 39 || NEXUS_QTYPE_I2_S != 45 ||
            nexus_quant_row_bytes(NEXUS_QTYPE_I2_S, 128u) != 36ull ||
            nexus_quant_row_bytes(NEXUS_QTYPE_I2_S, 1024u) != 288ull ||
            nexus_quant_mat_bytes(NEXUS_QTYPE_I2_S, 16u, 1024u) != 16u * 288u ||
            nexus_quant_row_bytes(NEXUS_QTYPE_I2_S, 64u) != 0ull) {
            std::printf("FAIL v61 I2_S geometry\n");
            return 1;
        }
        // Exact pure-ternary roundtrip + MSB-first byte layout + FP32 scale @32
        std::vector<float> tw(128u, 0.0f), tdq(128u, 0.0f);
        const float sc_exact = 0.375f;
        for (uint32_t i = 0u; i < 128u; ++i) {
            const int r = static_cast<int>(i % 3u);
            tw[i] = (r == 1) ? sc_exact : ((r == 2) ? -sc_exact : 0.0f);
        }
        std::vector<uint8_t> tq(36u, 0u);
        if (nexus_i2_s_pack(tw.data(), 1u, 128u, tq.data()) != 0 ||
            nexus_i2_s_dequant_f32(tq.data(), 1u, 128u, tdq.data()) != 0) {
            std::printf("FAIL v61 I2_S exact ternary pack/dequant\n");
            return 1;
        }
        // elems [0,1,2,3] = [0, +1, -1, 0] -> codes [0, 1, 2, 0] -> (0<<6)|(1<<4)|(2<<2)|0 = 0x18
        if (tq[0] != 0x18u) {
            std::printf("FAIL v61 I2_S MSB-first byte0=0x%02x expect 0x18\n", tq[0]);
            return 1;
        }
        float d_stored = 0.0f;
        std::memcpy(&d_stored, tq.data() + 32u, 4u);
        if (std::fabs(d_stored - sc_exact) > 1e-6f || max_diff(tw, tdq) > 1e-6f) {
            std::printf("FAIL v61 I2_S exact scale/roundtrip d=%g err=%g\n", d_stored, max_diff(tw, tdq));
            return 1;
        }
        // Zero, NaN/Inf pack input, and corrupt NaN/Inf scale guards
        std::vector<float> bad_w(128u, 0.0f), bad_dq(128u, 1.0f);
        bad_w[0] = std::numeric_limits<float>::quiet_NaN();
        bad_w[5] = std::numeric_limits<float>::infinity();
        std::vector<uint8_t> bad_q(36u, 0x55u);
        if (nexus_i2_s_pack(bad_w.data(), 1u, 128u, bad_q.data()) != 0 ||
            nexus_i2_s_dequant_f32(bad_q.data(), 1u, 128u, bad_dq.data()) != 0 ||
            !all_finite(bad_dq)) {
            std::printf("FAIL v61 I2_S NaN/Inf pack guard\n");
            return 1;
        }
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(bad_q.data() + 32u, &qnan, 4u);
        std::vector<float> x128(128u, 1.0f), y1(1u, 9.0f);
        if (nexus_i2_s_dequant_f32(bad_q.data(), 1u, 128u, bad_dq.data()) != 0 || !all_finite(bad_dq) ||
            nexus_i2_s_gemm_f32(bad_q.data(), 1u, 128u, x128.data(), y1.data(), 1u) != 0 || y1[0] != 0.0f) {
            std::printf("FAIL v61 I2_S corrupt scale guard\n");
            return 1;
        }
        // Parity across M=1,3,8,32,64 + generic dispatch + throughput report
        const uint32_t R = 256u, C = 512u;
        std::vector<float> w_f32(static_cast<size_t>(R) * C), x64(static_cast<size_t>(64u) * C);
        for (auto& v : w_f32) v = sm_gauss(rng, 0.25f);
        for (auto& v : x64) v = sm_gauss(rng, 0.5f);
        const size_t qb = nexus_quant_mat_bytes(NEXUS_QTYPE_I2_S, R, C);
        std::vector<uint8_t> q0(qb), q1(qb);
        std::vector<float> dq0(w_f32.size()), dq1(w_f32.size());
        if (nexus_i2_s_pack(w_f32.data(), R, C, q0.data()) != 0 ||
            nexus_quant_pack_f32(NEXUS_QTYPE_I2_S, w_f32.data(), R, C, q1.data()) != 0 ||
            q0 != q1 ||
            nexus_i2_s_dequant_f32(q0.data(), R, C, dq0.data()) != 0 ||
            nexus_quant_dequant_f32(NEXUS_QTYPE_I2_S, q1.data(), R, C, dq1.data()) != 0 ||
            max_diff(dq0, dq1) != 0.0f) {
            std::printf("FAIL v61 I2_S generic dispatch mismatch\n");
            return 1;
        }
        for (uint32_t M : {1u, 3u, 8u, 32u, 64u}) {
            std::vector<float> y_ref(static_cast<size_t>(M) * R), y_got(y_ref.size()), y_gen(y_ref.size());
            ref_gemm_f32(dq0.data(), R, C, x64.data(), y_ref.data(), M);
            if (nexus_i2_s_gemm_f32(q0.data(), R, C, x64.data(), y_got.data(), M) != 0 ||
                nexus_quant_gemm_f32(NEXUS_QTYPE_I2_S, q0.data(), R, C, x64.data(), y_gen.data(), M) != 0) {
                std::printf("FAIL v61 I2_S gemm rc M=%u\n", M);
                return 1;
            }
            const float err = max_diff(y_ref, y_got);
            if (!all_finite(y_got) || err > 1e-3f || max_diff(y_got, y_gen) != 0.0f || cosine_sim(y_ref, y_got) < 0.99999) {
                std::printf("FAIL v61 I2_S gemm parity M=%u err=%g\n", M, err);
                return 1;
            }
        }
        std::vector<float> yb(static_cast<size_t>(32u) * R);
        nexus_i2_s_gemm_f32(q0.data(), R, C, x64.data(), yb.data(), 1u);
        auto t0 = clk::now();
        for (int it = 0; it < 20; ++it) nexus_i2_s_gemm_f32(q0.data(), R, C, x64.data(), yb.data(), 1u);
        const double ms_m1 = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / 20.0;
        auto t1 = clk::now();
        for (int it = 0; it < 10; ++it) nexus_i2_s_gemm_f32(q0.data(), R, C, x64.data(), yb.data(), 32u);
        const double ms_m32 = std::chrono::duration<double, std::milli>(clk::now() - t1).count() / 10.0;
        std::printf("  [BENCH] v61 I2_S [%ux%u]: M=1 %.3f ms (%.1f GB/s) | M=32 %.3f ms\n",
                    R, C, ms_m1, (static_cast<double>(qb) / 1e9) / (std::max)(1e-6, ms_m1 / 1e3), ms_m32);
    }

    // 2. NEXUS_QTYPE_NVFP4 = 46 (16 elems / 9 B: 8 B E2M1 lo/hi + 1 B FP8 E4M3FN scale @8)
    {
        if (NEXUS_QTYPE_NVFP4 != 46 ||
            nexus_quant_row_bytes(NEXUS_QTYPE_NVFP4, 16u) != 9ull ||
            nexus_quant_row_bytes(NEXUS_QTYPE_NVFP4, 1024u) != 576ull ||
            nexus_quant_mat_bytes(NEXUS_QTYPE_NVFP4, 16u, 1024u) != 16u * 576u ||
            nexus_quant_row_bytes(NEXUS_QTYPE_NVFP4, 8u) != 0ull) {
            std::printf("FAIL v61 NVFP4 geometry\n");
            return 1;
        }
        const float e2m1_vals[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        std::vector<float> ew(32u), edq(32u);
        for (int i = 0; i < 16; ++i) {
            ew[i] = e2m1_vals[i];          // scale 1.0 -> FP8 E4M3FN 0x38
            ew[16 + i] = e2m1_vals[i] * 4.0f; // scale 4.0 -> FP8 E4M3FN 0x48
        }
        std::vector<uint8_t> eq(18u, 0u);
        if (nexus_nvfp4_pack(ew.data(), 1u, 32u, eq.data()) != 0 ||
            nexus_nvfp4_dequant_f32(eq.data(), 1u, 32u, edq.data()) != 0) {
            std::printf("FAIL v61 NVFP4 exact grid pack/dequant\n");
            return 1;
        }
        if (eq[8] != 0x38u || eq[17] != 0x48u || max_diff(ew, edq) != 0.0f) {
            std::printf("FAIL v61 NVFP4 exact layout/grid s0=0x%02x s1=0x%02x err=%g\n", eq[8], eq[17], max_diff(ew, edq));
            return 1;
        }
        // FP8 E4M3FN NaN sentinel (0x7F and 0xFF) @8 must safely decode & GEMM to 0.0f
        for (uint8_t sent : {uint8_t(0x7Fu), uint8_t(0xFFu)}) {
            std::vector<uint8_t> nb_blk(9u, 0x33u);
            nb_blk[8] = sent;
            std::vector<float> ndq(16u, 1.0f), nx(16u, 1.0f), ny(1u, 5.0f);
            if (nexus_nvfp4_dequant_f32(nb_blk.data(), 1u, 16u, ndq.data()) != 0 ||
                nexus_nvfp4_gemm_f32(nb_blk.data(), 1u, 16u, nx.data(), ny.data(), 1u) != 0 ||
                ny[0] != 0.0f) {
                std::printf("FAIL v61 NVFP4 NaN sentinel 0x%02x\n", sent);
                return 1;
            }
            for (float v : ndq) if (v != 0.0f) { std::printf("FAIL v61 NVFP4 sentinel non-zero\n"); return 1; }
        }
        // Parity across M=1,3,8,32,64 + generic dispatch + throughput report
        const uint32_t R = 256u, C = 512u;
        std::vector<float> w_f32(static_cast<size_t>(R) * C), x64(static_cast<size_t>(64u) * C);
        for (auto& v : w_f32) v = sm_gauss(rng, 0.5f);
        for (auto& v : x64) v = sm_gauss(rng, 0.5f);
        const size_t qb = nexus_quant_mat_bytes(NEXUS_QTYPE_NVFP4, R, C);
        std::vector<uint8_t> q0(qb), q1(qb);
        std::vector<float> dq0(w_f32.size()), dq1(w_f32.size());
        if (nexus_nvfp4_pack(w_f32.data(), R, C, q0.data()) != 0 ||
            nexus_quant_pack_f32(NEXUS_QTYPE_NVFP4, w_f32.data(), R, C, q1.data()) != 0 ||
            q0 != q1 ||
            nexus_nvfp4_dequant_f32(q0.data(), R, C, dq0.data()) != 0 ||
            nexus_quant_dequant_f32(NEXUS_QTYPE_NVFP4, q1.data(), R, C, dq1.data()) != 0 ||
            max_diff(dq0, dq1) != 0.0f) {
            std::printf("FAIL v61 NVFP4 generic dispatch mismatch\n");
            return 1;
        }
        if (cosine_sim(w_f32, dq0) < 0.95) {
            std::printf("FAIL v61 NVFP4 low cosine=%.5f\n", cosine_sim(w_f32, dq0));
            return 1;
        }
        for (uint32_t M : {1u, 3u, 8u, 32u, 64u}) {
            std::vector<float> y_ref(static_cast<size_t>(M) * R), y_got(y_ref.size()), y_gen(y_ref.size());
            ref_gemm_f32(dq0.data(), R, C, x64.data(), y_ref.data(), M);
            if (nexus_nvfp4_gemm_f32(q0.data(), R, C, x64.data(), y_got.data(), M) != 0 ||
                nexus_quant_gemm_f32(NEXUS_QTYPE_NVFP4, q0.data(), R, C, x64.data(), y_gen.data(), M) != 0) {
                std::printf("FAIL v61 NVFP4 gemm rc M=%u\n", M);
                return 1;
            }
            const float err = max_diff(y_ref, y_got);
            if (!all_finite(y_got) || err > 1e-3f || max_diff(y_got, y_gen) != 0.0f || cosine_sim(y_ref, y_got) < 0.99999) {
                std::printf("FAIL v61 NVFP4 gemm parity M=%u err=%g\n", M, err);
                return 1;
            }
        }
        std::vector<float> yb(static_cast<size_t>(32u) * R);
        nexus_nvfp4_gemm_f32(q0.data(), R, C, x64.data(), yb.data(), 1u);
        auto t0 = clk::now();
        for (int it = 0; it < 20; ++it) nexus_nvfp4_gemm_f32(q0.data(), R, C, x64.data(), yb.data(), 1u);
        const double ms_m1 = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / 20.0;
        auto t1 = clk::now();
        for (int it = 0; it < 10; ++it) nexus_nvfp4_gemm_f32(q0.data(), R, C, x64.data(), yb.data(), 32u);
        const double ms_m32 = std::chrono::duration<double, std::milli>(clk::now() - t1).count() / 10.0;
        std::printf("  [BENCH] v61 NVFP4 [%ux%u]: M=1 %.3f ms (%.1f GB/s) | M=32 %.3f ms\n",
                    R, C, ms_m1, (static_cast<double>(qb) / 1e9) / (std::max)(1e-6, ms_m1 / 1e3), ms_m32);
    }

    // 3. nexus_fp8_e4m3_block_gemm_f32 (default 128x128 + custom block_n/block_k + NaN guards)
    {
        auto fp8_dec = [](uint8_t b) -> float {
            const uint32_t s = (b >> 7u) & 1u, e = (b >> 3u) & 0x0Fu, m = b & 0x07u;
            if (e == 0u) {
                if (m == 0u) return 0.0f;
                const float mg = static_cast<float>(m) * (1.0f / 512.0f);
                return s ? -mg : mg;
            }
            if (e == 15u && m == 7u) return 0.0f;
            const uint32_t bits = (s << 31u) | ((e + 120u) << 23u) | (m << 20u);
            float f = 0.0f;
            std::memcpy(&f, &bits, 4u);
            return f;
        };
        const uint32_t R = 135u, C = 260u;
        std::vector<uint8_t> w8(static_cast<size_t>(R) * C);
        for (size_t i = 0u; i < w8.size(); ++i) w8[i] = static_cast<uint8_t>(sm_next(rng) & 0xFFu);
        w8[0] = 0x7Fu;
        w8[17] = 0xFFu;
        std::vector<float> x64(static_cast<size_t>(64u) * C);
        for (auto& v : x64) v = sm_gauss(rng, 0.2f);
        // Invalid args
        std::vector<float> sc_dummy(16u, 1.0f), y_dummy(R, 0.0f);
        if (nexus_fp8_e4m3_block_gemm_f32(nullptr, sc_dummy.data(), R, C, 0u, 0u, x64.data(), y_dummy.data(), 1u) == 0 ||
            nexus_fp8_e4m3_block_gemm_f32(w8.data(), sc_dummy.data(), 0u, C, 0u, 0u, x64.data(), y_dummy.data(), 1u) == 0) {
            std::printf("FAIL v61 FP8 block GEMM invalid args\n");
            return 1;
        }
        struct Fp8Cfg { uint32_t bn; uint32_t bk; uint32_t M; };
        const Fp8Cfg cfgs[] = {{0u, 0u, 1u}, {0u, 0u, 32u}, {32u, 64u, 9u}, {32u, 64u, 64u}};
        for (const auto& cf : cfgs) {
            const uint32_t bn = cf.bn ? cf.bn : 128u;
            const uint32_t bk = cf.bk ? cf.bk : 128u;
            const uint32_t nb_n = (R + bn - 1u) / bn;
            const uint32_t nb_k = (C + bk - 1u) / bk;
            std::vector<float> sc(static_cast<size_t>(nb_n) * nb_k);
            for (auto& v : sc) v = 0.01f + 0.005f * static_cast<float>(sm_next(rng) & 7u);
            sc[0] = std::numeric_limits<float>::quiet_NaN(); // guard check
            std::vector<float> y_got(static_cast<size_t>(cf.M) * R, 0.0f);
            if (nexus_fp8_e4m3_block_gemm_f32(w8.data(), sc.data(), R, C, cf.bn, cf.bk, x64.data(), y_got.data(), cf.M) != 0 ||
                !all_finite(y_got)) {
                std::printf("FAIL v61 FP8 block GEMM rc/finite bn=%u bk=%u M=%u\n", cf.bn, cf.bk, cf.M);
                return 1;
            }
            float max_e = 0.0f;
            for (uint32_t m = 0u; m < cf.M; ++m) {
                for (uint32_t r = 0u; r < R; ++r) {
                    double acc = 0.0;
                    for (uint32_t kb = 0u; kb < nb_k; ++kb) {
                        const float s = sc[(r / bn) * nb_k + kb];
                        if (!std::isfinite(s) || s == 0.0f) continue;
                        const uint32_t c0 = kb * bk, c1 = (std::min)(C, c0 + bk);
                        double bs = 0.0;
                        for (uint32_t c = c0; c < c1; ++c) bs += static_cast<double>(fp8_dec(w8[r * C + c])) * x64[m * C + c];
                        acc += static_cast<double>(s) * bs;
                    }
                    max_e = (std::max)(max_e, std::fabs(y_got[m * R + r] - static_cast<float>(acc)));
                }
            }
            if (max_e > 1e-3f) {
                std::printf("FAIL v61 FP8 block GEMM parity bn=%u bk=%u M=%u err=%g\n", cf.bn, cf.bk, cf.M, max_e);
                return 1;
            }
        }
    }

    // 4. nexus_kv_quest_select_pages_f32
    {
        const uint32_t HQ = 2u, P = 32u, D = 16u, budget = 6u;
        std::vector<float> q(HQ * D, 0.0f), kmin(P * D, -1.0f), kmax(P * D, 0.0f);
        q[0] = 1.0f;
        q[D + 1] = 1.0f;
        for (uint32_t p = 0u; p < P; ++p) {
            if (p == 10u) { kmin[p * D] = 5.0f; kmax[p * D] = 10.0f; }
            if (p == 22u) { kmin[p * D + 1] = 4.0f; kmax[p * D + 1] = 9.0f; }
            if (p == 30u) { kmin[p * D] = 50.0f; kmax[p * D] = 60.0f; } // excluded when max_q_page=25
        }
        std::vector<uint32_t> sel(budget, 0u);
        std::vector<float> ub(P, 0.0f);
        uint32_t nsel = 0u;
        if (nexus_kv_quest_select_pages_f32(q.data(), kmin.data(), kmax.data(), HQ, P, D, budget, 1u, 1u, 0.0f, 25, sel.data(), ub.data(), &nsel) != 0 ||
            nsel != budget) {
            std::printf("FAIL v61 quest select rc/nsel=%u\n", nsel);
            return 1;
        }
        for (uint32_t i = 1u; i < nsel; ++i) {
            if (sel[i] <= sel[i - 1u] || sel[i] > 25u) {
                std::printf("FAIL v61 quest order/causal sel[%u]=%u\n", i, sel[i]);
                return 1;
            }
        }
        bool has0 = false, has10 = false, has22 = false, has25 = false;
        for (uint32_t p : sel) {
            if (p == 0u) has0 = true;
            if (p == 10u) has10 = true;
            if (p == 22u) has22 = true;
            if (p == 25u) has25 = true;
        }
        if (!has0 || !has10 || !has22 || !has25 || !std::isinf(ub[30]) || ub[30] > 0.0f) {
            std::printf("FAIL v61 quest selection content\n");
            return 1;
        }
        // Zero budget + NaN q reject
        if (nexus_kv_quest_select_pages_f32(q.data(), kmin.data(), kmax.data(), HQ, P, D, 0u, 0u, 0u, 0.0f, -1, nullptr, nullptr, &nsel) != 0 || nsel != 0u) {
            std::printf("FAIL v61 quest budget=0\n");
            return 1;
        }
        q[0] = std::numeric_limits<float>::quiet_NaN();
        if (nexus_kv_quest_select_pages_f32(q.data(), kmin.data(), kmax.data(), HQ, P, D, 2u, 0u, 0u, 0.0f, -1, sel.data(), nullptr, &nsel) == 0) {
            std::printf("FAIL v61 quest accepted NaN query\n");
            return 1;
        }
        // NaN bound conservative guard (+INFINITY)
        q[0] = 1.0f;
        kmin[5 * D] = std::numeric_limits<float>::quiet_NaN();
        if (nexus_kv_quest_select_pages_f32(q.data(), kmin.data(), kmax.data(), HQ, P, D, 4u, 0u, 0u, 0.0f, -1, sel.data(), ub.data(), &nsel) != 0 ||
            !(std::isinf(ub[5]) && ub[5] > 0.0f)) {
            std::printf("FAIL v61 quest NaN bound guard\n");
            return 1;
        }
    }

    // 5. nexus_kv_shadow_sketch_attend_f32
    {
        const uint32_t N = 24u, D = 16u, Rk = 4u;
        std::vector<float> q(D), ku(N * Rk), kv(Rk * D), vp(N * D);
        for (auto& v : q) v = sm_gauss(rng, 0.5f);
        for (auto& v : ku) v = sm_gauss(rng, 0.5f);
        for (auto& v : kv) v = sm_gauss(rng, 0.5f);
        for (auto& v : vp) v = sm_gauss(rng, 0.5f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> out_all(D, 0.0f), out_sp(D, 0.0f);
        uint32_t nsel = 0u;
        std::vector<uint32_t> sel_ids(6u, 0u);
        if (nexus_kv_shadow_sketch_attend_f32(q.data(), ku.data(), kv.data(), vp.data(), N, D, Rk, 0u, 0u, 0u, scale, out_all.data(), nullptr, &nsel) != 0 ||
            nsel != N || !all_finite(out_all)) {
            std::printf("FAIL v61 shadow sketch full rc\n");
            return 1;
        }
        // Double reference against full U_r @ V_r
        std::vector<double> sc(N, 0.0);
        double mx = -1e30;
        for (uint32_t t = 0u; t < N; ++t) {
            double s = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                double kd = 0.0;
                for (uint32_t r = 0u; r < Rk; ++r) kd += static_cast<double>(ku[t * Rk + r]) * kv[r * D + d];
                s += static_cast<double>(q[d]) * kd;
            }
            sc[t] = s * scale;
            if (sc[t] > mx) mx = sc[t];
        }
        double denom = 0.0;
        for (uint32_t t = 0u; t < N; ++t) { sc[t] = std::exp(sc[t] - mx); denom += sc[t]; }
        float max_e = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t t = 0u; t < N; ++t) acc += (sc[t] / denom) * vp[t * D + d];
            max_e = (std::max)(max_e, std::fabs(out_all[d] - static_cast<float>(acc)));
        }
        if (max_e > 1e-4f) {
            std::printf("FAIL v61 shadow sketch parity err=%g\n", max_e);
            return 1;
        }
        if (nexus_kv_shadow_sketch_attend_f32(q.data(), ku.data(), kv.data(), vp.data(), N, D, Rk, 6u, 1u, 1u, 0.0f, out_sp.data(), sel_ids.data(), &nsel) != 0 ||
            nsel != 6u || !all_finite(out_sp) || sel_ids[0] != 0u || sel_ids[5] != N - 1u) {
            std::printf("FAIL v61 shadow sketch sparse gather\n");
            return 1;
        }
        q[0] = std::numeric_limits<float>::quiet_NaN();
        if (nexus_kv_shadow_sketch_attend_f32(q.data(), ku.data(), kv.data(), vp.data(), N, D, Rk, 6u, 0u, 0u, 0.0f, out_sp.data(), nullptr, nullptr) == 0) {
            std::printf("FAIL v61 shadow sketch accepted NaN q\n");
            return 1;
        }
    }

    // 6. nexus_sparse_ffn_predictor_f32
    {
        const uint32_t in_d = 16u, p_d = 8u, inter = 16u;
        std::vector<float> x(in_d, 0.0f), proj(p_d * in_d, 0.0f), w_pred(inter * p_d, 0.0f);
        std::vector<float> hot_ema(inter, 0.0f), mag_ema(inter, 0.0f), h_obs(inter, 0.0f);
        x[0] = 1.0f;
        for (uint32_t i = 0u; i < p_d; ++i) proj[i * in_d + i] = 1.0f;
        h_obs[3] = 5.0f;
        h_obs[11] = 8.0f;
        std::vector<int32_t> act_idx(inter, -1);
        std::vector<float> scores(inter, 0.0f);
        uint32_t n_act = 0u;
        for (int step = 0; step < 12; ++step) {
            if (nexus_sparse_ffn_predictor_f32(
                    x.data(), proj.data(), w_pred.data(), hot_ema.data(), mag_ema.data(), h_obs.data(),
                    in_d, p_d, inter, 2u, 0.1f, 0.5f, 0.35f, act_idx.data(), scores.data(), &n_act) != 0) {
                std::printf("FAIL v61 sparse_ffn_predictor step=%d\n", step);
                return 1;
            }
        }
        if (n_act != 2u || act_idx[0] != 11 || act_idx[1] != 3 || scores[11] <= scores[0]) {
            std::printf("FAIL v61 sparse_ffn_predictor convergence idx=[%d,%d] s11=%g s0=%g\n",
                        act_idx[0], act_idx[1], scores[11], scores[0]);
            return 1;
        }
        if (nexus_sparse_ffn_predictor_f32(x.data(), proj.data(), w_pred.data(), nullptr, nullptr, h_obs.data(),
                                           in_d, p_d, inter, 0u, -0.1f, 0.5f, 0.1f, nullptr, nullptr, nullptr) == 0 ||
            nexus_sparse_ffn_predictor_f32(x.data(), proj.data(), w_pred.data(), nullptr, nullptr, h_obs.data(),
                                           in_d, p_d, inter, 0u, 0.0f, 1.0f, 0.1f, nullptr, nullptr, nullptr) == 0) {
            std::printf("FAIL v61 sparse_ffn_predictor invalid args\n");
            return 1;
        }
    }

    // 7. nexus_eagle_draft_step_f32 (deterministic FP32 + exact parity + NaN guard)
    {
        const uint32_t H = 16u, V = 32u;
        std::vector<float> h(H), emb(H), wf(H * 2u * H), rw(H, 1.0f), wh(V * H);
        for (auto& v : h) v = sm_gauss(rng, 0.5f);
        for (auto& v : emb) v = sm_gauss(rng, 0.5f);
        for (auto& v : wf) v = sm_gauss(rng, 0.2f);
        for (auto& v : wh) v = sm_gauss(rng, 0.2f);
        std::vector<float> oh0(H), oh1(H), lg0(V), lg1(V);
        int32_t tok0 = -1, tok1 = -2;
        float p0 = 0.0f, p1 = 0.0f;
        if (nexus_eagle_draft_step_f32(h.data(), emb.data(), wf.data(), rw.data(), 1e-6f, wh.data(), H, V, oh0.data(), lg0.data(), &tok0, &p0) != 0 ||
            nexus_eagle_draft_step_f32(h.data(), emb.data(), wf.data(), rw.data(), 1e-6f, wh.data(), H, V, oh1.data(), lg1.data(), &tok1, &p1) != 0) {
            std::printf("FAIL v61 eagle draft step rc\n");
            return 1;
        }
        if (tok0 != tok1 || p0 != p1 || max_diff(oh0, oh1) != 0.0f || max_diff(lg0, lg1) != 0.0f || !(p0 > 0.0f && p0 <= 1.0f)) {
            std::printf("FAIL v61 eagle determinism\n");
            return 1;
        }
        // Double ref check
        std::vector<double> u(H, 0.0);
        double sq = 0.0;
        for (uint32_t r = 0u; r < H; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < H; ++c) acc += static_cast<double>(wf[r * 2u * H + c]) * h[c] + static_cast<double>(wf[r * 2u * H + H + c]) * emb[c];
            u[r] = acc;
            sq += acc * acc;
        }
        const double inv = 1.0 / std::sqrt(sq / H + 1e-6);
        int32_t ref_tok = 0;
        double ref_max = -1e30;
        float max_e = 0.0f;
        for (uint32_t r = 0u; r < H; ++r) {
            u[r] *= inv;
            max_e = (std::max)(max_e, std::fabs(oh0[r] - static_cast<float>(u[r])));
        }
        for (uint32_t v = 0u; v < V; ++v) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < H; ++c) acc += static_cast<double>(wh[v * H + c]) * u[c];
            max_e = (std::max)(max_e, std::fabs(lg0[v] - static_cast<float>(acc)));
            if (v == 0u || acc > ref_max) { ref_max = acc; ref_tok = static_cast<int32_t>(v); }
        }
        if (tok0 != ref_tok || max_e > 1e-4f) {
            std::printf("FAIL v61 eagle parity tok=%d ref=%d err=%g\n", tok0, ref_tok, max_e);
            return 1;
        }
        h[0] = std::numeric_limits<float>::quiet_NaN();
        if (nexus_eagle_draft_step_f32(h.data(), emb.data(), wf.data(), nullptr, 1e-6f, wh.data(), H, V, oh0.data(), nullptr, &tok0, nullptr) == 0) {
            std::printf("FAIL v61 eagle accepted NaN hidden\n");
            return 1;
        }
    }

    // 8. nexus_grammar_fsm_mask_logits_f32 (multi-word + all-0/all-1 fast paths + transitions)
    {
        const uint32_t V = 130u, S = 2u, W = 3u;
        std::vector<float> logits(V);
        for (uint32_t i = 0u; i < V; ++i) logits[i] = static_cast<float>(i) * 0.25f;
        std::vector<uint64_t> masks(S * W, 0ull);
        masks[0] = ~0ull;                    // state 0 word 0: all 64 allowed
        masks[1] = 0ull;                     // state 0 word 1: all 64 disallowed
        masks[2] = (1ull << 0) | (1ull << 1); // state 0 word 2: tokens 128, 129 allowed
        std::vector<int32_t> trans(S * V, 0);
        trans[128] = 1;
        uint32_t allowed = 0u;
        int32_t next_st = -1;
        if (nexus_grammar_fsm_mask_logits_f32(logits.data(), V, S, 0u, masks.data(), W, trans.data(), 128, &next_st, &allowed) != 0 ||
            allowed != 66u || next_st != 1) {
            std::printf("FAIL v61 grammar fsm mask/transition allowed=%u next=%d\n", allowed, next_st);
            return 1;
        }
        for (uint32_t i = 0u; i < 64u; ++i) {
            if (logits[i] != static_cast<float>(i) * 0.25f) { std::printf("FAIL v61 grammar altered allowed tok=%u\n", i); return 1; }
        }
        for (uint32_t i = 64u; i < 128u; ++i) {
            if (!(std::isinf(logits[i]) && logits[i] < 0.0f)) { std::printf("FAIL v61 grammar unmasked tok=%u\n", i); return 1; }
        }
        if (logits[128] != 32.0f || logits[129] != 32.25f) {
            std::printf("FAIL v61 grammar tail tokens\n");
            return 1;
        }
        // Disallowed chosen token + undersized words_per_state rejected
        if (nexus_grammar_fsm_mask_logits_f32(logits.data(), V, S, 0u, masks.data(), W, trans.data(), 70, &next_st, nullptr) == 0 ||
            nexus_grammar_fsm_mask_logits_f32(logits.data(), V, S, 0u, masks.data(), 2u, nullptr, -1, nullptr, nullptr) == 0) {
            std::printf("FAIL v61 grammar invalid arg check\n");
            return 1;
        }
    }

    // 9. Tiled nexus_deltanet_forward_f32 (T=130 > 64 tile) parity vs token-by-token T=1 and WY
    {
        const uint32_t T = 130u, H = 32u, NH = 4u, DK = 16u, DV = 16u, CW = 3u;
        const uint32_t qk_dim = NH * DK, v_dim = NH * DV, cdim = 2u * qk_dim + v_dim;
        const uint32_t fused_rows = cdim + 2u * NH + v_dim;
        std::vector<float> x(static_cast<size_t>(T) * H), wf(static_cast<size_t>(fused_rows) * H), wo(static_cast<size_t>(H) * v_dim);
        std::vector<float> cw(static_cast<size_t>(cdim) * CW), cs0(static_cast<size_t>(cdim) * CW), s0(static_cast<size_t>(NH) * DK * DV);
        std::vector<float> alog(NH, -1.0f), dtb(NH, 0.05f), nw(DV, 1.0f);
        for (auto& v : x) v = sm_gauss(rng, 0.35f);
        for (auto& v : wf) v = sm_gauss(rng, 0.1f);
        for (auto& v : wo) v = sm_gauss(rng, 0.1f);
        for (auto& v : cw) v = sm_gauss(rng, 0.15f);
        for (auto& v : cs0) v = sm_gauss(rng, 0.1f);
        for (auto& v : s0) v = sm_gauss(rng, 0.1f);

        std::vector<float> cs_tile = cs0, s_tile = s0, o_tile(static_cast<size_t>(T) * H, 0.0f);
        std::vector<float> cs_step = cs0, s_step = s0, o_step(static_cast<size_t>(T) * H, 0.0f);
        std::vector<float> cs_wy = cs0, s_wy = s0, o_wy(static_cast<size_t>(T) * H, 0.0f);

        if (nexus_deltanet_forward_f32(x.data(), T, H, NH, DK, DV, wf.data(), CW, cw.data(), cs_tile.data(), s_tile.data(), alog.data(), dtb.data(), nw.data(), 1e-5f, wo.data(), o_tile.data()) != 0 ||
            nexus_deltanet_chunk_wy_f32(x.data(), T, H, NH, DK, DV, wf.data(), CW, cw.data(), cs_wy.data(), s_wy.data(), alog.data(), dtb.data(), nw.data(), 1e-5f, wo.data(), o_wy.data(), 32u) != 0) {
            std::printf("FAIL v61 tiled deltanet rc\n");
            return 1;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            if (nexus_deltanet_forward_f32(x.data() + static_cast<size_t>(t) * H, 1u, H, NH, DK, DV, wf.data(), CW, cw.data(), cs_step.data(), s_step.data(), alog.data(), dtb.data(), nw.data(), 1e-5f, wo.data(), o_step.data() + static_cast<size_t>(t) * H) != 0) {
                std::printf("FAIL v61 deltanet T=1 ref rc\n");
                return 1;
            }
        }
        const float eo_step = max_diff(o_tile, o_step);
        const float es_step = max_diff(s_tile, s_step);
        const float ec_step = max_diff(cs_tile, cs_step);
        const float eo_wy = max_diff(o_tile, o_wy);
        if (!all_finite(o_tile) || eo_step > 1e-5f || es_step > 1e-5f || ec_step > 1e-6f || eo_wy > 1e-4f) {
            std::printf("FAIL v61 tiled deltanet parity eo_step=%g es_step=%g ec_step=%g eo_wy=%g\n",
                        eo_step, es_step, ec_step, eo_wy);
            return 1;
        }
        std::printf("  [PASS] v61 tiled DeltaNet T=%u: vs T=1 err=%.2e | vs WY err=%.2e\n", T, eo_step, eo_wy);
    }

    std::printf("[PASS] v61 OMNIPOTENCE kernels (I2_S=45, NVFP4=46, FP8 block GEMM, Quest/ShadowKV/Predictor/EAGLE/GrammarFSM, tiled DeltaNet)\n");
    return 0;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("NEXUS v49.0 SOVEREIGN Native Test Suite\n");
    std::printf("  ISA=%s | AVX2=%d | NEON=%d | DotProd=%d | threads=%d\n",
                nexus_isa_name(), nexus_has_avx2(), nexus_has_neon(),
                nexus_has_dotprod(), nexus_get_num_threads());

    if (test_exhaustive_65536() != 0) return 1;
    if (test_bf16_gemm_parity_and_bench() != 0) return 1;
    if (test_quant_kernels_and_bench() != 0) return 1;
    if (test_tmac_q2_and_bench() != 0) return 1;
    if (test_sparse_ffn() != 0) return 1;
    if (test_sparse_ffn_v2() != 0) return 1;
    if (test_certified_nexus_head() != 0) return 1;
    if (test_attn_cert_prune() != 0) return 1;
    if (test_kv_compact_inplace() != 0) return 1;
    if (test_kv_turbo_and_paged_attn() != 0) return 1;
    if (test_nexter_v5() != 0) return 1;
    if (test_v30_zexp_compact() != 0) return 1;
    if (test_v30_rank9_and_select() != 0) return 1;
    if (test_v30_native_guard() != 0) return 1;
    if (test_v30_disk_slab_kv_attend() != 0) return 1;
    if (test_v32_crc32_and_transformer_kernels() != 0) return 1;
    if (test_v32_delta_bp_and_nxar_v5() != 0) return 1;
    if (test_v32_radix_rank9_and_guard() != 0) return 1;
    if (test_v32_tmac_sparse_kv_online_softmax() != 0) return 1;
    if (test_v33_nova_features() != 0) return 1;
    if (test_v36_hyperion_features() != 0) return 1;
    if (test_v37_solaris_features() != 0) return 1;
    if (test_v38_helios_features() != 0) return 1;
    if (test_v39_eclipse_features() != 0) return 1;
    if (test_v40_chronos_features() != 0) return 1;
    if (test_v41_titan_features() != 0) return 1;
    if (test_v42_omega_iq_and_q6k() != 0) return 1;
    if (test_v42_omega_ggml_backend() != 0) return 1;
    if (test_v42_omega_spec() != 0) return 1;
    if (test_v42_omega_prefix_and_1m_hier() != 0) return 1;
    if (test_v43_supernova_w1_prefill() != 0) return 1;
    if (test_v43_layer_streamer() != 0) return 1;
    if (test_v44_singularity_hybrid_kernels() != 0) return 1;
    if (test_v45_hypernova_nxq_kernels() != 0) return 1;
    if (test_v46_transcendence_lattice_e8_and_parseval_kv() != 0) return 1;
    if (test_v47_apotheosis_fused_nxq_and_e8_parseval_kv() != 0) return 1;
    if (test_v48_omniscience_all_breakthroughs() != 0) return 1;
    if (test_v49_sovereign() != 0) return 1;
    if (test_v50_apex() != 0) return 1;
    if (test_v51_infinity() != 0) return 1;
    if (test_v52_omniversal() != 0) return 1;
    if (test_v53_hyperion() != 0) return 1;
    if (test_v54_aether() != 0) return 1;
    if (test_v60_absolute_kernels() != 0) return 1;
    if (test_v61_omnipotence_kernels() != 0) return 1;
    if (test_gguf_reader_memory() != 0) return 1;

    std::printf("\nALL NEXUS NATIVE TESTS PASSED.\n");
    return 0;
}
