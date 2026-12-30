/*
 * Standalone Integration Test Suite for NEXUS v42.0 OMEGA llama.cpp / ggml Backend
 *
 * Covers:
 *   Test 1: Dense transformer layer graph + all 12 MUL_MAT dtypes + fusion stats
 *           (fused_rmsnorm_mul, fused_qkv, fused_ffn_full, 5-node SILU+MUL, 3-node GLU)
 *   Test 2: Standalone MUL_MAT_ID (broadcast & per-slot) + 6-node fused MoE subgraph
 *   Test 3: Certified NEXUS-HEAD lm_head top-k (Q4_0, Q4_0_4X4, BF16-X12) + SPARSE_FFN
 *   Test 4: 1,048,576-token (16,384 x 64) compact KV29 on-disk paged SSD Disk-KV &
 *           Disk-MLA FLASH_ATTN_EXT (N_q=1 & N_q=4, layouts 0 & 1) + 1-bit tamper -2
 *   Test 5: Clean fallback contract (unaligned K, unsupported type 999, non-zero
 *           max_bias/logit_softcap, spec break-even inequality fix)
 */

#include "ggml_nexus_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK_TRUE(cond, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::printf("[FAIL] line %d: ", __LINE__);                            \
            std::printf(__VA_ARGS__);                                             \
            std::printf("\n");                                                    \
            return false;                                                         \
        }                                                                         \
    } while (0)

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

inline uint16_t f32_to_bf16_rn(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32_exact(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline void put_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void put_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

inline void put_u64_le(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

inline void set_param_f32(NexusGgmlTensorDesc& t, uint32_t idx, float v) noexcept {
    std::memcpy(&t.op_params[idx], &v, sizeof(float));
}

inline void set_param_i32(NexusGgmlTensorDesc& t, uint32_t idx, int32_t v) noexcept {
    t.op_params[idx] = v;
}

inline void set_param_u32(NexusGgmlTensorDesc& t, uint32_t idx, uint32_t v) noexcept {
    std::memcpy(&t.op_params[idx], &v, sizeof(uint32_t));
}

NexusGgmlTensorDesc make_leaf(
    int32_t type,
    int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1,
    void* data = nullptr
) noexcept {
    NexusGgmlTensorDesc t{};
    t.op = NEXUS_GGML_OP_NONE;
    t.type = type;
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = ne3;
    t.data = data;
    return t;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = (std::max)(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

void ref_matmul_f32(
    const float* w, uint32_t N, uint32_t K,
    const float* x, uint32_t M,
    float* y
) {
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            double acc = 0.0;
            const float* wr = w + static_cast<size_t>(n) * K;
            const float* xr = x + static_cast<size_t>(m) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(wr[k]) * static_cast<double>(xr[k]);
            }
            y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

void ref_rmsnorm_f32(
    const float* x, const float* w, uint32_t M, uint32_t dim, float eps, float* y
) {
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * dim;
        float* yr = y + static_cast<size_t>(m) * dim;
        double ss = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) ss += static_cast<double>(xr[d]) * xr[d];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
        for (uint32_t d = 0u; d < dim; ++d) {
            yr[d] = xr[d] * inv * (w ? w[d] : 1.0f);
        }
    }
}

inline float silu_f32(float v) noexcept {
    return v / (1.0f + std::exp(-v));
}

bool pack_weight(
    int32_t dt,
    const std::vector<float>& w_f32,
    uint32_t N, uint32_t K,
    std::vector<uint8_t>& out_buf
) {
    if (dt == NEXUS_GGML_TYPE_F32) {
        out_buf.resize(w_f32.size() * sizeof(float));
        std::memcpy(out_buf.data(), w_f32.data(), out_buf.size());
        return true;
    }
    if (dt == NEXUS_GGML_TYPE_BF16) {
        out_buf.resize(w_f32.size() * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(out_buf.data());
        for (size_t i = 0; i < w_f32.size(); ++i) dst[i] = f32_to_bf16_rn(w_f32[i]);
        return true;
    }
    const size_t nbytes = nexus_quant_mat_bytes(dt, N, K);
    if (nbytes == 0u) return false;
    out_buf.assign(nbytes, 0u);
    return nexus_quant_pack_f32(dt, w_f32.data(), N, K, out_buf.data()) == 0;
}

bool dequant_weight(
    int32_t dt,
    const std::vector<uint8_t>& q_buf,
    uint32_t N, uint32_t K,
    std::vector<float>& out_f32
) {
    out_f32.resize(static_cast<size_t>(N) * K);
    if (dt == NEXUS_GGML_TYPE_F32) {
        std::memcpy(out_f32.data(), q_buf.data(), out_f32.size() * sizeof(float));
        return true;
    }
    if (dt == NEXUS_GGML_TYPE_BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(q_buf.data());
        for (size_t i = 0; i < out_f32.size(); ++i) out_f32[i] = bf16_to_f32_exact(src[i]);
        return true;
    }
    return nexus_quant_dequant_f32(dt, q_buf.data(), N, K, out_f32.data()) == 0;
}

/* ============================================================================
 * Test 1: Dense Transformer Layer Graph + All 12 MUL_MAT Dtypes + Fusion Stats
 * ============================================================================ */
bool test_1_dense_layer_and_12_dtypes() {
    std::mt19937 rng(42u);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    struct DtypeCase { int32_t dt; const char* name; double min_cos; };
    const DtypeCase cases[] = {
        { NEXUS_GGML_TYPE_F32,      "F32",      0.9999 },
        { NEXUS_GGML_TYPE_BF16,     "BF16",     0.9995 },
        { NEXUS_GGML_TYPE_Q4_0,     "Q4_0",     0.9990 },
        { NEXUS_GGML_TYPE_Q4_0_4X4, "Q4_0_4X4", 0.9990 },
        { NEXUS_GGML_TYPE_Q8_0,     "Q8_0",     0.9995 },
        { NEXUS_GGML_TYPE_Q4_K,     "Q4_K",     0.9950 },
        { NEXUS_GGML_TYPE_Q6_K,     "Q6_K",     0.9950 },
        { NEXUS_GGML_TYPE_IQ4_XS,   "IQ4_XS",   0.9950 },
        { NEXUS_GGML_TYPE_IQ3_S,    "IQ3_S",    0.9500 },
        { NEXUS_GGML_TYPE_IQ2_XS,   "IQ2_XS",   0.9000 },
        { NEXUS_GGML_TYPE_IQ2_XXS,  "IQ2_XXS",  0.8500 },
        { NEXUS_GGML_TYPE_IQ1_S,    "IQ1_S",    0.7500 },
    };

    const uint32_t N = 64u, K = 256u, M = 4u;
    std::vector<float> w_f32(static_cast<size_t>(N) * K);
    std::vector<float> x_f32(static_cast<size_t>(M) * K);
    for (auto& v : w_f32) v = dist(rng);
    for (auto& v : x_f32) v = dist(rng);

    for (const auto& c : cases) {
        CHECK_TRUE(ggml_nexus_supports_type(c.dt) == 1, "supports_type(%s) != 1", c.name);
        std::vector<uint8_t> w_buf;
        CHECK_TRUE(pack_weight(c.dt, w_f32, N, K, w_buf), "pack_weight(%s) failed", c.name);
        std::vector<float> w_dq;
        CHECK_TRUE(dequant_weight(c.dt, w_buf, N, K, w_dq), "dequant_weight(%s) failed", c.name);

        std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
        ref_matmul_f32(w_dq.data(), N, K, x_f32.data(), M, y_ref.data());

        std::vector<float> y_direct(y_ref.size(), 0.0f);
        CHECK_TRUE(ggml_nexus_try_mul_mat(c.dt, w_buf.data(), N, K, x_f32.data(), M, y_direct.data()) == 1,
                   "try_mul_mat(%s) failed", c.name);
        const double cos_d = cosine_sim(y_direct, y_ref);
        CHECK_TRUE(cos_d >= c.min_cos, "try_mul_mat(%s) cos=%.6f < %.4f", c.name, cos_d, c.min_cos);

        // Same MUL_MAT via standalone graph plan.
        std::vector<float> y_graph(y_ref.size(), 0.0f);
        NexusGgmlTensorDesc t_w = make_leaf(c.dt, K, N, 1, 1, w_buf.data());
        NexusGgmlTensorDesc t_x = make_leaf(NEXUS_GGML_TYPE_F32, K, M, 1, 1, x_f32.data());
        NexusGgmlTensorDesc t_y = make_leaf(NEXUS_GGML_TYPE_F32, N, M, 1, 1, y_graph.data());
        t_y.op = NEXUS_GGML_OP_MUL_MAT;
        t_y.src[0] = &t_w;
        t_y.src[1] = &t_x;
        const NexusGgmlTensorDesc* nodes[] = { &t_y };
        NexusGgmlGraphDesc g{ nodes, 1u, 0u };
        NexusGgmlPlanStats st{};
        CHECK_TRUE(ggml_nexus_graph_compute_plan(&g, nullptr, &st) == 1, "plan(%s) failed", c.name);
        CHECK_TRUE(st.mul_mat_ops == 1u, "plan(%s) mul_mat_ops=%u", c.name, st.mul_mat_ops);
        CHECK_TRUE(cosine_sim(y_graph, y_direct) > 0.99999, "plan(%s) != direct", c.name);
    }

    // Full dense transformer layer graph with Q4_0_4X4 weights:
    //   RMS_NORM + MUL -> Q, K, V -> RMS_NORM + MUL -> Gate, Up, GLU(SWIGLU), Down
    const uint32_t H = 128u, I = 256u, NQ = 128u, NK = 64u, NV = 64u, ML = 4u;
    const float eps = 1e-5f;
    std::vector<float> x_in(static_cast<size_t>(ML) * H);
    std::vector<float> h_attn(static_cast<size_t>(ML) * H);
    std::vector<float> nw1(H), nw2(H);
    std::vector<float> wq_f(static_cast<size_t>(NQ) * H), wk_f(static_cast<size_t>(NK) * H), wv_f(static_cast<size_t>(NV) * H);
    std::vector<float> wg_f(static_cast<size_t>(I) * H), wu_f(static_cast<size_t>(I) * H), wd_f(static_cast<size_t>(H) * I);
    for (auto& v : x_in) v = dist(rng);
    for (auto& v : h_attn) v = dist(rng);
    for (auto& v : nw1) v = 0.8f + 0.2f * dist(rng);
    for (auto& v : nw2) v = 0.8f + 0.2f * dist(rng);
    for (auto& v : wq_f) v = dist(rng);
    for (auto& v : wk_f) v = dist(rng);
    for (auto& v : wv_f) v = dist(rng);
    for (auto& v : wg_f) v = dist(rng);
    for (auto& v : wu_f) v = dist(rng);
    for (auto& v : wd_f) v = dist(rng);

    std::vector<uint8_t> wq, wk, wv, wg, wu, wd;
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0_4X4, wq_f, NQ, H, wq), "pack wq");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0_4X4, wk_f, NK, H, wk), "pack wk");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0_4X4, wv_f, NV, H, wv), "pack wv");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0_4X4, wg_f, I, H, wg), "pack wg");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0_4X4, wu_f, I, H, wu), "pack wu");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0_4X4, wd_f, H, I, wd), "pack wd");

    std::vector<float> rn1_tmp(ML * H), rn1_out(ML * H), out_q(ML * NQ), out_k(ML * NK), out_v(ML * NV);
    std::vector<float> rn2_tmp(ML * H), rn2_out(ML * H), fg(ML * I), fu(ML * I), fa(ML * I), out_ffn(ML * H);

    NexusGgmlTensorDesc t_xin = make_leaf(NEXUS_GGML_TYPE_F32, H, ML, 1, 1, x_in.data());
    NexusGgmlTensorDesc t_nw1 = make_leaf(NEXUS_GGML_TYPE_F32, H, 1, 1, 1, nw1.data());
    NexusGgmlTensorDesc t_rn1 = make_leaf(NEXUS_GGML_TYPE_F32, H, ML, 1, 1, rn1_tmp.data());
    t_rn1.op = NEXUS_GGML_OP_RMS_NORM; t_rn1.src[0] = &t_xin; set_param_f32(t_rn1, 0u, eps);
    NexusGgmlTensorDesc t_n1m = make_leaf(NEXUS_GGML_TYPE_F32, H, ML, 1, 1, rn1_out.data());
    t_n1m.op = NEXUS_GGML_OP_MUL; t_n1m.src[0] = &t_rn1; t_n1m.src[1] = &t_nw1;

    NexusGgmlTensorDesc t_wq = make_leaf(NEXUS_GGML_TYPE_Q4_0_4X4, H, NQ, 1, 1, wq.data());
    NexusGgmlTensorDesc t_wk = make_leaf(NEXUS_GGML_TYPE_Q4_0_4X4, H, NK, 1, 1, wk.data());
    NexusGgmlTensorDesc t_wv = make_leaf(NEXUS_GGML_TYPE_Q4_0_4X4, H, NV, 1, 1, wv.data());
    NexusGgmlTensorDesc t_q = make_leaf(NEXUS_GGML_TYPE_F32, NQ, ML, 1, 1, out_q.data());
    t_q.op = NEXUS_GGML_OP_MUL_MAT; t_q.src[0] = &t_wq; t_q.src[1] = &t_n1m;
    NexusGgmlTensorDesc t_k = make_leaf(NEXUS_GGML_TYPE_F32, NK, ML, 1, 1, out_k.data());
    t_k.op = NEXUS_GGML_OP_MUL_MAT; t_k.src[0] = &t_wk; t_k.src[1] = &t_n1m;
    NexusGgmlTensorDesc t_v = make_leaf(NEXUS_GGML_TYPE_F32, NV, ML, 1, 1, out_v.data());
    t_v.op = NEXUS_GGML_OP_MUL_MAT; t_v.src[0] = &t_wv; t_v.src[1] = &t_n1m;

    NexusGgmlTensorDesc t_ha = make_leaf(NEXUS_GGML_TYPE_F32, H, ML, 1, 1, h_attn.data());
    NexusGgmlTensorDesc t_nw2 = make_leaf(NEXUS_GGML_TYPE_F32, H, 1, 1, 1, nw2.data());
    NexusGgmlTensorDesc t_rn2 = make_leaf(NEXUS_GGML_TYPE_F32, H, ML, 1, 1, rn2_tmp.data());
    t_rn2.op = NEXUS_GGML_OP_RMS_NORM; t_rn2.src[0] = &t_ha; set_param_f32(t_rn2, 0u, eps);
    NexusGgmlTensorDesc t_n2m = make_leaf(NEXUS_GGML_TYPE_F32, H, ML, 1, 1, rn2_out.data());
    t_n2m.op = NEXUS_GGML_OP_MUL; t_n2m.src[0] = &t_rn2; t_n2m.src[1] = &t_nw2;

    NexusGgmlTensorDesc t_wg = make_leaf(NEXUS_GGML_TYPE_Q4_0_4X4, H, I, 1, 1, wg.data());
    NexusGgmlTensorDesc t_wu = make_leaf(NEXUS_GGML_TYPE_Q4_0_4X4, H, I, 1, 1, wu.data());
    NexusGgmlTensorDesc t_wd = make_leaf(NEXUS_GGML_TYPE_Q4_0_4X4, I, H, 1, 1, wd.data());
    NexusGgmlTensorDesc t_g = make_leaf(NEXUS_GGML_TYPE_F32, I, ML, 1, 1, fg.data());
    t_g.op = NEXUS_GGML_OP_MUL_MAT; t_g.src[0] = &t_wg; t_g.src[1] = &t_n2m;
    NexusGgmlTensorDesc t_u = make_leaf(NEXUS_GGML_TYPE_F32, I, ML, 1, 1, fu.data());
    t_u.op = NEXUS_GGML_OP_MUL_MAT; t_u.src[0] = &t_wu; t_u.src[1] = &t_n2m;
    NexusGgmlTensorDesc t_glu = make_leaf(NEXUS_GGML_TYPE_F32, I, ML, 1, 1, fa.data());
    t_glu.op = NEXUS_GGML_OP_GLU; t_glu.src[0] = &t_g; t_glu.src[1] = &t_u;
    set_param_i32(t_glu, 0u, NEXUS_GGML_GLU_OP_SWIGLU);
    NexusGgmlTensorDesc t_d = make_leaf(NEXUS_GGML_TYPE_F32, H, ML, 1, 1, out_ffn.data());
    t_d.op = NEXUS_GGML_OP_MUL_MAT; t_d.src[0] = &t_wd; t_d.src[1] = &t_glu;

    const NexusGgmlTensorDesc* layer_nodes[] = {
        &t_rn1, &t_n1m, &t_q, &t_k, &t_v, &t_rn2, &t_n2m, &t_g, &t_u, &t_glu, &t_d
    };
    NexusGgmlGraphDesc layer_g{ layer_nodes, 11u, 0u };
    NexusGgmlPlanStats lst{};
    CHECK_TRUE(ggml_nexus_graph_compute_plan(&layer_g, nullptr, &lst) == 1, "layer compute failed");
    CHECK_TRUE(lst.fused_rmsnorm_mul == 2u, "fused_rmsnorm_mul=%u != 2", lst.fused_rmsnorm_mul);
    CHECK_TRUE(lst.fused_qkv == 1u, "fused_qkv=%u != 1", lst.fused_qkv);
    CHECK_TRUE(lst.fused_ffn_full == 1u, "fused_ffn_full=%u != 1", lst.fused_ffn_full);
    CHECK_TRUE(lst.total_ops == 4u, "total_ops=%u != 4", lst.total_ops);

    // Verify numerical parity against unfused reference.
    std::vector<float> ref_n1(ML * H), ref_q(ML * NQ), ref_k(ML * NK), ref_v(ML * NV);
    std::vector<float> ref_n2(ML * H), ref_ffn(ML * H);
    ref_rmsnorm_f32(x_in.data(), nw1.data(), ML, H, eps, ref_n1.data());
    CHECK_TRUE(ggml_nexus_try_mul_mat(NEXUS_GGML_TYPE_Q4_0_4X4, wq.data(), NQ, H, ref_n1.data(), ML, ref_q.data()) == 1, "ref_q");
    CHECK_TRUE(ggml_nexus_try_mul_mat(NEXUS_GGML_TYPE_Q4_0_4X4, wk.data(), NK, H, ref_n1.data(), ML, ref_k.data()) == 1, "ref_k");
    CHECK_TRUE(ggml_nexus_try_mul_mat(NEXUS_GGML_TYPE_Q4_0_4X4, wv.data(), NV, H, ref_n1.data(), ML, ref_v.data()) == 1, "ref_v");
    ref_rmsnorm_f32(h_attn.data(), nw2.data(), ML, H, eps, ref_n2.data());
    CHECK_TRUE(ggml_nexus_try_q4_0_4x4_ffn_full_f32(wg.data(), wu.data(), wd.data(), I, H, ref_n2.data(), ML, NEXUS_FFN_ACT_FAST_SILU, ref_ffn.data()) == 1, "ref_ffn");
    CHECK_TRUE(max_abs_diff(out_q, ref_q) < 1e-4f, "Q diff=%g", max_abs_diff(out_q, ref_q));
    CHECK_TRUE(max_abs_diff(out_k, ref_k) < 1e-4f, "K diff=%g", max_abs_diff(out_k, ref_k));
    CHECK_TRUE(max_abs_diff(out_v, ref_v) < 1e-4f, "V diff=%g", max_abs_diff(out_v, ref_v));
    CHECK_TRUE(max_abs_diff(out_ffn, ref_ffn) < 1e-4f, "FFN diff=%g", max_abs_diff(out_ffn, ref_ffn));

    // Also verify 5-node SILU+MUL FFN fusion & 3-node Gate+Up+SwiGLU fusion.
    std::vector<float> silu_buf(ML * I), mul_buf(ML * I), out_ffn5(ML * H), out_gu3(ML * I);
    NexusGgmlTensorDesc t_silu = make_leaf(NEXUS_GGML_TYPE_F32, I, ML, 1, 1, silu_buf.data());
    t_silu.op = NEXUS_GGML_OP_UNARY; t_silu.src[0] = &t_g; set_param_i32(t_silu, 0u, NEXUS_GGML_UNARY_OP_SILU);
    NexusGgmlTensorDesc t_mul5 = make_leaf(NEXUS_GGML_TYPE_F32, I, ML, 1, 1, mul_buf.data());
    t_mul5.op = NEXUS_GGML_OP_MUL; t_mul5.src[0] = &t_silu; t_mul5.src[1] = &t_u;
    NexusGgmlTensorDesc t_d5 = make_leaf(NEXUS_GGML_TYPE_F32, H, ML, 1, 1, out_ffn5.data());
    t_d5.op = NEXUS_GGML_OP_MUL_MAT; t_d5.src[0] = &t_wd; t_d5.src[1] = &t_mul5;
    const NexusGgmlTensorDesc* nodes5[] = { &t_g, &t_silu, &t_u, &t_mul5, &t_d5 };
    NexusGgmlGraphDesc g5{ nodes5, 5u, 0u };
    NexusGgmlPlanStats st5{};
    CHECK_TRUE(ggml_nexus_graph_compute_plan(&g5, nullptr, &st5) == 1 && st5.fused_ffn_full == 1u, "5-node FFN failed");
    CHECK_TRUE(max_abs_diff(out_ffn5, ref_ffn) < 1e-4f, "5-node FFN diff=%g", max_abs_diff(out_ffn5, ref_ffn));

    NexusGgmlTensorDesc t_gu3 = make_leaf(NEXUS_GGML_TYPE_F32, I, ML, 1, 1, out_gu3.data());
    t_gu3.op = NEXUS_GGML_OP_GLU; t_gu3.src[0] = &t_g; t_gu3.src[1] = &t_u;
    set_param_i32(t_gu3, 0u, NEXUS_GGML_GLU_OP_SWIGLU);
    const NexusGgmlTensorDesc* nodes3[] = { &t_g, &t_u, &t_gu3 };
    NexusGgmlGraphDesc g3{ nodes3, 3u, 0u };
    NexusGgmlPlanStats st3{};
    CHECK_TRUE(ggml_nexus_graph_compute_plan(&g3, nullptr, &st3) == 1 && st3.fused_gate_up_swiglu == 1u, "3-node Gate+Up+SwiGLU failed");

    std::printf("[PASS] Test 1: 12 MUL_MAT dtypes + dense layer fusion (rmsnorm_mul=%u, qkv=%u, ffn_full=%u, gu3=%u)\n",
                lst.fused_rmsnorm_mul, lst.fused_qkv, lst.fused_ffn_full, st3.fused_gate_up_swiglu);
    return true;
}

/* ============================================================================
 * Test 2: Standalone & 6-Node Fused Grouped MoE MUL_MAT_ID
 * ============================================================================ */
bool test_2_moe_mul_mat_id() {
    std::mt19937 rng(123u);
    std::normal_distribution<float> dist(0.0f, 0.2f);

    const uint32_t E = 6u, H = 256u, I = 256u, M = 4u, K_TOP = 2u;
    const int32_t ids[M * K_TOP] = { 0, 3,  2, 0,  5, 1,  3, 4 };
    const float wts[M * K_TOP]   = { 0.6f, 0.4f,  0.7f, 0.3f,  0.5f, 0.5f,  0.8f, 0.2f };

    std::vector<float> wg_f(static_cast<size_t>(E) * I * H);
    std::vector<float> wu_f(static_cast<size_t>(E) * I * H);
    std::vector<float> wd_f(static_cast<size_t>(E) * H * I);
    std::vector<float> x_bc(static_cast<size_t>(M) * H);
    std::vector<float> x_ps(static_cast<size_t>(M) * K_TOP * H);
    for (auto& v : wg_f) v = dist(rng);
    for (auto& v : wu_f) v = dist(rng);
    for (auto& v : wd_f) v = dist(rng);
    for (auto& v : x_bc) v = dist(rng);
    for (auto& v : x_ps) v = dist(rng);

    const int32_t moe_types[] = {
        NEXUS_GGML_TYPE_F32,
        NEXUS_GGML_TYPE_BF16,
        NEXUS_GGML_TYPE_Q4_0,
        NEXUS_GGML_TYPE_Q4_0_4X4,
        NEXUS_GGML_TYPE_Q8_0,
        NEXUS_GGML_TYPE_Q4_K,
        NEXUS_GGML_TYPE_Q6_K,
        NEXUS_GGML_TYPE_IQ4_XS,
    };

    for (int32_t dt : moe_types) {
        std::vector<uint8_t> eg0, wg_3d, wu_3d, wd_3d;
        uint64_t s_gu = 0ull, s_d = 0ull;
        for (uint32_t e = 0u; e < E; ++e) {
            std::vector<float> sg(wg_f.begin() + static_cast<size_t>(e) * I * H,
                                  wg_f.begin() + static_cast<size_t>(e + 1u) * I * H);
            std::vector<float> su(wu_f.begin() + static_cast<size_t>(e) * I * H,
                                  wu_f.begin() + static_cast<size_t>(e + 1u) * I * H);
            std::vector<float> sd(wd_f.begin() + static_cast<size_t>(e) * H * I,
                                  wd_f.begin() + static_cast<size_t>(e + 1u) * H * I);
            std::vector<uint8_t> bg, bu, bd;
            CHECK_TRUE(pack_weight(dt, sg, I, H, bg) && pack_weight(dt, su, I, H, bu) && pack_weight(dt, sd, H, I, bd),
                       "pack moe dt=%d e=%u", dt, e);
            if (e == 0u) { s_gu = bg.size(); s_d = bd.size(); }
            wg_3d.insert(wg_3d.end(), bg.begin(), bg.end());
            wu_3d.insert(wu_3d.end(), bu.begin(), bu.end());
            wd_3d.insert(wd_3d.end(), bd.begin(), bd.end());
        }

        // Standalone MUL_MAT_ID: broadcast (x_n_expert=1) and per-slot (x_n_expert=K_TOP).
        std::vector<float> out_bc(static_cast<size_t>(M) * K_TOP * I, 0.0f);
        std::vector<float> out_ps(static_cast<size_t>(M) * K_TOP * I, 0.0f);
        CHECK_TRUE(ggml_nexus_try_mul_mat_id(dt, wg_3d.data(), s_gu, E, I, H, x_bc.data(), 1u, M, ids, K_TOP, K_TOP, out_bc.data()) == 1,
                   "mmid broadcast dt=%d", dt);
        CHECK_TRUE(ggml_nexus_try_mul_mat_id(dt, wg_3d.data(), s_gu, E, I, H, x_ps.data(), K_TOP, M, ids, K_TOP, K_TOP, out_ps.data()) == 1,
                   "mmid per-slot dt=%d", dt);

        // Verify standalone against per-expert try_mul_mat.
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < K_TOP; ++k) {
                const uint32_t eid = static_cast<uint32_t>(ids[m * K_TOP + k]);
                const uint8_t* we = wg_3d.data() + static_cast<size_t>(eid) * s_gu;
                std::vector<float> ref_row(I), got_row(I);
                CHECK_TRUE(ggml_nexus_try_mul_mat(dt, we, I, H, x_bc.data() + static_cast<size_t>(m) * H, 1u, ref_row.data()) == 1, "ref bc");
                std::memcpy(got_row.data(), out_bc.data() + (static_cast<size_t>(m) * K_TOP + k) * I, I * sizeof(float));
                CHECK_TRUE(cosine_sim(got_row, ref_row) > 0.9999, "mmid bc mismatch dt=%d", dt);

                CHECK_TRUE(ggml_nexus_try_mul_mat(dt, we, I, H, x_ps.data() + (static_cast<size_t>(m) * K_TOP + k) * H, 1u, ref_row.data()) == 1, "ref ps");
                std::memcpy(got_row.data(), out_ps.data() + (static_cast<size_t>(m) * K_TOP + k) * I, I * sizeof(float));
                CHECK_TRUE(cosine_sim(got_row, ref_row) > 0.9999, "mmid ps mismatch dt=%d", dt);
            }
        }

        // 6-node fused MoE subgraph: MMID(g), MMID(u), GLU(SWIGLU), MMID(d), MUL(wts), SUM_ROWS.
        std::vector<float> g_buf(M * K_TOP * I), u_buf(M * K_TOP * I), a_buf(M * K_TOP * I);
        std::vector<float> d_buf(M * K_TOP * H), mw_buf(M * K_TOP * H), y_moe(M * H, 0.0f), y_ref(M * H, 0.0f);

        NexusGgmlTensorDesc t_wg = make_leaf(dt, H, I, E, 1, wg_3d.data());
        NexusGgmlTensorDesc t_wu = make_leaf(dt, H, I, E, 1, wu_3d.data());
        NexusGgmlTensorDesc t_wd = make_leaf(dt, I, H, E, 1, wd_3d.data());
        NexusGgmlTensorDesc t_x  = make_leaf(NEXUS_GGML_TYPE_F32, H, 1, M, 1, x_bc.data());
        NexusGgmlTensorDesc t_id = make_leaf(NEXUS_GGML_TYPE_I32_ID, K_TOP, M, 1, 1, const_cast<int32_t*>(ids));
        NexusGgmlTensorDesc t_wt = make_leaf(NEXUS_GGML_TYPE_F32, 1, K_TOP, M, 1, const_cast<float*>(wts));

        NexusGgmlTensorDesc n0 = make_leaf(NEXUS_GGML_TYPE_F32, I, K_TOP, M, 1, g_buf.data());
        n0.op = NEXUS_GGML_OP_MUL_MAT_ID; n0.src[0] = &t_wg; n0.src[1] = &t_x; n0.src[2] = &t_id;
        NexusGgmlTensorDesc n1 = make_leaf(NEXUS_GGML_TYPE_F32, I, K_TOP, M, 1, u_buf.data());
        n1.op = NEXUS_GGML_OP_MUL_MAT_ID; n1.src[0] = &t_wu; n1.src[1] = &t_x; n1.src[2] = &t_id;
        NexusGgmlTensorDesc n2 = make_leaf(NEXUS_GGML_TYPE_F32, I, K_TOP, M, 1, a_buf.data());
        n2.op = NEXUS_GGML_OP_GLU; n2.src[0] = &n0; n2.src[1] = &n1; set_param_i32(n2, 0u, NEXUS_GGML_GLU_OP_SWIGLU);
        NexusGgmlTensorDesc n3 = make_leaf(NEXUS_GGML_TYPE_F32, H, K_TOP, M, 1, d_buf.data());
        n3.op = NEXUS_GGML_OP_MUL_MAT_ID; n3.src[0] = &t_wd; n3.src[1] = &n2; n3.src[2] = &t_id;
        NexusGgmlTensorDesc n4 = make_leaf(NEXUS_GGML_TYPE_F32, H, K_TOP, M, 1, mw_buf.data());
        n4.op = NEXUS_GGML_OP_MUL; n4.src[0] = &n3; n4.src[1] = &t_wt;
        NexusGgmlTensorDesc n5 = make_leaf(NEXUS_GGML_TYPE_F32, H, M, 1, 1, y_moe.data());
        n5.op = NEXUS_GGML_OP_SUM_ROWS; n5.src[0] = &n4;

        const NexusGgmlTensorDesc* mnodes[] = { &n0, &n1, &n2, &n3, &n4, &n5 };
        NexusGgmlGraphDesc mg{ mnodes, 6u, 0u };
        NexusGgmlPlanStats mst{};
        CHECK_TRUE(ggml_nexus_graph_compute_plan(&mg, nullptr, &mst) == 1, "6-node MoE dt=%d failed", dt);
        CHECK_TRUE(mst.fused_moe_grouped == 1u && mst.total_ops == 1u, "MoE fusion stats dt=%d fused=%u ops=%u", dt, mst.fused_moe_grouped, mst.total_ops);

        // Reference via per-expert calls.
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < K_TOP; ++k) {
                const uint32_t eid = static_cast<uint32_t>(ids[m * K_TOP + k]);
                const float wt = wts[m * K_TOP + k];
                std::vector<float> gv(I), uv(I), hv(I), dv(H);
                CHECK_TRUE(ggml_nexus_try_mul_mat(dt, wg_3d.data() + eid * s_gu, I, H, x_bc.data() + m * H, 1u, gv.data()) == 1, "moe ref g");
                CHECK_TRUE(ggml_nexus_try_mul_mat(dt, wu_3d.data() + eid * s_gu, I, H, x_bc.data() + m * H, 1u, uv.data()) == 1, "moe ref u");
                for (uint32_t d = 0u; d < I; ++d) hv[d] = silu_f32(gv[d]) * uv[d];
                CHECK_TRUE(ggml_nexus_try_mul_mat(dt, wd_3d.data() + eid * s_d, H, I, hv.data(), 1u, dv.data()) == 1, "moe ref d");
                for (uint32_t d = 0u; d < H; ++d) y_ref[m * H + d] += wt * dv[d];
            }
        }
        const double cos_m = cosine_sim(y_moe, y_ref);
        CHECK_TRUE(cos_m > 0.9990, "6-node MoE dt=%d cos=%.6f", dt, cos_m);
    }

    std::printf("[PASS] Test 2: Standalone & 6-node fused MoE MUL_MAT_ID across 8 dtypes (F32, BF16, Q4_0, Q4_0_4X4, Q8_0, Q4_K, Q6_K, IQ4_XS)\n");
    return true;
}

/* ============================================================================
 * Test 3: Certified NEXUS-HEAD Top-K + SPARSE_FFN
 * ============================================================================ */
bool test_3_certified_head_and_sparse_ffn() {
    std::mt19937 rng(77u);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    const uint32_t V = 512u, C = 128u, M = 2u, TOPK = 8u;
    std::vector<float> w_f32(static_cast<size_t>(V) * C);
    std::vector<float> x_f32(static_cast<size_t>(M) * C);
    for (auto& v : w_f32) v = dist(rng);
    for (auto& v : x_f32) v = dist(rng);

    std::vector<uint8_t> w_q4, w_4x4;
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0, w_f32, V, C, w_q4), "pack q4 head");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0_4X4, w_f32, V, C, w_4x4), "pack 4x4 head");

    std::vector<float> logits_ref(static_cast<size_t>(M) * V);
    CHECK_TRUE(ggml_nexus_try_mul_mat(NEXUS_GGML_TYPE_Q4_0, w_q4.data(), V, C, x_f32.data(), M, logits_ref.data()) == 1, "head dense ref");

    NexusGgmlContext* ctx = ggml_nexus_context_create();
    CHECK_TRUE(ctx != nullptr, "context_create");

    // Q4_0 certified head via graph binding
    std::vector<int32_t> out_ids(M * TOPK, -1);
    std::vector<float> out_scores(M * TOPK, 0.0f);
    std::vector<float> dummy_logits(M * V, 0.0f);
    NexusHeadStats hst{};
    NexusGgmlLmHeadBinding hb{};
    hb.weight_key = w_q4.data();
    hb.w_type = NEXUS_GGML_TYPE_Q4_0;
    hb.vocab_size = V;
    hb.cols = C;
    hb.topk = TOPK;
    hb.out_ids = out_ids.data();
    hb.out_scores = out_scores.data();
    hb.out_stats_or_null = &hst;
    CHECK_TRUE(ggml_nexus_bind_lm_head(ctx, &hb) == 0, "bind_lm_head q4");

    NexusGgmlTensorDesc t_w = make_leaf(NEXUS_GGML_TYPE_Q4_0, C, V, 1, 1, w_q4.data());
    NexusGgmlTensorDesc t_x = make_leaf(NEXUS_GGML_TYPE_F32, C, M, 1, 1, x_f32.data());
    NexusGgmlTensorDesc t_y = make_leaf(NEXUS_GGML_TYPE_F32, V, M, 1, 1, dummy_logits.data());
    t_y.op = NEXUS_GGML_OP_MUL_MAT; t_y.src[0] = &t_w; t_y.src[1] = &t_x;
    const NexusGgmlTensorDesc* hnodes[] = { &t_y };
    NexusGgmlGraphDesc hg{ hnodes, 1u, 0u };
    NexusGgmlPlanStats pst{};
    CHECK_TRUE(ggml_nexus_graph_compute_plan(&hg, ctx, &pst) == 1 && pst.certified_lm_head == 1u, "certified_lm_head q4");

    for (uint32_t m = 0u; m < M; ++m) {
        std::vector<uint32_t> order(V);
        for (uint32_t v = 0u; v < V; ++v) order[v] = v;
        std::partial_sort(order.begin(), order.begin() + TOPK, order.end(),
                          [&](uint32_t a, uint32_t b) { return logits_ref[m * V + a] > logits_ref[m * V + b]; });
        for (uint32_t k = 0u; k < TOPK; ++k) {
            CHECK_TRUE(out_ids[m * TOPK + k] == static_cast<int32_t>(order[k]),
                       "head q4 mismatch m=%u k=%u got=%d exp=%u", m, k, out_ids[m * TOPK + k], order[k]);
        }
    }

    // Q4_0_4X4 certified head v2
    ggml_nexus_context_clear(ctx);
    std::fill(out_ids.begin(), out_ids.end(), -1);
    hb.weight_key = w_4x4.data();
    hb.w_type = NEXUS_GGML_TYPE_Q4_0_4X4;
    CHECK_TRUE(ggml_nexus_bind_lm_head(ctx, &hb) == 0, "bind_lm_head 4x4");
    t_w.type = NEXUS_GGML_TYPE_Q4_0_4X4;
    t_w.data = w_4x4.data();
    CHECK_TRUE(ggml_nexus_graph_compute_plan(&hg, ctx, &pst) == 1 && pst.certified_lm_head == 1u, "certified_lm_head 4x4");
    for (uint32_t m = 0u; m < M; ++m) {
        std::vector<uint32_t> order(V);
        for (uint32_t v = 0u; v < V; ++v) order[v] = v;
        std::partial_sort(order.begin(), order.begin() + TOPK, order.end(),
                          [&](uint32_t a, uint32_t b) { return logits_ref[m * V + a] > logits_ref[m * V + b]; });
        for (uint32_t k = 0u; k < TOPK; ++k) {
            CHECK_TRUE(out_ids[m * TOPK + k] == static_cast<int32_t>(order[k]),
                       "head 4x4 mismatch m=%u k=%u", m, k);
        }
    }

    // SPARSE_FFN via binding over a 4-node dense FFN graph.
    ggml_nexus_context_clear(ctx);
    const uint32_t H = 128u, I = 128u;
    std::vector<float> wg_f(I * H), wu_f(I * H), wd_f(H * I), wd_cols_f(I * H), xf(M * H);
    for (auto& v : wg_f) v = dist(rng);
    for (auto& v : wu_f) v = dist(rng);
    for (auto& v : wd_f) v = dist(rng);
    for (auto& v : xf) v = dist(rng);
    for (uint32_t n = 0u; n < I; ++n) {
        for (uint32_t h = 0u; h < H; ++h) {
            wd_cols_f[static_cast<size_t>(n) * H + h] = wd_f[static_cast<size_t>(h) * I + n];
        }
    }
    std::vector<uint8_t> wg_q, wu_q, wd_q, wdc_q;
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0, wg_f, I, H, wg_q), "pack sp wg");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0, wu_f, I, H, wu_q), "pack sp wu");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0, wd_f, H, I, wd_q), "pack sp wd");
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_Q4_0, wd_cols_f, I, H, wdc_q), "pack sp wdc");

    std::vector<float> y_sp_graph(M * H, 0.0f), y_sp_ref(M * H, 0.0f), gtmp(M * I), utmp(M * I), atmp(M * I);
    uint64_t act_g = 0ull, act_r = 0ull;
    NexusGgmlSparseFfnBinding sb{};
    sb.w_gate_key = wg_q.data();
    sb.w_up_key = wu_q.data();
    sb.w_down_key = wd_q.data();
    sb.w_type = NEXUS_GGML_TYPE_Q4_0;
    sb.w_gate_q = wg_q.data();
    sb.w_up_q = wu_q.data();
    sb.w_down_cols_q = wdc_q.data();
    sb.hidden = H;
    sb.inter = I;
    sb.tau_gate = -1.0f;
    sb.tau_out = 0.05f;
    sb.out_active_neurons_or_null = &act_g;
    CHECK_TRUE(ggml_nexus_bind_sparse_ffn(ctx, &sb) == 0, "bind_sparse_ffn");

    NexusGgmlTensorDesc t_wg = make_leaf(NEXUS_GGML_TYPE_Q4_0, H, I, 1, 1, wg_q.data());
    NexusGgmlTensorDesc t_wu = make_leaf(NEXUS_GGML_TYPE_Q4_0, H, I, 1, 1, wu_q.data());
    NexusGgmlTensorDesc t_wd = make_leaf(NEXUS_GGML_TYPE_Q4_0, I, H, 1, 1, wd_q.data());
    NexusGgmlTensorDesc t_xs = make_leaf(NEXUS_GGML_TYPE_F32, H, M, 1, 1, xf.data());
    NexusGgmlTensorDesc t_sg = make_leaf(NEXUS_GGML_TYPE_F32, I, M, 1, 1, gtmp.data());
    t_sg.op = NEXUS_GGML_OP_MUL_MAT; t_sg.src[0] = &t_wg; t_sg.src[1] = &t_xs;
    NexusGgmlTensorDesc t_su = make_leaf(NEXUS_GGML_TYPE_F32, I, M, 1, 1, utmp.data());
    t_su.op = NEXUS_GGML_OP_MUL_MAT; t_su.src[0] = &t_wu; t_su.src[1] = &t_xs;
    NexusGgmlTensorDesc t_sa = make_leaf(NEXUS_GGML_TYPE_F32, I, M, 1, 1, atmp.data());
    t_sa.op = NEXUS_GGML_OP_GLU; t_sa.src[0] = &t_sg; t_sa.src[1] = &t_su; set_param_i32(t_sa, 0u, NEXUS_GGML_GLU_OP_SWIGLU);
    NexusGgmlTensorDesc t_sd = make_leaf(NEXUS_GGML_TYPE_F32, H, M, 1, 1, y_sp_graph.data());
    t_sd.op = NEXUS_GGML_OP_MUL_MAT; t_sd.src[0] = &t_wd; t_sd.src[1] = &t_sa;
    const NexusGgmlTensorDesc* snodes[] = { &t_sg, &t_su, &t_sa, &t_sd };
    NexusGgmlGraphDesc sg{ snodes, 4u, 0u };
    CHECK_TRUE(ggml_nexus_graph_compute_plan(&sg, ctx, &pst) == 1 && pst.sparse_ffn == 1u, "sparse_ffn plan failed");
    CHECK_TRUE(ggml_nexus_try_sparse_ffn_q4_0(wg_q.data(), wu_q.data(), wdc_q.data(), nullptr, H, I, xf.data(), M, -1.0f, 0.05f, y_sp_ref.data(), &act_r) == 1, "sparse_ffn ref");
    CHECK_TRUE(act_g == act_r && max_abs_diff(y_sp_graph, y_sp_ref) < 1e-5f, "sparse_ffn mismatch act=%llu/%llu diff=%g",
               static_cast<unsigned long long>(act_g), static_cast<unsigned long long>(act_r), max_abs_diff(y_sp_graph, y_sp_ref));

    ggml_nexus_context_free(ctx);
    std::printf("[PASS] Test 3: Certified NEXUS-HEAD (Q4_0, Q4_0_4X4, 100%% top-%u recall) + SPARSE_FFN (active=%llu)\n",
                TOPK, static_cast<unsigned long long>(act_g));
    return true;
}

/* ============================================================================
 * Test 4: 1,048,576-Token (16,384 x 64) Paged SSD Disk-KV & Disk-MLA + Tamper
 * ============================================================================ */
struct UniqueDiskFrame {
    std::vector<uint16_t> k_bf16;
    std::vector<uint16_t> v_bf16;
    std::vector<uint16_t> mla_bf16;
    uint64_t file_offset = 0ull;
    uint32_t physical_bytes = 0u;
    uint32_t payload_crc32 = 0u;
};

static bool append_kv29_frame(
    std::vector<uint8_t>& slab,
    uint8_t mode_id,
    uint8_t codec_id,
    uint16_t num_tokens,
    uint32_t num_heads,
    uint32_t dim,
    uint64_t page_id,
    const std::vector<uint16_t>& elems,
    UniqueDiskFrame& out_meta
) {
    std::vector<uint8_t> payload(elems.size() * 2u + 256u);
    uint64_t phys_u64 = 0ull;
    if (codec_id == 11u) {
        if (nexus_zexp_compact_encode_bf16(elems.data(), elems.size(), payload.data(), payload.size(), &phys_u64) <= 0) {
            return false;
        }
        payload.resize(static_cast<size_t>(phys_u64));
    } else {
        phys_u64 = static_cast<uint64_t>(elems.size()) * 2ull;
        payload.resize(static_cast<size_t>(phys_u64));
        std::memcpy(payload.data(), elems.data(), payload.size());
    }
    const uint32_t logical_b = static_cast<uint32_t>(elems.size() * 2u);
    const uint32_t phys_b = static_cast<uint32_t>(payload.size());
    const uint32_t pay_crc = nexus_crc32_ieee_update_fast(0u, payload.data(), payload.size());

    std::vector<uint8_t> hp{'K', 'V', '2', '9', mode_id, codec_id};
    put_u16_le(hp, num_tokens);
    put_u32_le(hp, num_heads);
    put_u32_le(hp, dim);
    put_u32_le(hp, logical_b);
    put_u32_le(hp, phys_b);
    put_u64_le(hp, page_id);
    std::vector<uint8_t> hci = hp;
    put_u32_le(hci, pay_crc);
    const uint32_t hdr_crc = nexus_crc32_ieee_update_fast(0u, hci.data(), hci.size());

    out_meta.file_offset = static_cast<uint64_t>(slab.size());
    out_meta.physical_bytes = phys_b;
    out_meta.payload_crc32 = pay_crc;

    slab.insert(slab.end(), hp.begin(), hp.end());
    put_u32_le(slab, hdr_crc);
    put_u32_le(slab, pay_crc);
    slab.insert(slab.end(), payload.begin(), payload.end());
    return true;
}

static bool write_bytes_file(const std::filesystem::path& p, const std::vector<uint8_t>& buf) {
    std::ofstream os(p, std::ios::binary | std::ios::trunc);
    if (!os) return false;
    os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return os.good();
}

static bool flip_bit_in_file(const std::filesystem::path& p, uint64_t offset) {
    std::fstream fs(p, std::ios::binary | std::ios::in | std::ios::out);
    if (!fs) return false;
    fs.seekg(static_cast<std::streamoff>(offset));
    char b = 0;
    if (!fs.read(&b, 1)) return false;
    b ^= 0x01;
    fs.seekp(static_cast<std::streamoff>(offset));
    fs.write(&b, 1);
    return fs.good();
}

bool test_4_disk_kv_and_mla_1m_tokens() {
    std::mt19937 rng(2026u);
    std::normal_distribution<float> dist(0.0f, 0.2f);

    constexpr uint32_t NP = 16384u;
    constexpr uint32_t PS = 64u;
    constexpr uint64_t TOTAL_TOKS = static_cast<uint64_t>(NP) * PS; /* 1,048,576 */
    constexpr uint32_t U_BASE = 16u;
    constexpr uint32_t NEEDLE_PAGE = 8192u;
    constexpr uint32_t NEEDLE_UID = U_BASE;

    const auto tmp_dir = std::filesystem::temp_directory_path();
    TempFileGuard kv_guard{ tmp_dir / "nexus_v42_1m_disk_kv.nxkv" };
    TempFileGuard mla_guard{ tmp_dir / "nexus_v42_1m_disk_mla.nxkv" };

    /* ---- Part A: Disk-KV (mode_id=1, codec_id=11 ZEXP_COMPACT) ---- */
    {
        constexpr uint32_t QH = 2u, KVH = 1u, HD = 32u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const size_t n_elem = static_cast<size_t>(KVH) * PS * HD;

        std::vector<UniqueDiskFrame> frames(U_BASE + 1u);
        std::vector<uint8_t> slab;
        for (uint32_t u = 0u; u <= U_BASE; ++u) {
            frames[u].k_bf16.resize(n_elem);
            frames[u].v_bf16.resize(n_elem);
            std::vector<uint16_t> kv_cat(n_elem * 2u);
            for (size_t i = 0; i < n_elem; ++i) {
                const float kv = (u == NEEDLE_UID) ? (dist(rng) * 0.5f + 0.6f) : (dist(rng) * 0.2f);
                const float vv = (u == NEEDLE_UID) ? (1.0f) : (dist(rng) * 0.2f);
                const uint16_t kb = f32_to_bf16_rn(kv);
                const uint16_t vb = f32_to_bf16_rn(vv);
                frames[u].k_bf16[i] = kb;
                frames[u].v_bf16[i] = vb;
                kv_cat[i] = kb;
                kv_cat[n_elem + i] = vb;
            }
            CHECK_TRUE(append_kv29_frame(slab, 1u, 11u, PS, KVH, HD, u + 1u, kv_cat, frames[u]), "encode disk_kv frame");
        }
        CHECK_TRUE(write_bytes_file(kv_guard.path, slab), "write disk_kv slab");

        std::vector<NexusDiskPageDesc64> pages(NP);
        std::vector<uint32_t> frame_counts(U_BASE + 1u, 0u);
        for (uint32_t p = 0u; p < NP; ++p) {
            const uint32_t uid = (p == NEEDLE_PAGE) ? NEEDLE_UID : (p % U_BASE);
            if (p + 1u < NP) ++frame_counts[uid]; /* last page handled token-wise for causal */
            pages[p].file_offset = frames[uid].file_offset;
            pages[p].start_tok = static_cast<uint64_t>(p) * PS;
            pages[p].physical_bytes = frames[uid].physical_bytes;
            pages[p].num_tokens = PS;
            pages[p].payload_crc32 = frames[uid].payload_crc32;
            pages[p].mode_id = 1u;
            pages[p].codec_id = 11u;
            pages[p].flags = 1u;
        }
        const uint32_t last_uid = (NP - 1u) % U_BASE;
        CHECK_TRUE(pages[NP - 1u].start_tok + pages[NP - 1u].num_tokens == TOTAL_TOKS, "1M span check");

        NexusDiskSlabHandle* sh = nexus_disk_slab_open(kv_guard.path.string().c_str(), 0);
        CHECK_TRUE(sh != nullptr, "open disk_kv slab");

        NexusGgmlContext* ctx = ggml_nexus_context_create();
        for (uint32_t nq : { 1u, 4u }) {
            std::vector<float> q(static_cast<size_t>(QH) * nq * HD);
            for (auto& v : q) v = dist(rng) * 0.3f + 0.1f;
            std::vector<int64_t> qpos(nq);
            for (uint32_t qt = 0u; qt < nq; ++qt) {
                qpos[qt] = static_cast<int64_t>(TOTAL_TOKS - nq + qt);
            }

            // Compute exact FP64 reference directly from 17 unique frames + counts.
            std::vector<float> ref_hq(q.size(), 0.0f);
            for (uint32_t h = 0u; h < QH; ++h) {
                const uint32_t kvh = h / (QH / KVH);
                for (uint32_t qt = 0u; qt < nq; ++qt) {
                    const float* qv = q.data() + (static_cast<size_t>(h) * nq + qt) * HD;
                    double mx = -1e300;
                    std::vector<std::vector<double>> sc(U_BASE + 1u, std::vector<double>(PS, 0.0));
                    for (uint32_t u = 0u; u <= U_BASE; ++u) {
                        for (uint32_t t = 0u; t < PS; ++t) {
                            double dot = 0.0;
                            const uint16_t* kr = frames[u].k_bf16.data() + (static_cast<size_t>(kvh) * PS + t) * HD;
                            for (uint32_t d = 0u; d < HD; ++d) dot += static_cast<double>(qv[d]) * bf16_to_f32_exact(kr[d]);
                            const double s = dot * scale;
                            sc[u][t] = s;
                            const bool vis_full = (frame_counts[u] > 0u);
                            const bool vis_last = (u == last_uid && static_cast<int64_t>(TOTAL_TOKS - PS + t) <= qpos[qt]);
                            if ((vis_full || vis_last) && s > mx) mx = s;
                        }
                    }
                    double sum_e = 0.0;
                    std::vector<double> acc(HD, 0.0);
                    for (uint32_t u = 0u; u <= U_BASE; ++u) {
                        for (uint32_t t = 0u; t < PS; ++t) {
                            double mult = static_cast<double>(frame_counts[u]);
                            if (u == last_uid && static_cast<int64_t>(TOTAL_TOKS - PS + t) <= qpos[qt]) mult += 1.0;
                            if (mult <= 0.0) continue;
                            const double wt = mult * std::exp(sc[u][t] - mx);
                            sum_e += wt;
                            const uint16_t* vr = frames[u].v_bf16.data() + (static_cast<size_t>(kvh) * PS + t) * HD;
                            for (uint32_t d = 0u; d < HD; ++d) acc[d] += wt * bf16_to_f32_exact(vr[d]);
                        }
                    }
                    float* dst = ref_hq.data() + (static_cast<size_t>(h) * nq + qt) * HD;
                    for (uint32_t d = 0u; d < HD; ++d) dst[d] = static_cast<float>(acc[d] / sum_e);
                }
            }

            for (uint32_t layout : { NEXUS_FA_OUT_LAYOUT_HQ_NQ_D, NEXUS_FA_OUT_LAYOUT_NQ_HQ_D }) {
                std::vector<float> out(q.size(), 0.0f);
                uint64_t bytes_r = 0ull, crc_chk = 0ull, fail_pg = 0ull;
                NexusGgmlDiskKvBinding db{};
                db.slab = sh; db.pages = pages.data(); db.num_pages = NP;
                db.q_positions_or_null = qpos.data();
                db.num_kv_heads = KVH; db.head_dim = HD; db.is_mla = 0u; db.causal = 1;
                db.out_bytes_read_or_null = &bytes_r;
                db.out_crc_checks_or_null = &crc_chk;
                db.out_crc_fail_page_or_null = &fail_pg;
                CHECK_TRUE(ggml_nexus_bind_disk_kv(ctx, &db) == 0, "bind_disk_kv");

                NexusGgmlTensorDesc t_q = make_leaf(NEXUS_GGML_TYPE_F32, HD, nq, QH, 1, q.data());
                NexusGgmlTensorDesc t_fa = make_leaf(NEXUS_GGML_TYPE_F32, HD, nq, QH, 1, out.data());
                t_fa.op = NEXUS_GGML_OP_FLASH_ATTN_EXT; t_fa.src[0] = &t_q;
                set_param_f32(t_fa, 0u, scale);
                set_param_f32(t_fa, 1u, 0.0f);
                set_param_f32(t_fa, 2u, 0.0f);
                set_param_i32(t_fa, 3u, 1);
                set_param_u32(t_fa, 4u, layout);
                const NexusGgmlTensorDesc* nodes[] = { &t_fa };
                NexusGgmlGraphDesc g{ nodes, 1u, 0u };
                NexusGgmlPlanStats st{};
                CHECK_TRUE(ggml_nexus_graph_compute_plan(&g, ctx, &st) == 1 && st.flash_attn_disk_kv == 1u,
                           "disk_kv 1M nq=%u layout=%u failed", nq, layout);
                CHECK_TRUE(bytes_r > 0ull && crc_chk == NP && fail_pg == 0ull,
                           "disk_kv counters bytes=%llu crc=%llu fail=%llu",
                           static_cast<unsigned long long>(bytes_r),
                           static_cast<unsigned long long>(crc_chk),
                           static_cast<unsigned long long>(fail_pg));

                std::vector<float> ref = ref_hq;
                if (layout == NEXUS_FA_OUT_LAYOUT_NQ_HQ_D) {
                    for (uint32_t qt = 0u; qt < nq; ++qt) {
                        for (uint32_t h = 0u; h < QH; ++h) {
                            std::memcpy(ref.data() + (static_cast<size_t>(qt) * QH + h) * HD,
                                        ref_hq.data() + (static_cast<size_t>(h) * nq + qt) * HD,
                                        HD * sizeof(float));
                        }
                    }
                }
                const float err = max_abs_diff(out, ref);
                CHECK_TRUE(err < 2e-3f, "disk_kv 1M nq=%u layout=%u err=%g", nq, layout, err);
            }
        }
        nexus_disk_slab_close(sh);

        // 1-bit tamper detection -> MUST return -2 with fail_pg == NEEDLE_PAGE + 1.
        CHECK_TRUE(flip_bit_in_file(kv_guard.path, frames[NEEDLE_UID].file_offset + 40ull + 12ull), "flip bit disk_kv");
        NexusDiskSlabHandle* sh_bad = nexus_disk_slab_open(kv_guard.path.string().c_str(), 0);
        CHECK_TRUE(sh_bad != nullptr, "reopen tampered disk_kv");
        std::vector<float> q_bad(QH * HD, 0.1f), out_bad(QH * HD, 0.0f);
        uint64_t fail_pg = 0ull;
        const int32_t trc = ggml_nexus_try_flash_attn_disk_kv(
            sh_bad, pages.data(), NP, nullptr, q_bad.data(), nullptr,
            QH, KVH, 1u, HD, scale, 0.0f, 0.0f, 0, NEXUS_FA_OUT_LAYOUT_HQ_NQ_D,
            out_bad.data(), nullptr, nullptr, &fail_pg);
        nexus_disk_slab_close(sh_bad);
        ggml_nexus_context_free(ctx);
        CHECK_TRUE(trc == -2 && fail_pg == static_cast<uint64_t>(NEEDLE_PAGE) + 1ull,
                   "disk_kv tamper expected rc=-2 fail=%u got rc=%d fail=%llu",
                   NEEDLE_PAGE + 1u, trc, static_cast<unsigned long long>(fail_pg));
    }

    /* ---- Part B: Disk-MLA (mode_id=7, codec_id=11 ZEXP_COMPACT) ---- */
    {
        constexpr uint32_t QH = 2u, D_C = 32u, D_ROPE = 8u, D_TOT = D_C + D_ROPE;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D_TOT));
        const size_t n_elem = static_cast<size_t>(PS) * D_TOT;

        std::vector<UniqueDiskFrame> frames(U_BASE + 1u);
        std::vector<uint8_t> slab;
        for (uint32_t u = 0u; u <= U_BASE; ++u) {
            frames[u].mla_bf16.resize(n_elem);
            for (uint32_t t = 0u; t < PS; ++t) {
                for (uint32_t d = 0u; d < D_TOT; ++d) {
                    const float val = (u == NEEDLE_UID) ? (dist(rng) * 0.4f + 0.5f) : (dist(rng) * 0.2f);
                    frames[u].mla_bf16[static_cast<size_t>(t) * D_TOT + d] = f32_to_bf16_rn(val);
                }
            }
            CHECK_TRUE(append_kv29_frame(slab, NEXUS_DISK_MODE_MLA_LATENT_BF16, 11u, PS, 1u, D_TOT, u + 1u, frames[u].mla_bf16, frames[u]),
                       "encode disk_mla frame");
        }
        CHECK_TRUE(write_bytes_file(mla_guard.path, slab), "write disk_mla slab");

        std::vector<NexusDiskPageDesc64> pages(NP);
        std::vector<uint32_t> frame_counts(U_BASE + 1u, 0u);
        for (uint32_t p = 0u; p < NP; ++p) {
            const uint32_t uid = (p == NEEDLE_PAGE) ? NEEDLE_UID : (p % U_BASE);
            if (p + 1u < NP) ++frame_counts[uid];
            pages[p].file_offset = frames[uid].file_offset;
            pages[p].start_tok = static_cast<uint64_t>(p) * PS;
            pages[p].physical_bytes = frames[uid].physical_bytes;
            pages[p].num_tokens = PS;
            pages[p].payload_crc32 = frames[uid].payload_crc32;
            pages[p].mode_id = NEXUS_DISK_MODE_MLA_LATENT_BF16;
            pages[p].codec_id = 11u;
            pages[p].flags = 1u;
        }
        const uint32_t last_uid = (NP - 1u) % U_BASE;

        NexusDiskSlabHandle* sh = nexus_disk_slab_open(mla_guard.path.string().c_str(), 0);
        CHECK_TRUE(sh != nullptr, "open disk_mla slab");
        NexusGgmlContext* ctx = ggml_nexus_context_create();

        for (uint32_t nq : { 1u, 4u }) {
            std::vector<float> q(static_cast<size_t>(QH) * nq * D_TOT);
            for (auto& v : q) v = dist(rng) * 0.3f + 0.1f;
            std::vector<int64_t> qpos(nq);
            for (uint32_t qt = 0u; qt < nq; ++qt) {
                qpos[qt] = static_cast<int64_t>(TOTAL_TOKS - nq + qt);
            }

            std::vector<float> ref_hq(static_cast<size_t>(QH) * nq * D_C, 0.0f);
            for (uint32_t h = 0u; h < QH; ++h) {
                for (uint32_t qt = 0u; qt < nq; ++qt) {
                    const float* qv = q.data() + (static_cast<size_t>(h) * nq + qt) * D_TOT;
                    double mx = -1e300;
                    std::vector<std::vector<double>> sc(U_BASE + 1u, std::vector<double>(PS, 0.0));
                    for (uint32_t u = 0u; u <= U_BASE; ++u) {
                        for (uint32_t t = 0u; t < PS; ++t) {
                            double dot = 0.0;
                            const uint16_t* row = frames[u].mla_bf16.data() + static_cast<size_t>(t) * D_TOT;
                            for (uint32_t d = 0u; d < D_TOT; ++d) dot += static_cast<double>(qv[d]) * bf16_to_f32_exact(row[d]);
                            const double s = dot * scale;
                            sc[u][t] = s;
                            const bool vis_full = (frame_counts[u] > 0u);
                            const bool vis_last = (u == last_uid && static_cast<int64_t>(TOTAL_TOKS - PS + t) <= qpos[qt]);
                            if ((vis_full || vis_last) && s > mx) mx = s;
                        }
                    }
                    double sum_e = 0.0;
                    std::vector<double> acc(D_C, 0.0);
                    for (uint32_t u = 0u; u <= U_BASE; ++u) {
                        for (uint32_t t = 0u; t < PS; ++t) {
                            double mult = static_cast<double>(frame_counts[u]);
                            if (u == last_uid && static_cast<int64_t>(TOTAL_TOKS - PS + t) <= qpos[qt]) mult += 1.0;
                            if (mult <= 0.0) continue;
                            const double wt = mult * std::exp(sc[u][t] - mx);
                            sum_e += wt;
                            const uint16_t* row = frames[u].mla_bf16.data() + static_cast<size_t>(t) * D_TOT;
                            for (uint32_t d = 0u; d < D_C; ++d) acc[d] += wt * bf16_to_f32_exact(row[d]);
                        }
                    }
                    float* dst = ref_hq.data() + (static_cast<size_t>(h) * nq + qt) * D_C;
                    for (uint32_t d = 0u; d < D_C; ++d) dst[d] = static_cast<float>(acc[d] / sum_e);
                }
            }

            for (uint32_t layout : { NEXUS_FA_OUT_LAYOUT_HQ_NQ_D, NEXUS_FA_OUT_LAYOUT_NQ_HQ_D }) {
                std::vector<float> out(static_cast<size_t>(QH) * nq * D_C, 0.0f);
                uint64_t bytes_r = 0ull, crc_chk = 0ull, fail_pg = 0ull;
                NexusGgmlDiskKvBinding db{};
                db.slab = sh; db.pages = pages.data(); db.num_pages = NP;
                db.q_positions_or_null = qpos.data();
                db.head_dim = D_C; db.d_rope = D_ROPE; db.is_mla = 1u; db.causal = 1;
                db.out_bytes_read_or_null = &bytes_r;
                db.out_crc_checks_or_null = &crc_chk;
                db.out_crc_fail_page_or_null = &fail_pg;
                CHECK_TRUE(ggml_nexus_bind_disk_mla(ctx, &db) == 0, "bind_disk_mla");

                NexusGgmlTensorDesc t_q = make_leaf(NEXUS_GGML_TYPE_F32, D_TOT, nq, QH, 1, q.data());
                NexusGgmlTensorDesc t_fa = make_leaf(NEXUS_GGML_TYPE_F32, D_C, nq, QH, 1, out.data());
                t_fa.op = NEXUS_GGML_OP_FLASH_ATTN_EXT; t_fa.src[0] = &t_q;
                t_fa.flags = NEXUS_GGML_TENSOR_FLAG_MLA;
                set_param_f32(t_fa, 0u, scale);
                set_param_f32(t_fa, 1u, 0.0f);
                set_param_f32(t_fa, 2u, 0.0f);
                set_param_i32(t_fa, 3u, 1);
                set_param_u32(t_fa, 4u, layout);
                const NexusGgmlTensorDesc* nodes[] = { &t_fa };
                NexusGgmlGraphDesc g{ nodes, 1u, 0u };
                NexusGgmlPlanStats st{};
                CHECK_TRUE(ggml_nexus_graph_compute_plan(&g, ctx, &st) == 1 && st.flash_attn_disk_mla == 1u,
                           "disk_mla 1M nq=%u layout=%u failed", nq, layout);
                CHECK_TRUE(bytes_r > 0ull && crc_chk == NP && fail_pg == 0ull, "disk_mla counters");

                std::vector<float> ref = ref_hq;
                if (layout == NEXUS_FA_OUT_LAYOUT_NQ_HQ_D) {
                    for (uint32_t qt = 0u; qt < nq; ++qt) {
                        for (uint32_t h = 0u; h < QH; ++h) {
                            std::memcpy(ref.data() + (static_cast<size_t>(qt) * QH + h) * D_C,
                                        ref_hq.data() + (static_cast<size_t>(h) * nq + qt) * D_C,
                                        D_C * sizeof(float));
                        }
                    }
                }
                const float err = max_abs_diff(out, ref);
                CHECK_TRUE(err < 2e-3f, "disk_mla 1M nq=%u layout=%u err=%g", nq, layout, err);
            }
        }
        nexus_disk_slab_close(sh);

        CHECK_TRUE(flip_bit_in_file(mla_guard.path, frames[NEEDLE_UID].file_offset + 40ull + 12ull), "flip bit disk_mla");
        NexusDiskSlabHandle* sh_bad = nexus_disk_slab_open(mla_guard.path.string().c_str(), 0);
        CHECK_TRUE(sh_bad != nullptr, "reopen tampered disk_mla");
        std::vector<float> q_bad(QH * D_TOT, 0.1f), out_bad(QH * D_C, 0.0f);
        uint64_t fail_pg = 0ull;
        const int32_t trc = ggml_nexus_try_flash_attn_disk_mla(
            sh_bad, pages.data(), NP, nullptr, q_bad.data(), nullptr,
            QH, 1u, D_C, D_ROPE, scale, 0.0f, 0.0f, 0, NEXUS_FA_OUT_LAYOUT_HQ_NQ_D,
            out_bad.data(), nullptr, nullptr, &fail_pg);
        nexus_disk_slab_close(sh_bad);
        ggml_nexus_context_free(ctx);
        CHECK_TRUE(trc == -2 && fail_pg == static_cast<uint64_t>(NEEDLE_PAGE) + 1ull,
                   "disk_mla tamper expected rc=-2 fail=%u got rc=%d fail=%llu",
                   NEEDLE_PAGE + 1u, trc, static_cast<unsigned long long>(fail_pg));
    }

    std::printf("[PASS] Test 4: 1,048,576-token (16,384x64) KV29 SSD Disk-KV & Disk-MLA (N_q=1,4, layouts=0,1, CRC32 + 1-bit tamper=-2)\n");
    return true;
}

/* ============================================================================
 * Test 5: Clean Fallback Contract & Spec Break-Even Inequality Fix
 * ============================================================================ */
bool test_5_fallback_contract() {
    std::vector<float> x(256u, 0.1f), w(4096u, 0.1f), y(256u, 0.0f);

    // Unsupported type 999
    CHECK_TRUE(ggml_nexus_supports_type(999) == 0, "supports_type(999) != 0");
    CHECK_TRUE(ggml_nexus_try_mul_mat(999, w.data(), 4u, 32u, x.data(), 1u, y.data()) == 0, "mul_mat(999) != 0");

    // Unaligned K
    CHECK_TRUE(ggml_nexus_try_mul_mat(NEXUS_GGML_TYPE_Q4_0, w.data(), 4u, 48u, x.data(), 1u, y.data()) == 0, "Q4_0 K=48 != 0");
    const int32_t k256_types[] = {
        NEXUS_GGML_TYPE_Q4_K, NEXUS_GGML_TYPE_Q6_K, NEXUS_GGML_TYPE_IQ4_XS,
        NEXUS_GGML_TYPE_IQ3_S, NEXUS_GGML_TYPE_IQ2_XS, NEXUS_GGML_TYPE_IQ2_XXS, NEXUS_GGML_TYPE_IQ1_S
    };
    for (int32_t dt : k256_types) {
        CHECK_TRUE(ggml_nexus_try_mul_mat(dt, w.data(), 4u, 128u, x.data(), 1u, y.data()) == 0, "dt=%d K=128 != 0", dt);
    }

    // Plan build rejects unaligned op so supports_op/plan_build never triggers mid-exec failure.
    NexusGgmlTensorDesc t_w = make_leaf(NEXUS_GGML_TYPE_Q4_0, 48, 4, 1, 1, w.data());
    NexusGgmlTensorDesc t_x = make_leaf(NEXUS_GGML_TYPE_F32, 48, 1, 1, 1, x.data());
    NexusGgmlTensorDesc t_y = make_leaf(NEXUS_GGML_TYPE_F32, 4, 1, 1, 1, y.data());
    t_y.op = NEXUS_GGML_OP_MUL_MAT; t_y.src[0] = &t_w; t_y.src[1] = &t_x;
    CHECK_TRUE(ggml_nexus_supports_op_desc(&t_y, nullptr) == 0, "supports_op_desc unaligned != 0");
    const NexusGgmlTensorDesc* nodes[] = { &t_y };
    NexusGgmlGraphDesc g{ nodes, 1u, 0u };
    CHECK_TRUE(ggml_nexus_plan_build(&g, nullptr, nullptr) == nullptr, "plan_build unaligned != nullptr");

    // Non-zero max_bias / logit_softcap must return 0 cleanly on all 3 FA bridges.
    const auto* fake_slab = reinterpret_cast<const NexusDiskSlabHandle*>(0x1);
    const NexusDiskPageDesc64 fake_pg{};
    CHECK_TRUE(ggml_nexus_try_flash_attn_disk_kv(fake_slab, &fake_pg, 1u, nullptr, x.data(), nullptr, 1u, 1u, 1u, 32u, 0.1f, 0.5f, 0.0f, 0, 0u, y.data(), nullptr, nullptr, nullptr) == 0, "disk_kv max_bias != 0");
    CHECK_TRUE(ggml_nexus_try_flash_attn_disk_kv(fake_slab, &fake_pg, 1u, nullptr, x.data(), nullptr, 1u, 1u, 1u, 32u, 0.1f, 0.0f, 30.0f, 0, 0u, y.data(), nullptr, nullptr, nullptr) == 0, "disk_kv softcap != 0");
    CHECK_TRUE(ggml_nexus_try_flash_attn_disk_mla(fake_slab, &fake_pg, 1u, nullptr, x.data(), nullptr, 1u, 1u, 32u, 8u, 0.1f, 1.0f, 0.0f, 0, 0u, y.data(), nullptr, nullptr, nullptr) == 0, "disk_mla max_bias != 0");
    CHECK_TRUE(ggml_nexus_try_flash_attn_disk_mla(fake_slab, &fake_pg, 1u, nullptr, x.data(), nullptr, 1u, 1u, 32u, 8u, 0.1f, 0.0f, 30.0f, 0, 0u, y.data(), nullptr, nullptr, nullptr) == 0, "disk_mla softcap != 0");
    CHECK_TRUE(ggml_nexus_try_flash_attn_paged(x.data(), w.data(), nullptr, w.data(), nullptr, NEXUS_KV_F32, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1u, 1u, 1u, 1u, 1u, 8u, 32u, 0.1f, 0.5f, 0.0f, 0.0f, nullptr, 0, 0u, y.data(), nullptr) == 0, "paged max_bias != 0");
    CHECK_TRUE(ggml_nexus_try_flash_attn_paged(x.data(), w.data(), nullptr, w.data(), nullptr, NEXUS_KV_F32, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1u, 1u, 1u, 1u, 1u, 8u, 32u, 0.1f, 0.0f, 30.0f, 0.0f, nullptr, 0, 0u, y.data(), nullptr) == 0, "paged softcap != 0");

    // Spec break-even inequality check (1.00x speedup MUST bypass when min_net_speedup=1.04).
    NexusSpecGateConfig cfg{ 0u, 0ull, 4u, 1.04f };
    CHECK_TRUE(nexus_spec_recommend_draft_len(&cfg, 10.0f, 20.0f, 2.0f) == 0, "1.00x speedup must bypass draft_len");
    CHECK_TRUE(nexus_spec_recommend_regime_v2(&cfg, 10.0f, 20.0f, 2.0f, 0) == NEXUS_SPEC_REGIME_BYPASS, "1.00x speedup must bypass regime_v2");
    CHECK_TRUE(nexus_spec_recommend_draft_len(&cfg, 10.0f, 18.0f, 2.0f) == 4, "1.11x speedup must accept draft_len");
    CHECK_TRUE(nexus_spec_recommend_regime_v2(&cfg, 10.0f, 18.0f, 2.0f, 0) == NEXUS_SPEC_REGIME_FULL_TREE, "1.11x speedup must accept FULL_TREE");

    std::printf("[PASS] Test 5: Clean fallback contract (type 999, unaligned K, max_bias/softcap, spec break-even)\n");
    return true;
}

/* ============================================================================
 * Test 6: NEXUS v45.0 HYPERNOVA NXQ4_H / NXQ2_H Dense + CSR Outliers + Fallback
 * ============================================================================ */
bool test_6_nxq_h_dense_and_outliers() {
    std::mt19937 rng(4501u);
    std::normal_distribution<float> dist(0.0f, 0.15f);

    const uint32_t N = 64u, K = 256u, M = 5u;
    std::vector<float> w_f32(static_cast<size_t>(N) * K);
    std::vector<float> x_f32(static_cast<size_t>(M) * K);
    for (auto& v : w_f32) v = dist(rng);
    for (auto& v : x_f32) v = dist(rng);

    // Inject heavy-tailed 50x outliers (~0.5% of entries).
    const size_t total = w_f32.size();
    const size_t step = 200u;
    for (size_t i = 17u; i < total; i += step) {
        w_f32[i] = ((i / step) & 1u) ? 7.5f : -7.5f;
    }

    std::vector<float> y_orig(static_cast<size_t>(M) * N, 0.0f);
    ref_matmul_f32(w_f32.data(), N, K, x_f32.data(), M, y_orig.data());

    std::vector<float> x_rot(x_f32.size(), 0.0f);
    CHECK_TRUE(nexus_fwht32_f32(x_f32.data(), M * (K / 32u), x_rot.data()) == NEXUS_NXQ_OK, "fwht32 x");

    struct NxqCase { int32_t dt; const char* name; uint32_t block_bytes; double min_dense_cos; double min_csr_cos; };
    const NxqCase cases[] = {
        { NEXUS_GGML_TYPE_NXQ4_H, "NXQ4_H", 18u, 0.9900, 0.9990 },
        { NEXUS_GGML_TYPE_NXQ2_H, "NXQ2_H", 10u, 0.9200, 0.9900 },
    };

    for (const auto& c : cases) {
        CHECK_TRUE(ggml_nexus_supports_type(c.dt) == 1, "supports_type(%s) != 1", c.name);
        CHECK_TRUE(nexus_quant_row_bytes(c.dt, K) == static_cast<uint64_t>(K / 32u) * c.block_bytes,
                   "row_bytes(%s)", c.name);

        // Dense pack/dequant/mul_mat/graph check.
        std::vector<uint8_t> w_q;
        std::vector<float> w_dq;
        CHECK_TRUE(pack_weight(c.dt, w_f32, N, K, w_q), "pack_weight(%s)", c.name);
        CHECK_TRUE(dequant_weight(c.dt, w_q, N, K, w_dq), "dequant_weight(%s)", c.name);

        std::vector<float> y_dq_ref(y_orig.size(), 0.0f), y_mm(y_orig.size(), 0.0f), y_graph(y_orig.size(), 0.0f);
        ref_matmul_f32(w_dq.data(), N, K, x_f32.data(), M, y_dq_ref.data());
        CHECK_TRUE(ggml_nexus_try_mul_mat(c.dt, w_q.data(), N, K, x_f32.data(), M, y_mm.data()) == 1,
                   "try_mul_mat(%s)", c.name);
        CHECK_TRUE(cosine_sim(y_mm, y_dq_ref) >= c.min_dense_cos,
                   "dense cos(%s)=%.6f < %.4f", c.name, cosine_sim(y_mm, y_dq_ref), c.min_dense_cos);

        NexusGgmlTensorDesc t_w = make_leaf(c.dt, K, N, 1, 1, w_q.data());
        NexusGgmlTensorDesc t_x = make_leaf(NEXUS_GGML_TYPE_F32, K, M, 1, 1, x_f32.data());
        NexusGgmlTensorDesc t_y = make_leaf(NEXUS_GGML_TYPE_F32, N, M, 1, 1, y_graph.data());
        t_y.op = NEXUS_GGML_OP_MUL_MAT; t_y.src[0] = &t_w; t_y.src[1] = &t_x;
        const NexusGgmlTensorDesc* nodes[] = { &t_y };
        NexusGgmlGraphDesc g{ nodes, 1u, 0u };
        NexusGgmlPlanStats st{};
        CHECK_TRUE(ggml_nexus_graph_compute_plan(&g, nullptr, &st) == 1 && st.mul_mat_ops == 1u,
                   "plan(%s)", c.name);
        CHECK_TRUE(max_abs_diff(y_graph, y_mm) < 1e-5f, "plan(%s) != direct", c.name);

        // CSR outlier extraction (F32 & F16) + rotated/unrotated epilogue check.
        const uint32_t max_nnz = static_cast<uint32_t>((total + 199u) / 200u);
        for (uint32_t vt : { NEXUS_NXQ_OUTLIER_VAL_F32, NEXUS_NXQ_OUTLIER_VAL_F16 }) {
            std::vector<uint32_t> row_ptr(N + 1u, 0u), col_idx(max_nnz, 0u);
            std::vector<float> val_f32(max_nnz, 0.0f), bulk(w_f32.size(), 0.0f);
            std::vector<uint16_t> val_f16(max_nnz, 0u);
            uint32_t nnz = 0u;
            void* val_ptr = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? static_cast<void*>(val_f32.data()) : static_cast<void*>(val_f16.data());
            CHECK_TRUE(nexus_nxq_extract_outliers_csr_f32(
                w_f32.data(), N, K, 4.0f, vt, max_nnz,
                row_ptr.data(), col_idx.data(), val_ptr, &nnz, bulk.data()) == NEXUS_NXQ_OK,
                "extract csr %s vt=%u", c.name, vt);
            CHECK_TRUE(nnz > 0u, "extract csr nnz==0");

            std::vector<uint8_t> bulk_q;
            CHECK_TRUE(pack_weight(c.dt, bulk, N, K, bulk_q), "pack bulk %s", c.name);

            NexusSparseOutliers csr{};
            csr.rows = N; csr.cols = K; csr.nnz = nnz; csr.val_type = vt;
            csr.row_ptr = row_ptr.data(); csr.col_idx = col_idx.data();
            csr.val_f32 = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? val_f32.data() : nullptr;
            csr.val_f16 = (vt == NEXUS_NXQ_OUTLIER_VAL_F16) ? val_f16.data() : nullptr;

            std::vector<float> y_unrot(y_orig.size(), 0.0f), y_rot_auto(y_orig.size(), 0.0f);
            CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(c.dt, bulk_q.data(), N, K, x_f32.data(), M, 0, &csr, nullptr, y_unrot.data()) == 1,
                       "try_mul_mat_nxq unrot %s vt=%u", c.name, vt);
            CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(c.dt, bulk_q.data(), N, K, x_rot.data(), M, 1, &csr, nullptr, y_rot_auto.data()) == 1,
                       "try_mul_mat_nxq rot_auto %s vt=%u", c.name, vt);
            const double cos_u = cosine_sim(y_unrot, y_orig);
            const double cos_r = cosine_sim(y_rot_auto, y_orig);
            CHECK_TRUE(cos_u >= c.min_csr_cos, "%s vt=%u unrot cos=%.6f < %.4f", c.name, vt, cos_u, c.min_csr_cos);
            CHECK_TRUE(cos_r >= c.min_csr_cos, "%s vt=%u rot_auto cos=%.6f < %.4f", c.name, vt, cos_r, c.min_csr_cos);
            CHECK_TRUE(cosine_sim(y_unrot, y_rot_auto) > 0.9999, "%s vt=%u unrot != rot_auto", c.name, vt);
        }

        // Unaligned K=48 fallback must return 0.
        CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(c.dt, w_q.data(), 4u, 48u, x_f32.data(), 1u, 0, nullptr, nullptr, y_mm.data()) == 0,
                   "try_mul_mat_nxq(%s) K=48 != 0", c.name);
        CHECK_TRUE(ggml_nexus_try_mul_mat(c.dt, w_q.data(), 4u, 48u, x_f32.data(), 1u, y_mm.data()) == 0,
                   "try_mul_mat(%s) K=48 != 0", c.name);
        NexusGgmlTensorDesc t_wu = make_leaf(c.dt, 48, 4, 1, 1, w_q.data());
        NexusGgmlTensorDesc t_xu = make_leaf(NEXUS_GGML_TYPE_F32, 48, 1, 1, 1, x_f32.data());
        NexusGgmlTensorDesc t_yu = make_leaf(NEXUS_GGML_TYPE_F32, 4, 1, 1, 1, y_mm.data());
        t_yu.op = NEXUS_GGML_OP_MUL_MAT; t_yu.src[0] = &t_wu; t_yu.src[1] = &t_xu;
        CHECK_TRUE(ggml_nexus_supports_op_desc(&t_yu, nullptr) == 0, "supports_op_desc(%s) K=48 != 0", c.name);
    }

    // Wrong type passed to try_mul_mat_nxq must return 0 cleanly.
    CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(NEXUS_GGML_TYPE_Q4_0, x_f32.data(), 4u, 32u, x_f32.data(), 1u, 0, nullptr, nullptr, y_orig.data()) == 0,
               "try_mul_mat_nxq(Q4_0) != 0");

    std::printf("[PASS] Test 6: NXQ4_H / NXQ2_H dense + CSR outliers (F32/F16, x_is_rotated=0/1) + unaligned K fallback\n");
    return true;
}

/* ============================================================================
 * Test 7: NEXUS v46.0 TRANSCENDENCE NXQ2_E8 Dense + CSR Outliers + Fallback
 * ============================================================================ */
bool test_7_nxq2_e8_dense_and_outliers() {
    std::mt19937 rng(4601u);
    std::normal_distribution<float> dist(0.0f, 0.15f);

    const uint32_t N = 64u, K = 256u, M = 5u;
    std::vector<float> w_f32(static_cast<size_t>(N) * K);
    std::vector<float> x_f32(static_cast<size_t>(M) * K);
    for (auto& v : w_f32) v = dist(rng);
    for (auto& v : x_f32) v = dist(rng);

    const size_t total = w_f32.size();
    const size_t step = 200u;
    for (size_t i = 13u; i < total; i += step) {
        w_f32[i] = ((i / step) & 1u) ? 7.5f : -7.5f;
    }

    std::vector<float> y_orig(static_cast<size_t>(M) * N, 0.0f);
    ref_matmul_f32(w_f32.data(), N, K, x_f32.data(), M, y_orig.data());

    std::vector<float> x_rot(x_f32.size(), 0.0f);
    CHECK_TRUE(nexus_fwht32_f32(x_f32.data(), M * (K / 32u), x_rot.data()) == NEXUS_NXQ_OK, "fwht32 x");

    CHECK_TRUE(ggml_nexus_supports_type(NEXUS_GGML_TYPE_NXQ2_E8) == 1, "supports_type(NXQ2_E8) != 1");
    CHECK_TRUE(nexus_quant_row_bytes(NEXUS_GGML_TYPE_NXQ2_E8, K) == static_cast<uint64_t>(K / 32u) * 10ull,
               "row_bytes(NXQ2_E8)");

    std::vector<uint8_t> w_q;
    std::vector<float> w_dq;
    CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_NXQ2_E8, w_f32, N, K, w_q), "pack_weight(NXQ2_E8)");
    CHECK_TRUE(dequant_weight(NEXUS_GGML_TYPE_NXQ2_E8, w_q, N, K, w_dq), "dequant_weight(NXQ2_E8)");

    std::vector<float> y_dq_ref(y_orig.size(), 0.0f), y_mm(y_orig.size(), 0.0f), y_graph(y_orig.size(), 0.0f);
    ref_matmul_f32(w_dq.data(), N, K, x_f32.data(), M, y_dq_ref.data());
    CHECK_TRUE(ggml_nexus_try_mul_mat(NEXUS_GGML_TYPE_NXQ2_E8, w_q.data(), N, K, x_f32.data(), M, y_mm.data()) == 1,
               "try_mul_mat(NXQ2_E8)");
    const double dense_cos = cosine_sim(y_mm, y_dq_ref);
    CHECK_TRUE(dense_cos >= 0.9900, "dense cos(NXQ2_E8)=%.6f < 0.9900", dense_cos);

    NexusGgmlTensorDesc t_w = make_leaf(NEXUS_GGML_TYPE_NXQ2_E8, K, N, 1, 1, w_q.data());
    NexusGgmlTensorDesc t_x = make_leaf(NEXUS_GGML_TYPE_F32, K, M, 1, 1, x_f32.data());
    NexusGgmlTensorDesc t_y = make_leaf(NEXUS_GGML_TYPE_F32, N, M, 1, 1, y_graph.data());
    t_y.op = NEXUS_GGML_OP_MUL_MAT; t_y.src[0] = &t_w; t_y.src[1] = &t_x;
    const NexusGgmlTensorDesc* nodes[] = { &t_y };
    NexusGgmlGraphDesc g{ nodes, 1u, 0u };
    NexusGgmlPlanStats st{};
    CHECK_TRUE(ggml_nexus_graph_compute_plan(&g, nullptr, &st) == 1 && st.mul_mat_ops == 1u,
               "plan(NXQ2_E8)");
    CHECK_TRUE(max_abs_diff(y_graph, y_mm) < 1e-5f, "plan(NXQ2_E8) != direct");

    const uint32_t max_nnz = static_cast<uint32_t>((total + 199u) / 200u);
    for (uint32_t vt : { NEXUS_NXQ_OUTLIER_VAL_F32, NEXUS_NXQ_OUTLIER_VAL_F16 }) {
        std::vector<uint32_t> row_ptr(N + 1u, 0u), col_idx(max_nnz, 0u);
        std::vector<float> val_f32(max_nnz, 0.0f), bulk(w_f32.size(), 0.0f);
        std::vector<uint16_t> val_f16(max_nnz, 0u);
        uint32_t nnz = 0u;
        void* val_ptr = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? static_cast<void*>(val_f32.data()) : static_cast<void*>(val_f16.data());
        CHECK_TRUE(nexus_nxq_extract_outliers_csr_f32(
            w_f32.data(), N, K, 4.0f, vt, max_nnz,
            row_ptr.data(), col_idx.data(), val_ptr, &nnz, bulk.data()) == NEXUS_NXQ_OK,
            "extract csr NXQ2_E8 vt=%u", vt);
        CHECK_TRUE(nnz > 0u, "extract csr nnz==0");

        std::vector<uint8_t> bulk_q;
        CHECK_TRUE(pack_weight(NEXUS_GGML_TYPE_NXQ2_E8, bulk, N, K, bulk_q), "pack bulk NXQ2_E8");

        NexusSparseOutliers csr{};
        csr.rows = N; csr.cols = K; csr.nnz = nnz; csr.val_type = vt;
        csr.row_ptr = row_ptr.data(); csr.col_idx = col_idx.data();
        csr.val_f32 = (vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? val_f32.data() : nullptr;
        csr.val_f16 = (vt == NEXUS_NXQ_OUTLIER_VAL_F16) ? val_f16.data() : nullptr;

        std::vector<float> y_unrot(y_orig.size(), 0.0f), y_rot(y_orig.size(), 0.0f);
        CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(NEXUS_GGML_TYPE_NXQ2_E8, bulk_q.data(), N, K, x_f32.data(), M, 0, &csr, nullptr, y_unrot.data()) == 1,
                   "try_mul_mat_nxq NXQ2_E8 unrot vt=%u", vt);
        CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(NEXUS_GGML_TYPE_NXQ2_E8, bulk_q.data(), N, K, x_rot.data(), M, 1, &csr, x_f32.data(), y_rot.data()) == 1,
                   "try_mul_mat_nxq NXQ2_E8 rot vt=%u", vt);
        CHECK_TRUE(cosine_sim(y_unrot, y_orig) >= 0.9900, "NXQ2_E8 vt=%u unrot cos=%.6f", vt, cosine_sim(y_unrot, y_orig));
        CHECK_TRUE(cosine_sim(y_rot, y_orig) >= 0.9900, "NXQ2_E8 vt=%u rot cos=%.6f", vt, cosine_sim(y_rot, y_orig));
        CHECK_TRUE(cosine_sim(y_unrot, y_rot) > 0.9999, "NXQ2_E8 vt=%u unrot != rot", vt);
    }

    CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(NEXUS_GGML_TYPE_NXQ2_E8, w_q.data(), 4u, 48u, x_f32.data(), 1u, 0, nullptr, nullptr, y_mm.data()) == 0,
               "try_mul_mat_nxq(NXQ2_E8) K=48 != 0");
    CHECK_TRUE(ggml_nexus_try_mul_mat(NEXUS_GGML_TYPE_NXQ2_E8, w_q.data(), 4u, 48u, x_f32.data(), 1u, y_mm.data()) == 0,
               "try_mul_mat(NXQ2_E8) K=48 != 0");

    std::printf("[PASS] Test 7: NXQ2_E8 dense (cos=%.6f) + CSR outliers (F32/F16, x_is_rotated=0/1) + unaligned K fallback\n", dense_cos);
    return true;
}

/* ============================================================================
 * Test 8: NEXUS v47.0 APOTHEOSIS Fused NXQ4_H / NXQ2_E8 GateUp+SwiGLU + Sparsity
 * ============================================================================ */
bool test_8_fused_nxq_ffn_swiglu() {
    std::mt19937 rng(4708u);
    std::normal_distribution<float> dist(0.0f, 0.2f);

    const uint32_t I = 96u, H = 256u;
    std::vector<float> wg_f(static_cast<size_t>(I) * H);
    std::vector<float> wu_f(static_cast<size_t>(I) * H);
    for (auto& v : wg_f) v = dist(rng);
    for (auto& v : wu_f) v = dist(rng);

    // Inject heavy outliers into gate & up; force row 5 near-zero bulk + big CSR outlier
    // so the test proves CSR outlier contribution is added BEFORE checking gate_threshold.
    for (uint32_t c = 0u; c < H; ++c) {
        wg_f[static_cast<size_t>(5u) * H + c] *= 0.01f;
    }
    wg_f[static_cast<size_t>(5u) * H + 7u] = 4.0f;
    for (size_t i = 23u; i < wg_f.size(); i += 257u) {
        wg_f[i] = ((i / 257u) & 1u) ? 5.0f : -5.0f;
        wu_f[i] = ((i / 257u) & 1u) ? -4.5f : 4.5f;
    }

    struct Case { int32_t dt; const char* name; uint32_t vt; };
    const Case cases[] = {
        { NEXUS_GGML_TYPE_NXQ4_H,  "NXQ4_H",  NEXUS_NXQ_OUTLIER_VAL_F32 },
        { NEXUS_GGML_TYPE_NXQ2_E8, "NXQ2_E8", NEXUS_NXQ_OUTLIER_VAL_F16 },
    };

    float worst_err = 0.0f;
    uint32_t sample_active = 0u;
    for (const auto& c : cases) {
        const uint32_t max_nnz = 256u;
        std::vector<uint32_t> g_rp(I + 1u, 0u), g_ci(max_nnz, 0u), u_rp(I + 1u, 0u), u_ci(max_nnz, 0u);
        std::vector<float> g_vf32(max_nnz, 0.0f), u_vf32(max_nnz, 0.0f), g_bulk(wg_f.size()), u_bulk(wu_f.size());
        std::vector<uint16_t> g_vf16(max_nnz, 0u), u_vf16(max_nnz, 0u);
        uint32_t g_nnz = 0u, u_nnz = 0u;
        void* gv = (c.vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? static_cast<void*>(g_vf32.data()) : static_cast<void*>(g_vf16.data());
        void* uv = (c.vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? static_cast<void*>(u_vf32.data()) : static_cast<void*>(u_vf16.data());
        CHECK_TRUE(nexus_nxq_extract_outliers_csr_f32(
            wg_f.data(), I, H, 3.5f, c.vt, max_nnz, g_rp.data(), g_ci.data(), gv, &g_nnz, g_bulk.data()) == NEXUS_NXQ_OK,
            "extract gate csr %s", c.name);
        CHECK_TRUE(nexus_nxq_extract_outliers_csr_f32(
            wu_f.data(), I, H, 3.5f, c.vt, max_nnz, u_rp.data(), u_ci.data(), uv, &u_nnz, u_bulk.data()) == NEXUS_NXQ_OK,
            "extract up csr %s", c.name);
        CHECK_TRUE(g_nnz > 0u && u_nnz > 0u, "empty csr %s", c.name);

        NexusSparseOutliers g_csr{ I, H, g_nnz, c.vt, g_rp.data(), g_ci.data(),
            (c.vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? g_vf32.data() : nullptr,
            (c.vt == NEXUS_NXQ_OUTLIER_VAL_F16) ? g_vf16.data() : nullptr };
        NexusSparseOutliers u_csr{ I, H, u_nnz, c.vt, u_rp.data(), u_ci.data(),
            (c.vt == NEXUS_NXQ_OUTLIER_VAL_F32) ? u_vf32.data() : nullptr,
            (c.vt == NEXUS_NXQ_OUTLIER_VAL_F16) ? u_vf16.data() : nullptr };

        std::vector<uint8_t> wg_q, wu_q;
        CHECK_TRUE(pack_weight(c.dt, g_bulk, I, H, wg_q), "pack wg %s", c.name);
        CHECK_TRUE(pack_weight(c.dt, u_bulk, I, H, wu_q), "pack wu %s", c.name);

        for (uint32_t M : { 1u, 4u }) {
            std::vector<float> x(static_cast<size_t>(M) * H);
            for (auto& v : x) v = dist(rng) * 1.5f;
            for (uint32_t m = 0u; m < M; ++m) x[static_cast<size_t>(m) * H + 7u] = 0.8f;

            std::vector<float> g_ref(static_cast<size_t>(M) * I, 0.0f);
            std::vector<float> u_ref(static_cast<size_t>(M) * I, 0.0f);
            CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(c.dt, wg_q.data(), I, H, x.data(), M, 0, &g_csr, x.data(), g_ref.data()) == 1, "ref gate");
            CHECK_TRUE(ggml_nexus_try_mul_mat_nxq(c.dt, wu_q.data(), I, H, x.data(), M, 0, &u_csr, x.data(), u_ref.data()) == 1, "ref up");

            for (float thr : { 0.0f, 0.35f }) {
                std::vector<float> out_ref(static_cast<size_t>(M) * I, 0.0f);
                std::vector<float> out_got(static_cast<size_t>(M) * I, -999.0f);
                uint32_t ref_active = 0u, got_active = 0u;
                for (size_t i = 0; i < out_ref.size(); ++i) {
                    if (thr > 0.0f && std::fabs(g_ref[i]) < thr) {
                        out_ref[i] = 0.0f;
                    } else {
                        out_ref[i] = silu_f32(g_ref[i]) * u_ref[i];
                        ++ref_active;
                    }
                }
                const int32_t rc = ggml_nexus_try_ffn_swiglu_nxq_f32(
                    wg_q.data(), wu_q.data(), I, H, c.dt,
                    x.data(), M, thr, &g_csr, &u_csr, out_got.data(), &got_active);
                CHECK_TRUE(rc == 1, "try_ffn_swiglu_nxq(%s, M=%u, thr=%g) rc=%d", c.name, M, thr, rc);
                CHECK_TRUE(got_active == ref_active, "active mismatch %s M=%u thr=%g got=%u exp=%u",
                           c.name, M, thr, got_active, ref_active);
                if (thr > 0.0f) {
                    CHECK_TRUE(got_active > 0u && got_active < M * I, "expected partial sparsity");
                    sample_active = got_active;
                    for (size_t i = 0; i < out_ref.size(); ++i) {
                        if (std::fabs(g_ref[i]) < thr) {
                            CHECK_TRUE(out_got[i] == 0.0f, "skipped entry not zero at %zu", i);
                        }
                    }
                }
                const float err = max_abs_diff(out_got, out_ref);
                worst_err = (std::max)(worst_err, err);
                CHECK_TRUE(err < 1e-4f, "parity fail %s M=%u thr=%g err=%g", c.name, M, thr, err);
            }
        }
    }

    // Fallback & error checks.
    std::vector<uint8_t> dummy_w(1024u, 0u);
    std::vector<float> dummy_x(256u, 0.0f), dummy_y(256u, 0.0f);
    CHECK_TRUE(ggml_nexus_try_ffn_swiglu_nxq_f32(
        dummy_w.data(), dummy_w.data(), 16u, 48u, NEXUS_GGML_TYPE_NXQ4_H,
        dummy_x.data(), 1u, 0.0f, nullptr, nullptr, dummy_y.data(), nullptr) == 0,
        "unaligned hidden_dim=48 must return 0");
    CHECK_TRUE(ggml_nexus_try_ffn_swiglu_nxq_f32(
        dummy_w.data(), dummy_w.data(), 16u, 32u, NEXUS_GGML_TYPE_Q4_0,
        dummy_x.data(), 1u, 0.0f, nullptr, nullptr, dummy_y.data(), nullptr) == 0,
        "unsupported type Q4_0 must return 0");
    CHECK_TRUE(ggml_nexus_try_ffn_swiglu_nxq_f32(
        dummy_w.data(), dummy_w.data(), 16u, 32u, NEXUS_GGML_TYPE_NXQ2_E8,
        dummy_x.data(), 1u, 0.0f, nullptr, nullptr, nullptr, nullptr) < 0,
        "null out_f32 must return < 0");

    std::printf("[PASS] Test 8: Fused NXQ4_H & NXQ2_E8 GateUp+SwiGLU + Gate-First CSR sparsity (max_err=%g, sparse_active=%u, fallback=0)\n",
                worst_err, sample_active);
    return true;
}

static bool test_9_deep_cpu_rope_qkv_fa_fallback() {
    std::mt19937 rng(48009u);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    // 1. ROPE parity: normal (0), NeoX (2), and YaRN (ext_factor > 0)
    const uint32_t M = 4u, NH = 4u, HD = 32u, ND = 32u;
    std::vector<float> x_rope(static_cast<size_t>(M) * NH * HD);
    for (float& v : x_rope) v = dist(rng);
    std::vector<int32_t> pos = {0, 3, 7, 15};
    std::vector<float> out_norm(x_rope.size(), 0.0f), out_neox(x_rope.size(), 0.0f), out_yarn(x_rope.size(), 0.0f);
    CHECK_TRUE(ggml_nexus_try_rope(x_rope.data(), pos.data(), nullptr, M, NH, HD, ND, 0,
                                   10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, out_norm.data()) == 1,
               "ROPE normal failed");
    CHECK_TRUE(ggml_nexus_try_rope(x_rope.data(), pos.data(), nullptr, M, NH, HD, ND, 2,
                                   10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, out_neox.data()) == 1,
               "ROPE NeoX failed");
    CHECK_TRUE(ggml_nexus_try_rope(x_rope.data(), pos.data(), nullptr, M, NH, HD, ND, 2,
                                   10000.0f, 0.5f, 1.0f, 1.0f, 32.0f, 1.0f, out_yarn.data()) == 1,
               "ROPE YaRN failed");
    // pos=0 must be identity for normal and NeoX.
    for (uint32_t i = 0u; i < NH * HD; ++i) {
        CHECK_TRUE(std::fabs(out_norm[i] - x_rope[i]) < 1e-5f, "ROPE normal pos=0 not identity");
        CHECK_TRUE(std::fabs(out_neox[i] - x_rope[i]) < 1e-5f, "ROPE NeoX pos=0 not identity");
    }
    // Check pos=3 interleaved reference for normal mode.
    const float theta_scale = std::pow(10000.0f, -2.0f / static_cast<float>(ND));
    float max_rope_err = 0.0f;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t h = 0u; h < NH; ++h) {
            float th = static_cast<float>(pos[m]);
            for (uint32_t i = 0u; i < ND; i += 2u) {
                const size_t base = (static_cast<size_t>(m) * NH + h) * HD;
                const float c = std::cos(th), s = std::sin(th);
                const float r0 = x_rope[base + i] * c - x_rope[base + i + 1u] * s;
                const float r1 = x_rope[base + i] * s + x_rope[base + i + 1u] * c;
                max_rope_err = (std::max)(max_rope_err, std::fabs(out_norm[base + i] - r0));
                max_rope_err = (std::max)(max_rope_err, std::fabs(out_norm[base + i + 1u] - r1));
                th *= theta_scale;
            }
        }
    }
    CHECK_TRUE(max_rope_err < 1e-5f, "ROPE normal parity err=%g", max_rope_err);
    CHECK_TRUE(std::isfinite(out_yarn[NH * HD]), "ROPE YaRN non-finite");

    // 2. QKV NXQ (NXQ2_E8) parity vs separate calls
    const uint32_t H = 64u, QR = 64u, KR = 32u, VR = 32u, MQ = 6u;
    std::vector<float> wq_f(QR * H), wk_f(KR * H), wv_f(VR * H), xq(MQ * H);
    for (float& v : wq_f) v = dist(rng);
    for (float& v : wk_f) v = dist(rng);
    for (float& v : wv_f) v = dist(rng);
    for (float& v : xq) v = dist(rng);
    std::vector<uint8_t> wq_q(nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ2_E8, QR, H));
    std::vector<uint8_t> wk_q(nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ2_E8, KR, H));
    std::vector<uint8_t> wv_q(nexus_quant_mat_bytes(NEXUS_QTYPE_NXQ2_E8, VR, H));
    CHECK_TRUE(nexus_nxq2_e8_pack_f32(wq_f.data(), QR, H, 1, wq_q.data()) == 0, "pack wq");
    CHECK_TRUE(nexus_nxq2_e8_pack_f32(wk_f.data(), KR, H, 1, wk_q.data()) == 0, "pack wk");
    CHECK_TRUE(nexus_nxq2_e8_pack_f32(wv_f.data(), VR, H, 1, wv_q.data()) == 0, "pack wv");
    std::vector<float> yq_got(MQ * QR), yk_got(MQ * KR), yv_got(MQ * VR);
    std::vector<float> yq_ref(MQ * QR), yk_ref(MQ * KR), yv_ref(MQ * VR);
    CHECK_TRUE(ggml_nexus_try_qkv_nxq(wq_q.data(), wk_q.data(), wv_q.data(), QR, KR, VR, H,
                                      NEXUS_GGML_TYPE_NXQ2_E8, nullptr, nullptr, nullptr,
                                      xq.data(), MQ, yq_got.data(), yk_got.data(), yv_got.data()) == 1,
               "qkv nxq failed");
    CHECK_TRUE(nexus_nxq2_e8_gemm_f32(wq_q.data(), QR, H, xq.data(), MQ, 0, nullptr, nullptr, yq_ref.data()) == 0, "ref q");
    CHECK_TRUE(nexus_nxq2_e8_gemm_f32(wk_q.data(), KR, H, xq.data(), MQ, 0, nullptr, nullptr, yk_ref.data()) == 0, "ref k");
    CHECK_TRUE(nexus_nxq2_e8_gemm_f32(wv_q.data(), VR, H, xq.data(), MQ, 0, nullptr, nullptr, yv_ref.data()) == 0, "ref v");
    const float qkv_err = (std::max)(max_abs_diff(yq_got, yq_ref),
                          (std::max)(max_abs_diff(yk_got, yk_ref), max_abs_diff(yv_got, yv_ref)));
    CHECK_TRUE(qkv_err < 1e-4f, "qkv nxq err=%g", qkv_err);

    // 3. ggml_nexus_cpu_graph_run: ADD + ROPE + FLASH_ATTN_EXT prefill + unsupported op fallback
    const uint32_t FA_NQ = 4u, FA_SEQ = 8u, FA_QH = 2u, FA_KVH = 2u, FA_HD = 32u;
    std::vector<float> fa_q(FA_NQ * FA_QH * FA_HD), fa_k(FA_SEQ * FA_KVH * FA_HD), fa_v(FA_SEQ * FA_KVH * FA_HD), fa_out(fa_q.size(), 0.0f);
    for (float& v : fa_q) v = dist(rng);
    for (float& v : fa_k) v = dist(rng);
    for (float& v : fa_v) v = dist(rng);
    std::vector<float> add_a(64u, 1.5f), add_b(64u, 2.25f), add_out(64u, 0.0f);
    std::vector<int32_t> fa_pos = {0, 1, 2, 3};

    NexusGgmlTensorDesc t_a{}, t_b{}, t_add{}, t_x{}, t_pos{}, t_rope{};
    NexusGgmlTensorDesc t_fq{}, t_fk{}, t_fv{}, t_fa{}, t_unsup{};
    t_a.type = NEXUS_GGML_TYPE_F32; t_a.ne[0] = 64; t_a.ne[1] = 1; t_a.ne[2] = 1; t_a.ne[3] = 1; t_a.data = add_a.data();
    t_b.type = NEXUS_GGML_TYPE_F32; t_b.ne[0] = 64; t_b.ne[1] = 1; t_b.ne[2] = 1; t_b.ne[3] = 1; t_b.data = add_b.data();
    t_add.op = NEXUS_GGML_OP_ADD; t_add.type = NEXUS_GGML_TYPE_F32;
    t_add.ne[0] = 64; t_add.ne[1] = 1; t_add.ne[2] = 1; t_add.ne[3] = 1;
    t_add.src[0] = &t_a; t_add.src[1] = &t_b; t_add.data = add_out.data();

    t_x.type = NEXUS_GGML_TYPE_F32; t_x.ne[0] = HD; t_x.ne[1] = NH; t_x.ne[2] = M; t_x.ne[3] = 1; t_x.data = x_rope.data();
    t_pos.type = NEXUS_GGML_TYPE_I32_ID; t_pos.ne[0] = M; t_pos.ne[1] = 1; t_pos.ne[2] = 1; t_pos.ne[3] = 1; t_pos.data = fa_pos.data();
    t_rope.op = NEXUS_GGML_OP_ROPE; t_rope.type = NEXUS_GGML_TYPE_F32;
    t_rope.ne[0] = HD; t_rope.ne[1] = NH; t_rope.ne[2] = M; t_rope.ne[3] = 1;
    t_rope.src[0] = &t_x; t_rope.src[1] = &t_pos; t_rope.data = out_norm.data();
    t_rope.op_params[1] = static_cast<int32_t>(ND);
    t_rope.op_params[2] = 0;
    const float fbase = 10000.0f, fscale = 1.0f, afac = 1.0f;
    std::memcpy(&t_rope.op_params[5], &fbase, 4u);
    std::memcpy(&t_rope.op_params[6], &fscale, 4u);
    std::memcpy(&t_rope.op_params[8], &afac, 4u);

    t_fq.type = NEXUS_GGML_TYPE_F32; t_fq.ne[0] = FA_HD; t_fq.ne[1] = FA_NQ; t_fq.ne[2] = FA_QH; t_fq.ne[3] = 1; t_fq.data = fa_q.data();
    t_fk.type = NEXUS_GGML_TYPE_F32; t_fk.ne[0] = FA_HD; t_fk.ne[1] = FA_SEQ; t_fk.ne[2] = FA_KVH; t_fk.ne[3] = 1; t_fk.data = fa_k.data();
    t_fv.type = NEXUS_GGML_TYPE_F32; t_fv.ne[0] = FA_HD; t_fv.ne[1] = FA_SEQ; t_fv.ne[2] = FA_KVH; t_fv.ne[3] = 1; t_fv.data = fa_v.data();
    t_fa.op = NEXUS_GGML_OP_FLASH_ATTN_EXT; t_fa.type = NEXUS_GGML_TYPE_F32;
    t_fa.ne[0] = FA_HD; t_fa.ne[1] = FA_NQ; t_fa.ne[2] = FA_QH; t_fa.ne[3] = 1;
    t_fa.src[0] = &t_fq; t_fa.src[1] = &t_fk; t_fa.src[2] = &t_fv; t_fa.data = fa_out.data();
    const float fa_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    std::memcpy(&t_fa.op_params[0], &fa_scale, 4u);
    t_fa.flags = NEXUS_GGML_TENSOR_FLAG_CAUSAL;

    t_unsup.op = 999; // unknown op -> must hit fallback callback without failing graph
    const NexusGgmlTensorDesc* nodes[] = {&t_add, &t_rope, &t_fa, &t_unsup};
    NexusGgmlGraphDesc gd{nodes, 4u, 0u};
    uint32_t fb_hits = 0u;
    NexusGgmlCpuGraphOptions opts{};
    opts.n_threads = 2;
    opts.cpu_fallback_node_fn = [](const NexusGgmlTensorDesc* n, void* ud) -> int32_t {
        if (n && n->op == 999) {
            ++(*static_cast<uint32_t*>(ud));
            return 1;
        }
        return 0;
    };
    opts.user_data = &fb_hits;
    NexusGgmlPlanStats st{};
    CHECK_TRUE(ggml_nexus_cpu_graph_run(&gd, nullptr, &opts, &st) == 1, "cpu_graph_run failed");
    CHECK_TRUE(fb_hits == 1u && st.fallback_nodes == 1u, "expected 1 fallback hit");
    CHECK_TRUE(st.add_ops == 1u && st.rope_ops == 1u && st.flash_attn_prefill == 1u, "unexpected op stats");
    CHECK_TRUE(std::fabs(add_out[0] - 3.75f) < 1e-6f, "ADD result mismatch");
    CHECK_TRUE(std::isfinite(fa_out[0]), "FA prefill non-finite");

    std::printf("[PASS] Test 9: Deep CPU ROPE (normal/NeoX/YaRN), QKV NXQ2_E8, FA prefill & mixed-op fallback (rope_err=%g, qkv_err=%g, fb=%u)\n",
                max_rope_err, qkv_err, fb_hits);
    return true;
}

} /* namespace */

int main() {
    if (!test_1_dense_layer_and_12_dtypes()) return 1;
    if (!test_2_moe_mul_mat_id()) return 1;
    if (!test_3_certified_head_and_sparse_ffn()) return 1;
    if (!test_4_disk_kv_and_mla_1m_tokens()) return 1;
    if (!test_5_fallback_contract()) return 1;
    if (!test_6_nxq_h_dense_and_outliers()) return 1;
    if (!test_7_nxq2_e8_dense_and_outliers()) return 1;
    if (!test_8_fused_nxq_ffn_swiglu()) return 1;
    if (!test_9_deep_cpu_rope_qkv_fa_fallback()) return 1;
    std::printf("ALL GGML NEXUS INTEGRATION TESTS PASSED.\n");
    return 0;
}
