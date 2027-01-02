#pragma once

// NEXUS v61.0 OMNIPOTENCE CUDA/HIP kernel launch declarations & CPU reference helpers for ABI v4.1 plugin.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nexus::gpu_plugin_cu {

int upload_iq_tables(void* stream) noexcept;
void release_iq_tables() noexcept;

int launch_fwht32(const void* d_x, float* d_out, uint32_t M, uint32_t K,
                  bool input_bf16, void* stream) noexcept;

int launch_quant_gemm(int32_t qtype,
                      const void* d_w,
                      const void* d_x,
                      void* d_y,
                      uint32_t M,
                      uint32_t N,
                      uint32_t K,
                      const float* d_bias_or_null,
                      bool add_to_y,
                      bool io_bf16,
                      void* stream) noexcept;

// act_kind: 0 = SwiGLU silu(g)*u, 1 = GeGLU gelu_tanh(g)*u clamped [-10, 10].
// d_rot_scratch_or_null is required only for Hadamard-rotated NXQ weights (40, 41, 43)
// and must hold at least M * K floats.
int launch_ffn_act_down_quant_f32(int32_t qtype_down,
                                  const void* d_w_down,
                                  const float* d_gate,
                                  const float* d_up,
                                  float* d_y,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  int32_t act_kind,
                                  const float* d_bias_or_null,
                                  bool add_to_y,
                                  float* d_rot_scratch_or_null,
                                  void* stream) noexcept;

int launch_rmsnorm_f32(const float* d_x, const float* d_w, float* d_out,
                       uint32_t M, uint32_t H, float eps, void* stream) noexcept;
int launch_silu_mul_f32(const float* d_g, const float* d_u, float* d_out,
                        uint32_t total, void* stream) noexcept;
int launch_add_inplace_f32(float* d_dst, const float* d_src,
                           uint32_t total, void* stream) noexcept;
int launch_rope_kv_write_f32(float* d_q, const float* d_k, const float* d_v,
                             float* d_kc, float* d_vc,
                             uint32_t M, uint32_t pos_start,
                             uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                             uint32_t max_seq, float rope_theta,
                             const uint32_t* d_pos_ids_or_null, void* stream) noexcept;
int launch_gqa_attn_f32(const float* d_q, const float* d_kc, const float* d_vc, float* d_out,
                        uint32_t M, uint32_t pos_start,
                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                        uint32_t max_seq, const uint32_t* d_tree_mask_or_null, void* stream) noexcept;
int launch_mla_attn_f32(const float* d_q_nope, const float* d_q_pe,
                        const float* d_ckv, const float* d_kpe, float* d_out,
                        uint32_t M, uint32_t pos_start, uint32_t n_heads,
                        uint32_t d_latent, uint32_t d_rope, uint32_t max_seq,
                        float scale, const uint32_t* d_tree_mask_or_null,
                        bool io_bf16, void* stream) noexcept;
int launch_row_argmax_f32(const float* d_logits, uint32_t V,
                          int32_t* d_best_id, float* d_best_val,
                          void* stream) noexcept;
int launch_argmax_rows_f32(const float* d_logits, uint32_t M, uint32_t V,
                           int32_t* d_out_ids, void* stream) noexcept;

// V3.1 frontier kernel launchers (sm_80/86/89/120 & HIP wave32/64 compatible).
int launch_mla_kv_pack_q4(const float* d_ckv_in,
                          uint8_t* d_slab_q4,
                          const uint32_t* d_slot_mapping_or_null,
                          uint32_t M,
                          uint32_t d_latent,
                          uint32_t page_size,
                          uint32_t slab_stride_bytes,
                          void* stream) noexcept;

int launch_mla_attend_paged_q4(const float* d_q_nope,
                               const float* d_q_pe,
                               const uint8_t* d_slab_q4,
                               const float* d_kpe,
                               const uint32_t* d_block_table_or_null,
                               const uint32_t* d_seq_lens_or_null,
                               float* d_out,
                               uint32_t M,
                               uint32_t n_heads,
                               uint32_t d_latent,
                               uint32_t d_rope,
                               uint32_t page_size,
                               uint32_t max_blocks_per_seq,
                               uint32_t slab_stride_bytes,
                               float scale,
                               const uint32_t* d_tree_mask_or_null,
                               bool io_bf16,
                               void* stream) noexcept;

int launch_sparse_indexer_scores(const float* d_q_idx,
                                 const float* d_k_idx,
                                 const float* d_weights,
                                 float* d_scores,
                                 uint32_t M,
                                 uint32_t n_idx_heads,
                                 uint32_t d_idx,
                                 uint32_t kv_len,
                                 uint32_t seq_offset,
                                 float scale,
                                 bool causal,
                                 void* stream) noexcept;

int launch_moe_expert_gateup_slot_m1(int32_t qtype_gu,
                                     int32_t qtype_down,
                                     const void* d_gate_slab,
                                     const void* d_up_slab,
                                     const void* d_down_slab,
                                     size_t slot_gu_bytes,
                                     size_t slot_down_bytes,
                                     uint32_t slot_idx,
                                     const float* d_x,
                                     float* d_act_scratch,
                                     float* d_y,
                                     uint32_t H,
                                     uint32_t F,
                                     int32_t act_kind,
                                     bool add_to_y,
                                     float route_weight,
                                     void* stream) noexcept;

// Dedicated warp-shuffle M=1 GEMV for IQ2_XXS (16), IQ4_NL (20), and IQ1_M (29).
int launch_native_iq_gemv_m1(int32_t qtype,
                             const void* d_w,
                             const float* d_x,
                             float* d_y,
                             uint32_t N,
                             uint32_t K,
                             const float* d_bias_or_null,
                             bool add_to_y,
                             void* stream) noexcept;

// V4.0 ABSOLUTE kernel launchers (sm_80/86/89/90, optional sm_120, & HIP wave32/64).
int launch_flash_mla_decode_fp4(const float* d_q_nope,
                                const float* d_q_pe,
                                const uint8_t* d_ckv_fp4,
                                const float* d_kpe,
                                const uint32_t* d_block_table_or_null,
                                const uint32_t* d_seq_lens_or_null,
                                float* d_out,
                                uint32_t M,
                                uint32_t n_heads,
                                uint32_t d_latent,
                                uint32_t d_rope,
                                uint32_t page_size,
                                uint32_t max_blocks_per_seq,
                                uint32_t slab_stride_bytes,
                                float scale,
                                const uint32_t* d_tree_mask_or_null,
                                bool io_bf16,
                                void* stream) noexcept;

int launch_fused_moe_group_gemm(int32_t qtype_gu,
                                int32_t qtype_down,
                                const void* d_gate_stack,
                                const void* d_up_stack,
                                const void* d_down_stack,
                                const float* d_x,
                                float* d_y,
                                const uint32_t* d_expert_ids,
                                const uint32_t* d_expert_offsets,
                                const uint32_t* d_token_idx,
                                const float* d_routing_weights,
                                float* d_act_scratch,
                                uint32_t M,
                                uint32_t H,
                                uint32_t F,
                                uint32_t n_active_experts,
                                uint32_t total_assignments,
                                int32_t act_kind,
                                bool add_to_y,
                                void* stream) noexcept;

int launch_deltanet_chunk_wy(const float* d_q,
                             const float* d_k,
                             const float* d_v,
                             const float* d_beta,
                             const float* d_decay,
                             float* d_state_io,
                             float* d_out,
                             uint32_t M,
                             uint32_t nqk,
                             uint32_t nv,
                             uint32_t dk,
                             uint32_t dv,
                             uint32_t chunk_size,
                             void* stream) noexcept;

int launch_tree_spec_attend(const float* d_q,
                            const float* d_kc,
                            const float* d_vc,
                            const uint32_t* d_tree_mask_or_null,
                            const uint32_t* d_pos_ids_or_null,
                            float* d_out,
                            uint32_t M,
                            uint32_t prefix_len,
                            uint32_t n_heads,
                            uint32_t n_kv_heads,
                            uint32_t head_dim,
                            uint32_t max_seq,
                            float scale,
                            void* stream) noexcept;

int launch_mxfp4_gemv_m1(const void* d_w_mxfp4,
                         const float* d_x,
                         float* d_y,
                         uint32_t N,
                         uint32_t K,
                         const float* d_bias_or_null,
                         bool add_to_y,
                         void* stream) noexcept;

int launch_lora_delta_add(const float* d_x,
                          const float* d_a,
                          const float* d_b,
                          float* d_y,
                          uint32_t M,
                          uint32_t K,
                          uint32_t N,
                          uint32_t rank,
                          float scale,
                          void* stream) noexcept;

// V4.1 OMNIPOTENCE kernel launchers (dp4a/wmma guarded; sm_80/86/89/90, optional sm_120, & HIP wave32/64).
int launch_i2s_gemv_m1(const void* d_w_i2s,
                       const float* d_x,
                       float* d_y,
                       uint32_t N,
                       uint32_t K,
                       const float* d_bias_or_null,
                       bool add_to_y,
                       void* stream) noexcept;

int launch_nvfp4_gemv_m1(const void* d_w_nvfp4,
                         const float* d_x,
                         float* d_y,
                         uint32_t N,
                         uint32_t K,
                         const float* d_bias_or_null,
                         bool add_to_y,
                         void* stream) noexcept;

int launch_fp8_block_gemm(const uint8_t* d_w_fp8,
                          const float* d_block_scales,
                          const float* d_x,
                          float* d_y,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          uint32_t block_r,
                          uint32_t block_c,
                          const float* d_bias_or_null,
                          bool add_to_y,
                          void* stream) noexcept;

int launch_quest_page_bounds(const float* d_k_pages,
                             float* d_out_k_min,
                             float* d_out_k_max,
                             uint32_t num_pages,
                             uint32_t page_size,
                             uint32_t head_dim,
                             void* stream) noexcept;

}  // namespace nexus::gpu_plugin_cu

// CPU-runnable host-reference helpers matching CUDA/HIP V3.1 kernel math bit-for-bit.
namespace nexus_cuda_ref {

inline constexpr float kInvSqrt32 = 0.17677669529663688f;
inline constexpr float kIq1sDelta = 0.125f;
inline constexpr int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline uint16_t rd_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

static inline uint32_t rd_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

static inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = s;
    if (e == 0u) {
        if (m != 0u) {
            e = 1u;
            while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
            m &= 0x03FFu;
            bits = s | ((e + 112u) << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t f32_to_f16(float v) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp > 15) {
        if (exp == 128 && mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= -14) {
        const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10u;
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t h_mant = mant >> 13u;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
            ++h_mant;
            if (h_mant == 0x0400u) return static_cast<uint16_t>(sign | (h_exp + 0x0400u));
        }
        return static_cast<uint16_t>(sign | h_exp | h_mant);
    }
    if (exp >= -24) {
        mant |= 0x00800000u;
        const uint32_t sh = static_cast<uint32_t>(-1 - exp);
        const uint32_t half = 1u << (sh - 1u);
        const uint32_t mask = (1u << sh) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t h_mant = mant >> sh;
        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) ++h_mant;
        return static_cast<uint16_t>(sign | h_mant);
    }
    if (exp == -25 && mant != 0u) return static_cast<uint16_t>(sign | 1u);
    return static_cast<uint16_t>(sign);
}

static inline float bf16_to_f32(uint16_t u) noexcept {
    const uint32_t bits = static_cast<uint32_t>(u) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t f32_to_bf16(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static inline void fwht32_inplace(float t[32]) noexcept {
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        for (uint32_t i = 0u; i < 32u; i += (h << 1u)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const float u = t[i + j];
                const float v = t[i + j + h];
                t[i + j] = u + v;
                t[i + j + h] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 32u; ++i) t[i] *= kInvSqrt32;
}

static inline float act_mul(float g, float u, int32_t act_kind) noexcept {
    if (act_kind == 1) {
        const float gc = std::fmin(10.0f, std::fmax(-10.0f, g));
        const float t = std::fmin(10.0f, std::fmax(-10.0f, 0.7978845608f * (gc + 0.044715f * gc * gc * gc)));
        return 0.5f * g * (1.0f + std::tanh(t)) * u;
    }
    const float ng = std::fmin(88.0f, std::fmax(-88.0f, -g));
    return (g / (1.0f + std::exp(ng))) * u;
}

static inline int cu_mla_kv_pack_q4_ref(const float* ckv_in,
                                        uint8_t* slab_q4,
                                        const uint32_t* slot_mapping_or_null,
                                        uint32_t M,
                                        uint32_t d_latent,
                                        uint32_t slab_stride_bytes) noexcept {
    if (!ckv_in || !slab_q4 || M == 0u || d_latent == 0u || (d_latent & 31u) != 0u) return -1;
    const uint32_t n_blk = d_latent >> 5u;
    const uint32_t min_stride = n_blk * 18u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) return -1;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t slot = slot_mapping_or_null ? slot_mapping_or_null[m] : m;
        const float* src_row = ckv_in + static_cast<size_t>(m) * d_latent;
        uint8_t* dst_row = slab_q4 + static_cast<size_t>(slot) * stride;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            float v[32];
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float raw = src_row[(b << 5u) + i];
                v[i] = std::isfinite(raw) ? raw : 0.0f;
            }
            fwht32_inplace(v);
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float a = std::isfinite(v[i]) ? std::fabs(v[i]) : 0.0f;
                if (a > amax) amax = a;
            }
            uint8_t* bp = dst_row + static_cast<size_t>(b) * 18u;
            if (!(amax > 0.0f) || !std::isfinite(amax)) {
                bp[0] = 0u;
                bp[1] = 0u;
                for (uint32_t j = 0u; j < 16u; ++j) bp[2u + j] = 0x88u;
                continue;
            }
            const uint16_t d_f16 = f32_to_f16(amax / 7.0f);
            const float d_q = f16_to_f32(d_f16);
            const float inv_d = (d_q > 0.0f && std::isfinite(d_q)) ? (1.0f / d_q) : 0.0f;
            bp[0] = static_cast<uint8_t>(d_f16 & 0xFFu);
            bp[1] = static_cast<uint8_t>((d_f16 >> 8u) & 0xFFu);
            for (uint32_t j = 0u; j < 16u; ++j) {
                const int q0 = std::clamp(static_cast<int>(std::rintf(v[j] * inv_d)) + 8, 0, 15);
                const int q1 = std::clamp(static_cast<int>(std::rintf(v[j + 16u] * inv_d)) + 8, 0, 15);
                bp[2u + j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
    return 0;
}

static inline int cu_mla_attend_paged_q4_ref(const float* q_nope,
                                             const float* q_pe,
                                             const uint8_t* slab_q4,
                                             const float* kpe,
                                             const uint32_t* block_table_or_null,
                                             const uint32_t* seq_lens_or_null,
                                             float* out,
                                             uint32_t M,
                                             uint32_t n_heads,
                                             uint32_t d_latent,
                                             uint32_t d_rope,
                                             uint32_t page_size,
                                             uint32_t max_blocks_per_seq,
                                             uint32_t slab_stride_bytes,
                                             float scale,
                                             const uint32_t* tree_mask_or_null,
                                             bool io_bf16) noexcept {
    if (!q_nope || !slab_q4 || !out || M == 0u || n_heads == 0u ||
        d_latent == 0u || (d_latent & 31u) != 0u || d_latent > 1024u || page_size == 0u) {
        return -1;
    }
    if (d_rope > 0u && (!q_pe || !kpe)) return -1;
    const uint32_t n_blk = d_latent >> 5u;
    const uint32_t min_stride = n_blk * 18u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) return -1;

    std::vector<float> q_rot(d_latent);
    std::vector<float> acc(d_latent);
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t seq_len = seq_lens_or_null ? seq_lens_or_null[m] : (m + 1u);
        const uint32_t mask = tree_mask_or_null ? tree_mask_or_null[m] : 0u;
        const uint32_t mask_base = (seq_len > M) ? (seq_len - M) : 0u;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float* qn = q_nope + (static_cast<size_t>(m) * n_heads + h) * d_latent;
            const float* qp = q_pe ? (q_pe + (static_cast<size_t>(m) * n_heads + h) * d_rope) : nullptr;
            float* dst = out + (static_cast<size_t>(m) * n_heads + h) * d_latent;
            for (uint32_t b = 0u; b < n_blk; ++b) {
                float tmp[32];
                std::memcpy(tmp, qn + (b << 5u), 32u * sizeof(float));
                fwht32_inplace(tmp);
                std::memcpy(q_rot.data() + (b << 5u), tmp, 32u * sizeof(float));
            }
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m_cur = -3.402823466e+38f;
            float l_cur = 0.0f;
            bool first = true;
            for (uint32_t t = 0u; t < seq_len; ++t) {
                if (tree_mask_or_null && t >= mask_base) {
                    const uint32_t bit = t - mask_base;
                    if (bit >= 32u || ((mask >> bit) & 1u) == 0u) continue;
                }
                const uint32_t lp = t / page_size;
                const uint32_t off = t - lp * page_size;
                if (block_table_or_null && lp >= max_blocks_per_seq) continue;
                const uint32_t pp = block_table_or_null
                    ? block_table_or_null[static_cast<size_t>(m) * max_blocks_per_seq + lp] : lp;
                const uint32_t slot = pp * page_size + off;
                const uint8_t* rp = slab_q4 + static_cast<size_t>(slot) * stride;
                float dot = 0.0f;
                for (uint32_t b = 0u; b < n_blk; ++b) {
                    const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
                    const float d = f16_to_f32(rd_u16(bp));
                    const uint32_t col0 = b << 5u;
                    float blk = 0.0f;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t q = bp[2u + j];
                        blk += static_cast<float>(static_cast<int>(q & 0x0Fu) - 8) * q_rot[col0 + j];
                        blk += static_cast<float>(static_cast<int>(q >> 4u) - 8) * q_rot[col0 + j + 16u];
                    }
                    dot += d * blk;
                }
                if (d_rope > 0u) {
                    const float* kp = kpe + static_cast<size_t>(slot) * d_rope;
                    for (uint32_t d = 0u; d < d_rope; ++d) dot += qp[d] * kp[d];
                }
                const float sc = dot * scale;
                float alpha = 0.0f;
                float p = 1.0f;
                if (first) {
                    m_cur = sc;
                    l_cur = 1.0f;
                    first = false;
                } else {
                    const float new_m = std::fmax(m_cur, sc);
                    const float dm = m_cur - new_m;
                    const float ds = sc - new_m;
                    alpha = (dm < -88.0f) ? 0.0f : std::exp(dm);
                    p = (ds < -88.0f) ? 0.0f : std::exp(ds);
                    l_cur = l_cur * alpha + p;
                    m_cur = new_m;
                }
                for (uint32_t b = 0u; b < n_blk; ++b) {
                    const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
                    const float d = f16_to_f32(rd_u16(bp));
                    const uint32_t col0 = b << 5u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t q = bp[2u + j];
                        const float v0 = d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8);
                        const float v1 = d * static_cast<float>(static_cast<int>(q >> 4u) - 8);
                        acc[col0 + j] = acc[col0 + j] * alpha + p * v0;
                        acc[col0 + j + 16u] = acc[col0 + j + 16u] * alpha + p * v1;
                    }
                }
            }
            const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            for (uint32_t b = 0u; b < n_blk; ++b) {
                float tmp[32];
                for (uint32_t i = 0u; i < 32u; ++i) tmp[i] = acc[(b << 5u) + i] * inv_l;
                fwht32_inplace(tmp);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    float ov = tmp[i];
                    if (io_bf16) ov = bf16_to_f32(f32_to_bf16(ov));
                    dst[(b << 5u) + i] = ov;
                }
            }
        }
    }
    return 0;
}

static inline int cu_sparse_indexer_scores_ref(const float* q_idx,
                                               const float* k_idx,
                                               const float* weights,
                                               float* scores,
                                               uint32_t M,
                                               uint32_t n_idx_heads,
                                               uint32_t d_idx,
                                               uint32_t kv_len,
                                               uint32_t seq_offset,
                                               float scale,
                                               bool causal) noexcept {
    if (!q_idx || !k_idx || !weights || !scores ||
        M == 0u || n_idx_heads == 0u || d_idx == 0u || kv_len == 0u) {
        return -1;
    }
    const float eff_scale = (scale != 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(d_idx)));
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t max_t = seq_offset + m;
        for (uint32_t t = 0u; t < kv_len; ++t) {
            if (causal && t > max_t) {
                scores[static_cast<size_t>(m) * kv_len + t] = -3.402823466e+38f;
                continue;
            }
            const float* kr = k_idx + static_cast<size_t>(t) * d_idx;
            float sum = 0.0f;
            for (uint32_t h = 0u; h < n_idx_heads; ++h) {
                const float* qr = q_idx + (static_cast<size_t>(m) * n_idx_heads + h) * d_idx;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < d_idx; ++d) dot += qr[d] * kr[d];
                const float s = dot * eff_scale;
                sum += weights[static_cast<size_t>(m) * n_idx_heads + h] * ((s > 0.0f) ? s : 0.0f);
            }
            scores[static_cast<size_t>(m) * kv_len + t] = sum;
        }
    }
    return 0;
}

static inline float dot_q40_or_q80_row_ref(int32_t qtype, const uint8_t* rp,
                                           const float* x, uint32_t K) noexcept {
    const uint32_t nb = K >> 5u;
    const size_t blk_b = (qtype == 2) ? 18u : 34u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = rp + static_cast<size_t>(b) * blk_b;
        const float d = f16_to_f32(rd_u16(bp));
        const float* x32 = x + (b << 5u);
        float blk = 0.0f;
        if (qtype == 2) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t q = bp[2u + j];
                blk += static_cast<float>(static_cast<int>(q & 0x0Fu) - 8) * x32[j];
                blk += static_cast<float>(static_cast<int>(q >> 4u) - 8) * x32[j + 16u];
            }
        } else {
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
            for (uint32_t j = 0u; j < 32u; ++j) blk += static_cast<float>(qs[j]) * x32[j];
        }
        acc += d * blk;
    }
    return acc;
}

static inline int cu_moe_expert_gateup_slot_m1_ref(int32_t qtype_gu,
                                                   int32_t qtype_down,
                                                   const uint8_t* gate_slab,
                                                   const uint8_t* up_slab,
                                                   const uint8_t* down_slab,
                                                   size_t slot_gu_bytes,
                                                   size_t slot_down_bytes,
                                                   uint32_t slot_idx,
                                                   const float* x,
                                                   float* act_out,
                                                   float* y,
                                                   uint32_t H,
                                                   uint32_t F,
                                                   int32_t act_kind,
                                                   bool add_to_y,
                                                   float route_weight) noexcept {
    if ((qtype_gu != 2 && qtype_gu != 8) || (qtype_down != 2 && qtype_down != 8) ||
        !gate_slab || !up_slab || !down_slab || !x || !act_out || !y ||
        H == 0u || F == 0u || (H & 31u) != 0u || (F & 31u) != 0u ||
        (act_kind != 0 && act_kind != 1)) {
        return -1;
    }
    const size_t gu_row_b = static_cast<size_t>(H >> 5u) * ((qtype_gu == 2) ? 18u : 34u);
    const size_t dn_row_b = static_cast<size_t>(F >> 5u) * ((qtype_down == 2) ? 18u : 34u);
    if (slot_gu_bytes < gu_row_b * F || slot_down_bytes < dn_row_b * H) return -1;
    const uint8_t* g_base = gate_slab + static_cast<size_t>(slot_idx) * slot_gu_bytes;
    const uint8_t* u_base = up_slab + static_cast<size_t>(slot_idx) * slot_gu_bytes;
    const uint8_t* d_base = down_slab + static_cast<size_t>(slot_idx) * slot_down_bytes;
    for (uint32_t f = 0u; f < F; ++f) {
        const float gv = dot_q40_or_q80_row_ref(qtype_gu, g_base + static_cast<size_t>(f) * gu_row_b, x, H);
        const float uv = dot_q40_or_q80_row_ref(qtype_gu, u_base + static_cast<size_t>(f) * gu_row_b, x, H);
        act_out[f] = act_mul(gv, uv, act_kind);
    }
    for (uint32_t h = 0u; h < H; ++h) {
        const float dv = dot_q40_or_q80_row_ref(qtype_down, d_base + static_cast<size_t>(h) * dn_row_b, act_out, F) * route_weight;
        if (add_to_y) y[h] += dv; else y[h] = dv;
    }
    return 0;
}

static inline float cu_iq4_nl_dot_row_ref(const uint8_t* row_ptr, const float* x, uint32_t K) noexcept {
    const uint32_t nb = K >> 5u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(b) * 18u;
        const float d = f16_to_f32(rd_u16(bp));
        const float* x32 = x + (b << 5u);
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t q = bp[2u + j];
            blk += static_cast<float>(kIq4NlValues[q & 0x0Fu]) * x32[j];
            blk += static_cast<float>(kIq4NlValues[q >> 4u]) * x32[j + 16u];
        }
        acc += d * blk;
    }
    return acc;
}

static inline float cu_iq2_xxs_dot_row_ref(const uint8_t* row_ptr, const float* x, uint32_t K,
                                           const uint64_t* iq2_grid, const uint8_t* iq2_signs) noexcept {
    const uint32_t nsb = K >> 8u;
    float acc = 0.0f;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 66u;
        const float d = f16_to_f32(rd_u16(bp));
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const uint32_t aux0 = rd_u32(bp + 2u + ib * 8u);
            const uint32_t aux1 = rd_u32(bp + 6u + ib * 8u);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28u)) * 0.25f;
            float blk = 0.0f;
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint64_t g64 = iq2_grid[(aux0 >> (l * 8u)) & 0xFFu];
                const uint8_t sgn = iq2_signs[(aux1 >> (l * 7u)) & 127u];
                const uint32_t col0 = (sb << 8u) + (ib << 5u) + (l << 3u);
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float gv = static_cast<float>((g64 >> (j * 8u)) & 0xFFu);
                    blk += (((sgn >> j) & 1u) ? -gv : gv) * x[col0 + j];
                }
            }
            acc += db * blk;
        }
    }
    return acc;
}

static inline float cu_iq1_m_dot_row_ref(const uint8_t* row_ptr, const float* x, uint32_t K,
                                         const uint64_t* iq1_grid) noexcept {
    const uint32_t nsb = K >> 8u;
    float acc = 0.0f;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 56u;
        const uint16_t sc0 = rd_u16(bp + 48u);
        const uint16_t sc1 = rd_u16(bp + 50u);
        const uint16_t sc2 = rd_u16(bp + 52u);
        const uint16_t sc3 = rd_u16(bp + 54u);
        const uint16_t d_bits = static_cast<uint16_t>(
            (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = f16_to_f32(d_bits);
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const uint16_t scw = (ib < 2u) ? sc0 : ((ib < 4u) ? sc1 : ((ib < 6u) ? sc2 : sc3));
            const uint32_t base_sh = 6u * (ib & 1u);
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t s_sh = base_sh + ((l >= 2u) ? 3u : 0u);
                const float dl = d * static_cast<float>(2u * ((scw >> s_sh) & 7u) + 1u);
                const uint8_t qhb = bp[32u + ib * 2u + (l >> 1u)];
                const uint32_t nib = (l & 1u) ? (qhb >> 4u) : (qhb & 0x0Fu);
                const uint32_t idx = static_cast<uint32_t>(bp[ib * 4u + l]) | ((nib & 7u) << 8u);
                const float delta = ((nib & 8u) != 0u) ? -kIq1sDelta : kIq1sDelta;
                const uint64_t g64 = iq1_grid[idx];
                const uint32_t col0 = (sb << 8u) + (ib << 5u) + (l << 3u);
                float blk = 0.0f;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float gv = static_cast<float>(static_cast<int8_t>((g64 >> (j * 8u)) & 0xFFu));
                    blk += (gv + delta) * x[col0 + j];
                }
                acc += dl * blk;
            }
        }
    }
    return acc;
}

// ===== V4.0 ABSOLUTE CPU parity reference helpers =====

inline constexpr float kMxfp4E2m1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
inline constexpr uint32_t kMxfp4BlockBytes = 17u;
inline constexpr uint32_t kMxfp4BlockElems = 32u;

static inline float ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0xFFu) return 0.0f;
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float mxfp4_dot_row_ref(const uint8_t* row_ptr, const float* x, uint32_t K) noexcept {
    const uint32_t nb = K >> 5u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(b) * kMxfp4BlockBytes;
        const float sc = ue8m0_to_f32(bp[0]);
        const float* x32 = x + (b << 5u);
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t q = bp[1u + j];
            blk += kMxfp4E2m1Lut[q & 0x0Fu] * x32[j * 2u];
            blk += kMxfp4E2m1Lut[q >> 4u] * x32[j * 2u + 1u];
        }
        acc += sc * blk;
    }
    return acc;
}

static inline int mxfp4_gemv_m1(const uint8_t* w_mxfp4,
                                const float* x,
                                float* y,
                                uint32_t N,
                                uint32_t K,
                                const float* bias_or_null,
                                bool add_to_y) noexcept {
    if (!w_mxfp4 || !x || !y || N == 0u || K == 0u || (K & 31u) != 0u) return -1;
    const size_t row_b = static_cast<size_t>(K >> 5u) * kMxfp4BlockBytes;
    for (uint32_t r = 0u; r < N; ++r) {
        float acc = mxfp4_dot_row_ref(w_mxfp4 + static_cast<size_t>(r) * row_b, x, K);
        if (bias_or_null) acc += bias_or_null[r];
        if (add_to_y) y[r] += acc; else y[r] = acc;
    }
    return 0;
}

static inline int flash_mla_decode_fp4(const float* q_nope,
                                       const float* q_pe,
                                       const uint8_t* ckv_fp4,
                                       const float* kpe,
                                       const uint32_t* block_table_or_null,
                                       const uint32_t* seq_lens_or_null,
                                       float* out,
                                       uint32_t M,
                                       uint32_t n_heads,
                                       uint32_t d_latent,
                                       uint32_t d_rope,
                                       uint32_t page_size,
                                       uint32_t max_blocks_per_seq,
                                       uint32_t slab_stride_bytes,
                                       float scale,
                                       const uint32_t* tree_mask_or_null,
                                       bool io_bf16) noexcept {
    if (!q_nope || !ckv_fp4 || !out || M == 0u || n_heads == 0u ||
        d_latent == 0u || (d_latent & 31u) != 0u || d_latent > 1024u || page_size == 0u) {
        return -1;
    }
    if (d_rope > 0u && (!q_pe || !kpe)) return -1;
    const uint32_t n_blk = d_latent >> 5u;
    const uint32_t min_stride = n_blk * kMxfp4BlockBytes;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) return -1;
    const float eff_scale = (scale != 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(d_latent + d_rope)));

    std::vector<float> acc(d_latent);
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t seq_len = seq_lens_or_null ? seq_lens_or_null[m] : (m + 1u);
        const uint32_t mask = tree_mask_or_null ? tree_mask_or_null[m] : 0u;
        const uint32_t mask_base = (seq_len > M) ? (seq_len - M) : 0u;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float* qn = q_nope + (static_cast<size_t>(m) * n_heads + h) * d_latent;
            const float* qp = q_pe ? (q_pe + (static_cast<size_t>(m) * n_heads + h) * d_rope) : nullptr;
            float* dst = out + (static_cast<size_t>(m) * n_heads + h) * d_latent;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m_cur = -3.402823466e+38f;
            float l_cur = 0.0f;
            bool first = true;
            for (uint32_t t = 0u; t < seq_len; ++t) {
                if (tree_mask_or_null && t >= mask_base) {
                    const uint32_t bit = t - mask_base;
                    if (bit >= 32u || ((mask >> bit) & 1u) == 0u) continue;
                }
                const uint32_t lp = t / page_size;
                const uint32_t off = t - lp * page_size;
                if (block_table_or_null && lp >= max_blocks_per_seq) continue;
                const uint32_t pp = block_table_or_null
                    ? block_table_or_null[static_cast<size_t>(m) * max_blocks_per_seq + lp] : lp;
                const uint32_t slot = pp * page_size + off;
                const uint8_t* rp = ckv_fp4 + static_cast<size_t>(slot) * stride;
                float dot = mxfp4_dot_row_ref(rp, qn, d_latent);
                if (d_rope > 0u) {
                    const float* kp = kpe + static_cast<size_t>(slot) * d_rope;
                    for (uint32_t d = 0u; d < d_rope; ++d) dot += qp[d] * kp[d];
                }
                const float sc = dot * eff_scale;
                float alpha = 0.0f;
                float p = 1.0f;
                if (first) {
                    m_cur = sc;
                    l_cur = 1.0f;
                    first = false;
                } else {
                    const float new_m = std::fmax(m_cur, sc);
                    const float dm = m_cur - new_m;
                    const float ds = sc - new_m;
                    alpha = (dm < -88.0f) ? 0.0f : std::exp(dm);
                    p = (ds < -88.0f) ? 0.0f : std::exp(ds);
                    l_cur = l_cur * alpha + p;
                    m_cur = new_m;
                }
                for (uint32_t b = 0u; b < n_blk; ++b) {
                    const uint8_t* bp = rp + static_cast<size_t>(b) * kMxfp4BlockBytes;
                    const float s = ue8m0_to_f32(bp[0]);
                    const uint32_t col0 = b << 5u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t q = bp[1u + j];
                        acc[col0 + j * 2u] = acc[col0 + j * 2u] * alpha + p * (s * kMxfp4E2m1Lut[q & 0x0Fu]);
                        acc[col0 + j * 2u + 1u] = acc[col0 + j * 2u + 1u] * alpha + p * (s * kMxfp4E2m1Lut[q >> 4u]);
                    }
                }
            }
            const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            for (uint32_t d = 0u; d < d_latent; ++d) {
                float ov = acc[d] * inv_l;
                if (io_bf16) ov = bf16_to_f32(f32_to_bf16(ov));
                dst[d] = ov;
            }
        }
    }
    return 0;
}

static inline float dot_moe_row_ref(int32_t qtype, const uint8_t* rp, const float* x, uint32_t K) noexcept {
    if (qtype == 39) return mxfp4_dot_row_ref(rp, x, K);
    return dot_q40_or_q80_row_ref(qtype, rp, x, K);
}

static inline uint32_t moe_qtype_blk_bytes(int32_t qtype) noexcept {
    if (qtype == 2) return 18u;
    if (qtype == 8) return 34u;
    if (qtype == 39) return kMxfp4BlockBytes;
    return 0u;
}

static inline int fused_moe_group_gemm(int32_t qtype_gu,
                                       int32_t qtype_down,
                                       const uint8_t* gate_stack,
                                       const uint8_t* up_stack,
                                       const uint8_t* down_stack,
                                       const float* x,
                                       float* y,
                                       const uint32_t* expert_ids,
                                       const uint32_t* expert_offsets,
                                       const uint32_t* token_idx,
                                       const float* routing_weights,
                                       uint32_t M,
                                       uint32_t H,
                                       uint32_t F,
                                       uint32_t n_active_experts,
                                       uint32_t total_assignments,
                                       int32_t act_kind,
                                       bool add_to_y) noexcept {
    const uint32_t gu_bb = moe_qtype_blk_bytes(qtype_gu);
    const uint32_t dn_bb = moe_qtype_blk_bytes(qtype_down);
    if (gu_bb == 0u || dn_bb == 0u || !gate_stack || !up_stack || !down_stack ||
        !x || !y || !expert_ids || !expert_offsets || !token_idx || !routing_weights ||
        M == 0u || H == 0u || F == 0u || (H & 31u) != 0u || (F & 31u) != 0u ||
        (act_kind != 0 && act_kind != 1)) {
        return -1;
    }
    if (!add_to_y) {
        std::fill(y, y + static_cast<size_t>(M) * H, 0.0f);
    }
    const size_t gu_row_b = static_cast<size_t>(H >> 5u) * gu_bb;
    const size_t dn_row_b = static_cast<size_t>(F >> 5u) * dn_bb;
    const size_t gu_exp_b = gu_row_b * F;
    const size_t dn_exp_b = dn_row_b * H;
    std::vector<float> act(F);
    for (uint32_t e = 0u; e < n_active_experts; ++e) {
        const uint32_t eid = expert_ids[e];
        const uint32_t beg = expert_offsets[e];
        const uint32_t end = expert_offsets[e + 1u];
        if (beg > end || end > total_assignments) return -1;
        const uint8_t* g_base = gate_stack + static_cast<size_t>(eid) * gu_exp_b;
        const uint8_t* u_base = up_stack + static_cast<size_t>(eid) * gu_exp_b;
        const uint8_t* d_base = down_stack + static_cast<size_t>(eid) * dn_exp_b;
        for (uint32_t a = beg; a < end; ++a) {
            const uint32_t tok = token_idx[a];
            if (tok >= M) return -1;
            const float rw = routing_weights[a];
            const float* xr = x + static_cast<size_t>(tok) * H;
            float* yr = y + static_cast<size_t>(tok) * H;
            for (uint32_t f = 0u; f < F; ++f) {
                const float gv = dot_moe_row_ref(qtype_gu, g_base + static_cast<size_t>(f) * gu_row_b, xr, H);
                const float uv = dot_moe_row_ref(qtype_gu, u_base + static_cast<size_t>(f) * gu_row_b, xr, H);
                act[f] = act_mul(gv, uv, act_kind);
            }
            for (uint32_t h = 0u; h < H; ++h) {
                yr[h] += rw * dot_moe_row_ref(qtype_down, d_base + static_cast<size_t>(h) * dn_row_b, act.data(), F);
            }
        }
    }
    return 0;
}

static inline int deltanet_chunk_wy(const float* q,
                                    const float* k,
                                    const float* v,
                                    const float* beta,
                                    const float* decay,
                                    float* state_io,
                                    float* out,
                                    uint32_t M,
                                    uint32_t nqk,
                                    uint32_t nv,
                                    uint32_t dk,
                                    uint32_t dv,
                                    uint32_t chunk_size) noexcept {
    if (!q || !k || !v || !beta || !decay || !state_io || !out ||
        M == 0u || nqk == 0u || nv == 0u || dk == 0u || dv == 0u) {
        return -1;
    }
    const uint32_t c_lim = (chunk_size == 0u) ? 32u : std::min<uint32_t>(chunk_size, 32u);
    std::vector<float> P(static_cast<size_t>(c_lim) * c_lim, 0.0f);
    std::vector<float> G(c_lim, 0.0f);
    std::vector<float> L(static_cast<size_t>(c_lim) * c_lim, 0.0f);
    std::vector<float> W(static_cast<size_t>(c_lim) * dv, 0.0f);
    std::vector<float> qk_dot(static_cast<size_t>(c_lim) * c_lim, 0.0f);

    for (uint32_t hv = 0u; hv < nv; ++hv) {
        const uint32_t hq = hv % nqk;
        float* S = state_io + static_cast<size_t>(hv) * dk * dv;
        for (uint32_t c0 = 0u; c0 < M; c0 += c_lim) {
            const uint32_t C = std::min<uint32_t>(c_lim, M - c0);
            for (uint32_t i = 0u; i < C; ++i) {
                const float di = decay[static_cast<size_t>(c0 + i) * nv + hv];
                G[i] = (i == 0u) ? di : (G[i - 1u] * di);
                P[static_cast<size_t>(i) * c_lim + i] = 1.0f;
                for (uint32_t j = 0u; j < i; ++j) {
                    P[static_cast<size_t>(i) * c_lim + j] =
                        P[static_cast<size_t>(i - 1u) * c_lim + j] * di;
                }
            }
            for (uint32_t i = 0u; i < C; ++i) {
                const float* ki = k + (static_cast<size_t>(c0 + i) * nqk + hq) * dk;
                const float* qi = q + (static_cast<size_t>(c0 + i) * nqk + hq) * dk;
                const float bi = beta[static_cast<size_t>(c0 + i) * nv + hv];
                for (uint32_t j = 0u; j <= i; ++j) {
                    const float* kj = k + (static_cast<size_t>(c0 + j) * nqk + hq) * dk;
                    float qkd = 0.0f;
                    for (uint32_t d = 0u; d < dk; ++d) qkd += qi[d] * kj[d];
                    qk_dot[static_cast<size_t>(i) * c_lim + j] = qkd;
                    if (j < i) {
                        float kkd = 0.0f;
                        for (uint32_t d = 0u; d < dk; ++d) kkd += ki[d] * kj[d];
                        L[static_cast<size_t>(i) * c_lim + j] =
                            bi * P[static_cast<size_t>(i) * c_lim + j] * kkd;
                    }
                }
            }
            for (uint32_t col = 0u; col < dv; ++col) {
                for (uint32_t i = 0u; i < C; ++i) {
                    const float* ki = k + (static_cast<size_t>(c0 + i) * nqk + hq) * dk;
                    const float bi = beta[static_cast<size_t>(c0 + i) * nv + hv];
                    float sk = 0.0f;
                    for (uint32_t d = 0u; d < dk; ++d) sk += S[static_cast<size_t>(d) * dv + col] * ki[d];
                    float rhs = bi * (v[(static_cast<size_t>(c0 + i) * nv + hv) * dv + col] - G[i] * sk);
                    for (uint32_t j = 0u; j < i; ++j) {
                        rhs -= L[static_cast<size_t>(i) * c_lim + j] * W[static_cast<size_t>(j) * dv + col];
                    }
                    W[static_cast<size_t>(i) * dv + col] = rhs;
                }
                for (uint32_t i = 0u; i < C; ++i) {
                    const float* qi = q + (static_cast<size_t>(c0 + i) * nqk + hq) * dk;
                    float sq = 0.0f;
                    for (uint32_t d = 0u; d < dk; ++d) sq += S[static_cast<size_t>(d) * dv + col] * qi[d];
                    float yv = G[i] * sq;
                    for (uint32_t j = 0u; j <= i; ++j) {
                        yv += P[static_cast<size_t>(i) * c_lim + j] *
                              qk_dot[static_cast<size_t>(i) * c_lim + j] *
                              W[static_cast<size_t>(j) * dv + col];
                    }
                    out[(static_cast<size_t>(c0 + i) * nv + hv) * dv + col] = yv;
                }
                const float g_end = G[C - 1u];
                for (uint32_t d = 0u; d < dk; ++d) {
                    float sv = g_end * S[static_cast<size_t>(d) * dv + col];
                    for (uint32_t j = 0u; j < C; ++j) {
                        const float* kj = k + (static_cast<size_t>(c0 + j) * nqk + hq) * dk;
                        sv += P[static_cast<size_t>(C - 1u) * c_lim + j] * kj[d] * W[static_cast<size_t>(j) * dv + col];
                    }
                    S[static_cast<size_t>(d) * dv + col] = sv;
                }
            }
        }
    }
    return 0;
}

static inline int tree_spec_attend(const float* q,
                                   const float* kc,
                                   const float* vc,
                                   const uint32_t* tree_mask_or_null,
                                   const uint32_t* pos_ids_or_null,
                                   float* out,
                                   uint32_t M,
                                   uint32_t prefix_len,
                                   uint32_t n_heads,
                                   uint32_t n_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t max_seq,
                                   float scale) noexcept {
    if (!q || !kc || !vc || !out || M == 0u || n_heads == 0u || n_kv_heads == 0u ||
        (n_heads % n_kv_heads) != 0u || head_dim == 0u || max_seq == 0u) {
        return -1;
    }
    const uint32_t gqa_group = n_heads / n_kv_heads;
    const float eff_scale = (scale != 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const uint32_t kv_total = std::min<uint32_t>(prefix_len + M, max_seq);
    std::vector<float> acc(head_dim);
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t mask = tree_mask_or_null ? tree_mask_or_null[m] : 0u;
        const uint32_t causal_lim = pos_ids_or_null ? pos_ids_or_null[m] : (prefix_len + m);
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const uint32_t kvh = h / gqa_group;
            const float* qr = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            float* dst = out + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m_cur = -3.402823466e+38f;
            float l_cur = 0.0f;
            bool first = true;
            for (uint32_t t = 0u; t < kv_total; ++t) {
                if (t >= prefix_len) {
                    if (tree_mask_or_null) {
                        const uint32_t bit = t - prefix_len;
                        if (bit >= 32u || ((mask >> bit) & 1u) == 0u) continue;
                    } else if (t > causal_lim) {
                        continue;
                    }
                }
                const float* kr = kc + (static_cast<size_t>(t) * n_kv_heads + kvh) * head_dim;
                const float* vr = vc + (static_cast<size_t>(t) * n_kv_heads + kvh) * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) dot += qr[d] * kr[d];
                const float sc = dot * eff_scale;
                float alpha = 0.0f;
                float p = 1.0f;
                if (first) {
                    m_cur = sc;
                    l_cur = 1.0f;
                    first = false;
                } else {
                    const float new_m = std::fmax(m_cur, sc);
                    const float dm = m_cur - new_m;
                    const float ds = sc - new_m;
                    alpha = (dm < -88.0f) ? 0.0f : std::exp(dm);
                    p = (ds < -88.0f) ? 0.0f : std::exp(ds);
                    l_cur = l_cur * alpha + p;
                    m_cur = new_m;
                }
                for (uint32_t d = 0u; d < head_dim; ++d) acc[d] = acc[d] * alpha + p * vr[d];
            }
            const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = acc[d] * inv_l;
        }
    }
    return 0;
}

static inline int lora_delta_add(const float* x,
                                 const float* a,
                                 const float* b,
                                 float* y,
                                 uint32_t M,
                                 uint32_t K,
                                 uint32_t N,
                                 uint32_t rank,
                                 float scale) noexcept {
    if (!x || !a || !b || !y || M == 0u || K == 0u || N == 0u || rank == 0u) return -1;
    std::vector<float> h(rank);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * K;
        float* yr = y + static_cast<size_t>(m) * N;
        for (uint32_t r = 0u; r < rank; ++r) {
            const float* ar = a + static_cast<size_t>(r) * K;
            float sum = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) sum += xr[k] * ar[k];
            h[r] = sum;
        }
        for (uint32_t n = 0u; n < N; ++n) {
            const float* br = b + static_cast<size_t>(n) * rank;
            float sum = 0.0f;
            for (uint32_t r = 0u; r < rank; ++r) sum += h[r] * br[r];
            yr[n] += scale * sum;
        }
    }
    return 0;
}

// ===== V4.1 OMNIPOTENCE CPU parity reference helpers =====

inline constexpr uint32_t kI2sBlockBytes = 36u;
inline constexpr uint32_t kI2sBlockElems = 128u;
inline constexpr uint32_t kNvfp4BlockBytes = 9u;
inline constexpr uint32_t kNvfp4BlockElems = 16u;

static inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24u;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0x0Fu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    if (e == 0x0Fu && m == 0x07u) return 0.0f;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        const float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return (s != 0u) ? -mag : mag;
    }
    const uint32_t bits = s | ((e + 120u) << 23u) | (m << 20u);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float trit_to_f32(uint32_t c) noexcept {
    if (c == 1u) return 1.0f;
    if (c == 2u) return -1.0f;
    return 0.0f;
}

static inline float i2s_dot_row_ref(const uint8_t* row_ptr, const float* x, uint32_t K) noexcept {
    const uint32_t nb = K >> 7u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(b) * kI2sBlockBytes;
        const uint32_t sb = rd_u32(bp + 32u);
        float sc = 0.0f;
        std::memcpy(&sc, &sb, sizeof(sc));
        if (!std::isfinite(sc)) sc = 0.0f;
        const float* x128 = x + (static_cast<size_t>(b) << 7u);
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint8_t q = bp[j];
            const uint32_t c0 = j << 2u;
            blk += trit_to_f32((static_cast<uint32_t>(q) >> 6u) & 3u) * x128[c0];
            blk += trit_to_f32((static_cast<uint32_t>(q) >> 4u) & 3u) * x128[c0 + 1u];
            blk += trit_to_f32((static_cast<uint32_t>(q) >> 2u) & 3u) * x128[c0 + 2u];
            blk += trit_to_f32(static_cast<uint32_t>(q) & 3u) * x128[c0 + 3u];
        }
        acc += sc * blk;
    }
    return acc;
}

static inline int i2s_gemv_m1(const uint8_t* w_i2s,
                              const float* x,
                              float* y,
                              uint32_t N,
                              uint32_t K,
                              const float* bias_or_null,
                              bool add_to_y) noexcept {
    if (!w_i2s || !x || !y || N == 0u || K == 0u || (K & 127u) != 0u) return -1;
    const size_t row_b = static_cast<size_t>(K >> 7u) * kI2sBlockBytes;
    for (uint32_t r = 0u; r < N; ++r) {
        float acc = i2s_dot_row_ref(w_i2s + static_cast<size_t>(r) * row_b, x, K);
        if (bias_or_null) acc += bias_or_null[r];
        if (add_to_y) y[r] += acc; else y[r] = acc;
    }
    return 0;
}

static inline float nvfp4_dot_row_ref(const uint8_t* row_ptr, const float* x, uint32_t K) noexcept {
    const uint32_t nb = K >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(b) * kNvfp4BlockBytes;
        const float sc = fp8_e4m3_to_f32(bp[8]);
        const float* x16 = x + (static_cast<size_t>(b) << 4u);
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t q = bp[j];
            blk += kMxfp4E2m1Lut[q & 0x0Fu] * x16[j * 2u];
            blk += kMxfp4E2m1Lut[q >> 4u] * x16[j * 2u + 1u];
        }
        acc += sc * blk;
    }
    return acc;
}

static inline int nvfp4_gemv_m1(const uint8_t* w_nvfp4,
                                const float* x,
                                float* y,
                                uint32_t N,
                                uint32_t K,
                                const float* bias_or_null,
                                bool add_to_y) noexcept {
    if (!w_nvfp4 || !x || !y || N == 0u || K == 0u || (K & 15u) != 0u) return -1;
    const size_t row_b = static_cast<size_t>(K >> 4u) * kNvfp4BlockBytes;
    for (uint32_t r = 0u; r < N; ++r) {
        float acc = nvfp4_dot_row_ref(w_nvfp4 + static_cast<size_t>(r) * row_b, x, K);
        if (bias_or_null) acc += bias_or_null[r];
        if (add_to_y) y[r] += acc; else y[r] = acc;
    }
    return 0;
}

static inline int fp8_block_gemm(const uint8_t* w_fp8,
                                 const float* block_scales,
                                 const float* x,
                                 float* y,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t block_r,
                                 uint32_t block_c,
                                 const float* bias_or_null,
                                 bool add_to_y) noexcept {
    if (!w_fp8 || !block_scales || !x || !y || M == 0u || N == 0u || K == 0u) return -1;
    const uint32_t br = (block_r == 0u) ? 128u : block_r;
    const uint32_t bc = (block_c == 0u) ? 128u : block_c;
    const size_t n_sc_cols = (static_cast<size_t>(K) + bc - 1u) / bc;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * K;
        float* yr = y + static_cast<size_t>(m) * N;
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* wr = w_fp8 + static_cast<size_t>(r) * K;
            const float* sr = block_scales + static_cast<size_t>(r / br) * n_sc_cols;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                const float raw_sc = sr[k / bc];
                const float sc = std::isfinite(raw_sc) ? raw_sc : 0.0f;
                acc += (fp8_e4m3_to_f32(wr[k]) * sc) * xr[k];
            }
            if (bias_or_null) acc += bias_or_null[r];
            if (add_to_y) yr[r] += acc; else yr[r] = acc;
        }
    }
    return 0;
}

static inline int quest_page_bounds(const float* k_pages,
                                    float* out_k_min,
                                    float* out_k_max,
                                    uint32_t num_pages,
                                    uint32_t page_size,
                                    uint32_t head_dim) noexcept {
    if (!k_pages || !out_k_min || !out_k_max || num_pages == 0u || page_size == 0u || head_dim == 0u) return -1;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        for (uint32_t d = 0u; d < head_dim; ++d) {
            const size_t base = (static_cast<size_t>(p) * page_size) * head_dim + d;
            bool valid = false;
            float mn = 0.0f;
            float mx = 0.0f;
            for (uint32_t t = 0u; t < page_size; ++t) {
                const float v = k_pages[base + static_cast<size_t>(t) * head_dim];
                if (!std::isnan(v)) {
                    if (!valid) { mn = v; mx = v; valid = true; }
                    else { mn = std::fmin(mn, v); mx = std::fmax(mx, v); }
                }
            }
            const size_t oi = static_cast<size_t>(p) * head_dim + d;
            out_k_min[oi] = mn;
            out_k_max[oi] = mx;
        }
    }
    return 0;
}

}  // namespace nexus_cuda_ref
