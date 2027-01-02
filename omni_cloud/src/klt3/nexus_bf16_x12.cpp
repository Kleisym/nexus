#include "klt3/nexus_bf16_x12.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>

#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <atomic>

#include "kernels/ggml_quant.hpp"
#ifndef NEXUS_PACK_DLL
#include "kernels/nexus_bf16_x12_moe_sm89.hpp"
#include "kernels/q2_0_moe_avx512.hpp"
#endif

namespace nexus::klt3 {

namespace {

struct ExpCount {
    uint64_t count = 0;
    uint8_t exp = 0;
};

bool encode_bf16_impl(const uint16_t* src_bf16,
                      uint32_t rows,
                      uint32_t cols,
                      uint8_t* dst_buf,
                      size_t dst_cap,
                      size_t* out_actual_bytes) noexcept {
    if (!src_bf16 || rows == 0u || cols == 0u || (cols % kNexusX12BlockElems) != 0u) {
        return false;
    }
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const uint32_t n_blocks_row = cols / kNexusX12BlockElems;

    // 1. Histogram of 8-bit BF16 exponents -> top-15 into exp_lut16[0..14]
    std::array<uint64_t, 256> hist{};
    for (size_t i = 0; i < numel; ++i) {
        const uint8_t e = static_cast<uint8_t>((src_bf16[i] >> 7u) & 0xFFu);
        ++hist[e];
    }
    std::array<ExpCount, 256> order{};
    for (uint32_t e = 0; e < 256u; ++e) {
        order[e] = ExpCount{hist[e], static_cast<uint8_t>(e)};
    }
    std::stable_sort(order.begin(), order.end(), [](const ExpCount& a, const ExpCount& b) noexcept {
        return a.count > b.count;
    });

    uint8_t exp_lut16[16]{};
    uint8_t inv_lut[256];
    std::memset(inv_lut, 15, sizeof(inv_lut));
    for (uint32_t i = 0; i < 15u; ++i) {
        exp_lut16[i] = order[i].exp;
        inv_lut[order[i].exp] = static_cast<uint8_t>(i);
    }
    exp_lut16[15] = 0u;

    // Exact escape count from histogram
    uint64_t n_esc64 = 0;
    for (uint32_t i = 15u; i < 256u; ++i) {
        n_esc64 += order[i].count;
    }
    if (n_esc64 > 0xFFFFFFFFull) return false;
    const uint32_t n_esc = static_cast<uint32_t>(n_esc64);

    const size_t pa_off = sizeof(NexusX12MatHeader);
    const size_t pa_bytes = nexus_x12_plane_a_bytes(rows, cols);
    const size_t pb_off = nexus_x12_align16(pa_off + pa_bytes);
    const size_t pb_bytes = nexus_x12_plane_b_bytes(rows, cols);
    const size_t ero_off = nexus_x12_align16(pb_off + pb_bytes);
    const size_t ero_bytes = nexus_x12_esc_row_off_bytes(rows);
    const size_t ed_off = nexus_x12_align16(ero_off + ero_bytes);
    const size_t min_total = nexus_x12_align16(ed_off + static_cast<size_t>(n_esc));

    if (out_actual_bytes) *out_actual_bytes = min_total;
    if (!dst_buf) return true;
    if (min_total > dst_cap) return false;

    std::memset(dst_buf, 0, dst_cap);

    NexusX12MatHeader hdr{};
    std::memcpy(hdr.magic, kNexusX12Magic, 4);
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.n_blocks_row = n_blocks_row;
    hdr.n_esc = n_esc;
    hdr.plane_a_off = static_cast<uint32_t>(pa_off);
    hdr.plane_b_off = static_cast<uint32_t>(pb_off);
    hdr.esc_row_off_off = static_cast<uint32_t>(ero_off);
    hdr.esc_delta_off = static_cast<uint32_t>(ed_off);
    hdr.total_bytes = static_cast<uint32_t>(dst_cap);
    hdr.flags = 0u;
    std::memcpy(hdr.exp_lut16, exp_lut16, 16);
    hdr.reserved = 0u;
    std::memcpy(dst_buf, &hdr, sizeof(hdr));

    uint8_t* plane_a = dst_buf + pa_off;
    uint8_t* plane_b = dst_buf + pb_off;
    auto* esc_row_off = reinterpret_cast<uint32_t*>(dst_buf + ero_off);
    uint8_t* esc_delta = dst_buf + ed_off;

    uint32_t esc_cur = 0u;
    for (uint32_t r = 0; r < rows; ++r) {
        esc_row_off[r] = esc_cur;
        const uint16_t* srow = src_bf16 + static_cast<size_t>(r) * cols;
        uint8_t* pa_row = plane_a + static_cast<size_t>(r) * cols;
        uint8_t* pb_row = plane_b + static_cast<size_t>(r) * (cols / 2u);

        for (uint32_t b = 0; b < n_blocks_row; ++b) {
            const uint16_t* sb = srow + static_cast<size_t>(b) * 32u;
            uint8_t* pab = pa_row + static_cast<size_t>(b) * 32u;
            uint8_t* pbb = pb_row + static_cast<size_t>(b) * 16u;
            uint8_t mlo[32];

            for (uint32_t j = 0; j < 32u; ++j) {
                const uint16_t u = sb[j];
                const uint8_t sign = static_cast<uint8_t>(u >> 15u);
                const uint8_t exp = static_cast<uint8_t>((u >> 7u) & 0xFFu);
                const uint8_t m_hi = static_cast<uint8_t>((u >> 4u) & 0x07u);
                const uint8_t m_lo = static_cast<uint8_t>(u & 0x0Fu);
                const uint8_t eidx = inv_lut[exp];
                pab[j] = static_cast<uint8_t>((sign << 7u) | (eidx << 3u) | m_hi);
                mlo[j] = m_lo;
                if (eidx == 15u) {
                    esc_delta[esc_cur++] = exp;
                }
            }
            // Split-half 4-bit nibble packing matching GPU/AVX2 decoders:
            // byte[i] = low nibble lane i | (high nibble lane i+16 << 4)
            for (uint32_t i = 0; i < 16u; ++i) {
                pbb[i] = static_cast<uint8_t>(mlo[i] | (mlo[i + 16u] << 4u));
            }
        }
    }
    esc_row_off[rows] = esc_cur;
    return (esc_cur == n_esc);
}

}  // namespace

bool nexus_x12_encode_bf16_compact(const uint16_t* src_bf16,
                                   uint32_t rows,
                                   uint32_t cols,
                                   std::vector<uint8_t>& out_blob) noexcept {
    size_t needed = 0;
    if (!encode_bf16_impl(src_bf16, rows, cols, nullptr, 0, &needed)) {
        return false;
    }
    try {
        out_blob.resize(needed);
    } catch (...) {
        return false;
    }
    return encode_bf16_impl(src_bf16, rows, cols, out_blob.data(), out_blob.size(), nullptr);
}

bool nexus_x12_encode_bf16_fixed(const uint16_t* src_bf16,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint8_t* dst_buf,
                                 size_t fixed_bytes) noexcept {
    if (!dst_buf || fixed_bytes < sizeof(NexusX12MatHeader)) return false;
    return encode_bf16_impl(src_bf16, rows, cols, dst_buf, fixed_bytes, nullptr);
}

bool nexus_x12_validate_header(const uint8_t* blob, size_t blob_bytes) noexcept {
    if (!blob || blob_bytes < sizeof(NexusX12MatHeader)) return false;
    NexusX12MatHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    if (std::memcmp(hdr.magic, kNexusX12Magic, 4) != 0) return false;
    if (hdr.rows == 0u || hdr.cols == 0u || (hdr.cols % kNexusX12BlockElems) != 0u) return false;
    if (hdr.rows == UINT32_MAX) return false;
    if (hdr.n_blocks_row != hdr.cols / kNexusX12BlockElems) return false;
    if (hdr.plane_a_off < sizeof(NexusX12MatHeader) ||
        hdr.plane_b_off < sizeof(NexusX12MatHeader) ||
        hdr.esc_row_off_off < sizeof(NexusX12MatHeader) ||
        hdr.esc_delta_off < sizeof(NexusX12MatHeader)) {
        return false;
    }
    if (hdr.cols > (static_cast<size_t>(-1) / static_cast<size_t>(hdr.rows))) return false;
    const size_t pa_bytes = nexus_x12_plane_a_bytes(hdr.rows, hdr.cols);
    const size_t pb_bytes = nexus_x12_plane_b_bytes(hdr.rows, hdr.cols);
    const size_t ero_count = static_cast<size_t>(hdr.rows) + 1u;
    if (ero_count > (static_cast<size_t>(-1) / sizeof(uint32_t))) return false;
    const size_t ero_bytes = ero_count * sizeof(uint32_t);
    const size_t ed_bytes = static_cast<size_t>(hdr.n_esc);

    if (hdr.plane_a_off > blob_bytes || pa_bytes > blob_bytes - hdr.plane_a_off) return false;
    if (hdr.plane_b_off > blob_bytes || pb_bytes > blob_bytes - hdr.plane_b_off) return false;
    if (hdr.esc_row_off_off > blob_bytes || ero_bytes > blob_bytes - hdr.esc_row_off_off) return false;
    if (hdr.esc_delta_off > blob_bytes || ed_bytes > blob_bytes - hdr.esc_delta_off) return false;

    const uint8_t* ero_ptr = blob + hdr.esc_row_off_off;
    uint32_t prev = 0u;
    for (size_t r = 0u; r < ero_count; ++r) {
        uint32_t cur = 0u;
        std::memcpy(&cur, ero_ptr + r * sizeof(uint32_t), sizeof(uint32_t));
        if (r == 0u && cur != 0u) return false;
        if (cur < prev || cur > hdr.n_esc) return false;
        prev = cur;
    }
    if (prev != hdr.n_esc) return false;
    return true;
}

bool nexus_x12_decode_bf16(const uint8_t* blob,
                           size_t blob_bytes,
                           uint16_t* dst_bf16,
                           size_t dst_elems) noexcept {
    if (!dst_bf16 || !nexus_x12_validate_header(blob, blob_bytes)) return false;
    NexusX12MatHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    const size_t numel = static_cast<size_t>(hdr.rows) * static_cast<size_t>(hdr.cols);
    if (dst_elems < numel) return false;

    const uint8_t* plane_a = blob + hdr.plane_a_off;
    const uint8_t* plane_b = blob + hdr.plane_b_off;
    const auto* esc_row_off = reinterpret_cast<const uint32_t*>(blob + hdr.esc_row_off_off);
    const uint8_t* esc_delta = blob + hdr.esc_delta_off;

    for (uint32_t r = 0; r < hdr.rows; ++r) {
        uint32_t esc_cur = esc_row_off[r];
        const uint8_t* pa_row = plane_a + static_cast<size_t>(r) * hdr.cols;
        const uint8_t* pb_row = plane_b + static_cast<size_t>(r) * (hdr.cols / 2u);
        uint16_t* drow = dst_bf16 + static_cast<size_t>(r) * hdr.cols;

        for (uint32_t b = 0; b < hdr.n_blocks_row; ++b) {
            const uint8_t* pab = pa_row + static_cast<size_t>(b) * 32u;
            const uint8_t* pbb = pb_row + static_cast<size_t>(b) * 16u;
            uint16_t* db = drow + static_cast<size_t>(b) * 32u;
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint8_t c = pab[j];
                const uint32_t eidx = (c >> 3u) & 0x0Fu;
                const uint32_t e_val = (eidx == 15u) ? esc_delta[esc_cur++] : hdr.exp_lut16[eidx];
                const uint8_t pb = pbb[j & 15u];
                const uint32_t m_lo = (j < 16u) ? (pb & 0x0Fu) : (pb >> 4u);
                const uint32_t s = static_cast<uint32_t>(c >> 7u) << 15u;
                const uint32_t m_val = ((static_cast<uint32_t>(c) & 7u) << 4u) | m_lo;
                db[j] = static_cast<uint16_t>(s | (e_val << 7u) | m_val);
            }
        }
    }
    return true;
}

bool nexus_x12_gemm_ref(const uint8_t* blob,
                        const float* X,
                        float* Y,
                        int M,
                        int N,
                        int K,
                        bool accumulate) noexcept {
    if (!blob || !X || !Y || M <= 0 || N <= 0 || K <= 0) return false;
    NexusX12MatHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    if (std::memcmp(hdr.magic, kNexusX12Magic, 4) != 0 ||
        static_cast<int>(hdr.rows) != N || static_cast<int>(hdr.cols) != K) {
        return false;
    }
    const uint8_t* plane_a = blob + hdr.plane_a_off;
    const uint8_t* plane_b = blob + hdr.plane_b_off;
    const auto* esc_row_off = reinterpret_cast<const uint32_t*>(blob + hdr.esc_row_off_off);
    const uint8_t* esc_delta = blob + hdr.esc_delta_off;

    for (int r = 0; r < N; ++r) {
        const uint8_t* pa_row = plane_a + static_cast<size_t>(r) * hdr.cols;
        const uint8_t* pb_row = plane_b + static_cast<size_t>(r) * (hdr.cols / 2u);
        for (int m = 0; m < M; ++m) {
            const float* xm = X + static_cast<size_t>(m) * K;
            uint32_t esc_cur = esc_row_off[r];
            float acc = 0.0f;
            for (uint32_t b = 0; b < hdr.n_blocks_row; ++b) {
                const uint8_t* pab = pa_row + static_cast<size_t>(b) * 32u;
                const uint8_t* pbb = pb_row + static_cast<size_t>(b) * 16u;
                const float* xb = xm + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0; j < 32u; ++j) {
                    const uint8_t c = pab[j];
                    const uint32_t eidx = (c >> 3u) & 0x0Fu;
                    const uint32_t e_val = (eidx == 15u) ? esc_delta[esc_cur++] : hdr.exp_lut16[eidx];
                    const uint8_t pb = pbb[j & 15u];
                    const uint32_t m_lo = (j < 16u) ? (pb & 0x0Fu) : (pb >> 4u);
                    const uint16_t u = static_cast<uint16_t>(
                        (static_cast<uint32_t>(c >> 7u) << 15u) |
                        (e_val << 7u) |
                        ((static_cast<uint32_t>(c) & 7u) << 4u) |
                        m_lo);
                    acc = std::fma(kernels::bf16_bits_to_f32(u), xb[j], acc);
                }
            }
            float& dst = Y[static_cast<size_t>(m) * N + r];
            dst = accumulate ? (dst + acc) : acc;
        }
    }
    return true;
}

bool nexus_x12_v3_encode_from_nx12(const uint8_t* nx12_blob,
                                   size_t nx12_bytes,
                                   std::vector<uint8_t>& out_v3) noexcept {
    if (!nexus_x12_validate_header(nx12_blob, nx12_bytes)) return false;
    NexusX12MatHeader src_hdr{};
    std::memcpy(&src_hdr, nx12_blob, sizeof(src_hdr));
    const uint32_t rows = src_hdr.rows;
    const uint32_t cols = src_hdr.cols;
    const uint32_t n_blk = src_hdr.n_blocks_row;
    const size_t blk_bytes = static_cast<size_t>(rows) * static_cast<size_t>(n_blk) * 48u;
    const size_t ero_off = nexus_x12_align16(sizeof(NexusX12V3Header) + blk_bytes);
    const size_t ero_bytes = nexus_x12_esc_row_off_bytes(rows);
    const size_t ed_off = nexus_x12_align16(ero_off + ero_bytes);
    const size_t total = nexus_x12_align16(ed_off + static_cast<size_t>(src_hdr.n_esc));
    try {
        out_v3.assign(total, 0u);
    } catch (...) {
        return false;
    }
    NexusX12V3Header vh{};
    std::memcpy(vh.magic, kNexusX12V3Magic, 4);
    vh.rows = rows;
    vh.cols = cols;
    vh.n_blocks_row = n_blk;
    vh.n_esc = src_hdr.n_esc;
    vh.blk_data_off = sizeof(NexusX12V3Header);
    vh.esc_row_off_off = static_cast<uint32_t>(ero_off);
    vh.esc_delta_off = static_cast<uint32_t>(ed_off);
    vh.total_bytes = static_cast<uint32_t>(total);
    vh.flags = 1u;
    std::memcpy(vh.exp_lut16, src_hdr.exp_lut16, 16u);
    std::memcpy(out_v3.data(), &vh, sizeof(vh));

    const uint8_t* src_pa = nx12_blob + src_hdr.plane_a_off;
    const uint8_t* src_pb = nx12_blob + src_hdr.plane_b_off;
    const uint8_t* src_ero_b = nx12_blob + src_hdr.esc_row_off_off;
    const uint8_t* src_ed = nx12_blob + src_hdr.esc_delta_off;

    uint8_t* dst_blk = out_v3.data() + vh.blk_data_off;
    auto* dst_ero = reinterpret_cast<uint32_t*>(out_v3.data() + vh.esc_row_off_off);
    uint8_t* dst_ed = out_v3.data() + vh.esc_delta_off;

    // Swizzle map: pa_v3[0..7]=0..7, [8..15]=16..23, [16..23]=8..15, [24..31]=24..31
    // so AVX2 unpacklo/unpackhi yield linear [0..7|8..15] and [16..23|24..31].
    static constexpr uint8_t kSwizMap[32] = {
        0, 1, 2, 3, 4, 5, 6, 7,
        16, 17, 18, 19, 20, 21, 22, 23,
        8, 9, 10, 11, 12, 13, 14, 15,
        24, 25, 26, 27, 28, 29, 30, 31
    };

    uint32_t dst_esc_cur = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        dst_ero[r] = dst_esc_cur;
        uint32_t src_esc_cur = 0u;
        std::memcpy(&src_esc_cur, src_ero_b + static_cast<size_t>(r) * 4u, 4u);
        const uint8_t* pa_row = src_pa + static_cast<size_t>(r) * cols;
        const uint8_t* pb_row = src_pb + static_cast<size_t>(r) * (cols / 2u);
        uint8_t* out_row = dst_blk + static_cast<size_t>(r) * static_cast<size_t>(n_blk) * 48u;

        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint8_t* pab = pa_row + static_cast<size_t>(b) * 32u;
            const uint8_t* pbb = pb_row + static_cast<size_t>(b) * 16u;
            uint8_t* out_pa = out_row + static_cast<size_t>(b) * 48u;
            uint8_t* out_pb = out_pa + 32u;

            uint8_t mlo[32];
            uint8_t esc_lin[32];
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint8_t bv = pbb[i];
                mlo[i] = static_cast<uint8_t>(bv & 0x0Fu);
                mlo[i + 16u] = static_cast<uint8_t>((bv >> 4u) & 0x0Fu);
            }
            if (src_hdr.n_esc != 0u) {
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t c = pab[j];
                    esc_lin[j] = (((c >> 3u) & 0x0Fu) == 15u) ? src_ed[src_esc_cur++] : 0u;
                }
            }
            for (uint32_t idx = 0u; idx < 32u; ++idx) {
                const uint8_t lin = kSwizMap[idx];
                const uint8_t c = pab[lin];
                out_pa[idx] = c;
                if (src_hdr.n_esc != 0u && (((c >> 3u) & 0x0Fu) == 15u)) {
                    dst_ed[dst_esc_cur++] = esc_lin[lin];
                }
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                out_pb[i]      = static_cast<uint8_t>(mlo[i]       | (mlo[i + 8u]  << 4u));
                out_pb[i + 8u] = static_cast<uint8_t>(mlo[i + 16u] | (mlo[i + 24u] << 4u));
            }
        }
    }
    dst_ero[rows] = dst_esc_cur;
    return (dst_esc_cur == src_hdr.n_esc);
}

bool run_nexus_x12_cpu_tests(std::string* report_out) {
    std::ostringstream oss;
    bool all_ok = true;
    auto ck = [&](bool cond, const char* name) {
        oss << "  [" << (cond ? "PASS" : "FAIL") << "] " << name << "\n";
        if (!cond) all_ok = false;
    };

    // T1: Exhaustive ALL 65,536 IEEE-754 BF16 bit patterns (256 x 256) bit-exact roundtrip!
    {
        std::vector<uint16_t> all_bf16(65536u);
        for (uint32_t i = 0; i < 65536u; ++i) all_bf16[i] = static_cast<uint16_t>(i);
        std::vector<uint8_t> blob;
        const bool enc_ok = nexus_x12_encode_bf16_compact(all_bf16.data(), 256u, 256u, blob);
        std::vector<uint16_t> dec(65536u, 0u);
        const bool dec_ok = enc_ok && nexus_x12_decode_bf16(blob.data(), blob.size(), dec.data(), dec.size());
        const bool exact = dec_ok && (std::memcmp(all_bf16.data(), dec.data(), 65536u * 2u) == 0);
        ck(exact, "NX12.1 Exhaustive 65,536/65,536 BF16 bit-patterns roundtrip (memcmp == 0)");
    }

    // T2: Realistic neural weight distribution (narrow exponents + rare outliers) compact & fixed-slot
    {
        const uint32_t rows = 128u, cols = 256u;
        std::vector<uint16_t> w(rows * cols);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        for (size_t i = 0; i < w.size(); ++i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const float f = (i % 5000 == 0)
                                ? 12.5f  // rare outlier exponent -> tests CSR escape path!
                                : (static_cast<float>(static_cast<int32_t>((rng >> 40) & 0xFFFF) - 32768) / 32768.0f) * 0.08f;
            w[i] = kernels::f32_to_bf16_bits(f);
        }
        std::vector<uint8_t> compact;
        ck(nexus_x12_encode_bf16_compact(w.data(), rows, cols, compact), "NX12.2 Compact encode");
        const double bpw = static_cast<double>(compact.size()) * 8.0 / static_cast<double>(w.size());
        ck(bpw < 12.4, "NX12.3 Compact compression ratio (~12.02 bpw < 12.4 bpw)");

        const size_t fbytes = nexus_x12_moe_matrix_fixed_bytes(rows, cols);
        std::vector<uint8_t> fixed(fbytes);
        ck(nexus_x12_encode_bf16_fixed(w.data(), rows, cols, fixed.data(), fbytes), "NX12.4 Fixed-slot MoE encode");

        std::vector<uint16_t> dec_c(w.size()), dec_f(w.size());
        ck(nexus_x12_decode_bf16(compact.data(), compact.size(), dec_c.data(), dec_c.size()) &&
               std::memcmp(w.data(), dec_c.data(), w.size() * 2u) == 0 &&
               nexus_x12_decode_bf16(fixed.data(), fixed.size(), dec_f.data(), dec_f.size()) &&
               std::memcmp(w.data(), dec_f.data(), w.size() * 2u) == 0,
           "NX12.5 Compact & fixed-slot decode bit-exact (memcmp == 0)");

        // T3: GEMM parity vs raw BF16 reference (max_abs_diff == 0.0)
        const int M = 4;
        std::vector<float> X(static_cast<size_t>(M) * cols);
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.19f);
        std::vector<float> y_x12(static_cast<size_t>(M) * rows, 0.0f);
        std::vector<float> y_ref(static_cast<size_t>(M) * rows, 0.0f);
        ck(nexus_x12_gemm_ref(compact.data(), X.data(), y_x12.data(), M, rows, cols, false), "NX12.6 GEMM ref run");
        for (int m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < cols; ++c) {
                    acc = std::fma(kernels::bf16_bits_to_f32(w[r * cols + c]), X[m * cols + c], acc);
                }
                y_ref[m * rows + r] = acc;
            }
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(y_x12[i] - y_ref[i]));
        }
        ck(max_err == 0.0f, "NX12.7 GEMM exact bit-identical parity vs raw BF16 (max_err == 0.0)");

#if !defined(NEXUS_PACK_DLL) && defined(NEXUS_ENABLE_AVX512_KERNELS)
        // T4: AVX-512 vs Scalar MoE parity (2-row/4-row register-blocked + n_toks=1,2,4) on AVX-512 hosts
        if (kernels::cpu_supports_avx512_nexus()) {
            const int H = 256, F = 128;
            std::vector<uint16_t> wg(F * H), wu(F * H), wd(H * F);
            for (size_t i = 0; i < wg.size(); ++i) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                const float f1 = (i % 1024 == 0) ? 9.5f : (static_cast<float>(static_cast<int32_t>((rng >> 40) & 0xFFFF) - 32768) / 32768.0f) * 0.1f;
                wg[i] = kernels::f32_to_bf16_bits(f1);
                wu[i] = kernels::f32_to_bf16_bits(f1 * -0.7f + 0.01f);
            }
            for (size_t i = 0; i < wd.size(); ++i) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                const float f2 = (i % 1024 == 0) ? -11.25f : (static_cast<float>(static_cast<int32_t>((rng >> 40) & 0xFFFF) - 32768) / 32768.0f) * 0.1f;
                wd[i] = kernels::f32_to_bf16_bits(f2);
            }
            std::vector<uint8_t> bg, bu, bd;
            nexus_x12_encode_bf16_compact(wg.data(), F, H, bg);
            nexus_x12_encode_bf16_compact(wu.data(), F, H, bu);
            nexus_x12_encode_bf16_compact(wd.data(), H, F, bd);

            float max_avx_err = 0.0f;
            double avx_dot = 0.0, avx_na = 0.0, avx_nb = 0.0;
            for (int nt : {1, 2, 4}) {
                std::vector<float> xm(nt * H);
                // Use BF16-representable activations so vdpbf16ps vs FP32 scalar checks bit-level permutation parity!
                for (size_t i = 0; i < xm.size(); ++i) {
                    xm[i] = kernels::bf16_bits_to_f32(kernels::f32_to_bf16_bits(std::sin(static_cast<float>(i) * 0.17f)));
                }
                std::vector<float> isca(nt * F, 0.0f), iavx(nt * F, 0.0f);
                std::vector<float> ysca(nt * H, 0.0f), yavx(nt * H, 0.0f);
                std::vector<const float*> xp(nt), ip_sc(nt), ip_av(nt);
                std::vector<float*> ipm_sc(nt), ipm_av(nt), yp_sc(nt), yp_av(nt);
                std::vector<float> wts(nt, 0.625f);
                for (int t = 0; t < nt; ++t) {
                    xp[t] = xm.data() + t * H;
                    ipm_sc[t] = isca.data() + t * F; ip_sc[t] = ipm_sc[t];
                    ipm_av[t] = iavx.data() + t * F; ip_av[t] = ipm_av[t];
                    yp_sc[t] = ysca.data() + t * H;
                    yp_av[t] = yavx.data() + t * H;
                }
                kernels::nexus_x12_expert_gate_up_swiglu_batch_scalar(bg.data(), bu.data(), xp.data(), ipm_sc.data(), nt, H, 0, F);
                kernels::nexus_x12_expert_gate_up_swiglu_batch_avx512(bg.data(), bu.data(), xp.data(), ipm_av.data(), nt, H, 0, F);
                for (size_t i = 0; i < isca.size(); ++i) {
                    max_avx_err = std::max(max_avx_err, std::fabs(isca[i] - iavx[i]));
                }
                kernels::nexus_x12_expert_down_batch_scalar(bd.data(), ip_sc.data(), wts.data(), yp_sc.data(), nt, F, 0, H, true);
                kernels::nexus_x12_expert_down_batch_avx512(bd.data(), ip_av.data(), wts.data(), yp_av.data(), nt, F, 0, H, true);
                for (size_t i = 0; i < ysca.size(); ++i) {
                    avx_dot += static_cast<double>(ysca[i]) * static_cast<double>(yavx[i]);
                    avx_na += static_cast<double>(ysca[i]) * static_cast<double>(ysca[i]);
                    avx_nb += static_cast<double>(yavx[i]) * static_cast<double>(yavx[i]);
                }
            }
            const double avx_cos = (avx_na > 0.0 && avx_nb > 0.0) ? (avx_dot / (std::sqrt(avx_na) * std::sqrt(avx_nb))) : 0.0;
            oss << "  [INFO] NX12.8 AVX-512/BF16 vs Scalar MoE (nt=1,2,4) gate_up_err=" << max_avx_err
                << " full_cos=" << avx_cos << "\n";
            ck(max_avx_err < 1e-4f && avx_cos >= 0.99995, "NX12.8 Zen4 AVX-512/BF16 MoE parity vs scalar");
        }
#endif
    }

    if (report_out) *report_out = oss.str();
    return all_ok;
}

}  // namespace nexus::klt3

namespace nexus::kernels {

// Baseline (non-AVX2 / non-AVX-512) runtime CPUID helpers safe on any x86-64 CPU.
bool cpu_supports_avx2_fma() noexcept {
    static std::atomic<int> cached{0};
    const int v = cached.load(std::memory_order_relaxed);
    if (v != 0) return (v == 2);
    bool has = false;
#if defined(_MSC_VER)
    int regs[4]{0, 0, 0, 0};
    __cpuidex(regs, 0, 0);
    if (regs[0] >= 7) {
        int r1[4]{0, 0, 0, 0};
        __cpuidex(r1, 1, 0);
        const bool os_avx = ((r1[2] & (1 << 27)) != 0) && ((_xgetbv(0) & 0x6) == 0x6);
        const bool fma = (r1[2] & (1 << 12)) != 0;
        int r7[4]{0, 0, 0, 0};
        __cpuidex(r7, 7, 0);
        const bool avx2 = (r7[1] & (1 << 5)) != 0;
        has = os_avx && fma && avx2;
    }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    cached.store(has ? 2 : 1, std::memory_order_relaxed);
    return has;
}

bool cpu_supports_avx512_nexus() noexcept {
    static std::atomic<int> cached{0};
    const int v = cached.load(std::memory_order_relaxed);
    if (v != 0) return (v == 2);
    bool has = false;
#if defined(_MSC_VER)
    int regs[4]{0, 0, 0, 0};
    __cpuidex(regs, 0, 0);
    if (regs[0] >= 7) {
        int r1[4]{0, 0, 0, 0};
        __cpuidex(r1, 1, 0);
        const bool os_avx512 = ((r1[2] & (1 << 27)) != 0) && ((_xgetbv(0) & 0xE6) == 0xE6);
        int r7[4]{0, 0, 0, 0};
        __cpuidex(r7, 7, 0);
        const bool avx512f = (r7[1] & (1 << 16)) != 0;
        const bool avx512bw = (r7[1] & (1 << 30)) != 0;
        const bool avx512vl = (r7[1] & (1 << 31)) != 0;
        has = os_avx512 && avx512f && avx512bw && avx512vl;
    }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    has = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
#endif
    cached.store(has ? 2 : 1, std::memory_order_relaxed);
    return has;
}

bool cpu_supports_avx512_bf16() noexcept {
    static std::atomic<int> cached{0};
    const int v = cached.load(std::memory_order_relaxed);
    if (v != 0) return (v == 2);
    bool has = false;
    if (cpu_supports_avx512_nexus()) {
#if defined(_MSC_VER)
        int r7_0[4]{0, 0, 0, 0};
        __cpuidex(r7_0, 7, 0);
        if (r7_0[0] >= 1) {
            int r7_1[4]{0, 0, 0, 0};
            __cpuidex(r7_1, 7, 1);
            // CPUID.(EAX=7, ECX=1):EAX[bit 5] == AVX512_BF16
            has = ((r7_1[0] & (1 << 5)) != 0);
        }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
        has = __builtin_cpu_supports("avx512bf16");
#endif
    }
    cached.store(has ? 2 : 1, std::memory_order_relaxed);
    return has;
}

void nexus_x12_expert_gate_up_swiglu_batch_scalar(const uint8_t* gate_nx12,
                                                  const uint8_t* up_nx12,
                                                  const float* const* x_ptrs,
                                                  float* const* inter_ptrs,
                                                  int n_toks,
                                                  int hidden_dim,
                                                  int ffn_begin,
                                                  int ffn_end) noexcept {
    using namespace nexus::klt3;
    if (!gate_nx12 || !up_nx12 || n_toks <= 0 || ffn_begin >= ffn_end) return;
    NexusX12MatHeader ghdr{}, uhdr{};
    std::memcpy(&ghdr, gate_nx12, sizeof(ghdr));
    std::memcpy(&uhdr, up_nx12, sizeof(uhdr));
    const uint32_t n_blk = static_cast<uint32_t>(hidden_dim) / kNexusX12BlockElems;
    const auto* g_ero = reinterpret_cast<const uint32_t*>(gate_nx12 + ghdr.esc_row_off_off);
    const uint8_t* g_ed = gate_nx12 + ghdr.esc_delta_off;
    const auto* u_ero = reinterpret_cast<const uint32_t*>(up_nx12 + uhdr.esc_row_off_off);
    const uint8_t* u_ed = up_nx12 + uhdr.esc_delta_off;
    auto u16_to_f32 = [](uint16_t u) noexcept -> float {
        const uint32_t bits = static_cast<uint32_t>(u) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    };

    for (int r = ffn_begin; r < ffn_end; ++r) {
        const uint8_t* gpa = gate_nx12 + ghdr.plane_a_off + static_cast<size_t>(r) * hidden_dim;
        const uint8_t* gpb = gate_nx12 + ghdr.plane_b_off + static_cast<size_t>(r) * (hidden_dim / 2);
        const uint8_t* upa = up_nx12 + uhdr.plane_a_off + static_cast<size_t>(r) * hidden_dim;
        const uint8_t* upb = up_nx12 + uhdr.plane_b_off + static_cast<size_t>(r) * (hidden_dim / 2);

        for (int t0 = 0; t0 < n_toks; t0 += 4) {
            const int cnt = std::min(4, n_toks - t0);
            float ga[4] = {}, ua[4] = {};
            uint32_t ge = g_ero[r];
            uint32_t ue = u_ero[r];
            for (uint32_t b = 0; b < n_blk; ++b) {
                const uint8_t* gpab = gpa + b * 32u;
                const uint8_t* gpbb = gpb + b * 16u;
                const uint8_t* upab = upa + b * 32u;
                const uint8_t* upbb = upb + b * 16u;
                const int col0 = static_cast<int>(b * 32u);
                for (uint32_t j = 0; j < 32u; ++j) {
                    const uint8_t gc = gpab[j];
                    const uint32_t gei = (gc >> 3u) & 0x0Fu;
                    const uint32_t gev = (gei == 15u) ? g_ed[ge++] : ghdr.exp_lut16[gei];
                    const uint8_t gpb_v = gpbb[j & 15u];
                    const uint32_t gml = (j < 16u) ? (gpb_v & 0x0Fu) : (gpb_v >> 4u);
                    const float wg = u16_to_f32(static_cast<uint16_t>(
                        (static_cast<uint32_t>(gc >> 7u) << 15u) | (gev << 7u) | ((gc & 7u) << 4u) | gml));

                    const uint8_t uc = upab[j];
                    const uint32_t uei = (uc >> 3u) & 0x0Fu;
                    const uint32_t uev = (uei == 15u) ? u_ed[ue++] : uhdr.exp_lut16[uei];
                    const uint8_t upb_v = upbb[j & 15u];
                    const uint32_t uml = (j < 16u) ? (upb_v & 0x0Fu) : (upb_v >> 4u);
                    const float wu = u16_to_f32(static_cast<uint16_t>(
                        (static_cast<uint32_t>(uc >> 7u) << 15u) | (uev << 7u) | ((uc & 7u) << 4u) | uml));

                    for (int k = 0; k < cnt; ++k) {
                        const float xv = x_ptrs[t0 + k][col0 + j];
                        ga[k] = std::fma(wg, xv, ga[k]);
                        ua[k] = std::fma(wu, xv, ua[k]);
                    }
                }
            }
            for (int k = 0; k < cnt; ++k) {
                const float sg = ga[k] / (1.0f + std::exp(-ga[k]));
                inter_ptrs[t0 + k][r] = sg * ua[k];
            }
        }
    }
}

void nexus_x12_expert_down_batch_scalar(const uint8_t* down_nx12,
                                        const float* const* inter_ptrs,
                                        const float* weights,
                                        float* const* y_ptrs,
                                        int n_toks,
                                        int ffn_dim,
                                        int h_begin,
                                        int h_end,
                                        bool overwrite) noexcept {
    using namespace nexus::klt3;
    if (!down_nx12 || n_toks <= 0 || h_begin >= h_end) return;
    NexusX12MatHeader dhdr{};
    std::memcpy(&dhdr, down_nx12, sizeof(dhdr));
    const uint32_t n_blk = static_cast<uint32_t>(ffn_dim) / kNexusX12BlockElems;
    const auto* d_ero = reinterpret_cast<const uint32_t*>(down_nx12 + dhdr.esc_row_off_off);
    const uint8_t* d_ed = down_nx12 + dhdr.esc_delta_off;
    auto u16_to_f32 = [](uint16_t u) noexcept -> float {
        const uint32_t bits = static_cast<uint32_t>(u) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    };

    for (int r = h_begin; r < h_end; ++r) {
        const uint8_t* dpa = down_nx12 + dhdr.plane_a_off + static_cast<size_t>(r) * ffn_dim;
        const uint8_t* dpb = down_nx12 + dhdr.plane_b_off + static_cast<size_t>(r) * (ffn_dim / 2);

        for (int t0 = 0; t0 < n_toks; t0 += 4) {
            const int cnt = std::min(4, n_toks - t0);
            float acc[4] = {};
            uint32_t de = d_ero[r];
            for (uint32_t b = 0; b < n_blk; ++b) {
                const uint8_t* dpab = dpa + b * 32u;
                const uint8_t* dpbb = dpb + b * 16u;
                const int col0 = static_cast<int>(b * 32u);
                for (uint32_t j = 0; j < 32u; ++j) {
                    const uint8_t dc = dpab[j];
                    const uint32_t dei = (dc >> 3u) & 0x0Fu;
                    const uint32_t dev = (dei == 15u) ? d_ed[de++] : dhdr.exp_lut16[dei];
                    const uint8_t dpb_v = dpbb[j & 15u];
                    const uint32_t dml = (j < 16u) ? (dpb_v & 0x0Fu) : (dpb_v >> 4u);
                    const float wd = u16_to_f32(static_cast<uint16_t>(
                        (static_cast<uint32_t>(dc >> 7u) << 15u) | (dev << 7u) | ((dc & 7u) << 4u) | dml));
                    for (int k = 0; k < cnt; ++k) {
                        acc[k] = std::fma(wd, inter_ptrs[t0 + k][col0 + j], acc[k]);
                    }
                }
            }
            for (int k = 0; k < cnt; ++k) {
                const float val = weights[t0 + k] * acc[k];
                if (overwrite) {
                    y_ptrs[t0 + k][r] = val;
                } else {
                    y_ptrs[t0 + k][r] += val;
                }
            }
        }
    }
}

}  // namespace nexus::kernels
