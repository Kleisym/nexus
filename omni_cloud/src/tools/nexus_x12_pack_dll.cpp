#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "klt3/crc32_sha256.hpp"
#include "klt3/nexus_bf16_x12.hpp"

#ifdef _WIN32
#define NX12_EXPORT __declspec(dllexport)
#else
#define NX12_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

NX12_EXPORT uint32_t nexus_x12_expert_slot_bytes_c(uint32_t H, uint32_t F) noexcept {
    return static_cast<uint32_t>(koliti::klt3::nexus_x12_expert_total_bytes(H, F));
}

NX12_EXPORT uint32_t nexus_x12_gate_slot_bytes_c(uint32_t H, uint32_t F) noexcept {
    return static_cast<uint32_t>(koliti::klt3::nexus_x12_gate_bytes(H, F));
}

NX12_EXPORT uint32_t nexus_x12_down_slot_bytes_c(uint32_t H, uint32_t F) noexcept {
    return static_cast<uint32_t>(koliti::klt3::nexus_x12_down_bytes(H, F));
}

NX12_EXPORT uint32_t nexus_x12_crc32_c(const uint8_t* data, uint64_t len) noexcept {
    if (!data || len == 0u) return 0u;
    uint32_t crc = 0u;
    constexpr uint64_t kChunk = 64ull * 1024ull * 1024ull;
    uint64_t off = 0u;
    while (off < len) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, len - off));
        crc = koliti::klt3::crc32_update(crc, data + off, n);
        off += n;
    }
    return crc;
}

NX12_EXPORT uint32_t nexus_x12_crc32_update_c(uint32_t prev_crc, const uint8_t* data, uint64_t len) noexcept {
    if (!data || len == 0u) return prev_crc;
    uint32_t crc = prev_crc;
    constexpr uint64_t kChunk = 64ull * 1024ull * 1024ull;
    uint64_t off = 0u;
    while (off < len) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, len - off));
        crc = koliti::klt3::crc32_update(crc, data + off, n);
        off += n;
    }
    return crc;
}

NX12_EXPORT int32_t nexus_x12_pack_gate_up_bf16_c(
    const uint16_t* gate_up_bf16,
    uint32_t n_experts,
    uint32_t H,
    uint32_t F,
    uint8_t* out_gu_slots,
    int32_t num_threads,
    int32_t verify_roundtrip) noexcept {
    if (!gate_up_bf16 || !out_gu_slots || n_experts == 0u || H == 0u || F == 0u) return -1;
    const size_t gate_elems = static_cast<size_t>(F) * static_cast<size_t>(H);
    const size_t gate_up_stride = 2u * gate_elems;
    const size_t gate_slot_b = koliti::klt3::nexus_x12_gate_bytes(H, F);
    const size_t gu_slot_b = 2u * gate_slot_b;

    unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    uint32_t nt = (num_threads > 0) ? static_cast<uint32_t>(num_threads) : std::min<uint32_t>(hw, 16u);
    nt = std::max<uint32_t>(1u, std::min<uint32_t>(nt, n_experts));

    std::atomic<uint32_t> next_e{0u};
    std::atomic<int32_t> err_code{0};

    auto worker = [&]() {
        std::vector<uint16_t> verify_buf;
        if (verify_roundtrip != 0) verify_buf.resize(gate_elems);
        for (;;) {
            if (err_code.load(std::memory_order_relaxed) != 0) return;
            const uint32_t e = next_e.fetch_add(1u, std::memory_order_relaxed);
            if (e >= n_experts) return;
            const uint16_t* g_ptr = gate_up_bf16 + static_cast<size_t>(e) * gate_up_stride;
            const uint16_t* u_ptr = g_ptr + gate_elems;
            uint8_t* dst = out_gu_slots + static_cast<size_t>(e) * gu_slot_b;
            if (!koliti::klt3::nexus_x12_encode_bf16_fixed(g_ptr, F, H, dst, gate_slot_b)) {
                err_code.store(-10, std::memory_order_relaxed);
                return;
            }
            if (!koliti::klt3::nexus_x12_encode_bf16_fixed(u_ptr, F, H, dst + gate_slot_b, gate_slot_b)) {
                err_code.store(-11, std::memory_order_relaxed);
                return;
            }
            if (verify_roundtrip != 0) {
                if (!koliti::klt3::nexus_x12_decode_bf16(dst, gate_slot_b, verify_buf.data(), gate_elems) ||
                    std::memcmp(verify_buf.data(), g_ptr, gate_elems * sizeof(uint16_t)) != 0 ||
                    !koliti::klt3::nexus_x12_decode_bf16(dst + gate_slot_b, gate_slot_b, verify_buf.data(), gate_elems) ||
                    std::memcmp(verify_buf.data(), u_ptr, gate_elems * sizeof(uint16_t)) != 0) {
                    err_code.store(-20, std::memory_order_relaxed);
                    return;
                }
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (uint32_t t = 0u; t < nt; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();
    return err_code.load(std::memory_order_acquire);
}

NX12_EXPORT int32_t nexus_x12_pack_down_bf16_c(
    const uint16_t* down_bf16,
    uint32_t n_experts,
    uint32_t H,
    uint32_t F,
    uint8_t* out_down_slots,
    int32_t num_threads,
    int32_t verify_roundtrip) noexcept {
    if (!down_bf16 || !out_down_slots || n_experts == 0u || H == 0u || F == 0u) return -1;
    const size_t down_elems = static_cast<size_t>(H) * static_cast<size_t>(F);
    const size_t down_slot_b = koliti::klt3::nexus_x12_down_bytes(H, F);

    unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    uint32_t nt = (num_threads > 0) ? static_cast<uint32_t>(num_threads) : std::min<uint32_t>(hw, 16u);
    nt = std::max<uint32_t>(1u, std::min<uint32_t>(nt, n_experts));

    std::atomic<uint32_t> next_e{0u};
    std::atomic<int32_t> err_code{0};

    auto worker = [&]() {
        std::vector<uint16_t> verify_buf;
        if (verify_roundtrip != 0) verify_buf.resize(down_elems);
        for (;;) {
            if (err_code.load(std::memory_order_relaxed) != 0) return;
            const uint32_t e = next_e.fetch_add(1u, std::memory_order_relaxed);
            if (e >= n_experts) return;
            const uint16_t* d_ptr = down_bf16 + static_cast<size_t>(e) * down_elems;
            uint8_t* dst = out_down_slots + static_cast<size_t>(e) * down_slot_b;
            if (!koliti::klt3::nexus_x12_encode_bf16_fixed(d_ptr, H, F, dst, down_slot_b)) {
                err_code.store(-12, std::memory_order_relaxed);
                return;
            }
            if (verify_roundtrip != 0) {
                if (!koliti::klt3::nexus_x12_decode_bf16(dst, down_slot_b, verify_buf.data(), down_elems) ||
                    std::memcmp(verify_buf.data(), d_ptr, down_elems * sizeof(uint16_t)) != 0) {
                    err_code.store(-22, std::memory_order_relaxed);
                    return;
                }
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (uint32_t t = 0u; t < nt; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();
    return err_code.load(std::memory_order_acquire);
}

}  // extern "C"
