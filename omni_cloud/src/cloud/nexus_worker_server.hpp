#pragma once

// NEXUS v25.0 OMNI-CLOUD Worker Daemon Server (`Nxc2WorkerServer`):
// Serves bit-exact BF16-X12 MoE SwiGLU computation (`OP_MOE_BATCH`) and virtual cloud RAM
// caching (`OP_EXPERT_PUT`) over BOTH:
//   - Raw persistent TCP_NODELAY (`--port`) for LAN multi-node cloud meshes
//   - Zero-copy Win32 Shared Memory (`--shm`) for <15 us local multi-process virtual clouds
// Dispatches dynamically to AVX-512_BF16 -> AVX2+FMA -> Scalar.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "cloud/nexus_cloud_fabric.hpp"

namespace nexus::cloud {

struct Nxc2WorkerConfig {
    std::string bind_host = "0.0.0.0";
    uint16_t tcp_port = 0;           // 0 = disable TCP listener; >0 = listen on port (use ephemeral_port_out for OS-chosen)
    bool tcp_ephemeral = false;      // If true and tcp_port==0, bind port 0 (OS-chosen)
    std::string shm_name;            // Optional Win32 Shared Memory mailbox name (e.g. "NexusCloud0")
    uint32_t n_layers = 40u;
    uint32_t n_experts = 256u;
    uint32_t hidden_dim = 2048u;
    uint32_t ffn_dim = 512u;
    size_t expert_slot_bytes = 4788224u;
    size_t ram_budget_bytes = 4096ull * 1024ull * 1024ull;  // Default 4 GiB virtual cloud RAM pool
    uint32_t compute_threads = 0;    // 0 = auto hardware_concurrency
    bool verbose = false;
    bool require_auth = false;
    std::string cluster_secret;
    std::string node_id = "nx-cpp-worker";
    uint32_t rpc_timeout_ms = 5000u;
};

struct Nxc2WorkerRuntimeStats {
    uint16_t bound_tcp_port = 0;
    uint32_t capacity_slots = 0;
    uint32_t occupied_slots = 0;
    uint32_t simd_level = 0;         // 0=scalar, 1=avx2, 2=avx512
    uint64_t requests_total = 0;
    uint64_t moe_batches = 0;
    uint64_t experts_computed = 0;
    uint64_t experts_stored = 0;
    uint64_t evictions = 0;
    double total_compute_ms = 0.0;
};

class Nxc2WorkerServer {
public:
    Nxc2WorkerServer();
    ~Nxc2WorkerServer();

    Nxc2WorkerServer(const Nxc2WorkerServer&) = delete;
    Nxc2WorkerServer& operator=(const Nxc2WorkerServer&) = delete;

    bool start(const Nxc2WorkerConfig& cfg, std::string* err_out = nullptr);
    void stop() noexcept;
    bool is_running() const noexcept;

    // Directly preload an expert blob into this worker's RAM pool (e.g. from local KLT3 file).
    bool preload_expert(uint16_t layer, uint16_t eid, const uint8_t* raw_nx12, size_t bytes) noexcept;

    Nxc2WorkerRuntimeStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nexus::cloud
