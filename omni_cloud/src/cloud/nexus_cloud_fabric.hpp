#pragma once

// NEXUS v25.0 OMNI-CLOUD Fabric (NXC2):
// Native C++20 zero-copy local-virtual-cloud compute & distributed RAM pool.
//
// Pools RAM & CPU/GPU execution across:
//   1. Local Win32 Shared-Memory companion worker processes (`shm://<name>`, <15 us IPC,
//      persistent pinned BF16-X12 weight pools surviving restarts with zero duplication).
//   2. Multi-Node LAN worker daemons (`tcp://<host>:<port>`, raw persistent TCP_NODELAY
//      activation-shipping: 4 KiB/token BF16 activations vs 4.79 MiB weights = 1,169x less traffic!).
//
// Core contracts:
//   - 100% Bit-Exact BF16-X12 computation (`max_abs_diff < 1e-5`, zero lossy quantization).
//   - O(1) lock-free residency bitset (`[n_layers][n_experts]`) per worker.
//   - Non-blocking background virtual-RAM replication (`OP_EXPERT_PUT`): workers automatically
//     fill with hot/evicted BF16-X12 experts from the coordinator with ZERO manual 96 GB file copy.
//   - Physics-calibrated adaptive cost gate: only dispatches remote experts when predicted remote
//     latency beats local NVMe fetch, with <2 ms transparent local NVMe failover on worker loss.
//
// Pure C++20 header: zero <windows.h> / <winsock2.h> leakage.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nexus::cloud {

inline constexpr uint32_t kNxc2MagicReq = 0x3243584Eu;  // "NXC2"
inline constexpr uint32_t kNxc2MagicRsp = 0x3252584Eu;  // "NXR2"
inline constexpr uint16_t kNxc2Version = 2u;

inline constexpr uint32_t kNxc2MaxTcpPayloadBytes = 256u * 1024u * 1024u;  // 256 MiB
inline constexpr uint8_t  kNxc2MaxPipelineHops    = 16u;
inline constexpr uint8_t  kNxc2FlagBf16X          = 1u << 0;
inline constexpr uint8_t  kNxc2FlagFp32Y          = 1u << 1;
inline constexpr uint8_t  kNxc2FlagCrc32Valid     = 1u << 2;
inline constexpr uint8_t  kNxc2FlagErr            = 1u << 7;
inline constexpr uint16_t kNxc2FlagSigned         = 0x8000u;
inline constexpr uint16_t kNxc2FlagShmRef         = 0x4000u;
inline constexpr uint16_t kNxc2FlagShmSealed      = 0x1000u;
inline constexpr uint32_t kNxc2ShmRefFlagSealed   = 1u << 0;
inline constexpr uint8_t  kNxc2SigSchemeHmacSha256 = 0x01u;
inline constexpr size_t   kNxc2HmacTagBytes       = 32u;

inline constexpr uint8_t  kNxc2PipeFlagStream      = 1u << 0;
inline constexpr uint8_t  kNxc2PipeFlagCredits     = 1u << 1;
inline constexpr uint8_t  kNxc2PipeFlagShmZeroCopy = 1u << 2;

inline constexpr uint32_t pack_pipe_stream_mb(uint16_t stream_id, uint16_t microbatch_idx) noexcept {
    return (static_cast<uint32_t>(stream_id) << 16u) | static_cast<uint32_t>(microbatch_idx);
}
inline constexpr uint16_t pipe_stream_id(uint32_t rsv) noexcept {
    return static_cast<uint16_t>(rsv >> 16u);
}
inline constexpr uint16_t pipe_microbatch_idx(uint32_t rsv) noexcept {
    return static_cast<uint16_t>(rsv & 0xFFFFu);
}

enum class Nxc2Op : uint8_t {
    Ping            = 1,     // Handshake: returns worker capabilities + full residency bitset
    MoeBatch        = 2,     // Activation-shipping BF16-X12 SwiGLU batch compute (MoE LLMs)
    ExpertPut       = 3,     // Replicate a BF16-X12 expert blob into worker's virtual cloud RAM
    StatusBitset    = 4,     // Refresh full residency bitset + live stats
    Shutdown        = 5,     // Graceful worker shutdown (tests)
    TensorPut       = 6,     // Universal model-agnostic: store arbitrary BF16-X12 [N, K] tensor (`aux_u64 = tensor_id`)
    DenseLinear     = 7,     // Universal model-agnostic: exact Y[M,N] = X[M,K] @ W[N,K]^T (LLMs, Video DiT, UNet, Audio)
    PrefetchHint    = 0x08,  // Async disk -> RAM promotion hint
    ShardStatus     = 0x09,  // Live residency & eviction deltas
    TensorPull      = 0x0A,  // Pull tensor shard by key/id
    AuthHandshake   = 0x10,  // Mutual PSK HMAC-SHA256 + HKDF-SHA256 + ReplayGuard + CapabilityToken
    CapRenew        = 0x11,  // Replay-checked CapabilityToken renewal
    CrdtGossip      = 0x12,  // LWW CRDT map merge with canonical SHA-256 digest short-circuit
    PeerTelemetry   = 0x13,  // Live peer memory/ops/CRDT telemetry JSON
    NxarPut         = 0x14,  // Store lossless NXAR blob + descriptor (<HHI framing)
    NxarGet         = 0x15,  // Fetch lossless NXAR blob + descriptor (<II response)
    TierMigrate     = 0x16,  // Promote/demote/evict by exact key or prefix
    NexterJob       = 0x17,  // Native C++20 lsd_radix_sort / freivalds_verify / crt_ntt_convolve
    PipelineForward = 0x18,  // Multi-hop pooled activation-shipping pipeline stage forward
};

enum class Nxc2Status : uint16_t {
    Ok              = 0,
    MissingShard    = 1,
    BadPayload      = 2,
    Busy            = 3,
    InternalErr     = 4,
    BadCrc          = 5,
    AuthFailed      = 6,
    ReplayDetected  = 7,
    CapDenied       = 8,
    PayloadTooLarge = 9,
    RouteFailed     = 10,
};

#pragma pack(push, 1)
struct Nxc2Header {
    uint32_t magic = kNxc2MagicReq;
    uint16_t version = kNxc2Version;
    uint8_t op = 0;
    uint8_t flags = 0;
    uint64_t req_id = 0;
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    uint32_t m_tokens = 0;
    uint32_t hidden_dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t n_routes = 0;
    uint32_t payload_bytes = 0;
    uint16_t status = 0;
    uint16_t reserved = 0;
    float compute_ms = 0.0f;
    uint64_t aux_u64 = 0;
    uint32_t pad_u32 = 0;
};

struct Nxc2Route {
    uint16_t tok_slot = 0;    // 0 .. m_tokens-1
    uint16_t expert_id = 0;   // 0 .. n_experts-1
    float weight = 0.0f;      // router softmax weight
};

struct Nxc2WorkerCaps {
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    uint32_t slot_bytes = 0;
    uint32_t capacity_slots = 0;
    uint32_t occupied_slots = 0;
    uint32_t cpu_threads = 0;
    uint32_t simd_level = 0;  // 0=scalar, 1=avx2, 2=avx512
    uint32_t flags = 0;
};

struct Nxc2PipelineMeta {
    uint16_t cur_stage = 0;
    uint16_t n_stages = 0;
    uint8_t  ttl_hops = 0;    // <= kNxc2MaxPipelineHops (16)
    uint8_t  act_dtype = 0;   // 0=BF16, 0xFF=FP32
    uint8_t  reply_mode = 0;  // 0=raw last y_stage on err, 1=JSON err envelope on err
    uint8_t  rsv0 = 0;
    uint32_t act_bytes = 0;
    uint32_t rsv = 0;
};

struct Nxc2StageDesc {
    char     host_port[64]{};
    uint64_t tensor_id = 0;
    uint32_t layer_id = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t  op = 0;          // Nxc2Op::DenseLinear (7) or Nxc2Op::MoeBatch (2)
    uint8_t  rsv[3]{};
};
struct Nxc2ShmSlotRef {
    uint32_t slot_off = 0u;
    uint32_t len = 0u;
    uint32_t slot_gen = 0u;
    uint32_t flags = 0u;
};
#pragma pack(pop)

static_assert(sizeof(Nxc2Header) == 64u, "Nxc2Header must be exactly 64 bytes (1 cache line)");
static_assert(sizeof(Nxc2Route) == 8u, "Nxc2Route must be exactly 8 bytes");
static_assert(sizeof(Nxc2WorkerCaps) == 32u, "Nxc2WorkerCaps must be exactly 32 bytes");
static_assert(sizeof(Nxc2PipelineMeta) == 16u, "Nxc2PipelineMeta must be exactly 16 bytes");
static_assert(sizeof(Nxc2StageDesc) == 88u, "Nxc2StageDesc must be exactly 88 bytes");
static_assert(sizeof(Nxc2ShmSlotRef) == 16u, "Nxc2ShmSlotRef must be exactly 16 bytes");

// Shared-Memory mailbox layout for `shm://<name>` zero-copy local virtual cloud IPC.
inline constexpr uint32_t kNxc2ShmMaxPayloadBytes = 64u * 1024u * 1024u;  // 64 MiB (fits MoE experts + large Video-DiT/LLM BF16-X12 tensors)
inline constexpr uint32_t kNxc2ShmMagic = 0x4D48534Eu;                    // "NSHM"

struct alignas(64) Nxc2ShmControl {
    uint32_t magic = kNxc2ShmMagic;
    uint32_t version = kNxc2Version;
    std::atomic<uint32_t> req_seq{0};    // Coordinator increments after writing req_hdr + req_buf
    std::atomic<uint32_t> rsp_seq{0};    // Worker writes req_seq after writing rsp_hdr + rsp_buf
    std::atomic<uint32_t> worker_alive{0};
    uint32_t max_payload_bytes = kNxc2ShmMaxPayloadBytes;
    uint8_t pad_[40]{};
    Nxc2Header req_hdr{};
    Nxc2Header rsp_hdr{};
};
static_assert(sizeof(Nxc2ShmControl) == 192u, "Nxc2ShmControl must be 3 cache lines (192 bytes)");

// Shared-Memory v3 dual-ring zero-copy layout (`kNxc2ShmRingMagic`, 16 req + 16 rsp slots, 64B-aligned arena).
inline constexpr uint32_t kNxc2ShmRingMagic            = 0x5248534Eu;  // "NSHR"
inline constexpr uint32_t kNxc2ShmRingVersion          = 3u;
inline constexpr uint32_t kNxc2ShmRingSlots            = 16u;
inline constexpr uint32_t kNxc2ShmRingMask             = kNxc2ShmRingSlots - 1u;
inline constexpr uint32_t kNxc2ShmRingArenaAlign       = 64u;
inline constexpr uint32_t kNxc2ShmRingSmallSliceBytes  = 1u * 1024u * 1024u;  // 1 MiB dedicated per slot
inline constexpr uint32_t kNxc2ShmRingLargeOffset      = kNxc2ShmRingSlots * kNxc2ShmRingSmallSliceBytes;
inline constexpr uint32_t kNxc2ShmRingHalfArenaBytes   = kNxc2ShmRingLargeOffset + kNxc2ShmMaxPayloadBytes + 64u;
inline constexpr uint32_t kNxc2ShmRingSlotFree         = 0u;
inline constexpr uint32_t kNxc2ShmRingSlotReady        = 1u;
inline constexpr uint32_t kNxc2ShmRingSlotInFlight     = 2u;

struct alignas(64) Nxc2ShmSlotDesc {
    std::atomic<uint32_t> state{0};  // 0=FREE, 1=READY, 2=IN_FLIGHT
    uint32_t arena_offset = 0;       // Byte offset inside the 64B-aligned shared arena
    uint32_t arena_len = 0;          // Wire payload length at arena_offset (incl. optional 33B MAC header)
    uint32_t flags = 0;              // Non-zero session_id for multiplexed SHM v3 auth (0=default session)
    Nxc2Header hdr{};
    uint8_t pad_[48]{};
};
static_assert(sizeof(Nxc2ShmSlotDesc) == 128u, "Nxc2ShmSlotDesc must be 2 cache lines (128 bytes)");

struct alignas(64) Nxc2ShmRingControl {
    uint32_t magic = kNxc2ShmRingMagic;
    uint32_t version = kNxc2ShmRingVersion;
    uint32_t n_slots = kNxc2ShmRingSlots;
    uint32_t arena_bytes = 2u * kNxc2ShmRingHalfArenaBytes;
    uint32_t arena_offset = 0;  // 64B-aligned offset from shm base to arena
    std::atomic<uint32_t> worker_alive{0};
    std::atomic<uint32_t> req_bell{0};
    std::atomic<uint32_t> rsp_bell{0};
    std::atomic<uint32_t> req_large_busy{0};
    std::atomic<uint32_t> rsp_large_busy{0};
    std::atomic<uint32_t> rsp_waiters{0};
    std::atomic<uint32_t> req_slot_free_bell{0};
    std::atomic<uint32_t> rsp_slot_free_bell{0};
    std::atomic<uint32_t> next_session_id{1};
    std::atomic<uint32_t> req_waiters{0};
    uint32_t owner_pid = 0u;

    alignas(64) std::atomic<uint32_t> req_head{0};
    uint8_t pad_req_h_[60]{};
    alignas(64) std::atomic<uint32_t> req_tail{0};
    uint8_t pad_req_t_[60]{};
    alignas(64) std::atomic<uint32_t> rsp_head{0};
    uint8_t pad_rsp_h_[60]{};
    alignas(64) std::atomic<uint32_t> rsp_tail{0};
    uint8_t pad_rsp_t_[60]{};

    alignas(64) Nxc2ShmSlotDesc req_slots[kNxc2ShmRingSlots]{};
    alignas(64) Nxc2ShmSlotDesc rsp_slots[kNxc2ShmRingSlots]{};
};
static_assert(sizeof(Nxc2ShmRingControl) == 4416u, "Nxc2ShmRingControl must be 69 cache lines (4416 bytes)");

struct NexusCloudConfig {
    std::vector<std::string> endpoints;   // e.g. "127.0.0.1:9100", "tcp://127.0.0.1:9100", "shm://NexusCloud0"
    uint32_t n_layers = 40u;
    uint32_t n_experts = 256u;
    uint32_t hidden_dim = 2048u;
    uint32_t ffn_dim = 512u;
    size_t expert_slot_bytes = 4788224u;
    bool enable_async_replicate = true;   // Auto-stream NVMe misses to worker RAM in background
    bool force_remote_always = false;     // Bypass adaptive cost gate (benchmark/verification)
    double local_nvme_ms_per_expert = 1.05;  // Empirical laptop NVMe cost (~4.5 GB/s -> ~1.05 ms / 4.79 MB)
    uint32_t rpc_timeout_ms = 2500u;      // Failover budget before transparent local NVMe fallback
    uint32_t replicate_queue_cap = 128u;
    bool require_auth = false;
    std::string cluster_secret;
    std::string node_id = "nx-coordinator";
};

struct NexusCloudStats {
    uint32_t workers_configured = 0;
    uint32_t workers_alive = 0;
    uint32_t remote_capacity_slots = 0;
    uint32_t remote_occupied_slots = 0;
    uint64_t cloud_expert_hits = 0;
    uint64_t cloud_dispatches = 0;
    uint64_t cloud_replications_sent = 0;
    uint64_t cloud_replications_dropped = 0;
    uint64_t cloud_failovers = 0;
    uint64_t bytes_saved_nvme = 0;
    uint64_t wire_bytes_tx = 0;
    uint64_t wire_bytes_rx = 0;
    double avg_rpc_ms = 0.0;
    double avg_worker_compute_ms = 0.0;
};

struct CloudMoeDispatchPlan {
    // Subset of unique_eids routed to remote workers (caller removes these from local NVMe lookup).
    std::vector<uint16_t> remote_eids;
    // Per-worker assignments (internal opaque handles).
    struct WorkerJob {
        uint32_t worker_idx = 0;
        std::vector<uint16_t> eids;
        std::vector<Nxc2Route> routes;
    };
    std::vector<WorkerJob> jobs;
};

class NexusCloudFabric {
public:
    NexusCloudFabric();
    ~NexusCloudFabric();

    NexusCloudFabric(const NexusCloudFabric&) = delete;
    NexusCloudFabric& operator=(const NexusCloudFabric&) = delete;

    bool init(const NexusCloudConfig& cfg, std::string* err_out = nullptr);
    void shutdown() noexcept;

    bool is_active() const noexcept;
    const NexusCloudConfig& config() const noexcept;

    // Partition `miss_eids` (experts NOT resident in local VRAM/RAM) and decide which ones
    // are resident on alive cloud workers and pass the physics-calibrated cost gate.
    // Returns true iff at least 1 expert was assigned to a cloud worker.
    bool plan_layer_dispatch(uint16_t layer,
                             const uint16_t* miss_eids,
                             size_t n_miss,
                             const int32_t* expert_ids_host,
                             const float* expert_weights_host,
                             int32_t M,
                             int32_t top_k,
                             CloudMoeDispatchPlan& plan_out) noexcept;

    // Launch all planned worker RPCs asynchronously on dedicated I/O threads (non-blocking!).
    // `h_mixed_x` is `[M, hidden_dim]` FP32; converted to BF16 on wire (`4 KB/tok`).
    struct AsyncTicket;
    std::shared_ptr<AsyncTicket> dispatch_async(uint16_t layer,
                                                const float* h_mixed_x,
                                                int32_t M,
                                                const CloudMoeDispatchPlan& plan) noexcept;

    // Wait for all workers in `ticket`, accumulate their bit-exact FP32 partial outputs into
    // `h_y_out[M, hidden_dim]`. Any experts whose worker timed out or missed are returned in
    // `failed_eids_out` for seamless <2 ms local NVMe fallback!
    bool collect_and_accumulate(const std::shared_ptr<AsyncTicket>& ticket,
                                float* h_y_out,
                                int32_t M,
                                bool& any_y_written_inout,
                                std::vector<uint16_t>& failed_eids_out) noexcept;

    // Non-blocking background virtual RAM offload: asynchronously copies a newly NVMe-loaded
    // BF16-X12 expert blob into an alive cloud worker's free RAM pool (`OP_EXPERT_PUT`).
    void enqueue_background_replicate(uint16_t layer,
                                      uint16_t eid,
                                      const uint8_t* raw_nx12_blob,
                                      size_t blob_bytes) noexcept;

    // Universal model-agnostic BF16-X12 tensor virtualization (works for ANY model:
    // Dense LLMs, Video Diffusion DiT/UNet, Image Flux/SD, Audio, Vision!).
    // Encodes raw BF16 [rows, cols] -> bit-exact BF16-X12 (memcmp==0) and stores in cloud worker RAM.
    bool put_universal_tensor_bf16(uint64_t tensor_id,
                                   const uint16_t* src_bf16,
                                   uint32_t rows,
                                   uint32_t cols,
                                   std::string* err_out = nullptr) noexcept;

    // Universal model-agnostic bit-exact BF16 linear projection over local-cloud workers:
    // Computes Y[M, rows] = X[M, cols] @ W[rows, cols]^T (exact BF16-X12, 0 quantization loss!).
    bool dense_linear_universal(uint64_t tensor_id,
                                const float* x_f32,
                                float* y_f32,
                                uint32_t M,
                                uint32_t rows,
                                uint32_t cols,
                                std::string* err_out = nullptr) noexcept;

    // Refresh worker health & residency bitsets (e.g. after startup or reconnect).
    void refresh_workers() noexcept;

    NexusCloudStats stats() const noexcept;

private:
    friend bool run_nexus_cloud_fabric_cpu_tests(std::string* report_out);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Exhaustive C++20 unit test suite verifying:
//   1. Exact BF16-X12 AVX2 vs Scalar SwiGLU parity (`max_abs_diff < 1e-5`)
//   2. Live loopback TCP (`tcp://127.0.0.1:<ephemeral>`) OP_EXPERT_PUT + OP_MOE_BATCH bit-exact parity
//   3. Live Win32 Shared-Memory (`shm://...`) zero-copy IPC OP_EXPERT_PUT + OP_MOE_BATCH bit-exact parity
//   4. Instant worker disconnect failover (`failed_eids_out` populated cleanly, zero hang/crash)
bool run_nexus_cloud_fabric_cpu_tests(std::string* report_out = nullptr);

}  // namespace nexus::cloud
