#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "cloud/nexus_opencl_gpu.hpp"
#include "cloud/nexus_worker_server.hpp"
#include "klt3/klt3_reader.hpp"
#include "klt3/nexus_bf16_x12.hpp"

namespace {

std::atomic<bool> g_stop{false};

#ifdef _WIN32
BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_stop.store(true, std::memory_order_release);
        return TRUE;
    }
    return FALSE;
}
#else
void posix_sig_handler(int) {
    g_stop.store(true, std::memory_order_release);
}
#endif

void print_usage() {
    std::cout
        << "NEXUS v62.0 SOVEREIGNTY Worker Daemon (nexus-worker.exe)\n"
        << "Usage:\n"
        << "  nexus-worker.exe [options]\n\n"
        << "Options:\n"
        << "  --bind <ip>          Bind IP for TCP listener (default: 0.0.0.0)\n"
        << "  --port <port>        TCP NXC2 port (default: 9100; 0 disables TCP)\n"
        << "  --ephemeral          Bind OS-chosen ephemeral TCP port\n"
        << "  --print-port         Print NEXUS_PORT=<port> line once ready\n"
        << "  --node-id <id>       Node identity label (default: nx-cpp-worker)\n"
        << "  --require-auth       Enforce mutual HMAC-SHA256 zero-trust auth\n"
        << "  --cluster-secret <s> Shared cluster secret for auth handshake\n"
        << "  --rpc-timeout-ms <n> Downstream pipeline hop timeout in ms (default: 5000)\n"
        << "  --shm <name>         Enable Win32 Shared-Memory zero-copy mailbox (<15us local IPC)\n"
        << "  --ram-mb <MiB>       Virtual Cloud RAM budget for BF16-X12 experts (default: 6144)\n"
        << "  --threads <N>        Compute worker threads (default: 0 = auto CPU cores)\n"
        << "  --layers <N>         Model layers (default: 40)\n"
        << "  --experts <N>        Experts per layer (default: 256)\n"
        << "  --hidden <N>         Hidden dim (default: 2048)\n"
        << "  --ffn <N>            MoE FFN dim (default: 512)\n"
        << "  --klt <path>         Optional local BF16-X12 .klt file to pre-seed RAM pool\n"
        << "  --layer-start <L>    Optional start layer when pre-seeding from --klt (default: 0)\n"
        << "  --layer-end <L>      Optional end layer exclusive when pre-seeding (default: all)\n"
        << "  --self-test          Run built-in AVX2 + TCP + SHM + failover self-tests and exit\n";
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    std::signal(SIGINT, posix_sig_handler);
    std::signal(SIGTERM, posix_sig_handler);
#endif

    nexus::cloud::Nxc2WorkerConfig cfg{};
    cfg.bind_host = "0.0.0.0";
    cfg.tcp_port = 9100u;
    cfg.n_layers = 40u;
    cfg.n_experts = 256u;
    cfg.hidden_dim = 2048u;
    cfg.ffn_dim = 512u;
    cfg.ram_budget_bytes = 6144ull * 1024ull * 1024ull;
    cfg.compute_threads = 0u;

    std::string klt_path;
    int layer_start = 0;
    int layer_end = -1;
    bool run_self_test = false;
    bool print_port = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            print_usage();
            return 0;
        } else if (std::strcmp(a, "--self-test") == 0) {
            run_self_test = true;
        } else if (std::strcmp(a, "--ephemeral") == 0) {
            cfg.tcp_port = 0u;
            cfg.tcp_ephemeral = true;
        } else if (std::strcmp(a, "--print-port") == 0) {
            print_port = true;
        } else if (std::strcmp(a, "--require-auth") == 0) {
            cfg.require_auth = true;
        } else if (std::strcmp(a, "--cluster-secret") == 0 && i + 1 < argc) {
            cfg.cluster_secret = argv[++i];
        } else if (std::strcmp(a, "--node-id") == 0 && i + 1 < argc) {
            cfg.node_id = argv[++i];
        } else if (std::strcmp(a, "--rpc-timeout-ms") == 0 && i + 1 < argc) {
            cfg.rpc_timeout_ms = static_cast<uint32_t>(std::max(100, std::atoi(argv[++i])));
        } else if (std::strcmp(a, "--bind") == 0 && i + 1 < argc) {
            cfg.bind_host = argv[++i];
        } else if (std::strcmp(a, "--port") == 0 && i + 1 < argc) {
            cfg.tcp_port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--shm") == 0 && i + 1 < argc) {
            cfg.shm_name = argv[++i];
        } else if (std::strcmp(a, "--ram-mb") == 0 && i + 1 < argc) {
            const long long mb = std::atoll(argv[++i]);
            cfg.ram_budget_bytes = static_cast<size_t>(mb > 32 ? mb : 32) * 1024ull * 1024ull;
        } else if (std::strcmp(a, "--threads") == 0 && i + 1 < argc) {
            cfg.compute_threads = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
        } else if (std::strcmp(a, "--layers") == 0 && i + 1 < argc) {
            cfg.n_layers = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        } else if (std::strcmp(a, "--experts") == 0 && i + 1 < argc) {
            cfg.n_experts = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        } else if (std::strcmp(a, "--hidden") == 0 && i + 1 < argc) {
            cfg.hidden_dim = static_cast<uint32_t>(std::max(32, std::atoi(argv[++i])));
        } else if (std::strcmp(a, "--ffn") == 0 && i + 1 < argc) {
            cfg.ffn_dim = static_cast<uint32_t>(std::max(32, std::atoi(argv[++i])));
        } else if (std::strcmp(a, "--klt") == 0 && i + 1 < argc) {
            klt_path = argv[++i];
        } else if (std::strcmp(a, "--layer-start") == 0 && i + 1 < argc) {
            layer_start = std::max(0, std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--layer-end") == 0 && i + 1 < argc) {
            layer_end = std::atoi(argv[++i]);
        }
    }

    if (run_self_test) {
        std::string rep_cpu, rep_gpu;
        const bool ok_cpu = nexus::cloud::run_nexus_cloud_fabric_cpu_tests(&rep_cpu);
        const bool ok_gpu = nexus::cloud::NexusOpenClGpu::run_self_test(&rep_gpu);
        std::cout << "=== NEXUS v62.0 SOVEREIGNTY Self-Tests (CPU SHM+TCP) ===\n" << rep_cpu
                  << "=== NEXUS v62.0 SOVEREIGNTY Self-Tests (OpenCL GPU Part1-69: SoA/PrefillV4/MLA/MoE/WY/TreeSpec/MXFP4/Quest/I2_S/NVFP4/FP8/EAGLE/Grammar) ===\n" << rep_gpu
                  << "Result: " << ((ok_cpu && ok_gpu) ? "PASS" : "FAIL") << "\n";
        return (ok_cpu && ok_gpu) ? 0 : 1;
    }

    cfg.expert_slot_bytes = nexus::klt3::nexus_x12_expert_total_bytes(cfg.hidden_dim, cfg.ffn_dim);

    nexus::cloud::Nxc2WorkerServer server;
    std::string err;
    if (!server.start(cfg, &err)) {
        std::cerr << "[nexus-worker] FAILED to start: " << err << "\n";
        return 1;
    }

    const auto st0 = server.stats();
    if (print_port) {
        std::cout << "NEXUS_PORT=" << st0.bound_tcp_port << "\n" << std::flush;
    }
    const char* simd_str = (st0.simd_level >= 2u) ? "AVX-512_BF16" : (st0.simd_level == 1u ? "AVX2+FMA" : "Scalar");
    std::cout << "[nexus-worker] NEXUS v62.0 SOVEREIGNTY Worker READY\n"
              << "  TCP:      " << (st0.bound_tcp_port > 0 ? (cfg.bind_host + ":" + std::to_string(st0.bound_tcp_port)) : "disabled") << "\n"
              << "  SHM:      " << (cfg.shm_name.empty() ? "disabled" : ("shm://" + cfg.shm_name)) << "\n"
              << "  SIMD:     " << simd_str << "\n"
              << "  RAM Pool: " << st0.capacity_slots << " BF16-X12 expert slots ("
              << (static_cast<double>(st0.capacity_slots) * static_cast<double>(cfg.expert_slot_bytes) / (1024.0 * 1024.0))
              << " MiB)\n"
              << "  Geometry: " << cfg.n_layers << "L x " << cfg.n_experts << "E (H=" << cfg.hidden_dim
              << ", F=" << cfg.ffn_dim << ", slot=" << cfg.expert_slot_bytes << " B)\n"
              << std::flush;

    // Optional local KLT3 pre-seeding (fills worker RAM immediately so first token hits 100% cloud RAM!)
    if (!klt_path.empty()) {
        nexus::klt3::Klt3Reader reader;
        std::string rerr;
        if (!reader.open(klt_path, &rerr)) {
            std::cerr << "[nexus-worker] Warning: failed to open --klt " << klt_path << ": " << rerr << "\n";
        } else {
            const int l_end = (layer_end > 0) ? std::min<int>(layer_end, static_cast<int>(cfg.n_layers))
                                              : static_cast<int>(cfg.n_layers);
            uint32_t seeded = 0;
            std::vector<uint8_t> buf(cfg.expert_slot_bytes);
            const auto t0 = std::chrono::steady_clock::now();
            for (const auto& rec : reader.experts()) {
                if (g_stop.load(std::memory_order_acquire)) break;
                if (seeded >= st0.capacity_slots) break;
                if (static_cast<int>(rec.layer) < layer_start || static_cast<int>(rec.layer) >= l_end) continue;
                if (rec.codec_id != nexus::klt3::kCodecIdNexusBf16X12) continue;
                if (rec.disk_bytes != cfg.expert_slot_bytes) continue;
                if (reader.io_reader().read_exact(rec.file_offset, buf.data(), buf.size(), &rerr)) {
                    if (server.preload_expert(rec.layer, rec.expert_id, buf.data(), buf.size())) {
                        ++seeded;
                    }
                }
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[nexus-worker] Pre-seeded " << seeded << " BF16-X12 experts from " << klt_path
                      << " in " << sec << " s\n" << std::flush;
            reader.close();
        }
    }

    auto last_log = std::chrono::steady_clock::now();
    uint64_t last_batches = 0;
    while (!g_stop.load(std::memory_order_acquire) && server.is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - last_log).count() >= 15.0) {
            const auto st = server.stats();
            if (st.moe_batches != last_batches || st.occupied_slots > 0u) {
                std::cout << "[nexus-worker] occupied=" << st.occupied_slots << "/" << st.capacity_slots
                          << " batches=" << st.moe_batches
                          << " experts_computed=" << st.experts_computed
                          << " stored=" << st.experts_stored
                          << " evictions=" << st.evictions
                          << " total_compute_ms=" << st.total_compute_ms << "\n"
                          << std::flush;
                last_batches = st.moe_batches;
            }
            last_log = now;
        }
    }

    std::cout << "[nexus-worker] Shutting down cleanly...\n" << std::flush;
    server.stop();
    return 0;
}
