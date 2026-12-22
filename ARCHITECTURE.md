# NEXUS Architecture (`v26.0` — Unified Single Technology)

NEXUS unites **resource virtualization (`NexusUnit` / `NexterCat_4`)**, **zero-loss algorithmic dispatch (`NexusRuntime`)**, **bit-exact neural codecs (`BF16-X12`, `BF16-X8`, `ZEXP-SM`)**, **entropy-gated SSD/RAM Vault (`NexusVaultHypervisor`)**, and the **`NXC2` Local Cloud Cube** behind **one single API (`from koliti_nexus import Nexus`)**, one 48-byte `NexusBlock` descriptor table, one `object_catalog`, and one convergent `CvRDT` state plane.

```mermaid
flowchart TD
    U["Client Request / CLI / Dashboard"] --> P["Control Plane & Physics Planner<br/>(HiGHS LP + KKT / Sigma_Nx / Thermal brentq / T^beta Gate)"]
    P --> S["Auth & State Layer<br/>(Ed25519 + HMAC-SHA256 + ReplayGuard + CvRDT Gossip)"]
    S --> C["NXC2 Coordinator<br/>(Po2C Queue-Aware Scheduler + R=2 Failover + NexterVector Pool)"]
    C --> W0["NXC2 Worker Node 0<br/>(NexterV4Runtime + 48B Block Vault + Optional C++20/OpenCL)"]
    C --> W1["NXC2 Worker Node 1<br/>(NexterV4Runtime + 48B Block Vault + Optional C++20/OpenCL)"]
    C --> W2["NXC2 Worker Node N<br/>(NexterV4Runtime + 48B Block Vault + Optional C++20/OpenCL)"]
```

---

## 1. `nexter v4.1` Unified Resource Unit (`nexter/spec.py`)

Every node, slice, or cluster pool is represented as a typed 8-component object in the symmetric monoidal category **`(NexterCat_4, tensor, I)`**:

```text
X = (C_fp, C_int, B_rw, M_cap, L_lat, E_op, H_rep, tau_sync)  [+ extensive power_w]
```

- Extensive axes (`C_fp`, `C_int`, `B_rw`, `M_cap`, `power_w`) add across nodes (`B_rw` capped by shared bus axioms).
- Intensive axes (`E_op`, `H_rep`) combine via extensive lifts so associativity, symmetry, and unit laws hold exactly even for zero-compute memory nodes.
- Latency axes (`L_lat`, `tau_sync`) combine via the max-semilattice.
- Every host-probed field carries an explicit provenance tag (`MEASURED`, `TRACKED`, `TRACKED_ENFORCED`, `ESTIMATED`, `UNAVAILABLE`) — unavailable GPU VRAM is never fabricated.
- Every content-addressed block uses a packed **48-byte `NexterBlockDescriptor`** (`<QIIHBBBBHIIQQ`) governed by `TierPolicy` (bypassing compression below `min_compress_gain` or above `entropy_bypass_q8`).
- Operator composition accounts for non-independence via the coupling factor `kappa(T1, T2) = R_true / (R1 * R2)` (never double-counting overlapping gains).

## 2. `NXC2` Local Cloud Cube Protocol (`cloud/protocol.py`, `worker.py`, `coordinator.py`, `cube.py`)

64-byte cache-line aligned binary header (`<4sBBHQIIQIIIIIfQ`), full-duplex out-of-order `u64 req_id` multiplexing, `TCP_NODELAY`, optional CRC32, and a 256 MiB payload safety cap. Backward-compatible with all legacy `NXC1` (`0x01..0x08`) BF16/MoE opcodes.

| Opcode | Name | Role |
|---|---|---|
| `0x10` | `OP_NEXTER_CAPS` | Advertise `NexterVector`, public key, auth scheme, runtime state |
| `0x11` | `OP_NEXTER_JOB` | Execute zero-loss `NexterV4Runtime` jobs (`compress`, `radix_sort_u32`, `crt_ntt_convolve`, `spmv_f64`, `bitmap_contains`, `elias_fano_next_geq`, `entropy_probe`, `[PROB-VERIFIED] freivalds_verify`) |
| `0x12` | `OP_CRDT_SYNC` | Two-round commutative/associative/idempotent CvRDT state merge |
| `0x13` | `OP_AUTH_CHALLENGE` | Nonce + timestamp anti-replay Ed25519 / HMAC-SHA256 handshake |
| `0x14` / `0x15` | `OP_BLOCK_PUT` / `GET` | R=2 content-addressed store with `EntropyGate` + `ThrashGuardFSM` + 48B descriptor + SSD persistence |
| `0x16` | `OP_HEARTBEAT` | Live queue depth (`inflight`) & digest probe for `Po2C` |

- **Failover:** `worker.stop()` closes active client sockets immediately so peers observe EOF/RST and fail over in `< 1 ms` (`0.287 ms` measured live) to replica `R=2` or local NVMe fallback, recording the event in CRDT state.
- **CRDTs (`nexter/crdt.py`):** `GCounter`, `PNCounter`, `LWWMap` (tie-broken by `(ts_ns, node_id)`), add-wins `ORSet`, and `ClusterStateCRDT`.
- **Auth (`nexter/security.py`):** Ed25519 asymmetric node signatures (when `cryptography` is installed) + HMAC-SHA256 cluster secret + sliding-window `ReplayGuard`.

## 3. Physics-Grounded Planners (`nexter/planner.py`)

- **`solve_tier_lp`:** `scipy.optimize.linprog(method="highs")` minimizing AMAT across VRAM/RAM/NVMe subject to energy budget, with **two-sided finite-difference KKT shadow-price checks** to detect degenerate kink vertices.
- **`sigma_nx_phase`:** USL coherence ceiling `P_max = sqrt((1 - alpha) / beta)` + link bandwidth barrier `B_link * AI * r >= C_node` recommending `LOCAL_OR_MOE_EXPERT_PIN`, `ACTIVATION_SHIPPING_OR_PP`, or `TENSOR_PARALLEL`.
- **`thermal_coupled_guard`:** Self-consistent `brentq` solver for `T_j = T_amb + R_th * (P_dyn(V) + P_leak(V, T_j))` across `air_farfield`, `microchannel_K22`, and `sic_nf20nm_K75` (returning `THERMAL_RUNAWAY` cleanly when no stable equilibrium exists).
- **`moe_spec_gate`:** `T^beta` roofline gate blocking low-yield speculative drafting under low residency.

## 4. Bit-Exact Lossless Codecs & Native Engines (`native/`, `omni_cloud/`)

- **`BF16-X12` & `ZEXP12-Contig`:** Bijective decomposition (`12.023 bpw` on Qwen2.5-1.5B, `0` bit flips across all 65,536 IEEE-754 BF16 patterns).
- **OpenCL 2.0 Zero-SDK Kernels:** Paired Wave64 BF16-IO GEMVs (`194.9 GB/s` M=1 on RX 590) and 2-stage `W_blk` tile-blocked SGEMM (`3.30 TF/s` M=1024).
- **CPU AVX2+FMA Runtime:** `InkSpinPool`, `NEXUS-BUFFER-RECYCLE`, byte-weighted GDSF, 1-row sequential 2-acc DDR4 streaming (`13.18 GB/s`), `QD=8 OVERLAPPED` SSD vault, and DXGI+PDH anti-GTT VRAM auto-clamp (`head_ms` `4,456 -> 67 ms`).
- **Strict Epistemic Charter:** Zero claims of violating Shannon, Dirichlet, Landauer, Carnot, `c`, or Turing inside fixed axioms; probabilistic verification (`Freivalds`) is always tagged `[PROB-VERIFIED]` and separated from `[ZERO-LOSS]` kernels.
