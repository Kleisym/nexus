"""NEXUS-CLOUD Async Multiplexed NXC1/NXC2 Worker Node (Pure-Python + Optional AVX2 DLL).

Supports BOTH:
  1. Unified Nexter Local Cloud (zero-loss, works WITHOUT compiling any DLL!):
     - OP_NEXTER_CAPS    : NodeIdentity pubkey + real NexterVector + supported codecs/ops
     - OP_AUTH_CHALLENGE : Ed25519 / HMAC-SHA256 anti-replay handshake
     - OP_HEARTBEAT      : sub-ms liveness, active queue depth (for Po2C), NexterVector
     - OP_BLOCK_PUT/GET  : content-addressed EntropyGate + ThrashGuard + 48B descriptor vault
     - OP_NEXTER_JOB     : zero-loss NexterV4Runtime execution (compress/decompress/spmv/sort/ntt/bitmap/ef/landau/freivalds)
     - OP_CRDT_SYNC      : lock-free CvRDT state merge across replicas
  2. Legacy NXC1 exact BF16/MoE shards (when koliti_nexus.dll is built & present):
     - OP_PING, OP_SHARD_PUT, OP_LINEAR_BF16, OP_MOE_BATCH, OP_PREFETCH_HINT, OP_SHARD_STATUS
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import struct
import tempfile
import time
import uuid
from typing import Any

import numpy as np

from ..nexter.crdt import ClusterStateCRDT
from ..nexter.runtime import (
    BitmapRankSelect,
    CRTNTTConvolver,
    EliasFano,
    EntropyGate,
    FreivaldsVerifier,
    LSDRadixSorter,
    LandauUnitaryReconstructor,
    SparseCSRDispatcher,
    StructuredTelemetryCodec,
    ThrashGuardFSM,
    sha256_bytes,
)
from ..nexter.security import NodeIdentity, ReplayGuard, hmac_sign, hmac_verify
from ..nexter.spec import (
    CODEC_DELTA_BP_ZSTD,
    CODEC_RAW,
    CODEC_ZSTD_CHUNK,
    FLAG_COMPRESSED,
    FLAG_IMMUTABLE,
    RES_RAM,
    NexterBlockDescriptor,
    TierPolicy,
    detect_host_nexter_unit,
)
from .protocol import (
    ERR_AUTH_FAILED,
    ERR_BAD_PAYLOAD,
    ERR_BLOCK_NOT_FOUND,
    ERR_INTERNAL,
    ERR_REPLAY_DETECTED,
    ERR_SHARD_NOT_FOUND,
    FLAG_BF16_X,
    FLAG_BF16_Y,
    FLAG_ERR,
    FLAG_FP32_Y,
    FLAG_NEXTER_JSON,
    FLAG_REDUCE_LOCAL,
    FLAG_XPLANE_SHARD,
    NXC1_RSP_MAGIC,
    NXC2_REQ_MAGIC,
    NXC2_RSP_MAGIC,
    OP_AUTH_CHALLENGE,
    OP_BLOCK_GET,
    OP_BLOCK_PUT,
    OP_CRDT_SYNC,
    OP_HEARTBEAT,
    OP_LINEAR_BF16,
    OP_MOE_BATCH,
    OP_NEXTER_CAPS,
    OP_NEXTER_JOB,
    OP_PING,
    OP_PREFETCH_HINT,
    OP_SHARD_PUT,
    OP_SHARD_STATUS,
    Nxc1Header,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    make_frame,
    pack_signed_envelope,
    read_frame,
    shard_key_to_u64,
    tune_tcp_socket,
    unpack_moe_batch_payload,
    unpack_prefetch_list,
    unpack_signed_envelope,
)

# Optional native DLL import (never crashes pure-Python Nexter Local Cloud workers!)
try:
    from ..core.native_ffi import (
        NEXUS_MODE_X8,
        NexusMatrix,
        load_nexus_dll,
        swiglu_exact,
    )
    from .vault_hypervisor import NexusVaultHypervisor

    _HAS_NATIVE_IMPORT = True
except Exception:  # pragma: no cover
    NEXUS_MODE_X8 = 8
    NexusMatrix = None  # type: ignore[misc,assignment]
    load_nexus_dll = None  # type: ignore[assignment]
    swiglu_exact = None  # type: ignore[assignment]
    NexusVaultHypervisor = None  # type: ignore[misc,assignment]
    _HAS_NATIVE_IMPORT = False


class NexusWorkerServer:
    """Async multiplexed NXC1/NXC2 worker backed by Nexter v4.1 + optional koliti_nexus.dll."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 9101,
        node_id: str = "worker-0",
        ram_budget_mb: float = 512.0,
        disk_budget_mb: float = 1024.0,
        vault_dir: str | None = None,
        threads: int = 2,
        cluster_secret: bytes | None = None,
        enable_native: bool = True,
    ) -> None:
        self.host = host
        self.port = port
        self.node_id = node_id
        self.ram_budget_mb = float(ram_budget_mb)
        self.disk_budget_mb = float(disk_budget_mb)
        self.vault_dir = vault_dir or tempfile.mkdtemp(prefix=f"nxworker_{node_id}_")
        os.makedirs(self.vault_dir, exist_ok=True)
        self.blocks_dir = os.path.join(self.vault_dir, "nx_blocks")
        os.makedirs(self.blocks_dir, exist_ok=True)

        # Optional native BF16-XPLANE DLL
        self.native_available = False
        self.vault = None
        if enable_native and _HAS_NATIVE_IMPORT and load_nexus_dll is not None:
            try:
                lib = load_nexus_dll()
                if threads > 0:
                    lib.nexus_set_num_threads(int(threads))
                self.vault = NexusVaultHypervisor(
                    self.vault_dir,
                    ram_budget_mb=ram_budget_mb,
                    default_mode=NEXUS_MODE_X8,
                    on_evict=lambda k: self.evicted_recent.append(k),
                )
                self.native_available = True
            except Exception:
                self.native_available = False
                self.vault = None

        # Nexter v4.1 Unified Resource Unit, Auth, CRDT, and Content-Addressed Block Store
        self.identity = NodeIdentity(node_id)
        self.cluster_secret = cluster_secret
        self.replay_guard = ReplayGuard()
        self.crdt = ClusterStateCRDT(node_id)
        self.policy = TierPolicy(max_vram_quota_mb=0)
        self.entropy_gate = EntropyGate(zstd_level=3, h_high_bpb=7.75)
        self.thrash_guard = ThrashGuardFSM(h_high_bpb=7.75)
        self.codec = StructuredTelemetryCodec(zstd_level=3)
        self.sparse = SparseCSRDispatcher()
        self.sorter = LSDRadixSorter()
        self.ntt = CRTNTTConvolver()
        self.freivalds = FreivaldsVerifier(k_rounds=20)
        self.landau = LandauUnitaryReconstructor()

        self.nexter_unit = detect_host_nexter_unit(
            label=node_id,
            ram_budget_mb=ram_budget_mb,
            disk_budget_mb=disk_budget_mb,
            disk_path=self.vault_dir,
            cpu_cores=max(1, threads),
        )
        self.crdt.upsert_node(
            node_id,
            {
                "host": host,
                "port": port,
                "pubkey": self.identity.public_key_b64(),
                "scheme": self.identity.scheme,
                "native_dll": self.native_available,
                "nx_cap_gib": round(self.nexter_unit.m_cap_gib, 3),
            },
        )

        # Content-addressed Nexter block store: block_id (hex) -> (NexterBlockDescriptor, bytes)
        self._block_descs: dict[str, NexterBlockDescriptor] = {}
        self._block_bytes: dict[str, bytes] = {}
        self._block_used_bytes: int = 0
        self._block_cap_bytes: int = int(max(16.0, ram_budget_mb) * 1024 * 1024)
        self._raw_stored_total: int = 0
        self._phys_stored_total: int = 0

        # Legacy NXC1 shard maps
        self.evicted_recent: list[str] = []
        self.id_to_key: dict[int, str] = {}
        self.moe_triplets: dict[tuple[int, int], tuple[str, str, str]] = {}
        self.ops_completed: int = 0
        self.inflight_jobs: int = 0
        self.wire_rx_bytes: int = 0
        self.wire_tx_bytes: int = 0
        self.authenticated_sessions: int = 0
        self.auth_failures: int = 0
        self._server: asyncio.AbstractServer | None = None
        self._client_tasks: set[asyncio.Task[Any]] = set()
        self._client_writers: set[asyncio.StreamWriter] = set()

    def capabilities(self) -> dict[str, Any]:
        eff_bpb = (
            8.0 * (self._phys_stored_total / max(1, self._raw_stored_total))
            if self._raw_stored_total > 0
            else 8.0
        )
        unit = detect_host_nexter_unit(
            label=self.node_id,
            ram_budget_mb=self.ram_budget_mb,
            disk_budget_mb=self.disk_budget_mb,
            disk_path=self.vault_dir,
            cpu_cores=max(1, int(self.nexter_unit.tags.get("_cores", 2))) if "_cores" in self.nexter_unit.tags else None,
            entropy_bpb_eff=eff_bpb,
        )
        return {
            "node_id": self.node_id,
            "protocol": "NXC2",
            "native_dll": self.native_available,
            "pubkey": self.identity.public_key_b64(),
            "auth_scheme": self.identity.scheme,
            "hmac_required": self.cluster_secret is not None,
            "ops": self.ops_completed,
            "inflight": self.inflight_jobs,
            "blocks_cached": len(self._block_descs),
            "block_used_mb": round(self._block_used_bytes / (1024 * 1024), 3),
            "compression_gain_x": round(
                self._raw_stored_total / max(1, self._phys_stored_total), 4
            )
            if self._raw_stored_total > 0
            else 1.0,
            "thrash_state": self.thrash_guard.state,
            "nexter_unit": unit.to_dict(),
            "crdt": self.crdt.summary(),
        }

    def _register_key(self, key: str) -> int:
        sid = shard_key_to_u64(key)
        self.id_to_key[sid] = key
        if key.startswith("moe.L"):
            parts = key.split(".")
            if len(parts) == 4 and parts[1].startswith("L") and parts[2].startswith("E"):
                li = int(parts[1][1:])
                ei = int(parts[2][1:])
                role = parts[3]
                g, u, d = self.moe_triplets.get((li, ei), ("", "", ""))
                if role == "gate":
                    g = key
                elif role == "up":
                    u = key
                elif role == "down":
                    d = key
                self.moe_triplets[(li, ei)] = (g, u, d)
        return sid

    # ------------------------------------------------------------------
    # NXC2 Auth, Heartbeat, CRDT, Content-Addressed Blocks & Nexter Jobs
    # ------------------------------------------------------------------
    def _handle_auth_challenge(self, payload: bytes) -> tuple[int, bytes]:
        meta, _ = unpack_signed_envelope(payload)
        nonce = str(meta.get("nonce", ""))
        ts = float(meta.get("ts", 0.0))
        if not nonce or not self.replay_guard.check_and_record(nonce, ts):
            self.auth_failures += 1
            return ERR_REPLAY_DETECTED, b"stale or replayed nonce"
        if self.cluster_secret is not None:
            client_sig_hex = str(meta.get("hmac_hex", ""))
            msg = f"NXC2-AUTH:{nonce}:{ts:.6f}".encode("utf-8")
            try:
                sig_b = bytes.fromhex(client_sig_hex)
            except ValueError:
                self.auth_failures += 1
                return ERR_AUTH_FAILED, b"malformed hmac"
            if not hmac_verify(self.cluster_secret, msg, sig_b):
                self.auth_failures += 1
                return ERR_AUTH_FAILED, b"bad cluster hmac"
        reply_msg = f"NXC2-OK:{self.node_id}:{nonce}:{ts:.6f}".encode("utf-8")
        rsp = {
            "node_id": self.node_id,
            "nonce": nonce,
            "pubkey": self.identity.public_key_b64(),
            "auth_scheme": self.identity.scheme,
            "sig_hex": self.identity.sign(reply_msg).hex(),
            "hmac_hex": hmac_sign(self.cluster_secret, reply_msg).hex() if self.cluster_secret else "",
        }
        self.authenticated_sessions += 1
        return 0, pack_signed_envelope(rsp)

    def _evict_blocks_if_needed(self, incoming: int) -> None:
        while self._block_bytes and (self._block_used_bytes + incoming > self._block_cap_bytes):
            oldest_key = next(iter(self._block_bytes))
            old_b = self._block_bytes.pop(oldest_key)
            self._block_used_bytes -= len(old_b)
            # Keep descriptor and on-disk copy so block remains retrievable from Tier-2 NVMe/SSD

    def _handle_block_put(self, payload: bytes) -> tuple[int, bytes]:
        meta, raw = unpack_signed_envelope(payload)
        channels = int(meta.get("channels", 1))
        dtype = str(meta.get("dtype", "u8"))
        block_id = str(meta.get("block_id") or sha256_bytes(raw))
        expected_sha = str(meta.get("sha256") or sha256_bytes(raw))
        if sha256_bytes(raw) != expected_sha:
            return ERR_BAD_PAYLOAD, b"sha256 mismatch on ingest"

        # EntropyGate + ThrashGuard zero-loss compression decision
        decision, probe = self.thrash_guard.decide(raw, self.entropy_gate)
        codec_id = CODEC_RAW
        stored = raw
        flags = FLAG_IMMUTABLE
        comp_mode = "RAW_BYPASS"
        h_raw_bpb = float(probe.h_raw_bpb) if probe is not None else 8.0
        if decision == "COMPRESS" and probe is not None and probe.is_compressible:
            if channels > 1 and dtype == "i16" and (len(raw) % (channels * 2) == 0):
                enc_bytes = self.codec.encode_i16(raw, n_ch=channels)
                if self.policy.accepts_compressed(len(raw), len(enc_bytes)):
                    stored = enc_bytes
                    codec_id = CODEC_DELTA_BP_ZSTD
                    flags |= FLAG_COMPRESSED
                    comp_mode = "DELTA_BP_ZSTD_I16"
            elif channels > 1 and dtype == "f32" and (len(raw) % (channels * 4) == 0):
                enc_bytes = self.codec.encode_f32(raw, n_ch=channels)
                if self.policy.accepts_compressed(len(raw), len(enc_bytes)):
                    stored = enc_bytes
                    codec_id = CODEC_DELTA_BP_ZSTD
                    flags |= FLAG_COMPRESSED
                    comp_mode = "DELTA_BP_ZSTD_F32"
            else:
                comp_mode, enc_bytes, _ = self.entropy_gate.compress_gated(raw)
                if self.policy.accepts_compressed(len(raw), len(enc_bytes)):
                    stored = enc_bytes
                    codec_id = CODEC_ZSTD_CHUNK
                    flags |= FLAG_COMPRESSED

        ratio = len(raw) / max(1, len(stored))
        saved = max(0, len(raw) - len(stored))

        # Persist to Tier-2 SSD backing file + hot RAM cache
        disk_path = os.path.join(self.blocks_dir, f"{block_id}.nxb")
        with open(disk_path, "wb") as fp:
            fp.write(stored)

        self._evict_blocks_if_needed(len(stored))
        self._block_bytes[block_id] = stored
        self._block_used_bytes += len(stored)
        try:
            nx_id = int(block_id[:16], 16) if len(block_id) >= 16 else shard_key_to_u64(block_id)
        except ValueError:
            nx_id = shard_key_to_u64(block_id)
        desc = NexterBlockDescriptor(
            nexter_id=nx_id,
            logical_size_bytes=len(raw),
            physical_size_bytes=len(stored),
            flags=flags,
            codec_id=codec_id,
            entropy_q8=min(255, int(round((h_raw_bpb / 8.0) * 255.0))),
            residency_mask=RES_RAM,
            owner_node_id=shard_key_to_u64(self.node_id) & 0xFFFFFFFF,
            phys_addr_or_lba=0,
            version_epoch=int(meta.get("epoch", 1)),
        )
        self._block_descs[block_id] = desc
        self._raw_stored_total += len(raw)
        self._phys_stored_total += len(stored)
        self.crdt.add_block_owner(
            block_id,
            self.node_id,
            meta={
                "sha256": expected_sha,
                "codec_id": codec_id,
                "channels": channels,
                "dtype": dtype,
                "raw_bytes": len(raw),
                "stored_bytes": len(stored),
                "ratio": round(ratio, 4),
            },
        )
        self.crdt.record_job(1, bytes_saved=saved)
        self.ops_completed += 1
        rsp = {
            "block_id": block_id,
            "sha256": expected_sha,
            "descriptor": desc.to_dict(),
            "descriptor_hex": desc.pack().hex(),
            "probe_mode": probe.recommended_mode if probe is not None else "BYPASS_SKIP",
            "comp_mode": comp_mode,
            "thrash_state": self.thrash_guard.state,
            "bytes_saved": saved,
        }
        return 0, pack_signed_envelope(rsp)

    def _handle_block_get(self, payload: bytes) -> tuple[int, bytes]:
        meta, _ = unpack_signed_envelope(payload)
        block_id = str(meta.get("block_id", ""))
        desc = self._block_descs.get(block_id)
        if desc is None:
            return ERR_BLOCK_NOT_FOUND, b"block not found"
        stored = self._block_bytes.get(block_id)
        if stored is None:
            disk_path = os.path.join(self.blocks_dir, f"{block_id}.nxb")
            if not os.path.exists(disk_path):
                return ERR_BLOCK_NOT_FOUND, b"block backing file missing"
            with open(disk_path, "rb") as fp:
                stored = fp.read()
            self._evict_blocks_if_needed(len(stored))
            self._block_bytes[block_id] = stored
            self._block_used_bytes += len(stored)

        want_raw = bool(meta.get("decompress", True))
        bmeta = self.crdt.block_meta.get(block_id, {})
        if want_raw and desc.codec_id == CODEC_DELTA_BP_ZSTD:
            channels = int(bmeta.get("channels", 1))
            dtype = str(bmeta.get("dtype", "i16"))
            if dtype == "f32":
                n_frames = desc.logical_size_bytes // (channels * 4)
                out_bytes = self.codec.decode_f32(stored, n_frames=n_frames, n_ch=channels)
            else:
                n_frames = desc.logical_size_bytes // (channels * 2)
                out_bytes = self.codec.decode_i16(stored, n_frames=n_frames, n_ch=channels)
        elif want_raw and desc.codec_id == CODEC_ZSTD_CHUNK:
            import zstandard as zstd

            out_bytes = zstd.ZstdDecompressor().decompress(stored, max_output_size=desc.logical_size_bytes)
        else:
            out_bytes = stored

        self.ops_completed += 1
        rsp = {
            "block_id": block_id,
            "decompressed": want_raw,
            "sha256": sha256_bytes(out_bytes),
            "descriptor": desc.to_dict(),
        }
        return 0, pack_signed_envelope(rsp, out_bytes)

    def _handle_nexter_job(self, payload: bytes) -> tuple[int, bytes]:
        meta, raw = unpack_signed_envelope(payload)
        job_type = str(meta.get("job_type", ""))
        t0 = time.perf_counter()
        out_raw = b""
        result: dict[str, Any] = {"job_type": job_type, "node_id": self.node_id}

        if job_type == "compress":
            channels = int(meta.get("channels", 1))
            dtype = str(meta.get("dtype", "u8"))
            probe = self.entropy_gate.probe(raw)
            if channels > 1 and dtype == "i16" and probe.is_compressible and (len(raw) % (channels * 2) == 0):
                enc = self.codec.encode_i16(raw, n_ch=channels)
                if len(enc) < len(raw):
                    mode, out_raw = "DELTA_BP_ZSTD_I16", enc
                else:
                    mode, out_raw = "RAW_BYPASS", raw
            elif channels > 1 and dtype == "f32" and probe.is_compressible and (len(raw) % (channels * 4) == 0):
                enc = self.codec.encode_f32(raw, n_ch=channels)
                if len(enc) < len(raw):
                    mode, out_raw = "DELTA_BP_ZSTD_F32", enc
                else:
                    mode, out_raw = "RAW_BYPASS", raw
            else:
                mode, out_raw, _ = self.entropy_gate.compress_gated(raw)
            saved = max(0, len(raw) - len(out_raw))
            result.update({
                "mode": mode,
                "raw_bytes": len(raw),
                "out_bytes": len(out_raw),
                "ratio_x": round(len(raw) / max(1, len(out_raw)), 4),
                "in_sha256": sha256_bytes(raw),
                "out_sha256": sha256_bytes(out_raw),
                "h_raw_bpb": round(probe.h_raw_bpb, 4),
                "h_delta_best_bpb": round(probe.h_delta_best_bpb, 4),
                "best_stride": int(probe.best_stride),
                "bytes_saved": saved,
            })
            self.crdt.record_job(1, bytes_saved=saved)

        elif job_type == "radix_sort_u32":
            arr = np.frombuffer(raw, dtype=np.uint32).copy()
            mode, sorted_arr = self.sorter.dispatch(arr)
            out_raw = np.ascontiguousarray(sorted_arr, dtype=np.uint32).tobytes()
            result.update({
                "mode": mode,
                "n": int(arr.size),
                "out_sha256": sha256_bytes(out_raw),
                "epistemic_tag": "[ZERO-LOSS]",
            })
            self.crdt.record_job(1)

        elif job_type == "crt_ntt_convolve":
            n_a = int(meta["len_a"])
            n_b = int(meta["len_b"])
            a = np.frombuffer(raw[: n_a * 8], dtype=np.uint64)
            b = np.frombuffer(raw[n_a * 8 : (n_a + n_b) * 8], dtype=np.uint64)
            mode, conv = self.ntt.dispatch(a, b)
            if isinstance(conv, tuple):
                lo_arr, hi_arr = conv
                out_raw = np.ascontiguousarray(lo_arr, dtype=np.uint64).tobytes() + np.ascontiguousarray(hi_arr, dtype=np.uint64).tobytes()
                out_len = int(lo_arr.size)
            else:
                conv_arr = np.ascontiguousarray(conv, dtype=np.uint64)
                out_raw = conv_arr.tobytes()
                out_len = int(conv_arr.size)
            result.update({
                "mode": str(mode),
                "out_len": out_len,
                "out_sha256": sha256_bytes(out_raw),
                "epistemic_tag": "[ZERO-LOSS]",
            })
            self.crdt.record_job(1)

        elif job_type == "spmv_f64":
            rows = int(meta["rows"])
            cols = int(meta["cols"])
            mat = np.frombuffer(raw[: rows * cols * 8], dtype=np.float64).reshape(rows, cols)
            x = np.frombuffer(raw[rows * cols * 8 : (rows * cols + cols) * 8], dtype=np.float64)
            mode, y = self.sparse.spmv(mat, x)
            y_arr = np.ascontiguousarray(y, dtype=np.float64)
            out_raw = y_arr.tobytes()
            result.update({
                "mode": str(mode),
                "out_len": int(y_arr.size),
                "out_sha256": sha256_bytes(out_raw),
                "epistemic_tag": "[ZERO-LOSS]",
            })
            self.crdt.record_job(1)

        elif job_type == "bitmap_contains":
            universe = int(meta["universe"])
            n_keys = int(meta["n_keys"])
            n_queries = int(meta["n_queries"])
            keys = np.frombuffer(raw[: n_keys * 4], dtype=np.uint32)
            queries = np.frombuffer(raw[n_keys * 4 : (n_keys + n_queries) * 4], dtype=np.uint32)
            bm = BitmapRankSelect.from_keys(keys, universe=universe)
            hits = bm.batch_contains(queries)
            out_raw = np.ascontiguousarray(hits, dtype=np.uint8).tobytes()
            bm_bytes = int(bm.words.nbytes + bm.rank_dir.nbytes)
            result.update({
                "mode": "BITMAP_SWAR_512B",
                "hits": int(np.sum(hits)),
                "index_bytes": bm_bytes,
                "vs_py_set_est_x": round((n_keys * 72.0) / max(1, bm_bytes), 2),
                "epistemic_tag": "[ZERO-LOSS]",
            })
            self.crdt.record_job(1, bytes_saved=max(0, n_keys * 8 - bm_bytes))

        elif job_type == "elias_fano_next_geq":
            n_keys = int(meta["n_keys"])
            n_queries = int(meta["n_queries"])
            keys = np.frombuffer(raw[: n_keys * 8], dtype=np.uint64)
            queries = np.frombuffer(raw[n_keys * 8 : (n_keys + n_queries) * 8], dtype=np.uint64)
            mode, ef = EliasFano.dispatch(keys)
            if ef is None:
                return ERR_BAD_PAYLOAD, f"elias_fano refused: {mode}".encode("utf-8")
            idxs = ef.batch_next_geq(queries)
            out_raw = np.ascontiguousarray(idxs, dtype=np.int64).tobytes()
            ef_bytes = int(ef.low_words.nbytes + ef.high_words.nbytes + ef.sel1.nbytes + ef.sel0.nbytes)
            result.update({
                "mode": mode,
                "n_keys": n_keys,
                "ef_bytes": ef_bytes,
                "vs_u64_x": round((n_keys * 8.0) / max(1, ef_bytes), 3),
                "epistemic_tag": "[ZERO-LOSS]",
            })
            self.crdt.record_job(1, bytes_saved=max(0, n_keys * 8 - ef_bytes))

        elif job_type == "freivalds_verify":
            n = int(meta["n"])
            k_rounds = int(meta.get("k_rounds", 20))
            sz = n * n * 8
            a = np.frombuffer(raw[:sz], dtype=np.float64).reshape(n, n)
            b = np.frombuffer(raw[sz : 2 * sz], dtype=np.float64).reshape(n, n)
            c = np.frombuffer(raw[2 * sz : 3 * sz], dtype=np.float64).reshape(n, n)
            self.freivalds.k_rounds = k_rounds
            fr = self.freivalds.verify_batched(a, b, c)
            result.update({
                "mode": "FREIVALDS_BATCHED",
                "ok": bool(fr.passed),
                "fp_bound": float(fr.fp_bound),
                "epistemic_tag": "[PROB-VERIFIED]",
            })
            self.crdt.record_job(1)

        elif job_type == "entropy_probe":
            probe = self.entropy_gate.probe(raw)
            result.update({
                "mode": probe.recommended_mode,
                "h_raw_bpb": round(probe.h_raw_bpb, 4),
                "h_delta_best_bpb": round(probe.h_delta_best_bpb, 4),
                "best_stride": int(probe.best_stride),
                "is_compressible": bool(probe.is_compressible),
            })
            self.crdt.record_job(1)

        else:
            return ERR_BAD_PAYLOAD, f"unknown nexter job_type={job_type!r}".encode("utf-8")

        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
        self.ops_completed += 1
        return 0, pack_signed_envelope(result, out_raw)

    def _handle_crdt_sync(self, payload: bytes) -> tuple[int, bytes]:
        remote_state = json.loads(payload.decode("utf-8"))
        self.crdt.merge_dict(remote_state)
        merged = self.crdt.to_dict()
        return 0, json.dumps(merged, separators=(",", ":"), sort_keys=True).encode("utf-8")

    # ------------------------------------------------------------------
    # Legacy NXC1 BF16 / MoE shard handlers (require koliti_nexus.dll)
    # ------------------------------------------------------------------
    def _handle_shard_put(self, hdr: Nxc1Header, payload: bytes) -> tuple[int, bytes]:
        if not self.native_available or self.vault is None:
            return ERR_INTERNAL, b"native koliti_nexus.dll not loaded"
        if len(payload) < 12:
            return ERR_BAD_PAYLOAD, b""
        klen, mode, sflags, rows, cols = struct.unpack_from("<HBBII", payload, 0)
        key = payload[12 : 12 + klen].decode("utf-8")
        body = payload[12 + klen :]
        self._register_key(key)
        if hdr.flags & FLAG_XPLANE_SHARD:
            mat = NexusMatrix.from_bytes(body)
            self.vault.put_nexus_matrix_hot(key, mat)
        else:
            u16 = np.frombuffer(body, dtype=np.uint16).reshape(rows, cols)
            self.vault.put_bf16_shard(key, u16, mode=mode or NEXUS_MODE_X8, pin_hot=bool(sflags & 1))
        return 0, b""

    def _handle_linear_bf16(self, hdr: Nxc1Header, payload: bytes) -> tuple[int, bytes, int]:
        if not self.native_available or self.vault is None:
            return ERR_INTERNAL, b"native koliti_nexus.dll not loaded", 0
        key = self.id_to_key.get(hdr.shard_id_or_tag)
        if not key or not self.vault.has_shard(key):
            return ERR_SHARD_NOT_FOUND, b"", 0
        mat = self.vault.acquire(key)
        M, H = hdr.M, hdr.hidden_dim
        if hdr.flags & FLAG_BF16_X:
            x_u16 = np.frombuffer(payload, dtype=np.uint16).reshape(M, H)
            x_f32 = bf16_u16_to_f32(x_u16)
        else:
            x_f32 = np.frombuffer(payload, dtype=np.float32).reshape(M, H)
        y_f32 = mat.gemm_exact(x_f32)
        self.ops_completed += 1
        if hdr.flags & FLAG_FP32_Y:
            return 0, np.ascontiguousarray(y_f32, dtype=np.float32).tobytes(), FLAG_FP32_Y
        return 0, f32_to_bf16_u16(y_f32).tobytes(), FLAG_BF16_Y

    def _handle_moe_batch(self, hdr: Nxc1Header, payload: bytes) -> tuple[int, bytes, int]:
        if not self.native_available or self.vault is None or swiglu_exact is None:
            return ERR_INTERNAL, b"native koliti_nexus.dll not loaded", 0
        m_w, H, r_w, li = hdr.M, hdr.hidden_dim, hdr.aux_dim, hdr.layer_id
        _, r_tok, r_exp, r_wgt, x_u16 = unpack_moe_batch_payload(payload, m_w, H, r_w)
        x_f32 = bf16_u16_to_f32(x_u16)
        y_acc = np.zeros((m_w, H), dtype=np.float32)

        exp_groups: dict[int, list[tuple[int, float]]] = {}
        for i in range(r_w):
            exp_groups.setdefault(int(r_exp[i]), []).append((int(r_tok[i]), float(r_wgt[i])))

        for ei, items in exp_groups.items():
            trip = self.moe_triplets.get((li, ei))
            if not trip or not all(trip):
                return ERR_SHARD_NOT_FOUND, b"", 0
            gk, uk, dk = trip
            if not (self.vault.has_shard(gk) and self.vault.has_shard(uk) and self.vault.has_shard(dk)):
                return ERR_SHARD_NOT_FOUND, b"", 0
            mg, mu, md = self.vault.acquire(gk), self.vault.acquire(uk), self.vault.acquire(dk)
            tok_slots = np.asarray([t for t, _ in items], dtype=np.int64)
            w_arr = np.asarray([w for _, w in items], dtype=np.float32)
            x_sub = np.ascontiguousarray(x_f32[tok_slots], dtype=np.float32)
            y_sub = swiglu_exact(mg, mu, md, x_sub, weights=w_arr)
            for idx_local, slot in enumerate(tok_slots):
                y_acc[slot] += y_sub[idx_local]

        self.ops_completed += 1
        if hdr.flags & FLAG_FP32_Y:
            return 0, y_acc.tobytes(), FLAG_FP32_Y | FLAG_REDUCE_LOCAL
        return 0, f32_to_bf16_u16(y_acc).tobytes(), FLAG_BF16_Y | FLAG_REDUCE_LOCAL

    # ------------------------------------------------------------------
    # Async multiplexed TCP framing loop
    # ------------------------------------------------------------------
    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._client_tasks.add(task)
        self._client_writers.add(writer)
        sock = writer.get_extra_info("socket")
        if sock is not None:
            tune_tcp_socket(sock)
        write_lock = asyncio.Lock()

        try:
            while True:
                try:
                    hdr, payload = await read_frame(reader)
                except (asyncio.IncompleteReadError, ConnectionResetError):
                    break
                self.wire_rx_bytes += 64 + len(payload)
                self.inflight_jobs += 1
                t0 = time.perf_counter()

                err_code = 0
                rsp_flags = 0
                rsp_payload = b""
                out_M = hdr.M
                out_H = hdr.hidden_dim
                rsp_magic = NXC2_RSP_MAGIC if hdr.magic == NXC2_REQ_MAGIC else NXC1_RSP_MAGIC

                try:
                    if hdr.op == OP_PING:
                        info = {
                            "node_id": self.node_id,
                            "ops": self.ops_completed,
                            "inflight": self.inflight_jobs,
                            "native_dll": self.native_available,
                            "vault": self.vault.telemetry() if self.vault is not None else {},
                            "crdt": self.crdt.summary(),
                        }
                        rsp_payload = json.dumps(info).encode("utf-8")
                    elif hdr.op == OP_HEARTBEAT:
                        rsp_payload = json.dumps({
                            "node_id": self.node_id,
                            "inflight": self.inflight_jobs,
                            "ops": self.ops_completed,
                            "block_used_mb": round(self._block_used_bytes / (1024 * 1024), 3),
                            "blocks_cached": len(self._block_descs),
                            "crdt_digest": self.crdt.digest(),
                            "ts": time.time(),
                        }).encode("utf-8")
                    elif hdr.op == OP_NEXTER_CAPS:
                        rsp_payload = json.dumps(self.capabilities()).encode("utf-8")
                        rsp_flags |= FLAG_NEXTER_JSON
                    elif hdr.op == OP_AUTH_CHALLENGE:
                        err_code, rsp_payload = self._handle_auth_challenge(payload)
                    elif hdr.op == OP_BLOCK_PUT:
                        err_code, rsp_payload = await asyncio.to_thread(self._handle_block_put, payload)
                    elif hdr.op == OP_BLOCK_GET:
                        err_code, rsp_payload = await asyncio.to_thread(self._handle_block_get, payload)
                    elif hdr.op == OP_NEXTER_JOB:
                        err_code, rsp_payload = await asyncio.to_thread(self._handle_nexter_job, payload)
                    elif hdr.op == OP_CRDT_SYNC:
                        err_code, rsp_payload = self._handle_crdt_sync(payload)
                        rsp_flags |= FLAG_NEXTER_JSON
                    elif hdr.op == OP_SHARD_PUT:
                        err_code, rsp_payload = await asyncio.to_thread(self._handle_shard_put, hdr, payload)
                    elif hdr.op == OP_LINEAR_BF16:
                        err_code, rsp_payload, rsp_flags = await asyncio.to_thread(
                            self._handle_linear_bf16, hdr, payload
                        )
                    elif hdr.op == OP_MOE_BATCH:
                        err_code, rsp_payload, rsp_flags = await asyncio.to_thread(
                            self._handle_moe_batch, hdr, payload
                        )
                    elif hdr.op == OP_PREFETCH_HINT:
                        if self.vault is not None:
                            pairs = unpack_prefetch_list(payload)
                            keys_to_pf: list[str] = []
                            for li, ei in pairs:
                                trip = self.moe_triplets.get((li, ei))
                                if trip:
                                    keys_to_pf.extend(k for k in trip if k)
                            self.vault.prefetch(keys_to_pf)
                        rsp_payload = b""
                    elif hdr.op == OP_SHARD_STATUS:
                        ev = list(self.evicted_recent)
                        self.evicted_recent.clear()
                        info = {
                            "node_id": self.node_id,
                            "hot_keys": self.vault.hot_keys() if self.vault is not None else [],
                            "evicted_since_last": ev,
                            "vault": self.vault.telemetry() if self.vault is not None else {},
                            "blocks": list(self._block_descs.keys()),
                        }
                        rsp_payload = json.dumps(info).encode("utf-8")
                    else:
                        err_code = ERR_BAD_PAYLOAD
                except Exception as exc:
                    err_code = ERR_INTERNAL
                    rsp_payload = f"{type(exc).__name__}: {exc}".encode("utf-8")
                finally:
                    self.inflight_jobs = max(0, self.inflight_jobs - 1)

                if err_code != 0:
                    rsp_flags |= FLAG_ERR

                comp_ms = float((time.perf_counter() - t0) * 1000.0)
                rsp_hdr, rsp_body = make_frame(
                    magic=rsp_magic,
                    op=hdr.op,
                    req_id=hdr.req_id,
                    payload=rsp_payload,
                    flags=rsp_flags,
                    layer_id=hdr.layer_id,
                    shard_id=hdr.shard_id_or_tag,
                    M=out_M,
                    hidden_dim=out_H,
                    aux_dim=err_code,
                    metric_f32=comp_ms,
                )
                async with write_lock:
                    writer.write(rsp_hdr)
                    if rsp_body:
                        writer.write(rsp_body)
                    await writer.drain()
                self.wire_tx_bytes += 64 + len(rsp_body)
        finally:
            self._client_writers.discard(writer)
            if task is not None:
                self._client_tasks.discard(task)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port, limit=64 * 1024 * 1024)
        # Support ephemeral port=0 cleanly
        if self._server.sockets:
            self.port = int(self._server.sockets[0].getsockname()[1])
        print(
            f"[nexus-worker] {self.node_id} NXC2 TCP listening on {self.host}:{self.port} "
            f"(vault={self.vault_dir}, ram={self.ram_budget_mb:.0f}MB, native={self.native_available})",
            flush=True,
        )

    def warmup(self) -> None:
        """Pre-warm disk-cached Numba JIT kernels so first NXC2 job hits sub-ms latency."""
        try:
            tiny_u32 = np.arange(4096, 0, -1, dtype=np.uint32)
            self.sorter.dispatch(tiny_u32)
            tiny_mat = np.zeros((16, 16), dtype=np.float64)
            tiny_mat[0, 0] = 1.0
            self.sparse.spmv(tiny_mat, np.ones(16, dtype=np.float64))
        except Exception:
            pass

    async def serve_forever(self) -> None:
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        # On stop/kill, abort active client sockets immediately so peers observe EOF/failover
        for w in list(self._client_writers):
            try:
                w.close()
            except Exception:
                pass
        for t in list(self._client_tasks):
            t.cancel()
        if self._client_tasks:
            await asyncio.gather(*list(self._client_tasks), return_exceptions=True)
        self._client_tasks.clear()
        self._client_writers.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        if self.vault is not None:
            self.vault.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="KOLITI-NEXUS NXC2 Local-Cloud Worker Node")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9101)
    ap.add_argument("--node-id", default="worker-0")
    ap.add_argument("--ram-mb", type=float, default=512.0)
    ap.add_argument("--disk-mb", type=float, default=1024.0)
    ap.add_argument("--vault-dir", default="")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-native", action="store_true")
    ap.add_argument("--secret-env", default="NEXUS_CLUSTER_SECRET")
    args = ap.parse_args()

    sec_hex = os.environ.get(args.secret_env, "").strip()
    secret = bytes.fromhex(sec_hex) if sec_hex else None

    srv = NexusWorkerServer(
        host=args.host,
        port=args.port,
        node_id=args.node_id,
        ram_budget_mb=args.ram_mb,
        disk_budget_mb=args.disk_mb,
        vault_dir=args.vault_dir or None,
        threads=args.threads,
        cluster_secret=secret,
        enable_native=not args.no_native,
    )

    async def _run() -> None:
        await srv.start()
        try:
            await srv.serve_forever()
        except asyncio.CancelledError:
            pass
        finally:
            await srv.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
