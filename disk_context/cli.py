"""Command-line interface for standalone ``disk_context``.

Subcommands:
  - ``info``          : Show capabilities, codecs, presets, and optional packages.
  - ``bench``         : Measure real zero-RAM streaming latency & SSD bypass % (JSON).
  - ``verify``        : Run exhaustive round-trip, CRC32 tamper, WAL, radix, and
                        zero-RAM accuracy tests in a temporary directory.
  - ``inspect <dir>`` : Inspect an existing vault directory read-only.
  - ``demo-zero-ram`` : Measure real process RSS while scaling 2K -> 32K tokens
                        with ``ram_pages=0``.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .codecs import (
    CODEC_RAW,
    MODE_BF16_EXACT,
    MODE_FP16,
    MODE_FP32_EXACT,
    MODE_FWHT_Q4,
    MODE_INT8,
    MODE_K8V4,
    VALID_MODES,
    KVCacheCorruptionError,
    bf16_u16_to_f32,
    decode_kv_page,
    decode_kv_page_bf16_u16,
    encode_kv_page,
    f32_to_bf16_u16,
    probe_native_capabilities,
)
from .engine import DiskContextConfig, DiskContextStore, MultiLayerDiskContext
from .lba_vault import FRAME_HDR, SLAB_FILENAME, WAL_FILENAME, WAL_RECORD_SIZE, LbaKvVault
from .radix_tree import RADIX_FILENAME, DiskPrefixRadixTree

PACKAGE_VERSION = "29.0.0"


# ---------------------------------------------------------------------------
# Cross-platform real process RSS measurement (bytes)
# ---------------------------------------------------------------------------
class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def measure_rss_bytes() -> tuple[int, str]:
    """Return ``(rss_bytes, source_tag)`` using Win32, POSIX, or tracemalloc."""
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            get_mem = getattr(k32, "K32GetProcessMemoryInfo", None) or psapi.GetProcessMemoryInfo
            get_mem.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong]
            get_mem.restype = ctypes.c_int
            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
            handle = k32.GetCurrentProcess()
            if get_mem(handle, ctypes.byref(pmc), pmc.cb):
                return int(pmc.WorkingSetSize), "win32_working_set"
        except Exception:
            pass
    else:
        try:
            import resource as _res

            ru = _res.getrusage(_res.RUSAGE_SELF).ru_maxrss
            # macOS reports bytes, Linux reports KiB
            rss = int(ru) if sys.platform == "darwin" else int(ru) * 1024
            return rss, "posix_rusage"
        except Exception:
            pass
    if tracemalloc.is_tracing():
        cur, _ = tracemalloc.get_traced_memory()
        return int(cur), "tracemalloc"
    return 0, "unavailable"


def _probe_optional_pkg(name: str) -> Optional[str]:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def _full_ram_ref_attn(q_hqd: np.ndarray, k_htd: np.ndarray, v_htd: np.ndarray, *, causal: bool = False) -> np.ndarray:
    H_q, Q, D = q_hqd.shape
    H_kv, T, _ = k_htd.shape
    scale = 1.0 / math.sqrt(float(D))
    out = np.zeros((H_q, Q, D), dtype=np.float64)
    g_sz = max(1, H_q // H_kv)
    for hh in range(H_q):
        kvh = min(hh // g_sz, H_kv - 1) if (H_q % H_kv == 0) else min(hh, H_kv - 1)
        k64 = k_htd[kvh].astype(np.float64)
        v64 = v_htd[kvh].astype(np.float64)
        q64 = q_hqd[hh].astype(np.float64)
        scores = (q64 @ k64.T) * scale
        if causal:
            p_off = T - Q
            for qi in range(Q):
                t_q = p_off + qi
                scores[qi, t_q + 1 :] = -np.inf
        m = np.max(scores, axis=-1, keepdims=True)
        w = np.exp(scores - m)
        w /= np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-300)
        out[hh] = w @ v64
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Subcommand: info
# ---------------------------------------------------------------------------
def cmd_info(_args: argparse.Namespace) -> int:
    payload = {
        "package": "disk_context",
        "version": PACKAGE_VERSION,
        "valid_modes": list(VALID_MODES),
        "presets": [
            "zero_ram_exact",
            "zero_ram_certified",
            "tiered_lossless",
            "tiered_q4_dense",
        ],
        "optional_packages": {
            "numpy": str(np.__version__),
            "torch": _probe_optional_pkg("torch"),
            "transformers": _probe_optional_pkg("transformers"),
        },
        "native_capabilities": probe_native_capabilities(),
        "platform": sys.platform,
    }
    print(json.dumps(payload, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Subcommand: bench
# ---------------------------------------------------------------------------
def cmd_bench(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(int(args.seed))
    T = int(args.tokens)
    H = int(args.heads)
    D = int(args.head_dim)
    page_size = int(args.page_size)
    mode = str(args.mode)
    eps = float(args.eps_mass)
    batch_pages = int(args.batch_pages)

    tmp_dir = Path(tempfile.mkdtemp(prefix="nexus_dkv_bench_"))
    try:
        cfg = DiskContextConfig(
            vault_dir=tmp_dir,
            kv_mode=mode,
            page_size=page_size,
            ram_pages=0,
            l2_budget_mb=0.0,
            eps_mass=eps,
            use_cert_prune=(eps > 0.0),
            stream_batch_pages=batch_pages,
            auto_cleanup_temp=False,
        )
        # Create clustered pages so certified hybrid pruning achieves realistic bypass
        n_pages = (T + page_size - 1) // page_size
        k_chunks: list[np.ndarray] = []
        v_chunks: list[np.ndarray] = []
        with DiskContextStore(H, D, config=cfg) as store:
            t_write0 = time.perf_counter()
            for pi in range(n_pages):
                nt = min(page_size, T - pi * page_size)
                center = rng.standard_normal((H, 1, D)).astype(np.float32) * 2.0
                if pi == n_pages // 2:
                    center += np.float32(5.0)
                kp = center + rng.standard_normal((H, nt, D)).astype(np.float32) * 0.25
                vp = rng.standard_normal((H, nt, D)).astype(np.float32)
                if mode == MODE_BF16_EXACT:
                    kp_u16 = f32_to_bf16_u16(kp)
                    vp_u16 = f32_to_bf16_u16(vp)
                    store.append(kp_u16, vp_u16, flush_partial=(pi == n_pages - 1))
                    k_chunks.append(bf16_u16_to_f32(kp_u16))
                    v_chunks.append(bf16_u16_to_f32(vp_u16))
                else:
                    store.append(kp, vp, flush_partial=(pi == n_pages - 1))
                    k_chunks.append(kp)
                    v_chunks.append(vp)
            store.flush_to_disk()
            write_ms = (time.perf_counter() - t_write0) * 1e3

            # Query targeting the hot cluster
            q = (k_chunks[n_pages // 2][:, 0:1, :] * 1.25).astype(np.float32)
            t_attn0 = time.perf_counter()
            out_dkv, astats = store.attend(q, causal=False)
            attn_ms = (time.perf_counter() - t_attn0) * 1e3

            k_all = np.concatenate(k_chunks, axis=1)
            v_all = np.concatenate(v_chunks, axis=1)
            ref = _full_ram_ref_attn(q, k_all, v_all, causal=False)
            max_err = float(np.max(np.abs(out_dkv - ref)))
            sstats = store.stats()
            rss_b, rss_src = measure_rss_bytes()

        result = {
            "tokens": T,
            "heads": H,
            "head_dim": D,
            "page_size": page_size,
            "mode": mode,
            "eps_mass": eps,
            "stream_batch_pages": batch_pages,
            "ram_pages": 0,
            "write_ms": round(write_ms, 3),
            "stream_attend_ms": round(attn_ms, 3),
            "max_abs_err_vs_ram_ref": max_err,
            "ssd_bypass_pct": astats["ssd_bypass_pct"],
            "pages_pruned_before_disk": sstats["pages_pruned_before_disk"],
            "pages_read_from_disk": sstats["pages_read_from_disk"],
            "bytes_read_from_disk": sstats["bytes_read_from_disk"],
            "vault_slab_bytes": sstats["vault_slab_bytes"],
            "compression_ratio": sstats["compression_ratio"],
            "rss_mib": round(rss_b / (1024.0 ** 2), 2),
            "rss_source": rss_src,
            "crc32_checks": sstats["crc32_checks"],
            "crc32_failures": sstats["crc32_failures"],
        }
        print(json.dumps(result, indent=2))
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subcommand: inspect
# ---------------------------------------------------------------------------
def cmd_inspect(args: argparse.Namespace) -> int:
    vdir = Path(args.vault_dir)
    if not vdir.is_dir():
        print(json.dumps({"error": f"Vault directory not found: {vdir}"}), file=sys.stderr)
        return 2
    with LbaKvVault(vdir, read_only=True) as vault:
        vstats = vault.stats()
        crc_report = vault.verify_all_crc32() if args.verify_crc else None
    radix_stats = None
    if (vdir / RADIX_FILENAME).is_file():
        rt = DiskPrefixRadixTree(vdir, read_only=True)
        radix_stats = rt.stats()
    payload = {
        "vault": vstats,
        "radix": radix_stats,
        "crc_verification": crc_report,
    }
    print(json.dumps(payload, indent=2))
    if crc_report is not None and not crc_report["ok"]:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Subcommand: verify
# ---------------------------------------------------------------------------
def cmd_verify(_args: argparse.Namespace) -> int:
    rng = np.random.default_rng(2026)
    checks: list[dict[str, Any]] = []
    root_tmp = Path(tempfile.mkdtemp(prefix="nexus_dkv_verify_"))

    def _record(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"Check {name!r} failed: {detail}")

    try:
        # 1. BF16 exact 0 bit-flip round-trip (specials + structured + incompressible RAW_BYPASS)
        specials = np.array([0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x7F7F, 0x7F80, 0xFF80, 0x7FC1, 0xFFFF], dtype=np.uint16)
        k_u16 = rng.integers(0, 65536, size=(2, 64, 32), dtype=np.uint16)
        v_u16 = rng.integers(0, 65536, size=(2, 64, 32), dtype=np.uint16)
        k_u16.ravel()[: specials.size] = specials
        c_id, blob, crc, st = encode_kv_page(k_u16, v_u16, MODE_BF16_EXACT)
        kd, vd = decode_kv_page_bf16_u16(c_id, blob, 64, 2, 32, expected_crc32=crc)
        flips_rand = int(np.sum(kd != k_u16) + np.sum(vd != v_u16))
        _record("bf16_exact_random_0_flips", flips_rand == 0 and c_id == CODEC_RAW, {"flips": flips_rand, "codec": c_id})

        k_comp = np.full((2, 64, 32), 0x3F80, dtype=np.uint16)
        v_comp = np.full((2, 64, 32), 0x4000, dtype=np.uint16)
        c_id2, blob2, crc2, st2 = encode_kv_page(k_comp, v_comp, MODE_BF16_EXACT)
        kd2, vd2 = decode_kv_page_bf16_u16(c_id2, blob2, 64, 2, 32, expected_crc32=crc2)
        flips_comp = int(np.sum(kd2 != k_comp) + np.sum(vd2 != v_comp))
        _record(
            "bf16_exact_compressed_0_flips",
            flips_comp == 0 and len(blob2) < st2["logical_bytes"] and float(np.max(st2["r_quant"])) == 0.0,
            {"flips": flips_comp, "ratio": round(st2["logical_bytes"] / max(1, len(blob2)), 2)},
        )

        # 2. FP32 exact 0 bit-flip round-trip (including -0.0, subnormals, Inf, NaN payload)
        k_f32 = rng.standard_normal((2, 64, 32)).astype(np.float32)
        v_f32 = rng.standard_normal((2, 64, 32)).astype(np.float32)
        u_spec = np.array([0x00000000, 0x80000000, 0x00000001, 0x7F800000, 0xFF800000, 0x7FC12345], dtype=np.uint32)
        k_f32.view(np.uint32).ravel()[: u_spec.size] = u_spec
        c32, b32, crc32_32, _ = encode_kv_page(k_f32, v_f32, MODE_FP32_EXACT)
        kd32, vd32 = decode_kv_page(c32, b32, MODE_FP32_EXACT, 64, 2, 32, expected_crc32=crc32_32)
        flips32 = int(
            np.sum(kd32.view(np.uint32) != k_f32.view(np.uint32))
            + np.sum(vd32.view(np.uint32) != v_f32.view(np.uint32))
        )
        _record("fp32_exact_0_flips", flips32 == 0, {"flips": flips32, "codec": c32})

        # 3. Quantized & FP16 codecs round-trip sanity
        for qmode in (MODE_FWHT_Q4, MODE_K8V4, MODE_INT8, MODE_FP16):
            kq = rng.standard_normal((2, 32, 64)).astype(np.float32)
            vq = rng.standard_normal((2, 32, 64)).astype(np.float32)
            cq, bq, crcq, stq = encode_kv_page(kq, vq, qmode)
            kqd, vqd = decode_kv_page(cq, bq, qmode, 32, 2, 64, expected_crc32=crcq)
            finite_ok = bool(np.all(np.isfinite(kqd)) and np.all(np.isfinite(vqd)))
            _record(f"codec_{qmode}_roundtrip", finite_ok and kqd.shape == kq.shape, {"bytes": len(bq), "logical": stq["logical_bytes"]})

        # 4. Codec-level CRC32 tamper rejection
        tampered = bytearray(b32)
        tampered[len(tampered) // 2] ^= 0x01
        caught_codec = False
        try:
            decode_kv_page(c32, bytes(tampered), MODE_FP32_EXACT, 64, 2, 32, expected_crc32=crc32_32)
        except KVCacheCorruptionError:
            caught_codec = True
        _record("codec_crc32_tamper_rejected", caught_codec)

        # 5. LbaKvVault payload tamper, header tamper, WAL replay, and torn-tail truncation
        vdir_wal = root_tmp / "wal_test"
        with LbaKvVault(vdir_wal, checkpoint_interval=4) as vault:
            pids = []
            for i in range(6):
                pld = f"page-payload-{i:04d}".encode("ascii") * 16
                pids.append(
                    vault.write_page(
                        mode_id=1, codec_id=0, num_tokens=16, num_kv_heads=1, head_dim=8,
                        logical_bytes=len(pld), payload=pld, layer_idx=0
                    )
                )
        # Append torn tail bytes to WAL and reopen
        wal_path = vdir_wal / WAL_FILENAME
        orig_wal_len = wal_path.stat().st_size
        with open(wal_path, "ab") as wf:
            wf.write(b"\xDE\xAD\xBE\xEF" * 5)  # 20B < 64B WAL record
        with LbaKvVault(vdir_wal) as vault:
            replayed_ok = all(vault.has_page(p) for p in pids) and vault._torn_tail_truncated_bytes == 20
            rep = vault.verify_all_crc32()
        _record("wal_replay_and_torn_tail", replayed_ok and rep["ok"], {"checked": rep["checked_pages"], "truncated": 20})

        # Tamper slab payload byte -> must raise KVCacheCorruptionError
        slab_path = vdir_wal / SLAB_FILENAME
        slab_data = bytearray(slab_path.read_bytes())
        slab_data[FRAME_HDR.size + 4] ^= 0x80
        slab_path.write_bytes(slab_data)
        caught_payload = False
        with LbaKvVault(vdir_wal, read_only=True) as vault:
            try:
                vault.read_page(pids[0])
            except KVCacheCorruptionError:
                caught_payload = True
        _record("vault_payload_crc32_tamper", caught_payload)

        # Tamper slab header byte on page 1 -> must raise KVCacheCorruptionError
        with LbaKvVault(vdir_wal, read_only=True) as vault:
            rec1 = vault.get_record(pids[1])
            assert rec1 is not None
            off1 = rec1.offset
        slab_data = bytearray(slab_path.read_bytes())
        slab_data[off1 + 10] ^= 0x04
        slab_path.write_bytes(slab_data)
        caught_hdr = False
        with LbaKvVault(vdir_wal, read_only=True) as vault:
            try:
                vault.read_page(pids[1])
            except KVCacheCorruptionError:
                caught_hdr = True
        _record("vault_header_crc32_tamper", caught_hdr)

        # 6. Radix tree persistence + pinning + quota LRU eviction
        vdir_rdx = root_tmp / "radix_test"
        with LbaKvVault(vdir_rdx, l3_quota_bytes=600) as vault:
            rt = DiskPrefixRadixTree(vdir_rdx, page_size=4, kv_mode=MODE_BF16_EXACT, on_pin=vault.pin_page, on_unpin=vault.unpin_page)
            vault._on_evict = rt.evict_page
            p1 = vault.write_page(mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=8, logical_bytes=200, payload=b"A" * 200)
            p2 = vault.write_page(mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=8, logical_bytes=200, payload=b"B" * 200)
            hashes = rt.insert_blocks([1, 2, 3, 4, 5, 6, 7, 8], layer_idx=0, page_ids=[p1, p2])
            rt.pin_path(hashes[:1])  # pin p1
            # Write two more 200B pages -> exceeds 600B quota, must evict unpinned p2 NOT pinned p1!
            p3 = vault.write_page(mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=8, logical_bytes=200, payload=b"C" * 200)
            p4 = vault.write_page(mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=8, logical_bytes=200, payload=b"D" * 200)
            _ = (p3, p4)
            pin_kept = vault.has_page(p1) and (not vault.has_page(p2))
            rt.close()
        rt2 = DiskPrefixRadixTree(vdir_rdx, page_size=4, kv_mode=MODE_BF16_EXACT, read_only=True)
        pm = rt2.match_prefix([1, 2, 3, 4, 5, 6, 7, 8])
        _record("radix_persist_pin_evict", pin_kept and pm.matched_tokens == 4 and pm.layer_pages.get(0) == [p1], {"matched": pm.matched_tokens, "pin_kept": pin_kept})

        # 7. True ram_pages=0 streaming attention accuracy (single-query, causal multi-query, GQA)
        cfg_zero = DiskContextConfig.zero_ram_exact(vault_dir=root_tmp / "zero_ram", page_size=32, stream_batch_pages=3)
        with DiskContextStore(num_kv_heads=2, head_dim=32, config=cfg_zero) as store:
            k_raw = rng.standard_normal((2, 330, 32)).astype(np.float32)
            v_raw = rng.standard_normal((2, 330, 32)).astype(np.float32)
            ku = f32_to_bf16_u16(k_raw)
            vu = f32_to_bf16_u16(v_raw)
            store.append(ku, vu, flush_partial=False)
            k_ref = bf16_u16_to_f32(ku)
            v_ref = bf16_u16_to_f32(vu)

            # Single query (triggers double-buffered > stream_batch_pages)
            q1 = rng.standard_normal((4, 1, 32)).astype(np.float32)  # GQA: 4 Q heads, 2 KV heads
            out1, st1 = store.attend(q1, causal=False)
            ref1 = _full_ram_ref_attn(q1, k_ref, v_ref, causal=False)
            err1 = float(np.max(np.abs(out1 - ref1)))

            # Multi-query causal
            qc = rng.standard_normal((4, 5, 32)).astype(np.float32)
            outc, _ = store.attend(qc, causal=True)
            refc = _full_ram_ref_attn(qc, k_ref, v_ref, causal=True)
            errc = float(np.max(np.abs(outc - refc)))

            sstats = store.stats()
            _record(
                "zero_ram_streaming_accuracy",
                err1 < 1e-6 and errc < 1e-6 and sstats["ram_resident_pages"] == 0 and sstats["streaming_batches_executed"] > 1,
                {"max_err_q1": err1, "max_err_causal": errc, "batches": sstats["streaming_batches_executed"]},
            )

        # 8. Pre-disk certified hybrid Sphere+AABB pruning
        cfg_cert = DiskContextConfig.zero_ram_certified(vault_dir=root_tmp / "cert", page_size=32, eps_mass=1e-3, stream_batch_pages=4)
        with DiskContextStore(num_kv_heads=2, head_dim=32, config=cfg_cert) as store:
            ks: list[np.ndarray] = []
            vs: list[np.ndarray] = []
            for pi in range(24):
                center = rng.standard_normal((2, 1, 32)).astype(np.float32) * (6.0 if pi == 7 else 1.0)
                kp = center + rng.standard_normal((2, 32, 32)).astype(np.float32) * 0.1
                vp = rng.standard_normal((2, 32, 32)).astype(np.float32)
                ku = f32_to_bf16_u16(kp)
                vu = f32_to_bf16_u16(vp)
                store.append(ku, vu)
                ks.append(bf16_u16_to_f32(ku))
                vs.append(bf16_u16_to_f32(vu))
            k_all = np.concatenate(ks, axis=1)
            v_all = np.concatenate(vs, axis=1)
            qh = (ks[7][:, 0:1, :] * 1.5).astype(np.float32)
            out_p, pst = store.attend(qh, causal=False)
            ref_p = _full_ram_ref_attn(qh, k_all, v_all, causal=False)
            err_p = float(np.max(np.abs(out_p - ref_p)))
            v_max = float(np.max(np.abs(v_all)))
            bound = 1e-3 * 2.0 * v_max + 1e-5
            _record(
                "cert_hybrid_predisk_pruning",
                pst["pages_pruned_before_disk"] > 0 and err_p <= bound,
                {"pruned": pst["pages_pruned_before_disk"], "ssd_bypass_pct": pst["ssd_bypass_pct"], "err": err_p, "bound": bound},
            )

        # 9. Tail-only compact_tree_slots (must NOT read untouched prefix pages!)
        cfg_cmp = DiskContextConfig.zero_ram_exact(vault_dir=root_tmp / "compact", page_size=16)
        with DiskContextStore(num_kv_heads=1, head_dim=8, config=cfg_cmp) as store:
            kc = np.arange(1, 1 + 80 * 8, dtype=np.float32).reshape(1, 80, 8)
            vc = (kc * 0.5).astype(np.float32)
            store.append(f32_to_bf16_u16(kc), f32_to_bf16_u16(vc), flush_partial=True)
            reads_before = store.pages_read_from_disk
            new_len = store.compact_tree_slots(prefix_len=66, accepted_nodes=[1, 4, 9])
            reads_delta = store.pages_read_from_disk - reads_before
            # Only page 4 (tokens 64..80) overlaps prefix_len=66 -> exactly 1 disk read!
            k_p4, _ = store.get_page_kv(4)
            expected_toks = bf16_u16_to_f32(f32_to_bf16_u16(kc[:, [64, 65, 67, 70, 75], :]))
            ok_cmp = new_len == 69 and reads_delta == 1 and bool(np.array_equal(k_p4, expected_toks))
            _record("tail_only_compact_tree_slots", ok_cmp, {"new_len": new_len, "disk_reads": reads_delta})

        # 10. disk_mmap metadata resize safety (Windows WinError 32/1224 regression)
        cfg_mm = DiskContextConfig.zero_ram_exact(vault_dir=root_tmp / "mmap_meta", page_size=8, metadata_tier="disk_mmap")
        with DiskContextStore(num_kv_heads=1, head_dim=8, config=cfg_mm) as store:
            # Force >64 pages to trigger memmap capacity doubling
            km = rng.standard_normal((1, 8 * 70, 8)).astype(np.float32)
            vm = rng.standard_normal((1, 8 * 70, 8)).astype(np.float32)
            store.append(f32_to_bf16_u16(km), f32_to_bf16_u16(vm))
            qm = rng.standard_normal((1, 1, 8)).astype(np.float32)
            om, _ = store.attend(qm)
            _record("disk_mmap_metadata_resize", store.num_pages == 70 and bool(np.all(np.isfinite(om))), {"pages": store.num_pages})

        # 11. MultiLayerDiskContext shared vault + prefix attach + cross-layer prefetch
        vdir_ml = root_tmp / "multi"
        tids = list(range(100, 100 + 64))
        cfg_ml = DiskContextConfig.zero_ram_exact(vault_dir=vdir_ml, page_size=32)
        with MultiLayerDiskContext(num_layers=2, num_kv_heads=1, head_dim=16, config=cfg_ml) as mctx:
            for li in range(2):
                kl = rng.standard_normal((1, 64, 16)).astype(np.float32)
                vl = rng.standard_normal((1, 64, 16)).astype(np.float32)
                pids = mctx.append(li, f32_to_bf16_u16(kl), f32_to_bf16_u16(vl), token_ids=tids)
                assert len(pids) == 2
            mctx.prefetch_pages_async(1, [0, 1])
            mctx.flush_to_disk()
            vrep = mctx.verify_all_crc32()
        with MultiLayerDiskContext(num_layers=2, num_kv_heads=1, head_dim=16, config=cfg_ml) as mctx2:
            pm_ml = mctx2.match_and_attach_prefix(tids)
            ok_ml = vrep["ok"] and pm_ml.matched_tokens == 64 and mctx2[0].num_tokens == 64 and mctx2[1].num_tokens == 64
            _record("multilayer_shared_vault_and_prefix", ok_ml, {"matched_tokens": pm_ml.matched_tokens})

        # 12. Optional bridges smoke check
        from .bridges.nexus_bridge import NexusDiskSessionAdapter

        with NexusDiskSessionAdapter(num_kv_heads=1, head_dim=16, page_size=16, mode=MODE_BF16_EXACT) as adp:
            adp.append(rng.standard_normal((1, 32, 16)).astype(np.float32), rng.standard_normal((1, 32, 16)).astype(np.float32))
            oa, sta = adp.attend(rng.standard_normal((1, 1, 16)).astype(np.float32))
            _record("nexus_adapter_smoke", adp.num_tokens == 32 and bool(np.all(np.isfinite(oa))) and sta["crc32_failures"] == 0)

        if _probe_optional_pkg("torch") is not None:
            import torch
            from .bridges.hf_cache import DiskOffloadHFCache
            from .bridges.pytorch import PyTorchDiskKVCache

            with PyTorchDiskKVCache(2, 16, config=DiskContextConfig.zero_ram_exact(page_size=16)) as pcache:
                kt = torch.randn(2, 32, 16, dtype=torch.bfloat16)
                vt = torch.randn(2, 32, 16, dtype=torch.bfloat16)
                pcache.append(kt, vt)
                k0, _ = pcache.get_page_tensors(0)
                exact_bf16 = bool(torch.equal(k0.view(torch.uint16), kt[:, :16, :].view(torch.uint16)))
                qt = torch.randn(2, 1, 16, dtype=torch.bfloat16)
                ot, _ = pcache.attend(qt)
                _record("pytorch_zero_copy_bf16_bridge", exact_bf16 and ot.dtype == torch.bfloat16)

            with DiskOffloadHFCache(config=DiskContextConfig.zero_ram_exact(page_size=16), num_layers=2) as hfc:
                k0_in = torch.randn(1, 2, 16, 16, dtype=torch.bfloat16)
                v0_in = torch.randn(1, 2, 16, 16, dtype=torch.bfloat16)
                hfc.update(k0_in, v0_in, 0)
                hfc.update(k0_in, v0_in, 1)
                q_in = torch.randn(1, 2, 1, 16, dtype=torch.bfloat16)
                oh = hfc.attend_streaming(q_in, 0, causal=True)
                _record(
                    "hf_cache_bridge_smoke",
                    hfc.get_seq_length(0) == 16 and hfc.stats()["active_materialized_layers"] == 0 and oh.shape == q_in.shape,
                )

        print(json.dumps({"ok": True, "passed": len(checks), "checks": checks}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "checks": checks}, indent=2), file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(root_tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subcommand: demo-zero-ram (real RSS scaling 2K -> 32K tokens, ram_pages=0)
# ---------------------------------------------------------------------------
def cmd_demo_zero_ram(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(7)
    H = int(args.heads)
    D = int(args.head_dim)
    page_size = int(args.page_size)
    targets = [2048, 4096, 8192, 16384, 32768]
    tmp_dir = Path(tempfile.mkdtemp(prefix="nexus_dkv_demo_"))

    tracemalloc.start()
    try:
        cfg = DiskContextConfig.zero_ram_exact(
            vault_dir=tmp_dir,
            page_size=page_size,
            stream_batch_pages=4,
            auto_cleanup_temp=False,
        )
        rows: list[dict[str, Any]] = []
        with DiskContextStore(H, D, config=cfg) as store:
            gc.collect()
            base_rss, rss_src = measure_rss_bytes()
            base_tm, _ = tracemalloc.get_traced_memory()
            cur_tok = 0
            for tgt in targets:
                chunk_n = tgt - cur_tok
                # Append in page-sized chunks so generator never allocates full 32K tensor in RAM
                rem = chunk_n
                while rem > 0:
                    take = min(page_size * 4, rem)
                    kp = f32_to_bf16_u16(rng.standard_normal((H, take, D)).astype(np.float32))
                    vp = f32_to_bf16_u16(rng.standard_normal((H, take, D)).astype(np.float32))
                    store.append(kp, vp)
                    del kp, vp
                    rem -= take
                cur_tok = tgt
                store.flush_to_disk()
                gc.collect()
                rss_now, _ = measure_rss_bytes()
                tm_now, _ = tracemalloc.get_traced_memory()
                q = rng.standard_normal((H, 1, D)).astype(np.float32)
                t0 = time.perf_counter()
                out, _ = store.attend(q, causal=False)
                attn_ms = (time.perf_counter() - t0) * 1e3
                st = store.stats()
                rows.append(
                    {
                        "tokens": cur_tok,
                        "ram_resident_pages": st["ram_resident_pages"],
                        "rss_mib": round(rss_now / (1024.0 ** 2), 2),
                        "rss_delta_mib": round((rss_now - base_rss) / (1024.0 ** 2), 2),
                        "py_alloc_delta_mib": round((tm_now - base_tm) / (1024.0 ** 2), 2),
                        "meta_kib": round(st["metadata_bytes"] / 1024.0, 1),
                        "disk_slab_mib": round(st["vault_slab_bytes"] / (1024.0 ** 2), 2),
                        "stream_attn_ms": round(attn_ms, 2),
                        "finite_out": bool(np.all(np.isfinite(out))),
                    }
                )
        summary = {
            "mode": MODE_BF16_EXACT,
            "ram_pages": 0,
            "heads": H,
            "head_dim": D,
            "page_size": page_size,
            "rss_source": rss_src,
            "scaling": rows,
        }
        print(f"Zero-RAM Disk Context Demo (ram_pages=0, H={H}, D={D}, rss_source={rss_src})")
        print(f"{'Tokens':>8} | {'RAM Pgs':>7} | {'RSS ΔMiB':>9} | {'Py ΔMiB':>8} | {'Meta KiB':>8} | {'Slab MiB':>8} | {'Attn ms':>8}")
        print("-" * 74)
        for r in rows:
            print(
                f"{r['tokens']:>8d} | {r['ram_resident_pages']:>7d} | {r['rss_delta_mib']:>9.2f} | "
                f"{r['py_alloc_delta_mib']:>8.2f} | {r['meta_kib']:>8.1f} | {r['disk_slab_mib']:>8.2f} | {r['stream_attn_ms']:>8.2f}"
            )
        if args.json:
            print(json.dumps(summary, indent=2))
        return 0
    finally:
        tracemalloc.stop()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="disk_context",
        description="Standalone Zero-RAM Disk Context Offloader (NEXUS v29.0)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show codecs, presets, and optional accelerators.")
    p_info.set_defaults(func=cmd_info)

    p_bench = sub.add_parser("bench", help="Benchmark zero-RAM streaming latency & SSD bypass %.")
    p_bench.add_argument("--tokens", type=int, default=4096)
    p_bench.add_argument("--heads", type=int, default=4)
    p_bench.add_argument("--head-dim", type=int, default=64)
    p_bench.add_argument("--page-size", type=int, default=64)
    p_bench.add_argument("--mode", choices=VALID_MODES, default=MODE_BF16_EXACT)
    p_bench.add_argument("--eps-mass", type=float, default=1e-3)
    p_bench.add_argument("--batch-pages", type=int, default=4)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.set_defaults(func=cmd_bench)

    p_verify = sub.add_parser("verify", help="Run round-trip, tamper, WAL, radix, and accuracy checks.")
    p_verify.set_defaults(func=cmd_verify)

    p_insp = sub.add_parser("inspect", help="Inspect an existing vault directory read-only.")
    p_insp.add_argument("vault_dir", type=str)
    p_insp.add_argument("--verify-crc", action="store_true")
    p_insp.set_defaults(func=cmd_inspect)

    p_demo = sub.add_parser("demo-zero-ram", help="Demonstrate flat process RSS from 2K -> 32K tokens.")
    p_demo.add_argument("--heads", type=int, default=4)
    p_demo.add_argument("--head-dim", type=int, default=64)
    p_demo.add_argument("--page-size", type=int, default=64)
    p_demo.add_argument("--json", action="store_true")
    p_demo.set_defaults(func=cmd_demo_zero_ram)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


__all__ = ["build_parser", "main", "measure_rss_bytes"]
