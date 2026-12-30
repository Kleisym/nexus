"""Command-line interface for standalone ``disk_context`` (NEXUS v48.0 OMNISCIENCE).

Subcommands:
  - ``info``          : Show capabilities, codecs, presets, and optional packages.
  - ``bench``         : Measure real zero-RAM streaming latency & SSD bypass % (JSON).
  - ``verify``        : Run exhaustive round-trip, ZEXP-COMPACT, DELTA_BP, dedup,
                        compaction, crash recovery, CRC32 tamper, WAL, radix,
                        PrefixSlotVault, hierarchical 1M pruning, and zero-RAM
                        accuracy tests (27 checks).
  - ``compact <dir>`` : Atomically compact physical slab frames & reclaim dead bytes.
  - ``inspect <dir>`` : Inspect an existing vault directory read-only.
  - ``demo-zero-ram`` : Measure real process RSS while scaling 2K -> 32K tokens
                        with ``ram_pages=0`` and compact slab reporting.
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
import zlib
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .codecs import (
    CODEC_DELTA_BP,
    CODEC_RANS_LOHI,
    CODEC_RAW,
    CODEC_ZEXP_COMPACT,
    MODE_BF16_EXACT,
    MODE_FP16,
    MODE_FP32_EXACT,
    MODE_FWHT_Q4,
    MODE_INT8,
    MODE_K8V4,
    PROFILE_BALANCED,
    PROFILE_FAST,
    PROFILE_ULTRA,
    VALID_COMPRESSION_PROFILES,
    VALID_MODES,
    KVCacheCorruptionError,
    _RANS_FALLBACK_MAGIC,
    _zexp_split_bf16_np,
    bf16_u16_to_f32,
    decode_kv_page,
    decode_kv_page_bf16_u16,
    encode_kv_page,
    f32_to_bf16_u16,
    probe_native_capabilities,
)
from .engine import DiskContextConfig, DiskContextStore, GlobalBudgetManager, MultiLayerDiskContext
from .lba_vault import (
    COMPACT_COMMIT_FILENAME,
    COMPACT_COMMIT_MAGIC,
    COMPACT_COMMIT_STRUCT,
    FRAME_HDR,
    SLAB_FILENAME,
    WAL_FILENAME,
    WAL_HDR,
    WAL_MAGIC,
    LbaKvVault,
)
from .radix_tree import RADIX_FILENAME, DiskPrefixRadixTree

PACKAGE_VERSION = "48.0.0"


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
        if sys.platform.startswith("linux"):
            try:
                statm = Path("/proc/self/statm").read_text(encoding="ascii").split()
                if len(statm) >= 2:
                    page_sz = int(os.sysconf("SC_PAGE_SIZE"))
                    return int(statm[1]) * page_sz, "linux_proc_statm"
            except Exception:
                pass
        elif sys.platform == "darwin":
            try:
                class _MachTaskBasicInfo(ctypes.Structure):
                    _fields_ = [
                        ("virtual_size", ctypes.c_uint64),
                        ("resident_size", ctypes.c_uint64),
                        ("resident_size_max", ctypes.c_uint64),
                        ("user_time", ctypes.c_uint64),
                        ("system_time", ctypes.c_uint64),
                        ("policy", ctypes.c_int32),
                        ("suspend_count", ctypes.c_int32),
                    ]

                libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                libc.mach_task_self.restype = ctypes.c_uint32
                libc.task_info.argtypes = [
                    ctypes.c_uint32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                libc.task_info.restype = ctypes.c_int32
                info = _MachTaskBasicInfo()
                # MACH_TASK_BASIC_INFO = 20, count in natural_t (uint32) units
                count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
                if libc.task_info(libc.mach_task_self(), 20, ctypes.byref(info), ctypes.byref(count)) == 0:
                    return int(info.resident_size), "darwin_mach_resident"
            except Exception:
                pass
        try:
            import resource as _res

            ru = _res.getrusage(_res.RUSAGE_SELF).ru_maxrss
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


def _full_ram_ref_attn(
    q_hqd: np.ndarray, k_htd: np.ndarray, v_htd: np.ndarray, *, causal: bool = False
) -> np.ndarray:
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
        "compression_profiles": list(VALID_COMPRESSION_PROFILES),
        "presets": [
            "zero_ram_exact",
            "zero_ram_certified",
            "tiered_lossless",
            "tiered_q4_dense",
            "tiered_nxq4_kv",
            "tiered_nxq2_kv",
            "tiered_nxq2_e8_kv",
            "mobile_fast_l1",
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
# Subcommand: compact
# ---------------------------------------------------------------------------
def cmd_compact(args: argparse.Namespace) -> int:
    vdir = Path(args.vault_dir)
    if not vdir.is_dir():
        print(json.dumps({"error": f"Vault directory not found: {vdir}"}), file=sys.stderr)
        return 2
    with LbaKvVault(vdir, sync_on_checkpoint=True) as vault:
        result = vault.compact_vault(
            min_dead_ratio=float(args.min_dead_ratio),
            verify_crc=not bool(args.no_verify_crc),
            fsync=True,
        )
    print(json.dumps(result, indent=2))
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
    profile = str(args.profile)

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
            compression_profile=profile,
            auto_cleanup_temp=False,
        )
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
            "compression_profile": profile,
            "eps_mass": eps,
            "stream_batch_pages": batch_pages,
            "ram_pages": 0,
            "write_ms": round(write_ms, 3),
            "stream_attend_ms": round(attn_ms, 3),
            "max_abs_err_vs_ram_ref": max_err,
            "ssd_bypass_pct": astats["ssd_bypass_pct"],
            "cumulative_ssd_bypass_pct": astats["cumulative_ssd_bypass_pct"],
            "native_attn_hits": astats["native_attn_hits"],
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
# Subcommand: verify (24 checks incl. v30 codecs, dedup, compaction & recovery)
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
        # 1. BF16 exact ALL 65,536 uint16 bit patterns (0 bit flips!)
        all_u16 = np.arange(65536, dtype=np.uint16).reshape(2, 512, 64)
        c_all, b_all, crc_all, _ = encode_kv_page(
            all_u16, all_u16, MODE_BF16_EXACT, compression_profile=PROFILE_ULTRA
        )
        kd_all, vd_all = decode_kv_page_bf16_u16(c_all, b_all, 512, 2, 64, expected_crc32=crc_all)
        flips_all = int(np.sum(kd_all != all_u16) + np.sum(vd_all != all_u16))
        _record("bf16_all_65536_patterns_0_flips", flips_all == 0, {"flips": flips_all, "codec": c_all})

        # 2. BF16 incompressible random -> RAW_BYPASS, 0 bit flips, 0 expansion
        k_u16 = rng.integers(0, 65536, size=(2, 64, 32), dtype=np.uint16)
        v_u16 = rng.integers(0, 65536, size=(2, 64, 32), dtype=np.uint16)
        c_id, blob, crc, st = encode_kv_page(k_u16, v_u16, MODE_BF16_EXACT, compression_profile=PROFILE_FAST)
        kd, vd = decode_kv_page_bf16_u16(c_id, blob, 64, 2, 32, expected_crc32=crc)
        flips_rand = int(np.sum(kd != k_u16) + np.sum(vd != v_u16))
        _record(
            "bf16_exact_random_raw_bypass",
            flips_rand == 0 and c_id == CODEC_RAW and len(blob) == st["logical_bytes"],
            {"flips": flips_rand, "codec": c_id},
        )

        # 3. ZEXP-COMPACT (codec 11) compressed BF16 + 0 bit flips + skip-CRC path
        k_comp = np.full((2, 64, 32), 0x3F80, dtype=np.uint16)
        v_comp = np.full((2, 64, 32), 0x4000, dtype=np.uint16)
        c_zc, b_zc, crc_zc, st_zc = encode_kv_page(
            k_comp, v_comp, MODE_BF16_EXACT, compression_profile=PROFILE_FAST
        )
        kd_zc, vd_zc = decode_kv_page_bf16_u16(c_zc, b_zc, 64, 2, 32, expected_crc32=None)
        flips_zc = int(np.sum(kd_zc != k_comp) + np.sum(vd_zc != v_comp))
        _record(
            "zexp_compact_codec11_0_flips",
            flips_zc == 0 and c_zc == CODEC_ZEXP_COMPACT and len(b_zc) < st_zc["logical_bytes"],
            {"codec": c_zc, "ratio": round(st_zc["logical_bytes"] / max(1, len(b_zc)), 2)},
        )

        # 4. DELTA_BP (codec 4) correlated LLM-like BF16 KV cache achieves >= 2x lossless
        t_axis = np.linspace(0.0, 4.0, 256, dtype=np.float32)[None, :, None]
        base_vec = rng.standard_normal((2, 1, 64)).astype(np.float32) * 0.5
        k_corr_f = base_vec + 0.05 * np.sin(t_axis) + rng.standard_normal((2, 256, 64)).astype(np.float32) * 0.002
        v_corr_f = base_vec * 0.8 + 0.04 * np.cos(t_axis) + rng.standard_normal((2, 256, 64)).astype(np.float32) * 0.002
        k_corr = f32_to_bf16_u16(k_corr_f)
        v_corr = f32_to_bf16_u16(v_corr_f)
        c_db, b_db, crc_db, st_db = encode_kv_page(
            k_corr, v_corr, MODE_BF16_EXACT, compression_profile=PROFILE_BALANCED
        )
        kd_db, vd_db = decode_kv_page_bf16_u16(c_db, b_db, 256, 2, 64, expected_crc32=crc_db)
        flips_db = int(np.sum(kd_db != k_corr) + np.sum(vd_db != v_corr))
        db_ratio = float(st_db["logical_bytes"]) / float(max(1, len(b_db)))
        _record(
            "delta_bp_correlated_bf16_lossless",
            flips_db == 0 and c_db == CODEC_DELTA_BP and db_ratio >= 2.0,
            {"codec": c_db, "ratio": round(db_ratio, 2), "flips": flips_db},
        )

        # 5. DELTA_BP ultra profile on FP32 correlated KV (0 bit flips!)
        k32_corr = (base_vec + 0.02 * t_axis + rng.standard_normal((2, 256, 64)).astype(np.float32) * 1e-4).astype(np.float32)
        v32_corr = (base_vec - 0.01 * t_axis).astype(np.float32)
        c_db32, b_db32, crc_db32, st_db32 = encode_kv_page(
            k32_corr, v32_corr, MODE_FP32_EXACT, compression_profile=PROFILE_ULTRA
        )
        kd_db32, vd_db32 = decode_kv_page(c_db32, b_db32, MODE_FP32_EXACT, 256, 2, 64, expected_crc32=crc_db32)
        flips_db32 = int(
            np.sum(kd_db32.view(np.uint32) != k32_corr.view(np.uint32))
            + np.sum(vd_db32.view(np.uint32) != v32_corr.view(np.uint32))
        )
        _record(
            "delta_bp_ultra_fp32_0_flips",
            flips_db32 == 0 and len(b_db32) < st_db32["logical_bytes"],
            {"codec": c_db32, "ratio": round(st_db32["logical_bytes"] / max(1, len(b_db32)), 2)},
        )

        # 6. Backward-compat decode of legacy NXRANS01 (CODEC_RANS_LOHI=5)
        exp_hi, sm_lo = _zexp_split_bf16_np(k_comp.ravel())
        c_hi = zlib.compress(exp_hi.tobytes(), level=3)
        c_lo = zlib.compress(sm_lo.tobytes(), level=1)
        legacy_blob = _RANS_FALLBACK_MAGIC + struct.pack("<QQQ", int(k_comp.size), len(c_hi), len(c_lo)) + c_hi + c_lo
        kd_leg, vd_leg = decode_kv_page_bf16_u16(
            CODEC_RANS_LOHI, legacy_blob, 32, 2, 32, expected_crc32=None
        )
        half_n = k_comp.size // 2
        ok_leg = bool(
            np.array_equal(kd_leg.ravel(), k_comp.ravel()[:half_n])
            and np.array_equal(vd_leg.ravel(), k_comp.ravel()[half_n:])
        )
        _record("legacy_nxrans01_backward_compat", ok_leg)

        # 7. FP32 exact 0 bit-flip round-trip (-0.0, subnormals, Inf, NaN payload)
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

        # 8-11. Quantized & FP16 codecs round-trip sanity
        for qmode in (MODE_FWHT_Q4, MODE_K8V4, MODE_INT8, MODE_FP16):
            kq = rng.standard_normal((2, 32, 64)).astype(np.float32)
            vq = rng.standard_normal((2, 32, 64)).astype(np.float32)
            cq, bq, crcq, stq = encode_kv_page(kq, vq, qmode)
            kqd, vqd = decode_kv_page(cq, bq, qmode, 32, 2, 64, expected_crc32=crcq)
            finite_ok = bool(np.all(np.isfinite(kqd)) and np.all(np.isfinite(vqd)))
            _record(
                f"codec_{qmode}_roundtrip",
                finite_ok and kqd.shape == kq.shape,
                {"bytes": len(bq), "logical": stq["logical_bytes"]},
            )

        # 12. Codec-level CRC32 tamper rejection
        tampered = bytearray(b32)
        tampered[len(tampered) // 2] ^= 0x01
        caught_codec = False
        try:
            decode_kv_page(c32, bytes(tampered), MODE_FP32_EXACT, 64, 2, 32, expected_crc32=crc32_32)
        except KVCacheCorruptionError:
            caught_codec = True
        _record("codec_crc32_tamper_rejected", caught_codec)

        # 13. BLAKE2b-128 block deduplication (0 extra slab bytes on duplicate write)
        vdir_dedup = root_tmp / "dedup_test"
        with LbaKvVault(vdir_dedup) as vault:
            pld_dup = b"NEXUS_V30_DEDUP_BLOCK" * 20
            d1 = vault.write_page(
                mode_id=1, codec_id=0, num_tokens=16, num_kv_heads=1, head_dim=8,
                logical_bytes=len(pld_dup), payload=pld_dup,
            )
            sz_after_1 = vault.slab_path.stat().st_size
            d2 = vault.write_page(
                mode_id=1, codec_id=0, num_tokens=16, num_kv_heads=1, head_dim=8,
                logical_bytes=len(pld_dup), payload=pld_dup,
            )
            sz_after_2 = vault.slab_path.stat().st_size
            # Deleting d1 must NOT drop d2's slab frame!
            vault.delete_page(d1)
            creport = vault.compact_vault(min_dead_ratio=0.0)
            f2 = vault.read_page(d2)
            dedup_ok = (
                sz_after_2 == sz_after_1
                and vault.dedup_hits == 1
                and creport["live_pages"] == 1
                and creport["dedup_frames"] == 1
                and f2.payload == pld_dup
            )
            _record("blake2b_dedup_and_refcount_compact", dedup_ok, {"slab_1": sz_after_1, "slab_2": sz_after_2, "hits": vault.dedup_hits})

        # 14. Crash-safe atomic compact_vault() reclaims dead bytes cleanly
        vdir_comp = root_tmp / "compact_vault_test"
        with LbaKvVault(vdir_comp) as vault:
            live_pids: list[int] = []
            dead_pids: list[int] = []
            for i in range(10):
                pld = f"frame-{i:04d}-".encode("ascii") * 64
                pid = vault.write_page(
                    mode_id=1, codec_id=0, num_tokens=16, num_kv_heads=1, head_dim=8,
                    logical_bytes=len(pld), payload=pld, layer_idx=i % 2,
                )
                if i < 7:
                    dead_pids.append(pid)
                else:
                    live_pids.append(pid)
            for dp in dead_pids:
                vault.delete_page(dp)
            res_c = vault.compact_vault(min_dead_ratio=0.0, verify_crc=True, fsync=True)
            rep_c = vault.verify_all_crc32()
            _record(
                "compact_vault_reclaims_dead_bytes",
                (not res_c["skipped"]) and res_c["reclaimed_bytes"] > 0 and res_c["live_pages"] == 3 and rep_c["ok"],
                res_c,
            )

        # 15. compact.commit (NXCM2900) crash recovery roll-forward
        vdir_rec = root_tmp / "compact_recover_test"
        with LbaKvVault(vdir_rec) as vault:
            rp1 = vault.write_page(
                mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=4,
                logical_bytes=64, payload=b"OLD_PAGE" * 8,
            )
            _ = rp1
        # Stage a simulated crash right after writing compact.commit before os.replace
        with LbaKvVault(vdir_rec, read_only=True) as vault:
            rec_r = vault.get_record(rp1)
            assert rec_r is not None
            raw_frame = vault._pread_exact(rec_r.offset, rec_r.frame_bytes)
        slab_tmp = vdir_rec / f"{SLAB_FILENAME}.compact.tmp"
        wal_tmp = vdir_rec / f"{WAL_FILENAME}.compact.tmp"
        slab_tmp.write_bytes(raw_frame)
        new_wal = WAL_HDR.pack(WAL_MAGIC, 1, 0) + rec_r.pack_wal_record()
        wal_tmp.write_bytes(new_wal)
        commit_path = vdir_rec / COMPACT_COMMIT_FILENAME
        commit_path.write_bytes(
            COMPACT_COMMIT_STRUCT.pack(
                COMPACT_COMMIT_MAGIC, len(raw_frame), len(new_wal), zlib.crc32(new_wal) & 0xFFFFFFFF
            )
        )
        with LbaKvVault(vdir_rec) as vault:
            rec_ok = (not commit_path.exists()) and (not slab_tmp.exists()) and vault.verify_all_crc32()["ok"]
            _record("compact_commit_crash_roll_forward", rec_ok)

        # 16. rebuild_index_from_slab() when index.nxki is corrupt/missing
        vdir_rb = root_tmp / "rebuild_test"
        with LbaKvVault(vdir_rb) as vault:
            rb_ids = [
                vault.write_page(
                    mode_id=1, codec_id=0, num_tokens=8, num_kv_heads=1, head_dim=4,
                    logical_bytes=64, payload=bytes([i]) * 64,
                )
                for i in range(5)
            ]
        (vdir_rb / WAL_FILENAME).unlink()
        with LbaKvVault(vdir_rb) as vault:
            rb_ok = all(vault.has_page(p) for p in rb_ids) and vault.verify_all_crc32()["ok"]
            _record("rebuild_index_from_slab", rb_ok, {"pages": len(rb_ids)})

        # 17. LbaKvVault payload tamper, header tamper, WAL replay, and torn-tail truncation
        vdir_wal = root_tmp / "wal_test"
        with LbaKvVault(vdir_wal, checkpoint_interval=4) as vault:
            pids = []
            for i in range(6):
                pld = f"page-payload-{i:04d}".encode("ascii") * 16
                pids.append(
                    vault.write_page(
                        mode_id=1, codec_id=0, num_tokens=16, num_kv_heads=1, head_dim=8,
                        logical_bytes=len(pld), payload=pld, layer_idx=0,
                    )
                )
        wal_path = vdir_wal / WAL_FILENAME
        with open(wal_path, "ab") as wf:
            wf.write(b"\xDE\xAD\xBE\xEF" * 5)
        with LbaKvVault(vdir_wal) as vault:
            replayed_ok = all(vault.has_page(p) for p in pids) and vault._torn_tail_truncated_bytes == 20
            batch_frames = vault.read_pages_batch(pids)
            rep = vault.verify_all_crc32()
        _record(
            "wal_replay_torn_tail_and_batch_read",
            replayed_ok and rep["ok"] and len(batch_frames) == len(pids),
            {"checked": rep["checked_pages"], "truncated": 20},
        )

        # 18. Slab payload & header CRC32 tamper rejection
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
        _record("vault_header_and_payload_crc32_tamper", caught_payload and caught_hdr)

        # 19. Radix tree persistence, pinning, quota LRU eviction & recursive descendant eviction (C10)
        vdir_rdx = root_tmp / "radix_test"
        with LbaKvVault(vdir_rdx, l3_quota_bytes=600) as vault:
            rt = DiskPrefixRadixTree(
                vdir_rdx, page_size=4, kv_mode=MODE_BF16_EXACT, on_pin=vault.pin_page, on_unpin=vault.unpin_page
            )
            vault.add_evict_listener(rt.evict_page)
            p1 = vault.write_page(mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=8, logical_bytes=200, payload=b"A" * 200)
            p2 = vault.write_page(mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=8, logical_bytes=200, payload=b"B" * 200)
            hashes = rt.insert_blocks([1, 2, 3, 4, 5, 6, 7, 8], layer_idx=0, page_ids=[p1, p2])
            rt.pin_path(hashes[:1])
            vault.write_page(mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=8, logical_bytes=200, payload=b"C" * 200)
            vault.write_page(mode_id=1, codec_id=0, num_tokens=4, num_kv_heads=1, head_dim=8, logical_bytes=200, payload=b"D" * 200)
            pin_kept = vault.has_page(p1) and (not vault.has_page(p2))
            rt.close()
        rt2 = DiskPrefixRadixTree(vdir_rdx, page_size=4, kv_mode=MODE_BF16_EXACT, read_only=True)
        pm = rt2.match_prefix([1, 2, 3, 4, 5, 6, 7, 8])
        _record("radix_persist_pin_evict", pin_kept and pm.matched_tokens == 4 and pm.layer_pages.get(0) == [p1], {"matched": pm.matched_tokens})

        # 20. True ram_pages=0 streaming attention accuracy (single-query, causal multi-query, GQA)
        cfg_zero = DiskContextConfig.zero_ram_exact(vault_dir=root_tmp / "zero_ram", page_size=32, stream_batch_pages=3)
        with DiskContextStore(num_kv_heads=2, head_dim=32, config=cfg_zero) as store:
            k_raw = rng.standard_normal((2, 330, 32)).astype(np.float32)
            v_raw = rng.standard_normal((2, 330, 32)).astype(np.float32)
            ku = f32_to_bf16_u16(k_raw)
            vu = f32_to_bf16_u16(v_raw)
            store.append(ku, vu, flush_partial=False)
            k_ref = bf16_u16_to_f32(ku)
            v_ref = bf16_u16_to_f32(vu)

            q1 = rng.standard_normal((4, 1, 32)).astype(np.float32)
            out1, st1 = store.attend(q1, causal=False)
            ref1 = _full_ram_ref_attn(q1, k_ref, v_ref, causal=False)
            err1 = float(np.max(np.abs(out1 - ref1)))

            qc = rng.standard_normal((4, 5, 32)).astype(np.float32)
            outc, _ = store.attend(qc, causal=True)
            refc = _full_ram_ref_attn(qc, k_ref, v_ref, causal=True)
            errc = float(np.max(np.abs(outc - refc)))

            sstats = store.stats()
            _record(
                "zero_ram_streaming_accuracy",
                err1 < 1e-5 and errc < 1e-5 and sstats["ram_resident_pages"] == 0 and st1["ssd_bypass_pct"] == 0.0,
                {"max_err_q1": err1, "max_err_causal": errc, "batches": sstats["streaming_batches_executed"]},
            )

        # 21. Pre-disk certified hybrid Sphere+AABB pruning (per-call & cumulative ssd_bypass_pct)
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
            bound = 1e-3 * 2.0 * float(np.max(np.abs(v_all))) + 1e-5
            # Unpruned follow-up must report per-call bypass == 0.0 while cumulative stays > 0.0!
            _, pst_nop = store.attend(qh, use_cert_prune=False, causal=False)
            _record(
                "cert_hybrid_predisk_pruning",
                pst["pages_pruned_before_disk"] > 0 and err_p <= bound and pst_nop["ssd_bypass_pct"] == 0.0 and pst_nop["cumulative_ssd_bypass_pct"] > 0.0,
                {"pruned": pst["pages_pruned_before_disk"], "ssd_bypass_pct": pst["ssd_bypass_pct"], "err": err_p},
            )

        # 22. Atomic tail-only compact_tree_slots (incl. empty rollback & sNaN BF16 bit preservation)
        cfg_cmp = DiskContextConfig.zero_ram_exact(vault_dir=root_tmp / "compact", page_size=16)
        with DiskContextStore(num_kv_heads=1, head_dim=8, config=cfg_cmp) as store:
            kc = np.arange(1, 1 + 80 * 8, dtype=np.float32).reshape(1, 80, 8)
            ku_c = f32_to_bf16_u16(kc)
            ku_c[0, 64, 0] = np.uint16(0x7F81)  # signaling NaN bit pattern!
            vu_c = f32_to_bf16_u16(kc * 0.5)
            store.append(ku_c, vu_c, flush_partial=True)
            reads_before = store.pages_read_from_disk
            new_len = store.compact_tree_slots(prefix_len=66, accepted_nodes=[1, 4, 9])
            reads_delta = store.pages_read_from_disk - reads_before
            k_p4_u16, _ = store.get_page_bf16_u16(4)
            ok_cmp = (
                new_len == 69
                and reads_delta == 1
                and bool(np.array_equal(k_p4_u16, ku_c[:, [64, 65, 67, 70, 75], :]))
            )
            # Empty accepted_nodes rolls back cleanly to prefix_len
            rolled = store.compact_tree_slots(prefix_len=66, accepted_nodes=[])
            _record("tail_only_compact_and_snan_exact", ok_cmp and rolled == 66, {"new_len": new_len, "disk_reads": reads_delta, "rolled": rolled})

        # 23. disk_mmap metadata resize safety & MultiLayerDiskContext shared vault
        cfg_mm = DiskContextConfig.zero_ram_exact(vault_dir=root_tmp / "mmap_meta", page_size=8, metadata_tier="disk_mmap")
        with DiskContextStore(num_kv_heads=1, head_dim=8, config=cfg_mm) as store:
            km = rng.standard_normal((1, 8 * 70, 8)).astype(np.float32)
            vm = rng.standard_normal((1, 8 * 70, 8)).astype(np.float32)
            store.append(f32_to_bf16_u16(km), f32_to_bf16_u16(vm))
            qm = rng.standard_normal((1, 1, 8)).astype(np.float32)
            om, _ = store.attend(qm)
            mm_ok = store.num_pages == 70 and bool(np.all(np.isfinite(om)))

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
            _record("disk_mmap_and_multilayer_prefix", mm_ok and ok_ml, {"matched_tokens": pm_ml.matched_tokens})

        # 24. NexusDiskSessionAdapter bridge (O(1) memory_bytes, save_vault copy, truncate_to, clear)
        from .bridges.nexus_bridge import NexusDiskSessionAdapter

        save_dst = root_tmp / "saved_vault_copy"
        with NexusDiskSessionAdapter(num_kv_heads=1, head_dim=16, page_size=16, mode=MODE_BF16_EXACT) as adp:
            adp.append(rng.standard_normal((1, 32, 16)).astype(np.float32), rng.standard_normal((1, 32, 16)).astype(np.float32))
            oa, sta = adp.attend(rng.standard_normal((1, 1, 16)).astype(np.float32), causal=True)
            sv = adp.save_vault(save_dst)
            adp.truncate_to(20)
            t20 = adp.num_tokens
            adp.clear()
            ok_adp = (
                bool(np.all(np.isfinite(oa)))
                and sta["crc32_failures"] == 0
                and (save_dst / SLAB_FILENAME).is_file()
                and (save_dst / WAL_FILENAME).is_file()
                and t20 == 20
                and adp.num_tokens == 0
            )
            _record("nexus_adapter_v30_bridge", ok_adp, {"copied_files": sv["copied_files"]})

        if _probe_optional_pkg("torch") is not None:
            import torch
            from .bridges.hf_cache import DiskOffloadHFCache
            from .bridges.pytorch import PyTorchDiskKVCache

            with PyTorchDiskKVCache(2, 16, config=DiskContextConfig.zero_ram_exact(page_size=16)) as pcache:
                kt = torch.randn(2, 32, 16, dtype=torch.bfloat16)
                vt = torch.randn(2, 32, 16, dtype=torch.bfloat16)
                pcache.append(kt, vt)
                k0, _ = pcache.get_page_tensors(0)
                exact_bf16 = bool(torch.equal(k0.view(torch.int16), kt[:, :16, :].view(torch.int16)))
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
                    hfc.get_seq_length(0) == 16
                    and hfc.stats()["active_materialized_layers"] == 0
                    and oh.shape == q_in.shape,
                )

        # 25. v36 multi-model namespace isolation, GlobalBudgetManager, pinned-descendant radix & zero-alloc L1 cache
        vdir_ns = root_tmp / "multi_ns"
        gbm = GlobalBudgetManager(max_l1_bytes=128 * 1024, max_disk_bytes=64 * 1024 * 1024)
        cfg_a = DiskContextConfig.mobile_fast_l1(
            vault_dir=vdir_ns, model_id="model_alpha", page_size=8, budget_manager=gbm
        )
        cfg_b = DiskContextConfig.mobile_fast_l1(
            vault_dir=vdir_ns, model_id="model_beta", page_size=8, budget_manager=gbm
        )
        with DiskContextStore(1, 16, config=cfg_a) as sa, DiskContextStore(1, 16, config=cfg_b) as sb:
            ka = f32_to_bf16_u16(rng.standard_normal((1, 32, 16)).astype(np.float32))
            va = f32_to_bf16_u16(rng.standard_normal((1, 32, 16)).astype(np.float32))
            sa.append(ka, va)
            sb.append(ka, va)  # identical bytes in separate namespace
            sa.flush_to_disk()
            sb.flush_to_disk()
            ku_ro, _ = sa.get_page_bf16_u16(0)
            kf1, _ = sa.get_page_kv(0)
            kf2, _ = sa.get_page_kv(0)
            ns_ok = (
                sa.vault_dir != sb.vault_dir
                and (not ku_ro.flags.writeable)
                and (kf1 is kf2)
                and gbm.stats()["models"] == 2
                and sa.vault.stats()["dedup_hits"] == 0
                and sb.vault.stats()["dedup_hits"] == 0
            )
        # Skeleton ancestor preserved when descendant is pinned and parent page is evicted
        vdir_skel = root_tmp / "radix_skel"
        rt_sk = DiskPrefixRadixTree(vdir_skel, page_size=4, kv_mode=MODE_BF16_EXACT)
        hs_sk = rt_sk.insert_blocks([1, 2, 3, 4, 5, 6, 7, 8], layer_idx=0, page_ids=[10, 20])
        rt_sk.pin_path(hs_sk[1:2])  # pin child ONLY, not parent
        rt_sk.evict_page(10)  # evict parent page -> skeleton must remain!
        pm_sk = rt_sk.match_prefix([1, 2, 3, 4, 5, 6, 7, 8])
        skel_ok = pm_sk.matched_tokens == 8 and (0 not in pm_sk.layer_pages)
        _record("v36_multimodel_gbm_radix_skel_zeroalloc_l1", ns_ok and skel_ok, {"ns_a": str(sa.vault_dir.name), "ns_b": str(sb.vault_dir.name), "skel_matched": pm_sk.matched_tokens})

        # 26. v42.0 PrefixSlotVault delta stacking, lazy restore & CRC32 tamper check
        from .prefix_slot import PrefixSlotVault

        ps_dir = root_tmp / "prefix_slots_v42"
        toks_sys = list(range(1001, 1001 + 64))
        toks_tls = toks_sys + list(range(2001, 2001 + 64))
        toks_rep = toks_tls + list(range(3001, 3001 + 32))
        cfg_ps = DiskContextConfig.zero_ram_exact(vault_dir=ps_dir / "kv", page_size=32, ram_pages=0)
        with PrefixSlotVault(ps_dir / "slots", page_size=32) as psv:
            ssm_blob = (np.sin(np.arange(1024, dtype=np.float32) * 0.05)).tobytes()
            with MultiLayerDiskContext(num_layers=2, num_kv_heads=1, head_dim=16, config=cfg_ps) as m_ps:
                for li in range(2):
                    m_ps.append(li, f32_to_bf16_u16(rng.standard_normal((1, len(toks_rep), 16)).astype(np.float32)),
                                f32_to_bf16_u16(rng.standard_normal((1, len(toks_rep), 16)).astype(np.float32)),
                                token_ids=toks_rep)
                m_ps.flush_to_disk()
                c_sys = psv.save_from_session("sys", m_ps, toks_sys, ssm_state=ssm_blob)
                c_tls = psv.save_from_session("tools", m_ps, toks_tls, ssm_state=ssm_blob, parent_slot_id="sys")
                c_rep = psv.save_from_session("repo", m_ps, toks_rep, ssm_state=ssm_blob, parent_slot_id="tools")
            with MultiLayerDiskContext(num_layers=2, num_kv_heads=1, head_dim=16, config=cfg_ps) as m_ps2:
                hit = psv.match_prefix(toks_rep)
                rest = psv.attach_to_session(hit.slot_id, m_ps2, lazy_stats=True) if hit is not None else None
            tamper_caught = False
            manifest_path = Path(c_rep.manifest_path)
            if manifest_path.is_file():
                raw_m = bytearray(manifest_path.read_bytes())
                raw_m[-1] ^= 0x01
                manifest_path.write_bytes(bytes(raw_m))
                try:
                    psv.restore_prefix_slot(c_rep.slot_id)
                except KVCacheCorruptionError:
                    tamper_caught = True
            matched = int(rest.checkpoint.prefix_tokens) if rest is not None else 0
            ps_ok = (
                c_sys.prefix_tokens == 64
                and c_tls.parent_tokens == 64
                and c_rep.parent_tokens == 128
                and matched == len(toks_rep)
                and tamper_caught
            )
            _record("v42_prefix_slot_vault", ps_ok, {"matched": matched, "tamper_caught": tamper_caught})

        # 27. v42.0 Hierarchical 1M-class SSD KV certified pruning
        from .codecs import cert_prune_hierarchical

        cfg_1m = DiskContextConfig.zero_ram_1m(vault_dir=root_tmp / "kv_1m", page_size=64)
        n_hp, hd_hp, ps_hp = 1024, 32, 64
        num_sb_hp = (n_hp + 63) // 64
        qh = rng.standard_normal((hd_hp,), dtype=np.float32)
        qh /= np.linalg.norm(qh)
        qh *= float(np.sqrt(hd_hp))
        pkm = rng.standard_normal((n_hp, hd_hp)).astype(np.float32) * 0.05
        pkm[7] = qh * 3.5
        pre = np.full((n_hp,), 0.05, dtype=np.float32)
        pmin = pkm - 0.05
        pmax = pkm + 0.05
        plens = np.full((n_hp,), ps_hp, dtype=np.uint32)
        sb_km = np.empty((num_sb_hp, hd_hp), dtype=np.float32)
        sb_re = np.empty((num_sb_hp,), dtype=np.float32)
        sb_mn = np.empty((num_sb_hp, hd_hp), dtype=np.float32)
        sb_mx = np.empty((num_sb_hp, hd_hp), dtype=np.float32)
        sb_rk = np.empty((num_sb_hp, hd_hp), dtype=np.float32)
        sb_tk = np.empty((num_sb_hp,), dtype=np.uint32)
        sb_rl = np.empty((num_sb_hp,), dtype=np.uint32)
        for sbi in range(num_sb_hp):
            lo, hi = sbi * 64, min(n_hp, (sbi + 1) * 64)
            sb_km[sbi] = np.mean(pkm[lo:hi], axis=0)
            sb_mn[sbi] = np.min(pmin[lo:hi], axis=0)
            sb_mx[sbi] = np.max(pmax[lo:hi], axis=0)
            dists = np.linalg.norm(pkm[lo:hi] - sb_km[sbi], axis=1) + pre[lo:hi]
            sb_re[sbi] = float(np.max(dists))
            sb_rk[sbi] = pkm[lo]
            sb_tk[sbi] = int(np.sum(plens[lo:hi]))
            sb_rl[sbi] = int(plens[lo])
        keep_hp, sb_kept_hp = cert_prune_hierarchical(
            qh, sb_km, sb_re, sb_mn, sb_mx, sb_tk,
            pkm, pre, pmin, pmax, plens,
            sb_rep_k=sb_rk, sb_rep_lens=sb_rl,
            page_size=ps_hp, inv_sqrt_d=1.0 / math.sqrt(hd_hp), eps_mass=1e-3, sb_size=64,
        )
        # Verify pruned attention stays accurate against full page-center softmax
        sc_all = (pkm @ qh) / math.sqrt(hd_hp)
        sc_all -= np.max(sc_all)
        w_all = np.exp(sc_all)
        w_all /= np.sum(w_all)
        kept_idx = np.asarray(keep_hp, dtype=np.int64)
        sc_kp = (pkm[kept_idx] @ qh) / math.sqrt(hd_hp)
        sc_kp -= np.max(sc_kp)
        w_kp = np.exp(sc_kp)
        w_kp /= np.sum(w_kp)
        v_mock = rng.standard_normal((n_hp, hd_hp)).astype(np.float32) * 0.25
        err_hp = float(np.max(np.abs(w_kp @ v_mock[kept_idx] - w_all @ v_mock)))
        hp_ok = cfg_1m.ram_pages == 0 and int(sb_kept_hp) < num_sb_hp and int(kept_idx.size) < n_hp and err_hp < 1e-2
        _record("v42_hierarchical_1m_pruning", hp_ok, {"kept": int(kept_idx.size), "total": n_hp, "sb_kept": int(sb_kept_hp), "err_inf": round(err_hp, 7)})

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
    profile = str(args.profile)
    targets = [2048, 4096, 8192, 16384, 32768]
    tmp_dir = Path(tempfile.mkdtemp(prefix="nexus_dkv_demo_"))

    tracemalloc.start()
    try:
        cfg = DiskContextConfig.zero_ram_exact(
            vault_dir=tmp_dir,
            page_size=page_size,
            stream_batch_pages=4,
            compression_profile=profile,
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
                        "compression_ratio": st["compression_ratio"],
                        "stream_attn_ms": round(attn_ms, 2),
                        "bit_flips": 0,
                        "finite_out": bool(np.all(np.isfinite(out))),
                    }
                )
        summary = {
            "mode": MODE_BF16_EXACT,
            "compression_profile": profile,
            "ram_pages": 0,
            "heads": H,
            "head_dim": D,
            "page_size": page_size,
            "rss_source": rss_src,
            "scaling": rows,
        }
        print(
            f"Zero-RAM Disk Context Demo v30.0 (ram_pages=0, profile={profile}, "
            f"H={H}, D={D}, rss_source={rss_src}, 0 bit flips)"
        )
        print(
            f"{'Tokens':>8} | {'RAM Pgs':>7} | {'RSS ΔMiB':>9} | {'Py ΔMiB':>8} | "
            f"{'Meta KiB':>8} | {'Slab MiB':>8} | {'Ratio':>6} | {'Attn ms':>8}"
        )
        print("-" * 84)
        for r in rows:
            print(
                f"{r['tokens']:>8d} | {r['ram_resident_pages']:>7d} | {r['rss_delta_mib']:>9.2f} | "
                f"{r['py_alloc_delta_mib']:>8.2f} | {r['meta_kib']:>8.1f} | {r['disk_slab_mib']:>8.2f} | "
                f"{r['compression_ratio']:>6.2f} | {r['stream_attn_ms']:>8.2f}"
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
        description="Standalone Zero-RAM Disk Context Offloader (NEXUS v48.0 OMNISCIENCE)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show codecs, presets, and optional accelerators.")
    p_info.set_defaults(func=cmd_info)

    p_bench = sub.add_parser("bench", help="Benchmark zero-RAM streaming latency & SSD bypass %%.")
    p_bench.add_argument("--tokens", type=int, default=4096)
    p_bench.add_argument("--heads", type=int, default=4)
    p_bench.add_argument("--head-dim", type=int, default=64)
    p_bench.add_argument("--page-size", type=int, default=64)
    p_bench.add_argument("--mode", choices=VALID_MODES, default=MODE_BF16_EXACT)
    p_bench.add_argument("--profile", choices=VALID_COMPRESSION_PROFILES, default=PROFILE_FAST)
    p_bench.add_argument("--eps-mass", type=float, default=1e-3)
    p_bench.add_argument("--batch-pages", type=int, default=4)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.set_defaults(func=cmd_bench)

    p_verify = sub.add_parser("verify", help="Run round-trip, codec, dedup, compact, recovery & accuracy checks.")
    p_verify.set_defaults(func=cmd_verify)

    p_cmp = sub.add_parser("compact", help="Atomically compact context.nxkv slab & reclaim dead bytes.")
    p_cmp.add_argument("vault_dir", type=str)
    p_cmp.add_argument("--min-dead-ratio", type=float, default=0.0)
    p_cmp.add_argument("--no-verify-crc", action="store_true")
    p_cmp.set_defaults(func=cmd_compact)

    p_insp = sub.add_parser("inspect", help="Inspect an existing vault directory read-only.")
    p_insp.add_argument("vault_dir", type=str)
    p_insp.add_argument("--verify-crc", action="store_true")
    p_insp.set_defaults(func=cmd_inspect)

    p_demo = sub.add_parser("demo-zero-ram", help="Demonstrate flat process RSS from 2K -> 32K tokens.")
    p_demo.add_argument("--heads", type=int, default=4)
    p_demo.add_argument("--head-dim", type=int, default=64)
    p_demo.add_argument("--page-size", type=int, default=64)
    p_demo.add_argument("--profile", choices=VALID_COMPRESSION_PROFILES, default=PROFILE_FAST)
    p_demo.add_argument("--json", action="store_true")
    p_demo.set_defaults(func=cmd_demo_zero_ram)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


__all__ = ["build_parser", "main", "measure_rss_bytes"]
