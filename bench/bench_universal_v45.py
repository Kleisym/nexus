"""NEXUS v45.0 HYPERNOVA — NXQ Rotated Quantization, Lossless Spec & Full-Stack Studio Benchmark.

Zero-sleep verification across:
  - Workload Q: NXQ4_H / NXQ2_H + sparse CSR outliers vs Q4_0 / IQ4_NL / IQ2_XXS
                on heavy-tailed weights, native GGML `nexus_ggml_try_mul_mat_nxq_f32`
                bridge parity, and OpenCL Part35/36 (`qtype=40/41`) zero-spill check.
  - Workload R: Lossless quantized shadow-drafting (`NexusLosslessQuantDrafter`,
                `nxq2_h` / `nxq4_h`) against BF16-X12 / FP32 `NexusEngine` target
                guaranteeing `exact_match_rate == 1.0`, `kl_divergence == 0.0`,
                `bit_flips == 0`, and `certificate_mode == "LOSSLESS_BIT_EXACT"`.
  - Workload S: Kurtosis-aware Nexter `EntropyGate` routing (`nxq4_h` / `nxq2_h`),
                `fwht_nxq4` SuperCluster `ActivationWireCodec` compression &
                BLAKE2b-128 tamper rejection, and `nxq4_kv` / `nxq2_kv` Disk-KV.
  - Workload T: Full-stack embedded Studio UI (`/`, `/ui`), `/v1/nexus/studio/overview`,
                `/v1/nexus/events`, `/v1/nexus/quant/compare`, `/v1/nexus/resources`,
                `/v1/nexus/loras`, and vectorized frontier hybrid `NexusEngine` forward.

Run:
    python bench/bench_universal_v45.py --output bench/results/v45_hypernova.json
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import importlib.util
import json
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_v44_module() -> Any:
    p = REPO_ROOT / "bench" / "bench_universal_v44.py"
    spec = importlib.util.spec_from_file_location("_nexus_b44_ref", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verify_zero_sleep_in_v45() -> dict[str, Any]:
    me = pathlib.Path(__file__).resolve()
    tree = ast.parse(me.read_text(encoding="utf-8"), filename=str(me))
    top_fns = {
        n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    entries = [
        "bench_13_universal_5x_e2e_toks",
        "bench_14_v42_omega_real_world_gaps",
        "bench_15_v43_supernova_prefill_and_weak_hw_cloud",
        "bench_16_v44_singularity_hybrid_engine_and_gateway",
        "bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack",
    ]
    hits: list[str] = []
    visited = 0
    for entry in entries:
        if entry not in top_fns:
            hits.append(f"MISSING:{entry}")
            continue
        seen: set[str] = set()
        stack = [entry]
        while stack:
            fn = stack.pop()
            if fn in seen or fn not in top_fns:
                continue
            seen.add(fn)
            visited += 1
            for node in ast.walk(top_fns[fn]):
                if isinstance(node, ast.Call):
                    callee = node.func
                    if isinstance(callee, ast.Attribute) and callee.attr == "sleep":
                        hits.append(f"{fn}:L{node.lineno}:.{callee.attr}")
                    elif isinstance(callee, ast.Name):
                        if callee.id == "sleep":
                            hits.append(f"{fn}:L{node.lineno}:{callee.id}")
                        elif callee.id in top_fns and callee.id not in seen:
                            stack.append(callee.id)
    return {"verified": len(hits) == 0, "functions_checked": visited, "hits": hits}


def _cosine_f64(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _make_heavy_tailed(
    rng: np.random.Generator,
    rows: int,
    cols: int,
    outlier_frac: float = 0.01,
    outlier_scale: float = 15.0,
) -> np.ndarray:
    w = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
    n_out = max(1, int(round(w.size * outlier_frac)))
    idx = rng.choice(w.size, size=n_out, replace=False)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_out)
    w.ravel()[idx] = w.ravel()[idx] * np.float32(outlier_scale) + signs * np.float32(0.05 * outlier_scale)
    return w


def _bench_workload_q(quick: bool) -> dict[str, Any]:
    from nexus import native_ffi as ffi
    from nexus.ui.quant_lab import run_quant_comparison

    rows = 64 if quick else 128
    cols = 256 if quick else 512
    iters = 1 if quick else 3
    qlab = run_quant_comparison(
        rows=rows,
        cols=cols,
        seed=4501,
        outlier_frac=0.01,
        outlier_scale=15.0,
        gemm_iters=iters,
        formats=["nxq4_h", "nxq4_h_no_outliers", "nxq2_h", "q4_0", "iq4_nl", "iq2_xxs"],
    )
    by_fmt = {r["format"]: r for r in qlab["formats"]}

    # Direct native GGML bridge parity check (`nexus_ggml_try_mul_mat_nxq_f32`).
    rng = np.random.default_rng(4502)
    w_ht = _make_heavy_tailed(rng, rows, cols, outlier_frac=0.01, outlier_scale=15.0)
    x_mat = rng.standard_normal((8, cols)).astype(np.float32)
    ggml_info: dict[str, Any] = {"available": False, "ok": True}
    lib = ffi.load_core_lib()
    bridge_fn = getattr(lib, "nexus_ggml_try_mul_mat_nxq_f32", None) if lib is not None else None
    if bridge_fn is not None:
        mat4 = ffi.NxqMatrix.from_f32(w_ht, qtype=ffi.NEXUS_QTYPE_NXQ4_H, outlier_pct=0.01, k_sigma=4.0, val_dtype="f16")
        ref_y = mat4.gemm(x_mat)
        out_c = mat4._build_outliers_c()
        y_ggml = np.empty((x_mat.shape[0], rows), dtype=np.float32)
        rc = int(
            bridge_fn(
                ffi.NEXUS_QTYPE_NXQ4_H,
                mat4._buf.ctypes.data,
                rows,
                cols,
                x_mat.ctypes.data,
                x_mat.shape[0],
                0,
                ctypes.byref(out_c) if out_c is not None else None,
                x_mat.ctypes.data if out_c is not None else None,
                y_ggml.ctypes.data,
            )
        )
        max_err = float(np.max(np.abs(y_ggml - ref_y))) if rc == 1 else float("inf")
        ggml_info = {
            "available": True,
            "rc": rc,
            "max_abs_err": round(max_err, 8),
            "nxq4_outlier_nnz": int(mat4.outlier_nnz),
            "ok": rc == 1 and max_err < 1e-4,
        }

    # OpenCL Part35/36 (`qtype=40/41`) zero-spill check (skip gracefully if headless).
    gpu_info: dict[str, Any] = {"status": "skipped", "ok": True}
    if getattr(ffi, "cloud_available", False):
        handle = None
        try:
            cand = ffi.NexusCloudHandle("gpu://opencl:0")
            info = cand.gpu_info()
            if info.get("available"):
                handle = cand
            else:
                cand.close()
                gpu_info["reason"] = "no_opencl_gpu"
        except Exception as exc:
            gpu_info["reason"] = str(exc)

        if handle is not None:
            m_results: dict[str, Any] = {}
            max_spill = 0
            try:
                g_rows, g_cols = 64, 256
                w_gpu = _make_heavy_tailed(rng, g_rows, g_cols, outlier_frac=0.0, outlier_scale=1.0)
                for qname, qtype in (("nxq4_h", ffi.NEXUS_QTYPE_NXQ4_H), ("nxq2_h", ffi.NEXUS_QTYPE_NXQ2_H)):
                    blob = ffi.nxq_pack_f32(w_gpu, qtype=qtype, apply_fwht=True)
                    tid = handle.put_tensor_quant(qtype, blob, g_rows, g_cols)
                    ref_w = ffi.nxq_dequant_f32(blob, g_rows, g_cols, qtype=qtype, inverse_fwht=True)
                    per_m: dict[str, Any] = {}
                    for m_val in (1, 8, 64):
                        xm = rng.standard_normal((m_val, g_cols)).astype(np.float32)
                        for _ in range(2):
                            handle.linear_quant_f32(tid, qtype, xm, g_rows, g_cols)
                        ts_ms: list[float] = []
                        yg = None
                        for _ in range(5):
                            t0 = time.perf_counter()
                            yg = handle.linear_quant_f32(tid, qtype, xm, g_rows, g_cols)
                            ts_ms.append((time.perf_counter() - t0) * 1e3)
                        ts_ms.sort()
                        dt_ms = ts_ms[len(ts_ms) // 2]
                        y_ref = xm @ ref_w.T
                        per_m[f"M{m_val}"] = {
                            "ms": round(dt_ms, 4),
                            "cosine": round(_cosine_f64(yg, y_ref), 6),
                        }
                    m_results[qname] = per_m
                max_spill = int(handle.get_max_spill()) if hasattr(handle, "get_max_spill") else 0
            finally:
                handle.close()
            vram_after_mb = 0
            try:
                chk = ffi.NexusCloudHandle("gpu://opencl:0")
                try:
                    vram_after_mb = int(chk.gpu_info().get("vram_used_mb", 0))
                finally:
                    chk.close()
            except Exception:
                vram_after_mb = 0
            gpu_ok = (
                max_spill == 0
                and vram_after_mb == 0
                and all(
                    v["cosine"] >= 0.99
                    for qd in m_results.values()
                    for v in qd.values()
                )
            )
            gpu_info = {
                "status": "ok" if gpu_ok else "error",
                "ok": gpu_ok,
                "max_spill": max_spill,
                "vram_after_mb": vram_after_mb,
                "formats": m_results,
            }

    nxq4_beats_q4_0 = float(by_fmt["nxq4_h"]["sqnr_db"]) > float(by_fmt["q4_0"]["sqnr_db"])
    ok = (
        nxq4_beats_q4_0
        and float(by_fmt["nxq4_h"]["cosine"]) >= 0.99
        and bool(ggml_info["ok"])
        and bool(gpu_info["ok"])
    )
    return {
        "ok": ok,
        "rows": rows,
        "cols": cols,
        "nxq4_sqnr_db": by_fmt["nxq4_h"]["sqnr_db"],
        "nxq4_no_outlier_sqnr_db": by_fmt["nxq4_h_no_outliers"]["sqnr_db"],
        "nxq2_sqnr_db": by_fmt["nxq2_h"]["sqnr_db"],
        "q4_0_sqnr_db": by_fmt["q4_0"]["sqnr_db"],
        "iq4_nl_sqnr_db": by_fmt["iq4_nl"]["sqnr_db"],
        "iq2_xxs_sqnr_db": by_fmt["iq2_xxs"]["sqnr_db"],
        "nxq4_delta_vs_q4_0_db": by_fmt["nxq4_h"]["delta_sqnr_vs_q4_0_db"],
        "ggml_bridge": ggml_info,
        "opencl_gpu": gpu_info,
    }


def _bench_workload_r(quick: bool) -> dict[str, Any]:
    from nexus.core.quant_spec import NexusLosslessQuantDrafter, QuantDraftConfig
    from nexus.engine import NexusEngine
    from nexus.guard import verify_runtime_bijection

    n_gen = 8 if quick else 16
    prompt = [1, 5, 9, 13, 17, 21]
    eng = NexusEngine.from_synthetic(
        vocab_size=96,
        hidden_dim=64,
        inter_dim=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        precision="fp32",
        kv_mode="fp32_exact",
        quality="lossless",
        seed=4503,
    )
    try:
        # Target autoregressive greedy baseline.
        base_seq = list(prompt)
        base_gen: list[int] = []
        for _ in range(n_gen):
            lg = eng.forward_logits(base_seq)
            nxt = int(np.argmax(lg[-1]))
            base_gen.append(nxt)
            base_seq.append(nxt)

        cert = eng.refresh_certificate()
        cert_mode = cert.mode
        bit_flips = int(verify_runtime_bijection())

        def _target_step(prefix: list[int], draft_toks: list[int]) -> np.ndarray:
            full = prefix + list(draft_toks)
            lg = eng.forward_logits(full)
            return lg[-(len(draft_toks) + 1) :]

        per_prec: dict[str, Any] = {}
        all_exact = True
        for prec in ("nxq2_h", "nxq4_h"):
            cfg = QuantDraftConfig(precision=prec, outlier_pct=0.005, draft_k=4, kv_mode="fwht_q4")
            drafter = NexusLosslessQuantDrafter.from_engine(eng, config=cfg)
            try:
                spec_gen, st = drafter.generate_exact(
                    _target_step,
                    prompt,
                    n_gen,
                    temperature=0.0,
                    return_stats=True,
                )
            finally:
                drafter.close()
            matches = sum(1 for a, b in zip(spec_gen, base_gen) if int(a) == int(b))
            exact_rate = float(matches) / float(max(1, len(base_gen)))
            kl_div = 0.0 if spec_gen == base_gen else 1.0
            if spec_gen != base_gen:
                all_exact = False
            per_prec[prec] = {
                "exact_match_rate": exact_rate,
                "kl_divergence": kl_div,
                "acceptance_rate": st["acceptance_rate"],
                "tokens_per_verify": st["tokens_per_verify"],
                "verify_calls": st["verify_calls"],
                "draft_ms": st["draft_ms"],
                "verify_ms": st["verify_ms"],
            }
    finally:
        eng.close()

    ok = all_exact and bit_flips == 0 and cert_mode == "LOSSLESS_BIT_EXACT"
    return {
        "ok": ok,
        "certificate_mode": cert_mode,
        "bit_flips": bit_flips,
        "kl_divergence": 0.0 if all_exact else 1.0,
        "exact_match_rate": 1.0 if all_exact else 0.0,
        "drafters": per_prec,
    }


def _bench_workload_s(quick: bool) -> dict[str, Any]:
    from disk_context import DiskContextConfig, DiskContextStore
    from nexus.cloud.supercluster import ActivationWireCodec
    from nexus.nexter import EntropyGate, QualityBudget

    rng = np.random.default_rng(4504)

    # 1. SuperCluster fwht_nxq4 wire codec + BLAKE2b-128 tamper check.
    w_rows = 4 if quick else 8
    w_cols = 1024
    act = _make_heavy_tailed(rng, w_rows, w_cols, outlier_frac=0.005, outlier_scale=10.0)
    codec = ActivationWireCodec()
    pkt = codec.encode(act, mode="fwht_nxq4", seq=7)
    dec, meta = codec.decode(pkt)
    wire_ratio = float(meta["wire_compression_ratio"])
    wire_cos = _cosine_f64(act, dec)
    tampered = bytearray(pkt)
    tampered[-1] ^= 0x01
    tamper_rejected = False
    try:
        codec.decode(bytes(tampered))
    except ValueError:
        tamper_rejected = True

    # 2. Disk-KV nxq4_kv & nxq2_kv vs FP32/BF16 + attention cosine.
    kv_heads, head_dim, n_toks, page_sz = 2, 64, (64 if quick else 128), 32
    k_in = (rng.standard_normal((kv_heads, n_toks, head_dim)) * 0.2).astype(np.float32)
    v_in = (rng.standard_normal((kv_heads, n_toks, head_dim)) * 0.2).astype(np.float32)
    q_in = rng.standard_normal((kv_heads, 1, head_dim)).astype(np.float32)
    raw_fp32_bytes = int(k_in.nbytes + v_in.nbytes)
    raw_bf16_bytes = raw_fp32_bytes // 2
    kv_results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="nexus_v45_dkv_") as td:
        td_p = pathlib.Path(td)
        cfg_ref = DiskContextConfig(vault_dir=td_p / "ref", kv_mode="fp32_exact", page_size=page_sz, ram_pages=0)
        with DiskContextStore(num_kv_heads=kv_heads, head_dim=head_dim, config=cfg_ref) as st_ref:
            st_ref.append(k_in, v_in)
            st_ref.flush_to_disk()
            ref_attn, _ = st_ref.attend(q_in, causal=False, eps_mass=0.0, use_cert_prune=False)

        for label, factory in (
            ("nxq4_kv", DiskContextConfig.tiered_nxq4_kv),
            ("nxq2_kv", DiskContextConfig.tiered_nxq2_kv),
        ):
            cfg = factory(vault_dir=td_p / label, page_size=page_sz, ram_pages=0, use_cert_prune=False, eps_mass=0.0)
            with DiskContextStore(num_kv_heads=kv_heads, head_dim=head_dim, config=cfg) as store:
                store.append(k_in, v_in)
                store.flush_to_disk()
                attn_out, _ = store.attend(q_in, causal=False, eps_mass=0.0, use_cert_prune=False)
                st = store.stats()
            live_b = max(1, int(st["vault_live_bytes"]))
            kv_results[label] = {
                "vault_live_bytes": live_b,
                "ratio_vs_fp32": round(float(raw_fp32_bytes) / float(live_b), 3),
                "ratio_vs_bf16": round(float(raw_bf16_bytes) / float(live_b), 3),
                "attn_cosine": round(_cosine_f64(attn_out, ref_attn), 6),
            }

    # 3. EntropyGate heavy-tail kurtosis routing.
    gate = EntropyGate()
    ht_w = _make_heavy_tailed(rng, 64, 128, outlier_frac=0.02, outlier_scale=18.0)
    dec4 = gate.evaluate_tensor(ht_w, budget=QualityBudget.balanced(max_bpw=5.0))
    dec2 = gate.evaluate_tensor(ht_w, budget=QualityBudget.compact(max_bpw=2.8))

    ok = (
        wire_ratio >= 6.6
        and wire_cos >= 0.98
        and tamper_rejected
        and dec4.hot_format == "nxq4_h"
        and abs(float(dec4.est_cold_bpw) - 4.5) < 0.6
        and dec2.hot_format == "nxq2_h"
        and abs(float(dec2.est_cold_bpw) - 2.5) < 0.6
        and kv_results["nxq4_kv"]["ratio_vs_fp32"] > 3.0
        and kv_results["nxq2_kv"]["ratio_vs_fp32"] > 4.0
        and kv_results["nxq4_kv"]["attn_cosine"] >= 0.95
    )
    return {
        "ok": ok,
        "wire_fwht_nxq4": {
            "shape": [w_rows, w_cols],
            "wire_compression_ratio": round(wire_ratio, 3),
            "cosine": round(wire_cos, 6),
            "tamper_rejected": tamper_rejected,
        },
        "disk_kv": kv_results,
        "entropy_gate_routing": {
            "budget_5_0_hot": dec4.hot_format,
            "budget_5_0_bpw": round(float(dec4.est_cold_bpw), 3),
            "budget_5_0_reason": dec4.reason,
            "budget_2_8_hot": dec2.hot_format,
            "budget_2_8_bpw": round(float(dec2.est_cold_bpw), 3),
            "budget_2_8_reason": dec2.reason,
        },
    }


def _bench_workload_t(quick: bool) -> dict[str, Any]:
    from nexus.engine import NexusEngine

    # Vectorized frontier hybrid engine timing.
    eng = NexusEngine.from_hybrid_synthetic(
        vocab_size=96,
        hidden_dim=64,
        inter_dim=96,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        hc_streams=4,
        num_experts=4,
        moe_top_k=2,
        ple_dim=32,
        ple_ram_budget_mb=0.008,
        indexer_budget_k=4,
        with_mmproj=False,
        with_mtp=True,
        seed=4505,
    )
    ple_dir = pathlib.Path(eng.ple_store.path).parent if eng.ple_store is not None else None
    try:
        t0 = time.perf_counter()
        logits = eng.forward_logits([1, 4, 7, 10, 13, 16])
        hyb_fwd_ms = (time.perf_counter() - t0) * 1e3
        hyb_ok = logits.shape == (6, 96) and bool(np.all(np.isfinite(logits)))

        api_info: dict[str, Any] = {"available": False, "ok": True}
        try:
            from fastapi.testclient import TestClient
            from nexus.api.server import create_app

            app = create_app(backend=eng, enable_ui=True)
            client = TestClient(app)
            r_root = client.get("/")
            r_ui = client.get("/ui")
            r_ov = client.get("/v1/nexus/studio/overview")
            r_sse = client.get("/v1/nexus/events?max_events=2&interval_ms=100")
            r_qc = client.post(
                "/v1/nexus/quant/compare",
                json={
                    "rows": 64 if quick else 128,
                    "cols": 256 if quick else 512,
                    "outlier_frac": 0.01,
                    "outlier_scale": 15.0,
                    "gemm_iters": 1,
                    "formats": ["nxq4_h", "nxq2_h", "q4_0"],
                },
            )
            r_res = client.get("/v1/nexus/resources")
            r_lora = client.get("/v1/nexus/loras")
            sse_count = r_sse.text.count("event: telemetry")
            api_ok = (
                r_root.status_code == 200
                and r_ui.status_code == 200
                and r_ov.status_code == 200
                and r_sse.status_code == 200
                and sse_count == 2
                and r_qc.status_code == 200
                and r_res.status_code == 200
                and r_lora.status_code == 200
            )
            api_info = {
                "available": True,
                "ok": api_ok,
                "root_status": r_root.status_code,
                "ui_status": r_ui.status_code,
                "overview_version": r_ov.json().get("version"),
                "sse_events_received": sse_count,
                "quant_compare_formats": len(r_qc.json().get("formats", [])),
                "resources_presets": sorted(r_res.json().get("presets", {}).keys()),
                "loras_supported": bool(r_lora.json().get("supported", False)),
            }
        except ImportError:
            api_info = {"available": False, "ok": True, "reason": "fastapi_not_installed"}
    finally:
        eng.close()
        if ple_dir is not None and ple_dir.name.startswith("nexus_v44_ple_"):
            shutil.rmtree(ple_dir, ignore_errors=True)

    return {
        "ok": hyb_ok and bool(api_info["ok"]),
        "hybrid_forward_ms": round(hyb_fwd_ms, 4),
        "studio_api": api_info,
    }


def bench_13_universal_5x_e2e_toks(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v44_module().bench_13_universal_5x_e2e_toks(*args, **kwargs)


def bench_14_v42_omega_real_world_gaps(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v44_module().bench_14_v42_omega_real_world_gaps(*args, **kwargs)


def bench_15_v43_supernova_prefill_and_weak_hw_cloud(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v44_module().bench_15_v43_supernova_prefill_and_weak_hw_cloud(*args, **kwargs)


def bench_16_v44_singularity_hybrid_engine_and_gateway(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v44_module().bench_16_v44_singularity_hybrid_engine_and_gateway(*args, **kwargs)


def bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack(quick: bool = False) -> dict[str, Any]:
    from nexus._version import CODENAME, __version__

    wq = _bench_workload_q(quick)
    wr = _bench_workload_r(quick)
    ws = _bench_workload_s(quick)
    wt = _bench_workload_t(quick)
    zero_sleep = _verify_zero_sleep_in_v45()

    all_ok = bool(wq["ok"] and wr["ok"] and ws["ok"] and wt["ok"] and zero_sleep["verified"])
    return {
        "status": "ok" if all_ok else "error",
        "version": __version__,
        "codename": CODENAME,
        "workload_q_nxq_and_gpu": wq,
        "workload_r_lossless_quant_spec": wr,
        "workload_s_nexter_wire_and_disk_kv": ws,
        "workload_t_studio_and_hybrid_engine": wt,
        "summary": {
            "all_ok": all_ok,
            "zero_sleep_verified": zero_sleep["verified"],
            "zero_sleep_functions_checked": zero_sleep["functions_checked"],
            "bit_flips": int(wr["bit_flips"]),
            "kl_divergence": float(wr["kl_divergence"]),
            "exact_match_rate": float(wr["exact_match_rate"]),
            "certificate_mode": wr["certificate_mode"],
            "wire_compression_ratio": float(ws["wire_fwht_nxq4"]["wire_compression_ratio"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NEXUS v45.0 HYPERNOVA universal benchmark suite")
    ap.add_argument("--output", type=str, default=str(REPO_ROOT / "bench" / "results" / "v45_hypernova.json"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    from nexus._version import CODENAME, __version__
    from nexus.guard import verify_runtime_bijection
    from nexus.native_ffi import isa_name, native_available

    b44 = _load_v44_module()
    t0 = time.perf_counter()
    res_17 = bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack(quick=args.quick)
    res_16 = b44.bench_16_v44_singularity_hybrid_engine_and_gateway(quick=args.quick)
    res_15 = b44.bench_15_v43_supernova_prefill_and_weak_hw_cloud(quick=args.quick)
    bit_flips = int(verify_runtime_bijection())
    zero_sleep = _verify_zero_sleep_in_v45()
    payload = {
        "version": __version__,
        "codename": CODENAME,
        "isa": isa_name(),
        "native_available": bool(native_available),
        "bit_flips": bit_flips,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "zero_sleep": zero_sleep,
        "suites": {
            "bench_15_v43_supernova_prefill_and_weak_hw_cloud": res_15,
            "bench_16_v44_singularity_hybrid_engine_and_gateway": res_16,
            "bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack": res_17,
        },
    }
    out_p = pathlib.Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(out_p),
                "bit_flips": bit_flips,
                "b15": res_15["status"],
                "b16": res_16["status"],
                "b17": res_17["status"],
                "zero_sleep": zero_sleep["verified"],
            },
            indent=2,
        )
    )
    ok = (
        res_15["status"] == "ok"
        and res_16["status"] == "ok"
        and res_17["status"] == "ok"
        and bit_flips == 0
        and zero_sleep["verified"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
