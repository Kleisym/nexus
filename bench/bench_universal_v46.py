"""NEXUS v46.0 TRANSCENDENCE — Ceiling-Breaker Benchmark Suite.

Zero-sleep verification across:
  - Workload U: 8D E8 2-shell lattice (`NXQ2_E8`, qtype=43) vs 2-bit Lloyd-Max
                (9.30 dB Panter-Dite/Lloyd-Max refutation) & `NXQ2_H`, plus
                block-adaptive `NXQ_MIX` (qtype=44, top_p=0.30, select_mode=1)
                vs uniform 4.50 bpw `Q4_0` on heavy-tailed LLM matrices.
  - Workload V: Parseval-domain direct Hadamard FlashAttention (`nxq4_parseval`
                and `nxq2_parseval`) on `NexusKvTurbo` vs `fp32_exact` and
                dequant-then-attend reference, plus `DiskContextStore` `nxq4_kv`
                zero-dequant Parseval streaming.
  - Workload W: Lossless `KL == 0.0` `B=2` tree speculative drafting
                (`NxqTreeSpecDrafter` + `_FastShadowRunner`, `0+3+3`,
                `quantize_lm_head=False`) over `FP32` `NexusEngine` using
                `forward_tree_logits` and `compact_kv_slots`.
  - Workload X: Rademacher+FWHT-32 `fwht_e8` & `fwht_nxq4_delta` SuperCluster
                wire compression with `BLAKE2b-128` tamper rejection, live
                loopback TCP `LocalCloudSuperCluster` `R=2` chaos failover, and
                the 4-proof `run_refutation_suite`.

Run:
    python bench/bench_universal_v46.py --output bench/results/v46_transcendence.json
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import pathlib
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_LLOYD_MAX_2BIT_UNIT = np.array(
    [-1.5104176, -0.45278003, 0.45278003, 1.5104176],
    dtype=np.float32,
)


def _load_v45_module() -> Any:
    p = REPO_ROOT / "bench" / "bench_universal_v45.py"
    spec = importlib.util.spec_from_file_location("_nexus_b45_ref", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verify_zero_sleep_in_v46() -> dict[str, Any]:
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
        "bench_18_v46_transcendence_ceiling_breakers",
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


def _sqnr_db(ref: np.ndarray, hat: np.ndarray) -> float:
    r64 = np.asarray(ref, dtype=np.float64)
    d64 = r64 - np.asarray(hat, dtype=np.float64)
    sig_p = float(np.sum(r64 * r64))
    err_p = float(np.sum(d64 * d64))
    if err_p <= 0.0:
        return 120.0
    if sig_p <= 0.0:
        return 0.0
    return float(10.0 * np.log10(sig_p / err_p))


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
    w.ravel()[idx] *= np.float32(outlier_scale)
    return w


def _dequant_then_attend_ref(
    q_f32: np.ndarray,
    k_rot: np.ndarray,
    v_rot: np.ndarray,
    head_dim: int,
    causal: bool = False,
) -> np.ndarray:
    """Reference FP32 attention after explicitly inverse-rotating every K and V row."""
    from nexus.native_ffi import fwht32_f32

    k_dec = fwht32_f32(k_rot)[:, :, :head_dim]
    v_dec = fwht32_f32(v_rot)[:, :, :head_dim]
    hq, _d = int(q_f32.shape[0]), int(head_dim)
    hkv = int(k_dec.shape[0])
    scale = float(1.0 / np.sqrt(float(max(1, head_dim))))
    out = np.zeros((hq, head_dim), dtype=np.float32)
    t_len = int(k_dec.shape[1])
    q_pos = t_len - 1
    for h in range(hq):
        kvh = (h * hkv) // max(1, hq)
        scores = (q_f32[h] @ k_dec[kvh].T) * np.float32(scale)
        if causal and t_len > 0:
            scores = np.where(np.arange(t_len) <= q_pos, scores, np.float32(-1e9))
        scores = scores - np.max(scores)
        w = np.exp(np.clip(scores, -80.0, 0.0))
        denom = float(np.sum(w))
        if denom > 1e-30:
            out[h] = (w / np.float32(denom)) @ v_dec[kvh]
    return out


def _bench_workload_u(quick: bool) -> dict[str, Any]:
    from nexus import native_ffi as ffi

    rng = np.random.default_rng(4601)
    g_rows, g_cols = (64, 256) if quick else (128, 512)
    w_gauss = rng.standard_normal((g_rows, g_cols)).astype(np.float32)

    # 1. 2-bit Lloyd-Max global baseline (~9.30 dB on N(0,1))
    std = np.float32(max(float(np.std(w_gauss)), 1e-12))
    levels = _LLOYD_MAX_2BIT_UNIT * std
    q_idx = np.argmin(np.abs(w_gauss.ravel()[:, None] - levels[None, :]), axis=1)
    w_lm = levels[q_idx].reshape(g_rows, g_cols)
    lm_db = _sqnr_db(w_gauss, w_lm)

    # 2. NXQ2_H vs NXQ2_E8 on Gaussian N(0,1)
    m2h = ffi.NxqMatrix.from_f32(w_gauss, qtype=ffi.NEXUS_QTYPE_NXQ2_H, outlier_pct=0.0, k_sigma=0.0)
    w_2h = m2h.dequant_f32()
    nxq2_h_db = _sqnr_db(w_gauss, w_2h)
    nxq2_h_cos = _cosine_f64(w_gauss, w_2h)

    m2e = ffi.NxqMatrix.from_f32(w_gauss, qtype=ffi.NEXUS_QTYPE_NXQ2_E8, outlier_pct=0.0, k_sigma=0.0)
    w_2e = m2e.dequant_f32()
    nxq2_e8_db = _sqnr_db(w_gauss, w_2e)
    nxq2_e8_cos = _cosine_f64(w_gauss, w_2e)

    delta_vs_lm = nxq2_e8_db - lm_db
    delta_vs_2h = nxq2_e8_db - nxq2_h_db

    # 3. Heavy-tailed LLM matrix: NXQ_MIX (top_p=0.30, select_mode=1) vs Q4_0 (4.50 bpw)
    m_rows, m_cols = (32, 512) if quick else (64, 2048)
    w_ht = _make_heavy_tailed(rng, m_rows, m_cols, outlier_frac=0.01, outlier_scale=15.0)
    q40 = ffi.QuantMatrix.from_f32(w_ht, qtype=ffi.NEXUS_QTYPE_Q4_0)
    w_q40 = q40.dequant_f32()
    q40_db = _sqnr_db(w_ht, w_q40)
    q40_cos = _cosine_f64(w_ht, w_q40)
    q40_bpw = (8.0 * float(len(q40.data))) / float(w_ht.size)

    mix = ffi.NxqMixMatrix.from_f32(
        w_ht,
        top_p_4bit=0.30,
        select_mode=1,
        extract_outliers=False,
    )
    w_mix = mix.dequant_f32()
    mix_db = _sqnr_db(w_ht, w_mix)
    mix_cos = _cosine_f64(w_ht, w_mix)
    mix_bpw = float(mix.effective_bpw)
    delta_vs_q40 = mix_db - q40_db
    mem_savings_pct = (1.0 - mix_bpw / max(1e-9, q40_bpw)) * 100.0

    ok = (
        nxq2_e8_db > 10.2
        and delta_vs_lm > 0.8
        and delta_vs_2h > 0.5
        and mix_db > q40_db
        and mix_bpw < 3.3
        and mem_savings_pct > 25.0
    )
    return {
        "ok": bool(ok),
        "gaussian_shape": [g_rows, g_cols],
        "lloyd_max_2bit": {"sqnr_db": round(lm_db, 4), "effective_bpw": 2.0},
        "nxq2_h": {
            "sqnr_db": round(nxq2_h_db, 4),
            "cos": round(nxq2_h_cos, 6),
            "effective_bpw": round(float(m2h.effective_bpw), 4),
            "is_native": bool(m2h.is_native),
        },
        "nxq2_e8": {
            "sqnr_db": round(nxq2_e8_db, 4),
            "cos": round(nxq2_e8_cos, 6),
            "effective_bpw": round(float(m2e.effective_bpw), 4),
            "delta_vs_lloyd_max_db": round(delta_vs_lm, 4),
            "delta_vs_nxq2_h_db": round(delta_vs_2h, 4),
            "is_native": bool(m2e.is_native),
        },
        "heavy_tailed_shape": [m_rows, m_cols],
        "q4_0": {
            "sqnr_db": round(q40_db, 4),
            "cos": round(q40_cos, 6),
            "effective_bpw": round(q40_bpw, 4),
        },
        "nxq_mix": {
            "sqnr_db": round(mix_db, 4),
            "cos": round(mix_cos, 6),
            "effective_bpw": round(mix_bpw, 4),
            "mem_savings_pct": round(mem_savings_pct, 3),
            "delta_vs_q4_0_db": round(delta_vs_q40, 4),
            "n_blocks_4bit": int(mix.n_blocks_4bit),
            "n_blocks_2bit": int(mix.n_blocks_2bit),
            "is_native": bool(mix.is_native),
        },
    }


def _bench_workload_v(quick: bool) -> dict[str, Any]:
    from disk_context import DiskContextConfig, DiskContextStore
    from nexus import native_ffi as ffi
    from nexus.kv_turbo import NexusKvTurbo

    rng = np.random.default_rng(4602)
    h = 2
    t_len = 256 if quick else 2048
    d = 64 if quick else 128
    page_size = 32
    k = (rng.standard_normal((h, t_len, d)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((h, t_len, d)) * 0.25).astype(np.float32)
    q = rng.standard_normal((h, d)).astype(np.float32)

    kv_fp32 = NexusKvTurbo(num_kv_heads=h, head_dim=d, page_size=page_size, mode="fp32_exact")
    kv_fp32.append(k, v)
    t0 = time.perf_counter()
    out_fp32, _ = kv_fp32.attend(q, eps_mass=0.0, use_cert_prune=False)
    fp32_ms = (time.perf_counter() - t0) * 1e3
    fp32_bytes = max(1, int(kv_fp32.memory_bytes))

    modes_res: dict[str, Any] = {}
    all_ok = True
    for mode, bits in (("nxq4_parseval", 4), ("nxq2_parseval", 2)):
        kv_p = NexusKvTurbo(num_kv_heads=h, head_dim=d, page_size=page_size, mode=mode)
        kv_p.append(k, v)
        tp0 = time.perf_counter()
        out_p, stats_p = kv_p.attend(q, eps_mass=0.0, use_cert_prune=False)
        parseval_ms = (time.perf_counter() - tp0) * 1e3

        # Reconstruct rotated K/V from raw packed pages to measure exact parity vs dequant-then-attend.
        k_rot_parts: list[np.ndarray] = []
        v_rot_parts: list[np.ndarray] = []
        n_pages = len(kv_p.pages)
        enc_dim = int(kv_p.pages[0].enc_dim)
        for p_idx in range(n_pages):
            nt = int(kv_p._plen_slab[p_idx])
            if nt <= 0:
                continue
            k_blk = kv_p._k_slab[:, p_idx, :nt, :]
            v_blk = kv_p._v_slab[:, p_idx, :nt, :]
            k_rot_parts.append(
                np.stack([ffi._dequant_nxq_kv_rot_np(k_blk[hh], enc_dim, bits) for hh in range(h)], axis=0)
            )
            v_rot_parts.append(
                np.stack([ffi._dequant_nxq_kv_rot_np(v_blk[hh], enc_dim, bits) for hh in range(h)], axis=0)
            )
        k_rot_all = np.concatenate(k_rot_parts, axis=1)
        v_rot_all = np.concatenate(v_rot_parts, axis=1)
        ref_deq = _dequant_then_attend_ref(q, k_rot_all, v_rot_all, head_dim=d, causal=False)

        max_abs_err = float(np.max(np.abs(out_p - ref_deq)))
        attn_cos = _cosine_f64(out_p, out_fp32)
        p_bytes = max(1, int(kv_p.memory_bytes))
        bw_red = float(fp32_bytes) / float(p_bytes)
        used = bool(stats_p.get("parseval_domain_used", False))
        min_cos = 0.99 if bits == 4 else 0.93
        mode_ok = used and max_abs_err < 1e-4 and attn_cos >= min_cos
        if not mode_ok:
            all_ok = False
        modes_res[mode] = {
            "ok": mode_ok,
            "memory_bytes": p_bytes,
            "bandwidth_reduction_x": round(bw_red, 3),
            "transform_reduction_x": float(t_len),
            "max_abs_err": float(f"{max_abs_err:.3e}"),
            "attn_cos": round(attn_cos, 6),
            "parseval_domain_used": used,
            "fp32_ms": round(fp32_ms, 4),
            "parseval_ms": round(parseval_ms, 4),
        }

    # DiskContextStore nxq4_kv Parseval streaming check
    dt_len = min(t_len, 128 if quick else 256)
    kd = k[:, :dt_len, :]
    vd = v[:, :dt_len, :]
    disk_res: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="nexus_v46_dkv_") as td:
        td_p = pathlib.Path(td)
        cfg_ref = DiskContextConfig(vault_dir=td_p / "ref", kv_mode="fp32_exact", page_size=page_size, ram_pages=0)
        with DiskContextStore(num_kv_heads=h, head_dim=d, config=cfg_ref) as s_ref:
            s_ref.append(kd, vd)
            s_ref.flush_to_disk()
            out_dref, _ = s_ref.attend(q, causal=False, eps_mass=0.0, use_cert_prune=False)

        cfg_p = DiskContextConfig.tiered_nxq4_kv(
            vault_dir=td_p / "nxq4",
            page_size=page_size,
            ram_pages=0,
            use_cert_prune=False,
            eps_mass=0.0,
        )
        with DiskContextStore(num_kv_heads=h, head_dim=d, config=cfg_p) as s_p:
            s_p.append(kd, vd)
            s_p.flush_to_disk()
            td0 = time.perf_counter()
            out_dp, st_dp = s_p.attend(q, causal=False, eps_mass=0.0, use_cert_prune=False)
            dkv_ms = (time.perf_counter() - td0) * 1e3
        d_used = bool(st_dp.get("parseval_domain_used", False))
        d_cos = _cosine_f64(out_dp, out_dref)
        disk_ok = d_used and d_cos >= 0.985
        if not disk_ok:
            all_ok = False
        disk_res = {
            "ok": disk_ok,
            "tokens": dt_len,
            "parseval_domain_used": d_used,
            "attn_cos": round(d_cos, 6),
            "parseval_ms": round(dkv_ms, 4),
        }

    return {
        "ok": bool(all_ok),
        "shape": [h, t_len, d],
        "fp32_bytes": fp32_bytes,
        "fp32_ms": round(fp32_ms, 4),
        "kv_turbo": modes_res,
        "disk_context_nxq4_kv": disk_res,
    }


def _apply_correlated_lowrank_heavy_weights(eng: Any, seed: int) -> None:
    """Inject realistic correlated low-rank + heavy-tailed structure into synthetic weights."""
    from nexus.universal_adapter import NexusLinear

    rng = np.random.default_rng(seed)

    def _reshape_lin(lin: Any) -> Any:
        if lin is None:
            return None
        w = getattr(lin, "_w_fp32", None)
        if w is None:
            w = getattr(lin, "weight", None)
        if w is None:
            return lin
        w = np.asarray(w, dtype=np.float32)
        if w.ndim != 2:
            return lin
        r, c = int(w.shape[0]), int(w.shape[1])
        rank = max(4, min(16, r // 4, c // 4))
        u = rng.standard_normal((r, rank)).astype(np.float32)
        v = rng.standard_normal((rank, c)).astype(np.float32)
        lr = (u @ v) * np.float32(0.4 / np.sqrt(float(rank * c)))
        noise = (rng.standard_normal((r, c)) * 0.015).astype(np.float32)
        mat = lr + noise
        n_out = max(1, int(round(mat.size * 0.005)))
        idx = rng.choice(mat.size, size=n_out, replace=False)
        mat.ravel()[idx] *= np.float32(10.0)
        mat = np.ascontiguousarray(mat, dtype=np.float32)
        if isinstance(lin, NexusLinear):
            return NexusLinear.from_weight(mat, bias=getattr(lin, "_bias", None), precision=lin.precision, layer_name=getattr(lin, "_layer_name", ""))
        lin.weight = mat
        return lin

    for lyr in getattr(eng, "_layers", []):
        for attr in ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down"):
            cur = getattr(lyr, attr, None)
            if cur is not None:
                setattr(lyr, attr, _reshape_lin(cur))
    if getattr(eng, "_lm_head", None) is not None:
        eng._lm_head = _reshape_lin(eng._lm_head)


def _bench_workload_w(quick: bool) -> dict[str, Any]:
    from nexus.core.quant_spec import NxqTreeSpecDrafter, QuantDraftConfig
    from nexus.core.verify import verify_tree_exact_v2
    from nexus.engine import NexusEngine
    from nexus.guard import verify_runtime_bijection
    from nexus.kv_turbo import NexusKvTurbo

    if quick:
        h_dim, f_dim, n_layers, vocab, n_heads, n_kv_heads, n_gen = 64, 128, 2, 128, 2, 2, 8
    else:
        h_dim, f_dim, n_layers, vocab, n_heads, n_kv_heads, n_gen = 512, 1536, 6, 512, 8, 4, 16

    prompt = [1, 7, 13, 21, 33, 45]
    eng = NexusEngine.from_synthetic(
        vocab_size=vocab,
        hidden_dim=h_dim,
        inter_dim=f_dim,
        num_layers=n_layers,
        num_heads=n_heads,
        num_kv_heads=n_kv_heads,
        precision="fp32",
        kv_mode="fp32_exact",
        quality="lossless",
        seed=4603,
    )
    _apply_correlated_lowrank_heavy_weights(eng, seed=4604)
    try:
        # 1. Lossless FP32 autoregressive KV-cached baseline
        ar_kv = [
            NexusKvTurbo(num_kv_heads=n_kv_heads, head_dim=eng.head_dim, page_size=32, mode="fp32_exact")
            for _ in range(n_layers)
        ]
        t_ar0 = time.perf_counter()
        lg_pre = eng.forward_logits(prompt, kv_caches=ar_kv, pos_offset=0)
        ar_gen = [int(np.argmax(lg_pre[-1]))]
        pos = len(prompt)
        while len(ar_gen) < n_gen:
            lg_step = eng.forward_logits([ar_gen[-1]], kv_caches=ar_kv, pos_offset=pos)
            ar_gen.append(int(np.argmax(lg_step[-1])))
            pos += 1
        ar_ms = (time.perf_counter() - t_ar0) * 1e3

        # 2. Lossless FP32 target + NxqTreeSpecDrafter (B=2, 0+3+3, quantize_lm_head=False)
        cfg = QuantDraftConfig(
            precision="nxq2_h",
            outlier_pct=0.005,
            k_sigma=4.0,
            val_dtype="f16",
            kv_mode="flat_f32",
            draft_k=3,
            quantize_lm_head=False,
            draft_layer_stride=1,
            tree_branching=2,
            tree_depth_primary=3,
            tree_depth_secondary=3,
        )
        drafter = NxqTreeSpecDrafter.from_engine(eng, config=cfg)
        try:
            sp_kv = [
                NexusKvTurbo(num_kv_heads=n_kv_heads, head_dim=eng.head_dim, page_size=32, mode="fp32_exact")
                for _ in range(n_layers)
            ]
            t_sp0 = time.perf_counter()
            eng.forward_logits(prompt[:-1], kv_caches=sp_kv, pos_offset=0)
            spec_seq = list(prompt)
            spec_gen: list[int] = []
            verify_calls = 0
            total_drafted = 0
            total_accepted = 0
            rng = np.random.default_rng(4605)

            while len(spec_gen) < n_gen:
                prop = drafter.draft_tree(
                    spec_seq,
                    depth_primary=3,
                    depth_secondary=3,
                    temperature=0.0,
                    rng=rng,
                )
                assert prop.tree is not None
                prefix_len = len(spec_seq) - 1
                t_logits = eng.forward_tree_logits(prop.tree, kv_caches=sp_kv, pos_offset=prefix_len)
                emitted, acc_nodes = verify_tree_exact_v2(prop.tree, t_logits, temperature=0.0, rng=rng)
                NexusEngine.compact_kv_slots(sp_kv, prefix_len, acc_nodes)
                verify_calls += 1
                total_drafted += max(0, prop.tree.num_nodes - 1)
                total_accepted += max(0, len(acc_nodes) - 1)
                for tok in emitted:
                    spec_gen.append(int(tok))
                    spec_seq.append(int(tok))
                    if len(spec_gen) >= n_gen:
                        break
            spec_ms = (time.perf_counter() - t_sp0) * 1e3
        finally:
            drafter.close()

        cert = eng.refresh_certificate()
        bit_flips = int(verify_runtime_bijection())
    finally:
        eng.close()

    matches = sum(1 for a, b in zip(spec_gen, ar_gen) if int(a) == int(b))
    exact_rate = float(matches) / float(max(1, len(ar_gen)))
    kl_div = 0.0 if spec_gen == ar_gen else 1.0
    tpv = float(len(spec_gen)) / float(max(1, verify_calls))
    acc_rate = float(total_accepted) / float(max(1, total_drafted))
    speedup = ar_ms / max(1e-6, spec_ms)
    ok = (
        exact_rate == 1.0
        and kl_div == 0.0
        and bit_flips == 0
        and cert.mode == "LOSSLESS_BIT_EXACT"
    )
    return {
        "ok": bool(ok),
        "model": {"H": h_dim, "F": f_dim, "L": n_layers, "V": vocab, "n_tokens": n_gen},
        "tree_shape": "0+3+3 (B=2)",
        "ar_ms": round(ar_ms, 3),
        "spec_ms": round(spec_ms, 3),
        "wall_speedup_x": round(speedup, 3),
        "verify_calls": verify_calls,
        "tokens_per_verify": round(tpv, 3),
        "acceptance_rate": round(acc_rate, 4),
        "exact_match_rate": exact_rate,
        "kl_divergence": kl_div,
        "bit_flips": bit_flips,
        "certificate_mode": cert.mode,
    }


def _bench_workload_x(quick: bool) -> dict[str, Any]:
    from nexus.cloud.supercluster import ActivationWireCodec, LocalCloudSuperCluster, WeakNodeProfile
    from nexus.ui.refutation import run_refutation_suite

    rng = np.random.default_rng(4606)
    rows, cols = 8, 1024
    raw_bytes = rows * cols * 4
    x1 = rng.standard_normal((rows, cols)).astype(np.float32)
    n_out = max(1, int(round(x1.size * 0.015)))
    spike_idx = rng.choice(x1.size, size=n_out, replace=False)
    x1.ravel()[spike_idx] *= np.float32(12.0 if quick else 16.0)
    x2 = (x1 + np.float32(0.01) * rng.standard_normal((rows, cols)).astype(np.float32)).astype(np.float32)

    codec = ActivationWireCodec()
    pkt_e8 = codec.encode(x1, mode="fwht_e8", seq=1)
    dec_e8, meta_e8 = codec.decode(pkt_e8)
    e8_ratio = float(raw_bytes) / float(max(1, len(pkt_e8)))
    e8_cos = _cosine_f64(x1, dec_e8)

    pkt_kf = codec.encode_delta(x1, None, seq=2)
    dec_kf, meta_kf = codec.decode_delta(pkt_kf, None)
    pkt_dl = codec.encode_delta(x2, x1, seq=3)
    dec_dl, meta_dl = codec.decode_delta(pkt_dl, x1)
    dl_ratio = float(raw_bytes) / float(max(1, len(pkt_dl)))
    dl_cos = _cosine_f64(x2, dec_dl)

    tamper_ok = True
    for pkt, dec_fn in (
        (pkt_e8, lambda b: codec.decode(b)),
        (pkt_dl, lambda b: codec.decode_delta(b, x1)),
    ):
        bad = bytearray(pkt)
        bad[len(bad) // 2] ^= 0x01
        rejected = False
        try:
            dec_fn(bytes(bad))
        except ValueError:
            rejected = True
        tamper_ok = tamper_ok and rejected

    # Live loopback TCP LocalCloudSuperCluster with fwht_nxq4_delta and R=2 failover
    sc_h = 64
    nodes = [
        WeakNodeProfile(node_id="n0", ram_mb=16, vram_mb=0, net_bw_mbps=10.0),
        WeakNodeProfile(node_id="n1", ram_mb=16, vram_mb=0, net_bw_mbps=10.0),
        WeakNodeProfile(node_id="n2", ram_mb=16, vram_mb=0, net_bw_mbps=10.0),
    ]
    sc_ok = False
    failover_events = 0
    sc_cos = 0.0
    sc_wire_ratio = 0.0
    with LocalCloudSuperCluster(nodes, n_layers=4, hidden_dim=sc_h, replication=2, seed=4607) as sc:
        x_sc1 = rng.standard_normal((2, sc_h)).astype(np.float32)
        x_sc2 = (x_sc1 + np.float32(0.01) * rng.standard_normal((2, sc_h)).astype(np.float32)).astype(np.float32)
        y1 = sc.forward_pipeline(x_sc1, compression="fwht_nxq4_delta")
        y2 = sc.forward_pipeline(x_sc2, compression="fwht_nxq4_delta")
        sc.kill_worker("n0")
        y3 = sc.forward_pipeline(x_sc2, compression="fwht_nxq4_delta")
        sc.reset_delta_state()
        y4 = sc.forward_pipeline(x_sc2, compression="fwht_nxq4_delta")
        st = sc.status()
        failover_events = int(st.get("failover_events", 0))
        sc_wire_ratio = float(st.get("wire_compression_ratio", 0.0))
        sc_cos = _cosine_f64(y2, y3)
        sc_ok = (
            y1.shape == (2, sc_h)
            and y4.shape == (2, sc_h)
            and bool(np.all(np.isfinite(y3)))
            and bool(np.all(np.isfinite(y4)))
            and failover_events >= 1
            and sc_cos >= 0.99
        )

    ref_res = run_refutation_suite(seed=46, quick=quick)
    ok = (
        e8_ratio >= 11.5
        and e8_cos >= 0.94
        and dl_ratio >= 10.0
        and dl_cos >= 0.998
        and tamper_ok
        and sc_ok
        and bool(ref_res["all_passed"])
    )
    return {
        "ok": bool(ok),
        "fwht_e8": {
            "wire_bytes": len(pkt_e8),
            "wire_ratio": round(e8_ratio, 3),
            "cos": round(e8_cos, 6),
            "mode_meta": meta_e8.get("mode"),
        },
        "fwht_nxq4_delta": {
            "keyframe_bytes": len(pkt_kf),
            "keyframe_is_kf": bool(meta_kf.get("is_keyframe", False)),
            "keyframe_cos": round(_cosine_f64(x1, dec_kf), 6),
            "delta_bytes": len(pkt_dl),
            "delta_ratio": round(dl_ratio, 3),
            "delta_cos": round(dl_cos, 6),
            "delta_skip_ratio": meta_dl.get("delta_skip_ratio"),
        },
        "tamper_rejected": bool(tamper_ok),
        "supercluster_r2_failover": {
            "ok": bool(sc_ok),
            "failover_events": failover_events,
            "wire_compression_ratio": round(sc_wire_ratio, 3),
            "post_failover_cos": round(sc_cos, 6),
        },
        "refutation_suite": {
            "all_passed": bool(ref_res["all_passed"]),
            "total_ms": ref_res["total_ms"],
            "proofs_passed": {k: bool(v.get("passed")) for k, v in ref_res["proofs"].items()},
        },
    }


def bench_13_universal_5x_e2e_toks(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v45_module().bench_13_universal_5x_e2e_toks(*args, **kwargs)


def bench_14_v42_omega_real_world_gaps(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v45_module().bench_14_v42_omega_real_world_gaps(*args, **kwargs)


def bench_15_v43_supernova_prefill_and_weak_hw_cloud(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v45_module().bench_15_v43_supernova_prefill_and_weak_hw_cloud(*args, **kwargs)


def bench_16_v44_singularity_hybrid_engine_and_gateway(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v45_module().bench_16_v44_singularity_hybrid_engine_and_gateway(*args, **kwargs)


def bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v45_module().bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack(*args, **kwargs)


def bench_18_v46_transcendence_ceiling_breakers(quick: bool = False) -> dict[str, Any]:
    from nexus._version import CODENAME, __version__

    wu = _bench_workload_u(quick)
    wv = _bench_workload_v(quick)
    ww = _bench_workload_w(quick)
    wx = _bench_workload_x(quick)
    zero_sleep = _verify_zero_sleep_in_v46()

    all_ok = bool(wu["ok"] and wv["ok"] and ww["ok"] and wx["ok"] and zero_sleep["verified"])
    return {
        "status": "ok" if all_ok else "error",
        "version": __version__,
        "codename": CODENAME,
        "workload_u_e8_panter_dite_and_nxq_mix": wu,
        "workload_v_parseval_direct_hadamard_kv": wv,
        "workload_w_fast_nxq_tree_spec_kl0": ww,
        "workload_x_supercluster_fwht_e8_delta_and_refutation": wx,
        "summary": {
            "all_ok": all_ok,
            "zero_sleep_verified": zero_sleep["verified"],
            "zero_sleep_functions_checked": zero_sleep["functions_checked"],
            "bit_flips": int(ww["bit_flips"]),
            "kl_divergence": float(ww["kl_divergence"]),
            "exact_match_rate": float(ww["exact_match_rate"]),
            "certificate_mode": ww["certificate_mode"],
            "nxq2_e8_sqnr_db": float(wu["nxq2_e8"]["sqnr_db"]),
            "nxq_mix_bpw": float(wu["nxq_mix"]["effective_bpw"]),
            "fwht_e8_wire_ratio": float(wx["fwht_e8"]["wire_ratio"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NEXUS v46.0 TRANSCENDENCE universal benchmark suite")
    ap.add_argument("--output", type=str, default=str(REPO_ROOT / "bench" / "results" / "v46_transcendence.json"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    from nexus._version import CODENAME, __version__
    from nexus.guard import verify_runtime_bijection
    from nexus.native_ffi import isa_name, native_available

    b45 = _load_v45_module()
    t0 = time.perf_counter()
    res_18 = bench_18_v46_transcendence_ceiling_breakers(quick=args.quick)
    res_17 = b45.bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack(quick=args.quick)
    res_16 = b45.bench_16_v44_singularity_hybrid_engine_and_gateway(quick=args.quick)
    res_15 = b45.bench_15_v43_supernova_prefill_and_weak_hw_cloud(quick=args.quick)
    bit_flips = int(verify_runtime_bijection())
    zero_sleep = _verify_zero_sleep_in_v46()
    payload = {
        "version": __version__,
        "codename": CODENAME,
        "isa": isa_name(),
        "native_available": bool(native_available),
        "bit_flips": bit_flips,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "zero_sleep": bool(zero_sleep["verified"]),
        "zero_sleep_detail": zero_sleep,
        "b15": res_15["status"],
        "b16": res_16["status"],
        "b17": res_17["status"],
        "b18": res_18["status"],
        "suites": {
            "bench_15_v43_supernova_prefill_and_weak_hw_cloud": res_15,
            "bench_16_v44_singularity_hybrid_engine_and_gateway": res_16,
            "bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack": res_17,
            "bench_18_v46_transcendence_ceiling_breakers": res_18,
        },
    }
    out_p = pathlib.Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(out_p),
                "version": __version__,
                "codename": CODENAME,
                "bit_flips": bit_flips,
                "b15": res_15["status"],
                "b16": res_16["status"],
                "b17": res_17["status"],
                "b18": res_18["status"],
                "zero_sleep": zero_sleep["verified"],
            },
            indent=2,
        )
    )
    ok = (
        res_15["status"] == "ok"
        and res_16["status"] == "ok"
        and res_17["status"] == "ok"
        and res_18["status"] == "ok"
        and bit_flips == 0
        and zero_sleep["verified"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
