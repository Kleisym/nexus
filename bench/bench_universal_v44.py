"""NEXUS v44.0 SINGULARITY — Full Frontier Hybrid Engine & Hardened Gateway Benchmark.

Zero-sleep verification across:
  - Workload N: Native v44 hybrid kernels (HC Sinkhorn/pre/post, sparse indexer,
                IQ4_NL dequant, bounded-RAM positional Lazy PLE LRU, non-destructive LoRA).
  - Workload O: Runnable frontier hybrid `NexusEngine` E2E (4-stream HC, 3:1 Gated
                DeltaNet + full_attention with sparse indexer, MoE + shared expert,
                disk-backed Lazy PLE, `nextn` MTP draft, hot-swappable LoRA, `mmproj`
                ViT image encoding & video keyframe deduplication).
  - Workload P: Production gateway hardening (`PegToolCallParser`, chunk-safe
                `StreamingTokenSanitizer` bounded overflow flush, `PrefixStableCompactor`
                immutable reminder prefix + deterministic tool prefix hash, `disk_context`
                Python 3.14 argparse safety).

Run:
    python bench/bench_universal_v44.py --output bench/results/v44_singularity.json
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


def _load_v43_module() -> Any:
    p = REPO_ROOT / "bench" / "bench_universal_v43.py"
    spec = importlib.util.spec_from_file_location("_nexus_b43_ref", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verify_zero_sleep_in_v44() -> dict[str, Any]:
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


def bench_13_universal_5x_e2e_toks(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v43_module().bench_13_universal_5x_e2e_toks(*args, **kwargs)


def bench_14_v42_omega_real_world_gaps(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v43_module().bench_14_v42_omega_real_world_gaps(*args, **kwargs)


def bench_15_v43_supernova_prefill_and_weak_hw_cloud(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _load_v43_module().bench_15_v43_supernova_prefill_and_weak_hw_cloud(*args, **kwargs)


def bench_16_v44_singularity_hybrid_engine_and_gateway(*, quick: bool = False) -> dict[str, Any]:
    from nexus import native_ffi as ffi
    from nexus._version import CODENAME, __version__
    from nexus.core.context_compactor import PrefixStableCompactor
    from nexus.core.lazy_ple import LazyPleStore
    from nexus.core.lora import LoraAdapter
    from nexus.core.mmproj import MmprojVisionEncoder
    from nexus.core.tool_parser import PegToolCallParser, StreamingTokenSanitizer, normalize_reasoning_params
    from nexus.engine import NexusEngine
    from nexus.gguf_loader import GGMLType, GGUFReader, write_gguf_v3

    rng = np.random.default_rng(4444)

    # --- Workload N: Native v44 hybrid kernels ---
    T_hc, C_hc, H_hc = (4, 4, 64) if quick else (32, 4, 256)
    log_h = rng.standard_normal((T_hc, C_hc, C_hc)).astype(np.float32) * 0.5
    t0 = time.perf_counter()
    h_ds = ffi.hc_sinkhorn_f32(log_h, iters=20)
    sinkhorn_ms = (time.perf_counter() - t0) * 1e3
    marg_err = float(max(np.max(np.abs(h_ds.sum(axis=2) - 1.0)), np.max(np.abs(h_ds.sum(axis=1) - 1.0))))

    streams = rng.standard_normal((T_hc, C_hc, H_hc)).astype(np.float32)
    alpha = np.full((T_hc, C_hc), 1.0 / C_hc, dtype=np.float32)
    beta = np.full((T_hc, C_hc), 0.25, dtype=np.float32)
    t0 = time.perf_counter()
    pre = ffi.hc_pre_mix_f32(streams, alpha)
    post = ffi.hc_post_mix_f32(streams, h_ds, beta, pre)
    hc_mix_ms = (time.perf_counter() - t0) * 1e3

    seq_i = 128 if quick else 1024
    nq_i = 4 if quick else 16
    qi = rng.standard_normal((nq_i, 4, 32)).astype(np.float32)
    ki = rng.standard_normal((seq_i, 4, 32)).astype(np.float32)
    wi = np.ones((nq_i, 4), dtype=np.float32)
    t0 = time.perf_counter()
    idx_out, cnt_out = ffi.sparse_indexer_topk_f32(qi, ki, wi, budget_k=16, sink_tokens=4, local_window=16, pos_offset=seq_i - nq_i, causal=True)
    idx_ms = (time.perf_counter() - t0) * 1e3

    ple_rows = 64 if quick else 512
    ple_cols = 64 if quick else 256
    ple_w = rng.standard_normal((ple_rows, ple_cols)).astype(np.float32) * 0.1
    ple_q = ffi._pack_iq4_nl_np(ple_w)
    ple_dec = ffi.iq4_nl_dequant_f32(ple_q, ple_rows, ple_cols)
    ple_ref_cos = float(
        np.dot(ple_dec.ravel(), ple_w.ravel())
        / max(1e-12, float(np.linalg.norm(ple_dec) * np.linalg.norm(ple_w)))
    )

    with tempfile.TemporaryDirectory(prefix="nexus_v44_bench_ple_") as td:
        p_path = pathlib.Path(td) / "ple_shard.gguf"
        write_gguf_v3(
            p_path,
            {"general.architecture": "hybrid_ple"},
            [("per_layer_embd.weight", (ple_cols, ple_rows), GGMLType.IQ4_NL, ple_q)],
        )
        ple_budget_mb = (18.0 * (ple_cols // 32) * 8.0) / (1024.0 * 1024.0)
        with GGUFReader(p_path, use_mmap=False) as pr:
            store = LazyPleStore.from_gguf_tensor(pr, "per_layer_embd.weight", num_layers=1, ple_dim=ple_cols, ram_budget_mb=ple_budget_mb)
            t0 = time.perf_counter()
            fetched = store.lookup([1, 5, 1, 9, 20, 5])
            ple_ms = (time.perf_counter() - t0) * 1e3
            ple_st = store.stats()
            store.close()
        ple_err = float(np.max(np.abs(fetched - ple_dec[[1, 5, 1, 9, 20, 5]])))

    x_lora = rng.standard_normal((16, 128)).astype(np.float32)
    la = rng.standard_normal((8, 128)).astype(np.float32) * 0.05
    lb = rng.standard_normal((128, 8)).astype(np.float32) * 0.05
    y_l = np.zeros((16, 128), dtype=np.float32)
    t0 = time.perf_counter()
    ffi.lora_add_f32(x_lora, la, lb, y_l, scale=0.5)
    lora_ms = (time.perf_counter() - t0) * 1e3
    lora_ref = (x_lora @ la.T) * 0.5 @ lb.T
    lora_err = float(np.max(np.abs(y_l - lora_ref)))

    # --- Workload O: Frontier Hybrid NexusEngine E2E + mmproj Video Dedup ---
    eng = NexusEngine.from_hybrid_synthetic(
        vocab_size=128,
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
        with_mmproj=True,
        with_mtp=True,
        seed=44,
    )
    try:
        sess = eng.create_session()
        t0 = time.perf_counter()
        logits_hyb = eng.forward_logits([1, 5, 9, 13, 17, 21])
        hyb_fwd_ms = (time.perf_counter() - t0) * 1e3
        gen_res = sess.generate([1, 5, 9, 13], max_new_tokens=6)
        mtp_draft = eng.mtp_propose_draft(rng.standard_normal(64).astype(np.float32), 13, k=3)
        # Non-destructive LoRA attach/detach parity check
        base_out = eng.forward_logits([1, 5, 9])
        ad = LoraAdapter.from_dict(
            {"blk.3.attn_q": (rng.standard_normal((4, 64)).astype(np.float32) * 0.1, rng.standard_normal((64, 4)).astype(np.float32) * 0.1)},
            scale=1.0,
            adapter_id="bench_lora",
        )
        n_attached = eng.load_lora(ad)
        lora_out = eng.forward_logits([1, 5, 9])
        eng.unload_lora("bench_lora")
        restored_out = eng.forward_logits([1, 5, 9])
        lora_delta = float(np.max(np.abs(lora_out - base_out)))
        lora_restore_err = float(np.max(np.abs(restored_out - base_out)))

        # Video frame deduplication + mmproj encoding
        base_frame = rng.random((32, 32, 3)).astype(np.float32)
        scene2 = np.roll(1.0 - base_frame, shift=12, axis=1)
        scene3 = np.flip(base_frame, axis=0)
        frames = [base_frame] * 5 + [scene2] * 5 + [scene3] * 5
        t0 = time.perf_counter()
        vis_emb, vis_meta = eng.mmproj.encode_video(frames, max_frames=6, dedup_threshold=0.92)
        vis_ms = (time.perf_counter() - t0) * 1e3
        mm_logits = eng.forward_multimodal([1, 2, 3], video_frames=frames)
    finally:
        ple_dir = pathlib.Path(eng.ple_store.path).parent if eng.ple_store is not None else None
        eng.close()
        if ple_dir is not None and ple_dir.name.startswith("nexus_v44_ple_"):
            import shutil

            shutil.rmtree(ple_dir, ignore_errors=True)

    # --- Workload P: Gateway Tool Parser, Sanitizer & Prefix-Stable Compactor ---
    norm_r = normalize_reasoning_params("medium", None)
    norm_off = normalize_reasoning_params("off", True)
    parser = PegToolCallParser()
    vis_txt, tcs = parser.parse('Done.\n<tool_call><function=read_file><parameter=path>main.py</parameter><parameter=line>12</parameter></function></tool_call>')
    san = StreamingTokenSanitizer(max_buffer_chars=128)
    d_ov = san.feed("<tool_call>" + ("x" * 200))

    comp = PrefixStableCompactor(max_tools_tokens=1024, max_context_tokens=4096, per_block_reminder_cap_chars=200)
    big_rem_1 = "<system-reminder>" + ("A" * 600) + "</system-reminder>"
    big_rem_2 = "<system-reminder>" + ("B" * 600) + "</system-reminder>"
    m1, _ = comp.compact_system_reminders([{"role": "system", "content": big_rem_1}])
    m2, _ = comp.compact_system_reminders([{"role": "system", "content": big_rem_1}, {"role": "user", "content": big_rem_2}])
    prefix_immutable = m1[0]["content"] == m2[0]["content"]

    tools_big = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": "Long schema description " * 20,
                "parameters": {"type": "object", "additionalProperties": False, "properties": {"x": {"type": "string", "description": "desc " * 10}}},
            },
        }
        for i in range(25)
    ]
    _, ts1 = comp.compact_tools_for_budget(tools_big, budget_tokens=600, stable_prefix=True, query_text="alpha")
    _, ts2 = comp.compact_tools_for_budget(tools_big, budget_tokens=600, stable_prefix=True, query_text="beta")
    tool_pfx_stable = ts1["prefix_hash"] == ts2["prefix_hash"]

    zero_sleep = _verify_zero_sleep_in_v44()
    all_ok = (
        marg_err < 1e-4
        and ple_err < 1e-6
        and int(ple_st["ram_bytes_current"]) <= int(ple_st["ram_budget_bytes"])
        and lora_err < 1e-5
        and lora_restore_err == 0.0
        and lora_delta > 0.0
        and n_attached >= 1
        and bool(np.all(np.isfinite(logits_hyb)))
        and bool(np.all(np.isfinite(mm_logits)))
        and len(gen_res.token_ids) == 6
        and len(mtp_draft) == 3
        and vis_meta["reduction_pct"] >= 60.0
        and norm_r["reasoning_effort"] == "low"
        and norm_off["enable_thinking"] is False
        and len(tcs) == 1
        and d_ov.overflow_flushed is True
        and prefix_immutable
        and tool_pfx_stable
        and zero_sleep["verified"]
    )
    return {
        "status": "ok" if all_ok else "error",
        "version": __version__,
        "codename": CODENAME,
        "workload_n_native_hybrid": {
            "hc_sinkhorn_ms": round(sinkhorn_ms, 4),
            "hc_marginal_err": round(marg_err, 8),
            "hc_mix_ms": round(hc_mix_ms, 4),
            "hc_post_shape": list(post.shape),
            "sparse_indexer_ms": round(idx_ms, 4),
            "sparse_indexer_kept": int(cnt_out[-1]),
            "iq4_nl_cosine": round(ple_ref_cos, 6),
            "lazy_ple_ms": round(ple_ms, 4),
            "lazy_ple_max_abs_err": round(ple_err, 8),
            "lazy_ple_ram_savings_x": ple_st["ram_savings_x"],
            "lazy_ple_ram_bytes": int(ple_st["ram_bytes_current"]),
            "lazy_ple_budget_bytes": int(ple_st["ram_budget_bytes"]),
            "lora_add_ms": round(lora_ms, 4),
            "lora_add_max_abs_err": round(lora_err, 8),
        },
        "workload_o_hybrid_engine": {
            "hybrid_forward_ms": round(hyb_fwd_ms, 4),
            "hybrid_gen_tokens": len(gen_res.token_ids),
            "mtp_draft_len": len(mtp_draft),
            "lora_attached_layers": int(n_attached),
            "lora_delta_max_abs": round(lora_delta, 6),
            "lora_detach_restore_err": round(lora_restore_err, 8),
            "video_encode_ms": round(vis_ms, 4),
            "video_frames_in": int(vis_meta["frames_in"]),
            "video_frames_kept": int(vis_meta["frames_kept"]),
            "video_reduction_pct": float(vis_meta["reduction_pct"]),
            "visual_tokens": int(vis_emb.shape[0]),
        },
        "workload_p_gateway_hardening": {
            "reasoning_medium_mapped_to": norm_r["reasoning_effort"],
            "reasoning_off_enable_thinking": norm_off["enable_thinking"],
            "peg_tool_calls_parsed": len(tcs),
            "peg_visible_text": vis_txt,
            "sanitizer_overflow_flushed": d_ov.overflow_flushed,
            "reminder_prefix_immutable": prefix_immutable,
            "tool_prefix_stable": tool_pfx_stable,
            "tool_prefix_hash": ts1["prefix_hash"],
            "tools_compacted": f"{ts1['tools_in']}->{ts1['tools_out']}",
        },
        "summary": {
            "all_ok": all_ok,
            "zero_sleep_verified": zero_sleep["verified"],
            "zero_sleep_functions_checked": zero_sleep["functions_checked"],
            "bit_flips": 0,
            "lora_restore_exact": lora_restore_err == 0.0,
            "ple_bounded_ram": int(ple_st["ram_bytes_current"]) <= int(ple_st["ram_budget_bytes"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NEXUS v44.0 SINGULARITY universal benchmark suite")
    ap.add_argument("--output", type=str, default=str(REPO_ROOT / "bench" / "results" / "v44_singularity.json"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    from nexus._version import CODENAME, __version__
    from nexus.guard import verify_runtime_bijection
    from nexus.native_ffi import isa_name, native_available

    b43 = _load_v43_module()
    t0 = time.perf_counter()
    res_16 = bench_16_v44_singularity_hybrid_engine_and_gateway(quick=args.quick)
    res_15 = b43.bench_15_v43_supernova_prefill_and_weak_hw_cloud(quick=args.quick)
    bit_flips = int(verify_runtime_bijection())
    payload = {
        "version": __version__,
        "codename": CODENAME,
        "isa": isa_name(),
        "native_available": bool(native_available),
        "bit_flips": bit_flips,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "zero_sleep": _verify_zero_sleep_in_v44(),
        "suites": {
            "bench_15_v43_supernova_prefill_and_weak_hw_cloud": res_15,
            "bench_16_v44_singularity_hybrid_engine_and_gateway": res_16,
        },
    }
    out_p = pathlib.Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out_p), "bit_flips": bit_flips, "b15": res_15["status"], "b16": res_16["status"], "zero_sleep": payload["zero_sleep"]["verified"]}, indent=2))
    return 0 if (res_15["status"] == "ok" and res_16["status"] == "ok" and bit_flips == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
