"""KOLITI-NEXUS v20 Deterministic Small-Resource Lab Harness.

Allocates small, fixed VRAM/RAM budgets so every A/B benchmark stays immune to
background desktop apps (browsers/games) and reports exact kernel-level deltas.

Usage:
    python F:\\localapi\\koliti_nexus\\bench\\stable_lab_v20.py --tag v19.1 --part all
    python F:\\localapi\\koliti_nexus\\bench\\stable_lab_v20.py --tag v20 --compare v19.1 --part omni
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r".")

LAB_DIR = Path(r".\bench\stable_lab")
WORKER_EXE = r".\omni_cloud\build\nexus-worker.exe"


def _median_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def bench_omni() -> dict:
    from koliti_nexus.universal_model_adapter import NexusUniversalCloud

    print("\n" + "=" * 78, flush=True)
    print("  [LAB: OMNI] Fixed Budget: <=160 MB VRAM | <=256 MB RAM | 2 CPU Threads", flush=True)
    print("=" * 78, flush=True)

    st = subprocess.run([WORKER_EXE, "--self-test"], capture_output=True, text=True, timeout=60)
    n_pass = sum(1 for ln in st.stdout.splitlines() if "[PASS]" in ln)
    n_fail = sum(1 for ln in st.stdout.splitlines() if "[FAIL]" in ln)
    print(f"  self-test: PASS={n_pass} FAIL={n_fail} rc={st.returncode}", flush=True)
    assert st.returncode == 0 and n_fail == 0, st.stdout + "\n" + st.stderr

    out: dict = {"self_test_pass": n_pass, "self_test_fail": n_fail, "dev_bf16_8192x4096": {}, "host_f32_8192x4096": {}}

    rng = np.random.default_rng(7)
    N, K = 8192, 4096
    w_f32 = rng.standard_normal((N, K)).astype(np.float32) * 0.05
    w_u16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
    w_exact = (w_u16.astype(np.uint32) << 16).view(np.float32)

    cloud = NexusUniversalCloud(["gpu://opencl:0"])
    tid = cloud.put_tensor_bf16_u16(w_u16)

    for M in (1, 4, 8, 16, 32, 64, 128, 256, 1024):
        x = rng.standard_normal((M, K)).astype(np.float32)
        xb_u16 = torch.from_numpy(x).to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        gflops = 2.0 * M * N * K / 1e9
        raw_gb = (N * K * 2.0) / 1e9
        iters = 30 if M <= 16 else (12 if M <= 128 else 6)
        rep = 5 if M <= 64 else 3

        d_x = cloud.gpu_create_bf16_buf(M * K, xb_u16)
        d_y = cloud.gpu_create_bf16_buf(M * N)

        # Correctness check on M<=128
        if M <= 128:
            cloud.cloud_linear_dev_bf16(tid, d_x, d_y, M, N, K)
            y_dev = cloud.gpu_read_bf16_buf(d_y, M * N).reshape(M, N)
            y_dev_f = (y_dev.astype(np.uint32) << 16).view(np.float32)
            xb_f = (xb_u16.astype(np.uint32) << 16).view(np.float32)
            y_ref = xb_f @ w_exact.T
            cos = float(np.dot(y_ref.ravel(), y_dev_f.ravel()) / (np.linalg.norm(y_ref) * np.linalg.norm(y_dev_f) + 1e-12))
            assert cos > 0.9999, f"OMNI parity fail M={M}: cos={cos}"

        def run_dev():
            for _ in range(iters):
                cloud.cloud_linear_dev_bf16(tid, d_x, d_y, M, N, K)
            cloud.gpu_finish()

        ms_dev = _median_ms(run_dev, warmup=1, iters=rep) / iters
        gbs = raw_gb / (ms_dev / 1000.0)
        tf = gflops / (ms_dev / 1000.0) / 1000.0
        out["dev_bf16_8192x4096"][str(M)] = {"ms": round(ms_dev, 4), "gbs_bf16": round(gbs, 2), "tflops": round(tf, 3)}
        cloud.gpu_destroy_bf16_buf(d_x)
        cloud.gpu_destroy_bf16_buf(d_y)

        ms_h = None
        if M in (1, 16, 64):
            def run_h():
                cloud.linear_f32(tid, x, N, K)
            ms_h = _median_ms(run_h, warmup=2, iters=12 if M <= 16 else 6)
            out["host_f32_8192x4096"][str(M)] = {"ms": round(ms_h, 4), "gbs_bf16": round(raw_gb / (ms_h / 1000.0), 2)}

        h_str = f" | host_f32={ms_h:6.3f}ms" if ms_h is not None else ""
        print(f"  M={M:4d} | dev_bf16={ms_dev:6.3f}ms | {gbs:6.1f} GB/s ({100*gbs/256:4.1f}% mem) | {tf:5.2f} TF/s ({100*tf/6.17:4.1f}% alu){h_str}", flush=True)

    cloud.close()
    del cloud
    gc.collect()

    # Video-DiT 8L GPU-Resident BF16 (M=1024, D=1536, 116.0 GFLOPs)
    torch.manual_seed(20)
    M_v, D_v = 1024, 1536
    class Block(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.qkv = nn.Linear(d, d * 3, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.fc1 = nn.Linear(d, d * 4, bias=False)
            self.fc2 = nn.Linear(d * 4, d, bias=False)

    dit = nn.ModuleList([Block(D_v).to(torch.bfloat16) for _ in range(2)]).eval()
    x_dit = torch.randn(M_v, D_v, dtype=torch.bfloat16)
    x_u16 = x_dit.view(torch.uint16).numpy().reshape(M_v, D_v)
    with torch.no_grad():
        h_ref = x_dit
        for blk in dit:
            q, k, v = blk.qkv(h_ref).chunk(3, dim=-1)
            h_ref = h_ref + blk.proj(torch.nn.functional.silu(q) * v + 0.1 * k)
            h_ref = h_ref + blk.fc2(torch.nn.functional.gelu(blk.fc1(h_ref)))
    ref_f = h_ref.float().numpy()

    def run_dit_cloud(specs: list[str], gpu_mb: int) -> tuple[float, float, dict]:
        cl = NexusUniversalCloud(specs)
        tids = []
        for blk in dit:
            row = []
            for mod in (blk.qkv, blk.proj, blk.fc1, blk.fc2):
                wu = mod.weight.detach().contiguous().view(torch.uint16).numpy()
                row.append((cl.put_tensor_bf16_u16(wu), wu.shape[0], wu.shape[1]))
            tids.append(row)
        d_x = cl.gpu_create_bf16_buf(M_v * D_v, x_u16)
        d_qkv = cl.gpu_create_bf16_buf(M_v * D_v * 3)
        d_attn = cl.gpu_create_bf16_buf(M_v * D_v)
        d_tmp = cl.gpu_create_bf16_buf(M_v * D_v)
        d_fc = cl.gpu_create_bf16_buf(M_v * D_v * 4)

        def step():
            cl.gpu_write_bf16_buf(d_x, x_u16)
            for (t_qkv, n0, k0), (t_pr, n1, k1), (t_f1, n2, k2), (t_f2, n3, k3) in tids:
                cl.cloud_linear_dev_bf16(t_qkv, d_x, d_qkv, M_v, n0, k0)
                cl.gpu_silu_mul_add_k_bf16_dev(d_qkv, d_attn, M_v, D_v, 0.1)
                cl.cloud_linear_dev_bf16(t_pr, d_attn, d_x, M_v, n1, k1, add_to_y=True)
                cl.cloud_linear_dev_bf16(t_f1, d_x, d_fc, M_v, n2, k2, act_mode=1)
                cl.cloud_linear_dev_bf16(t_f2, d_fc, d_x, M_v, n3, k3, add_to_y=True)
            out_u16 = cl.gpu_read_bf16_buf(d_x, M_v * D_v)
            return out_u16

        out_u16 = step()
        out_f = (out_u16.astype(np.uint32) << 16).view(np.float32).reshape(M_v, D_v)
        cos = float(np.dot(ref_f.ravel(), out_f.ravel()) / (np.linalg.norm(ref_f) * np.linalg.norm(out_f) + 1e-12))
        ms = _median_ms(step, warmup=2, iters=5)
        st_d = cl.omni_stats()
        for b in (d_x, d_qkv, d_attn, d_tmp, d_fc):
            cl.gpu_destroy_bf16_buf(b)
        cl.close()
        return ms, cos, st_d

    # Wait: use exact dimensions matching Video-DiT (1024x1024->8L=116 GFLOPs) for apples-to-apples!
    ms_gpu, cos_gpu, st_gpu = run_dit_cloud(["gpu://opencl:0"], 200)
    gfl_dit = 2.0 * len(dit) * M_v * (D_v * 3 * D_v + D_v * D_v + D_v * 4 * D_v + 4 * D_v * D_v) / 1e9
    print(f"  DiT-2B (M={M_v}, D={D_v}, {gfl_dit:.1f} GFLOPs) GPU-Res: {ms_gpu:6.2f}ms ({gfl_dit/(ms_gpu/1000)/1000:.2f} TF/s, cos={cos_gpu:.6f})", flush=True)
    out["dit_gpu_res"] = {"ms": round(ms_gpu, 2), "gflops": round(gfl_dit, 1), "tflops": round(gfl_dit / (ms_gpu / 1000) / 1000, 3), "cos": round(cos_gpu, 7)}

    ms_cas, cos_cas, st_cas = run_dit_cloud([
        "gpu://opencl:0?vram_mb=48",
        "cpu://avx2:2?ram_mb=96",
        r"disk://./cache/omni_tmp",
    ], 48)
    print(f"  DiT-2B 3-Tier (GPU=48MB + CPU=96MB/2t + SSD): {ms_cas:6.2f}ms ({gfl_dit/(ms_cas/1000)/1000:.2f} TF/s, cos={cos_cas:.6f}, tensors={st_cas['tensors']}, pf={st_cas['calls']['ssd_prefetch_hits']})", flush=True)
    out["dit_3tier_res"] = {"ms": round(ms_cas, 2), "tflops": round(gfl_dit / (ms_cas / 1000) / 1000, 3), "cos": round(cos_cas, 7), "tensors": st_cas["tensors"], "pf_hits": st_cas["calls"]["ssd_prefetch_hits"]}

    ms_ssd, cos_ssd, st_ssd = run_dit_cloud([
        "gpu://opencl:0?vram_mb=24",
        "cpu://avx2:2?ram_mb=24",
        r"disk://./cache/omni_tmp",
    ], 24)
    print(f"  DiT-2B SSD-Spill (GPU=24MB + CPU=24MB/2t + SSD): {ms_ssd:6.2f}ms ({gfl_dit/(ms_ssd/1000)/1000:.2f} TF/s, cos={cos_ssd:.6f}, tensors={st_ssd['tensors']}, pf={st_ssd['calls']['ssd_prefetch_hits']})", flush=True)
    out["dit_ssd_spill"] = {"ms": round(ms_ssd, 2), "tflops": round(gfl_dit / (ms_ssd / 1000) / 1000, 3), "cos": round(cos_ssd, 7), "tensors": st_ssd["tensors"], "pf_hits": st_ssd["calls"]["ssd_prefetch_hits"]}
    return out


def bench_qwen() -> dict:
    from transformers import AutoTokenizer
    from koliti_nexus.bench.run_v6_omega_bench import MAX_NEW, MODEL_DIR, PROMPTS
    from koliti_nexus.core.nexus_hypercube import NexusHypercubeEngine

    REFS_JSON = r".\bench\qwen25_refs_64.json"
    print("\n" + "=" * 78, flush=True)
    print("  [LAB: QWEN2.5-1.5B] Exact BF16-X12 (2.33 GB) & Turbo RawBF16 (2.98 GB)", flush=True)
    print("=" * 78, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    with open(REFS_JSON, "r", encoding="utf-8") as f:
        pt_raw = json.load(f)
    pt_refs = pt_raw.get("refs", pt_raw)
    encoded = {k: tok.encode(v, add_special_tokens=False) for k, v in PROMPTS.items()}
    pids_prof = tok.encode("Explain GPU coalescing, LDS bank conflicts, and register blocking on Polaris GCN4 in detail.")
    ids_pre = (pids_prof * 12)[:256]

    out: dict = {}
    modes = (("bf16_x12", 0), ("zexp12", 2), ("turbo_bf16", 1))
    if os.environ.get("NEXUS_LAB_SKIP_ZEXP12", "") == "1":
        modes = (("bf16_x12", 0), ("turbo_bf16", 1))
    for label, turbo in modes:
        eng = NexusHypercubeEngine(MODEL_DIR, mode="full_gpu", max_seq_len=512, enable_x4_draft=True, turbo_bf16_body=turbo)
        lib, h = eng.ocl_lib, eng.ocl_h
        preds = np.empty(512, dtype=np.int32)
        st = eng.get_stats()
        print(f"\n  [{label}] {st['gpu_device']} | VRAM_Exact={st['gpu_exact_mb']:.1f}MB | VRAM_Draft={st['gpu_draft_mb']:.1f}MB", flush=True)
        prof: dict = {}
        for pos in (64, 256):
            pre = np.array(ids_pre[:pos], dtype=np.int32)
            lib.nexus_ocl_qwen2_forward_exact(h, pre.ctypes.data, pos, 0, 1, preds.ctypes.data, None)
            row_d = {}
            row_s = []
            for M in (1, 2, 4, 6, 8, 12, 16):
                bat = np.array(ids_pre[:M], dtype=np.int32)
                iters = 16 if M <= 4 else 8
                def run_k():
                    for _ in range(iters):
                        lib.nexus_ocl_qwen2_forward_exact(h, bat.ctypes.data, M, pos, 1, preds.ctypes.data, None)
                ms = _median_ms(run_k, warmup=1, iters=3) / iters
                row_d[str(M)] = round(ms, 3)
                row_s.append(f"M{M}={ms:5.2f}ms")
            prof[f"pos_{pos}"] = row_d
            print(f"    pos={pos:3d}: " + " | ".join(row_s), flush=True)

        # Quick full 5-prompt parity & tok/s check
        wl = {}
        tot_d_m1 = 0
        tot_d_pt = 0
        for key, pids in encoded.items():
            r_m1 = eng.generate_omega(pids, max_new_tokens=MAX_NEW, use_sam=False, use_x4_draft=False)
            r_sam = eng.generate_omega(pids, max_new_tokens=MAX_NEW, use_sam=True, use_x4_draft=False)
            r_x4 = eng.generate_omega(pids, max_new_tokens=MAX_NEW, use_sam=True, use_x4_draft=True)
            dm1 = sum(1 for a, b in zip(r_m1.generated_ids, r_sam.generated_ids) if a != b) + sum(1 for a, b in zip(r_m1.generated_ids, r_x4.generated_ids) if a != b)
            ref_entry = pt_refs.get(key, {})
            ref_ids = ref_entry.get("ref_gen", ref_entry.get("ids", []))[:MAX_NEW]
            assert len(ref_ids) == MAX_NEW, f"Missing PT ref for {key}: len={len(ref_ids)}"
            dpt = sum(1 for a, b in zip(r_m1.generated_ids, ref_ids) if a != b)
            tot_d_m1 += dm1
            tot_d_pt += dpt
            wl[key] = {
                "m1": round(r_m1.tok_per_sec, 2),
                "sam": round(r_sam.tok_per_sec, 2),
                "sam_x4": round(r_x4.tok_per_sec, 2),
                "tau_sam": round((len(r_sam.generated_ids) - 1) / max(1, r_sam.waves), 2),
                "tau_x4": round((len(r_x4.generated_ids) - 1) / max(1, r_x4.waves), 2),
                "diffs_m1": dm1,
                "diffs_pt": dpt,
            }
            print(f"    {key:18s} | M1={r_m1.tok_per_sec:5.2f} | SAM={r_sam.tok_per_sec:6.2f} (t={wl[key]['tau_sam']:4.2f}) | X4={r_x4.tok_per_sec:6.2f} (t={wl[key]['tau_x4']:4.2f}) | d={dm1}/{dpt}", flush=True)
        assert tot_d_m1 == 0 and tot_d_pt == 0, f"QWEN PARITY FAIL: m1={tot_d_m1} pt={tot_d_pt}"
        out[label] = {"vram_exact_mb": round(st["gpu_exact_mb"], 2), "forward_ms": prof, "workloads": wl, "diffs_m1": tot_d_m1, "diffs_pt": tot_d_pt}
        eng.close()
        del eng
        gc.collect()
    return out


def bench_ink() -> dict:
    from koliti_nexus.core.nexus_inkling2 import NexusInkling2Engine

    print("\n" + "=" * 78, flush=True)
    print("  [LAB: INKLING-2-MINI 26B] Fixed Tiny Budget: GPU=512 MB | CPU=1024 MB", flush=True)
    print("=" * 78, flush=True)

    eng = NexusInkling2Engine(
        gpu_budget_mb=512,
        cpu_budget_mb=1024,
        use_spec=True,
        draft_k=12,
        draft_top_k=4,
        draft_passes=1,
        draft_cache_mode=3,
    )
    print(f"  Init={eng.init_seconds}s | {eng.status_dict()['gpu_name']}", flush=True)

    def run_g(ids: list[int], max_tok: int, use_spec: bool) -> dict:
        t0 = time.perf_counter()
        toks = []
        dec_tps = 0.0
        ttft = 0.0
        for ev in eng.stream_generate(ids, max_new_tokens=max_tok, temperature=0.0, use_spec=use_spec):
            ttft = ev["ttft_s"]
            if ev["is_stop"]:
                break
            toks.append(ev["token_id"])
            dec_tps = ev["decode_tok_s"]
        pr = eng.native.get_prof()
        st = eng.native.get_stats()
        sil_ms = pr["dense_ms"] + pr["moe_ms"] + pr["other_ms"] + pr["head_ms"] + pr["draft_ms"]
        sil_tps = max(0, len(toks) - 1) / max(1e-6, sil_ms / 1000.0)
        return {
            "toks": toks, "n": len(toks), "wall_s": round(time.perf_counter() - t0, 2),
            "ttft_s": round(ttft, 2), "tok_s": round(dec_tps, 3), "sil_tok_s": round(sil_tps, 3),
            "prof": pr, "gpu_exp": st["gpu_cached_experts"], "cpu_exp": st["cpu_cached_experts"],
            "gpu_mb": st["gpu_used_mb"], "cpu_mb": st["cpu_used_mb"], "pf": st["prefetch_hits"],
            "acc": st["spec_accept_rate"], "tok_rd": st["spec_avg_tok_per_round"],
        }

    p_py, _ = eng.tokenizer.format_chat([{"role": "user", "content": "Напиши короткую функцию на Python для бинарного поиска (только код)."}], reasoning_effort="none")
    ids_py = eng.tokenizer.encode(p_py)
    p_ru, _ = eng.tokenizer.format_chat([{"role": "user", "content": "Объясни простыми словами в 2 предложениях, как работает кэш процессора."}], reasoning_effort="none")
    ids_ru = eng.tokenizer.encode(p_ru)

    r_m1 = run_g(ids_py, 14, False)
    print(f"  M1-14   | {r_m1['tok_s']:.2f} tok/s (sil={r_m1['sil_tok_s']:.2f}) | exp={r_m1['gpu_exp']}/{r_m1['cpu_exp']} | prof={r_m1['prof']}", flush=True)
    r_k12 = run_g(ids_py, 14, True)
    diffs = sum(1 for a, b in zip(r_m1["toks"], r_k12["toks"]) if a != b) + abs(len(r_m1["toks"]) - len(r_k12["toks"]))
    assert diffs == 0, f"INK PARITY FAIL: diffs={diffs}"
    print(f"  K12-14  | {r_k12['tok_s']:.2f} tok/s (sil={r_k12['sil_tok_s']:.2f}) | diffs=0/14 PASS | pf={r_k12['pf']} acc={100*r_k12['acc']:.1f}% | prof={r_k12['prof']}", flush=True)
    eng.draft_k = 16
    r_py = run_g(ids_py, 32, True)
    print(f"  PY-32   | {r_py['tok_s']:.2f} tok/s (sil={r_py['sil_tok_s']:.2f}) | pf={r_py['pf']} acc={100*r_py['acc']:.1f}% ({r_py['tok_rd']} tok/rd) | prof={r_py['prof']}", flush=True)
    r_ru = run_g(ids_ru, 24, True)
    print(f"  RU-24   | {r_ru['tok_s']:.2f} tok/s (sil={r_ru['sil_tok_s']:.2f}) | pf={r_ru['pf']} acc={100*r_ru['acc']:.1f}% ({r_ru['tok_rd']} tok/rd) | prof={r_ru['prof']}", flush=True)
    eng.native.close()

    def strip(d):
        return {k: v for k, v in d.items() if k != "toks"}
    return {"budget_mb": {"gpu": 512, "cpu": 1024}, "m1_14": strip(r_m1), "k12_14": strip(r_k12), "py_32": strip(r_py), "ru_24": strip(r_ru), "diffs": diffs}


def print_compare(cur: dict, base: dict) -> None:
    print("\n" + "=" * 78, flush=True)
    print("  DELTA vs BASELINE", flush=True)
    print("=" * 78, flush=True)
    if "omni" in cur and "omni" in base:
        print("  [OMNI dev_bf16 8192x4096]", flush=True)
        for m, v in cur["omni"]["dev_bf16_8192x4096"].items():
            b = base["omni"]["dev_bf16_8192x4096"].get(m)
            if b:
                print(f"    M={int(m):4d}: {b['ms']:6.3f} -> {v['ms']:6.3f} ms ({b['ms']/v['ms']:.2f}x) | {v['tflops']:.2f} TF/s | {v['gbs_bf16']:.1f} GB/s", flush=True)
        for k in ("dit_gpu_res", "dit_3tier_res"):
            if k in cur["omni"] and k in base["omni"]:
                bm, cm = base["omni"][k]["ms"], cur["omni"][k]["ms"]
                print(f"    {k:14s}: {bm:6.2f} -> {cm:6.2f} ms ({bm/cm:.2f}x)", flush=True)
    if "qwen" in cur and "qwen" in base:
        for lbl in ("bf16_x12", "zexp12", "turbo_bf16"):
            if lbl not in cur["qwen"] or lbl not in base["qwen"]:
                continue
            print(f"  [QWEN {lbl}]", flush=True)
            for wk, v in cur["qwen"][lbl]["workloads"].items():
                bv = base["qwen"][lbl]["workloads"].get(wk)
                if bv:
                    print(f"    {wk:18s}: M1 {bv['m1']:.2f}->{v['m1']:.2f} ({v['m1']/bv['m1']:.2f}x) | SAM {bv['sam']:.2f}->{v['sam']:.2f} ({v['sam']/bv['sam']:.2f}x) | X4 {bv['sam_x4']:.2f}->{v['sam_x4']:.2f} ({v['sam_x4']/bv['sam_x4']:.2f}x)", flush=True)
    if "ink" in cur and "ink" in base:
        print("  [INKLING GPU=512MB CPU=1024MB]", flush=True)
        for k in ("m1_14", "k12_14", "py_32", "ru_24"):
            bv, cv = base["ink"][k]["tok_s"], cur["ink"][k]["tok_s"]
            print(f"    {k:8s}: {bv:.2f} -> {cv:.2f} tok/s ({cv/max(1e-6,bv):.2f}x) | sil {base['ink'][k]['sil_tok_s']:.2f}->{cur['ink'][k]['sil_tok_s']:.2f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--part", default="all", choices=("omni", "qwen", "ink", "all"))
    ap.add_argument("--compare", default="")
    args = ap.parse_args()

    LAB_DIR.mkdir(parents=True, exist_ok=True)
    res: dict = {"tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.part in ("omni", "all"):
        res["omni"] = bench_omni()
    if args.part in ("qwen", "all"):
        res["qwen"] = bench_qwen()
    if args.part in ("ink", "all"):
        res["ink"] = bench_ink()

    out_path = LAB_DIR / f"{args.tag}.json"
    if out_path.exists() and args.part != "all":
        old = json.loads(out_path.read_text(encoding="utf-8"))
        old.update(res)
        res = old
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[LAB] Saved -> {out_path}", flush=True)

    if args.compare:
        bp = LAB_DIR / f"{args.compare}.json"
        if bp.exists():
            print_compare(res, json.loads(bp.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
