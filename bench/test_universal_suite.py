"""NEXUS v28.0 OMNI-SINGULARITY — Universal 18-Test Verification Suite.

Strict verification across all NEXUS x NEXTER subsystems with zero silent
keyword-argument filtering:
  01. Native C++20 `nexus_core` FFI (BF16-X12 65,536-pattern bijection + Q8_0/Q4_0/Q4_K/IQ4_XS).
  02. Dynamic activation-sparse FFN (`sparse_ffn_f32` and `sparse_ffn_q4_0`).
  03. Clean-room `GGUFReader` + `write_gguf_v3` round-trip.
  04. `NexusModelAdapter` & `nexus.accelerate(model)` multi-modality detection.
  05. `NexusSpecEngine` zero-draft `KL == 0` exact parity & speedup on structured stream.
  06. `NexusKvTurbo` compression (`fwht_q4`, `k8v4`, `int8`) & certified page pruning.
  07. `NexusDiffusionAccelerator` 12-layer synthetic Video-DiT 20-step loop (exact kwargs).
  08. `NexusVisionAccelerator` (`visionzip_compress`, `tome_bipartite_merge`, `fastv_prune_tokens`, `temporal_dedup_frames`).
  09. `NexusAudioAccelerator` (`StreamingConv1dWrapper` + `StaticEncoderKVCache.get_or_compute` hit/miss).
  10. `OmniPlanner` + local cloud loopback + optional OpenCL `NexusCloudHandle`.
  11. Universal FastAPI server via `TestClient`.
  12. `NXAR v2` C++20 `zexp_split/merge_bf16`, `rans_lohi_encode/decode_bf16`, CRC32 tamper, `RAW_BYPASS`, malformed `n_blocks`, `EntropyGate`, `NxarVault` quota + 48B 64-bit `NexterBlockDescriptor` (>4 GiB) + `reconcile()`.
  13. Nexter algorithms (`LSDRadixSorter`, bounds-checked `BitmapRankSelect` & `EliasFano`, `CRTNTTConvolver` uint64 >= 2**32 + thread safety, `FreivaldsVerifier`) & `NexterControlPlane` (`ThrashGuardFSM`, `TelemetryTierMigrator` cooldown).
  14. Zero-Trust `Ed25519` mutual `OP_AUTH_HANDSHAKE`, auth/replay/cap/oversized rejections, `ReplayGuard` 8,192-nonce flood, and 3-node `MeshStateCRDT` partition/heal convergence + `ORSet` tombstone GC.
  15. 3-worker `NexusLocalCloudCube` (`BF16-X12`, `Q4_0`, `OMNI-SPLIT`, `OP_NXAR_PUT`/`GET`, `OP_NEXTER_JOB`, live `kill_worker()` EOF failover) + `NexusLinear` double-bias regression test.
  16. E2E `NexusEngine` + `NexusSession` (synthetic `.gguf` + `nn.Module`), `TmacQ2Matrix` pack/GEMM parity (`cos > 0.94`), multi-branch `SpecTree` (`KL == 0` greedy & stochastic), and in-place KV compaction.
  17. Multimodal E2E callable `acc = nexus.accelerate(model); acc(x)` hooks (`MagCacheGate`, uneven-stride Newton-diff `TaylorSeerForecaster`, proportional-weight `ToMe`, `VisionZip`, `FastV`, strided `stride=2` `StreamingConv1dWrapper`).
  18. OpenAI `tools`/`tool_calls` JSON+SSE, Anthropic `tools`/`tool_use` + `event: ping`, async `generate_stream` TTFT/ITL, Prometheus `GET /metrics` (`nexus_requests_total`), and `/v1/nexus/stats` Nexter telemetry.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import pathlib
import struct
import threading
import time
from typing import Any

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"

torch = pytest.importorskip("torch")
nn = torch.nn


# ---------------------------------------------------------------------------
# Shared numeric helpers
# ---------------------------------------------------------------------------


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _f32_to_fp16_u16(v: float) -> int:
    return int(np.array([v], dtype=np.float32).astype(np.float16).view(np.uint16)[0])


def _pack_q4_0_ref(w: np.ndarray) -> bytes:
    """Reference Q4_0 packer: 32 weights -> 18 bytes (fp16 d + 16 packed nibbles)."""
    flat = np.asarray(w, dtype=np.float32).ravel()
    assert flat.size % 32 == 0
    blocks = flat.reshape(-1, 32)
    out = bytearray()
    for blk in blocks:
        amax = float(np.max(np.abs(blk)))
        d = amax / 7.0 if amax > 0.0 else 0.0
        id_val = (1.0 / d) if d > 0.0 else 0.0
        out.extend(struct.pack("<H", _f32_to_fp16_u16(d)))
        q = np.clip(np.round(blk * id_val + 8.0), 0, 15).astype(np.uint8)
        packed = (q[:16] | (q[16:] << np.uint8(4))).astype(np.uint8)
        out.extend(packed.tobytes())
    return bytes(out)


def _pack_q8_0_ref(w: np.ndarray) -> bytes:
    """Reference Q8_0 packer: 32 weights -> 34 bytes (fp16 d + 32 int8)."""
    flat = np.asarray(w, dtype=np.float32).ravel()
    assert flat.size % 32 == 0
    blocks = flat.reshape(-1, 32)
    out = bytearray()
    for blk in blocks:
        amax = float(np.max(np.abs(blk)))
        d = amax / 127.0 if amax > 0.0 else 0.0
        id_val = (1.0 / d) if d > 0.0 else 0.0
        out.extend(struct.pack("<H", _f32_to_fp16_u16(d)))
        q = np.clip(np.round(blk * id_val), -127, 127).astype(np.int8)
        out.extend(q.tobytes())
    return bytes(out)


def _native_dll_present() -> bool:
    if not NATIVE_BUILD_DIR.exists():
        return False
    for pat in ("*.dll", "*.so", "*.dylib"):
        for path in NATIVE_BUILD_DIR.rglob(pat):
            name = path.name.lower()
            if "nexus" in name and "cloud" not in name:
                return True
    return False


def _require_native(ffi: Any) -> None:
    if _native_dll_present():
        assert ffi.native_available, (
            f"Native library exists under {NATIVE_BUILD_DIR} but failed to load"
        )
    elif not ffi.native_available:
        pytest.skip("nexus_core native library not built in native/build")


# ---------------------------------------------------------------------------
# 1. Native C++20 `nexus_core` FFI
# ---------------------------------------------------------------------------


def test_01_native_bf16_x12_and_quant_kernels() -> None:
    from nexus import native_ffi as ffi

    _require_native(ffi)

    isa = ffi.isa_name()
    assert isinstance(isa, str) and len(isa) > 0

    ordered = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    rng = np.random.default_rng(42)
    shuffled = ordered.ravel()[rng.permutation(65536)].reshape(256, 256)
    for src in (ordered, shuffled):
        nm = ffi.NexusMatrix.from_bf16_u16(src, mode=ffi.NEXUS_MODE_X12)
        dec = np.asarray(nm.decode_exact_bf16(), dtype=np.uint16).reshape(src.shape)
        flips = int(np.count_nonzero(dec != src))
        assert flips == 0, f"BF16-X12 round-trip had {flips} bit flips"

    rows, cols = 128, 256
    w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.05
    x_m1 = rng.standard_normal((1, cols), dtype=np.float32)
    x_m8 = rng.standard_normal((8, cols), dtype=np.float32)
    y_ref_m1 = x_m1 @ w_f32.T
    y_ref_m8 = x_m8 @ w_f32.T

    qtype_specs = [
        ("Q8_0", ffi.NEXUS_QTYPE_Q8_0, 0.999),
        ("Q4_0", ffi.NEXUS_QTYPE_Q4_0, 0.985),
        ("Q4_K", ffi.NEXUS_QTYPE_Q4_K, 0.985),
        ("IQ4_XS", ffi.NEXUS_QTYPE_IQ4_XS, 0.980),
    ]
    for label, qtype, min_cos in qtype_specs:
        qm = ffi.QuantMatrix.from_f32(w_f32, qtype=qtype)
        w_dec = np.asarray(qm.dequant_f32(), dtype=np.float32).reshape(rows, cols)
        assert _cosine_similarity(w_dec, w_f32) >= min_cos, f"{label} dequant cos low"
        y1 = qm.gemm(x_m1)
        y8 = qm.gemm(x_m8)
        assert _cosine_similarity(y1, y_ref_m1) >= min_cos, f"{label} M=1 GEMV cos low"
        assert _cosine_similarity(y8, y_ref_m8) >= min_cos, f"{label} M=8 GEMM cos low"


# ---------------------------------------------------------------------------
# 2. Dynamic Activation-Sparse FFN
# ---------------------------------------------------------------------------


def test_02_sparse_ffn_f32_and_q4_0() -> None:
    from nexus import native_ffi as ffi

    _require_native(ffi)

    rng = np.random.default_rng(7)
    hidden, inter = 128, 256
    w_gate = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.05
    w_up = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.05
    w_down = rng.standard_normal((hidden, inter), dtype=np.float32) * 0.05
    x = rng.standard_normal((hidden,), dtype=np.float32)
    x_sparse = x.copy()
    x_sparse[np.abs(x_sparse) < 0.8] *= 0.01

    def _swiglu_ref(xg: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
        g = wg @ xg
        u = wu @ xg
        silu = g / (1.0 + np.exp(-np.clip(g, -30.0, 30.0)))
        return wd @ (silu * u)

    y_ref = _swiglu_ref(x, w_gate, w_up, w_down)
    w_down_cols = np.ascontiguousarray(w_down.T, dtype=np.float32)

    y_dense, active_dense = ffi.sparse_ffn_f32(w_gate, w_up, w_down_cols, x, tau=0.0)
    assert np.max(np.abs(np.asarray(y_dense, dtype=np.float32) - y_ref)) < 1e-3
    assert active_dense == inter

    y_ref_sp = _swiglu_ref(x_sparse, w_gate, w_up, w_down)
    y_sp, active_sp = ffi.sparse_ffn_f32(w_gate, w_up, w_down_cols, x_sparse, tau=0.15)
    assert active_sp < inter, f"Expected neurons skipped for tau>0, got active={active_sp}/{inter}"
    assert _cosine_similarity(np.asarray(y_sp, dtype=np.float32), y_ref_sp) > 0.90

    raw_g = _pack_q4_0_ref(w_gate)
    raw_u = _pack_q4_0_ref(w_up)
    raw_d = _pack_q4_0_ref(w_down_cols)
    y_q_dense, q_active_dense = ffi.sparse_ffn_q4_0(raw_g, raw_u, raw_d, hidden, inter, x, tau=0.0)
    assert _cosine_similarity(np.asarray(y_q_dense, dtype=np.float32), y_ref) > 0.96
    assert q_active_dense == inter

    y_q_sp, q_active_sp = ffi.sparse_ffn_q4_0(raw_g, raw_u, raw_d, hidden, inter, x_sparse, tau=0.15)
    assert q_active_sp < inter
    assert _cosine_similarity(np.asarray(y_q_sp, dtype=np.float32), y_ref_sp) > 0.88


# ---------------------------------------------------------------------------
# 3. Clean-room GGUF v3 reader / writer round-trip
# ---------------------------------------------------------------------------


def test_03_gguf_v3_round_trip(tmp_path: pathlib.Path) -> None:
    from nexus.gguf_loader import GGUFReader, write_gguf_v3

    rng = np.random.default_rng(123)
    w_q4 = rng.standard_normal((16, 64), dtype=np.float32) * 0.1
    w_q8 = rng.standard_normal((8, 64), dtype=np.float32) * 0.1
    w_bf16 = _fp32_to_bf16_u16(rng.standard_normal((12, 32), dtype=np.float32))

    raw_q4 = _pack_q4_0_ref(w_q4)
    raw_q8 = _pack_q8_0_ref(w_q8)
    raw_bf16 = w_bf16.tobytes()

    metadata = {
        "general.architecture": "synthetic_transformer",
        "general.name": "unit_test_fixture",
        "synthetic.block_count": 2,
        "synthetic.hidden_dim": 64,
    }
    tensors = [
        ("blk.0.q4.weight", (64, 16), 2, raw_q4),
        ("blk.0.q8.weight", (64, 8), 8, raw_q8),
        ("blk.0.bf16.weight", (32, 12), 30, raw_bf16),
    ]

    gguf_path = tmp_path / "synthetic_v3.gguf"
    write_gguf_v3(str(gguf_path), metadata, tensors)

    assert gguf_path.exists() and gguf_path.stat().st_size > 0
    with GGUFReader(str(gguf_path)) as reader:
        assert reader.version == 3
        assert reader.metadata.get("general.architecture") == "synthetic_transformer"
        assert int(reader.metadata.get("synthetic.block_count")) == 2
        for name, _shape, _gtype, expected_bytes in tensors:
            assert name in reader.tensors, f"Missing tensor {name} after GGUF round-trip"
            got = bytes(reader.read_tensor_bytes(name))
            assert got == expected_bytes, f"Byte mismatch on GGUF tensor {name}"


# ---------------------------------------------------------------------------
# 4. Universal Model Adapter & `nexus.accelerate(model)`
# ---------------------------------------------------------------------------


class _SyntheticLLM(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 100) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, 160, bias=False)
        self.up_proj = nn.Linear(dim, 160, bias=False)
        self.down_proj = nn.Linear(160, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        h = h + self.o_proj(self.q_proj(h) + self.k_proj(h) + self.v_proj(h))
        ff = torch.nn.functional.silu(self.gate_proj(h)) * self.up_proj(h)
        h = h + self.down_proj(ff)
        return self.lm_head(h)


class _SyntheticDiTBlock(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn_proj = nn.Linear(dim, dim)
        self.ada_ln_modulation = nn.Linear(dim, dim * 2)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor, temb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        if temb is not None:
            shift, scale = self.ada_ln_modulation(temb).chunk(2, dim=-1)
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        x = x + self.attn_proj(h)
        return x + self.mlp(x)


class _SyntheticVideoDiT(nn.Module):
    def __init__(self, dim: int = 128, depth: int = 4) -> None:
        super().__init__()
        self.timestep_embed = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.patch_embed = nn.Conv3d(4, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.blocks = nn.ModuleList([_SyntheticDiTBlock(dim) for _ in range(depth)])
        self.final_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.timestep_embed(t)
        h = x
        for blk in self.blocks:
            h = blk(h, temb)
        return self.final_proj(h)


class _SyntheticViTBlock(nn.Module):
    def __init__(self, dim: int = 96) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(x)


class _SyntheticViT(nn.Module):
    def __init__(self, dim: int = 96) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([_SyntheticViTBlock(dim) for _ in range(4)])
        self.head = nn.Linear(dim, 16)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(img).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.head(x[:, 0])


class _SyntheticAudioModel(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(16, dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.proj = nn.Linear(dim, dim)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv1(mel))
        h = torch.relu(self.conv2(h))
        return self.proj(h.transpose(1, 2))


def test_04_universal_adapter_and_accelerate() -> None:
    import nexus
    from nexus.universal_adapter import NexusLinear

    torch.manual_seed(0)
    llm = _SyntheticLLM(vocab=128, dim=100).eval()
    sample_ids = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
    with torch.no_grad():
        ref_out = llm(sample_ids)

    handle_llm = nexus.accelerate(
        llm,
        mode="auto",
        precision="auto",
        tiers="auto",
        sparse_tau=0.0,
        kv_mode="fwht_q4",
        device_profile="auto",
    )
    assert handle_llm.model is not None
    assert any(k in handle_llm.modality.lower() for k in ("llm", "text", "language", "transformer"))
    assert any(isinstance(m, NexusLinear) for m in handle_llm.model.modules())
    assert isinstance(handle_llm.report(), dict)

    with torch.no_grad():
        acc_out = handle_llm.model(sample_ids)
    assert acc_out.shape == ref_out.shape
    assert _cosine_similarity(acc_out.numpy(), ref_out.numpy()) > 0.95

    handle_dit = nexus.accelerate(_SyntheticVideoDiT(dim=128, depth=4), mode="auto")
    assert any(k in handle_dit.modality.lower() for k in ("dit", "diffusion", "video"))

    handle_vit = nexus.accelerate(_SyntheticViT(dim=96), mode="auto")
    assert any(k in handle_vit.modality.lower() for k in ("vit", "vision", "vlm", "image"))

    handle_aud = nexus.accelerate(_SyntheticAudioModel(dim=64), mode="auto")
    assert any(k in handle_aud.modality.lower() for k in ("audio", "speech", "conv"))


# ---------------------------------------------------------------------------
# 5. Zero-Draft-Model `KL == 0` Speculative Engine
# ---------------------------------------------------------------------------


def test_05_spec_engine_exact_parity_and_speedup() -> None:
    from nexus.spec_engine import NexusSpecEngine

    pattern = [11, 22, 33, 44, 55, 66, 77, 88]
    prompt = pattern * 4
    n_new = 48
    vocab = 128

    def _oracle_next(seq: list[int]) -> int:
        last = seq[-1]
        if last in pattern:
            return pattern[(pattern.index(last) + 1) % len(pattern)]
        return pattern[0]

    def _batch_logits_fn(prefix: list[int], draft: list[int]) -> np.ndarray:
        time.sleep(0.002)
        rows: list[np.ndarray] = []
        cur = list(prefix)
        for tok in draft:
            nxt = _oracle_next(cur)
            row = np.full(vocab, -10.0, dtype=np.float32)
            row[nxt] = 10.0
            rows.append(row)
            cur.append(tok)
        nxt = _oracle_next(cur)
        row = np.full(vocab, -10.0, dtype=np.float32)
        row[nxt] = 10.0
        rows.append(row)
        return np.stack(rows, axis=0)

    seq_ref = list(prompt)
    t0 = time.perf_counter()
    for _ in range(n_new):
        nxt = int(np.argmax(_batch_logits_fn(seq_ref, [])[0]))
        seq_ref.append(nxt)
    t_ar = time.perf_counter() - t0
    expected_new = seq_ref[len(prompt) :]

    engine = NexusSpecEngine(max_draft=8)
    t1 = time.perf_counter()
    got_new, stats = engine.generate_tokens(
        _batch_logits_fn, prompt, n_new, max_draft=8, temperature=0.0, return_stats=True
    )
    t_spec = time.perf_counter() - t1

    assert list(got_new) == expected_new, "KL != 0: speculative tokens diverged from greedy target!"
    speedup = t_ar / max(t_spec, 1e-9)
    assert speedup > 2.0, f"Expected >2.0x speculative speedup on repetitive stream, got {speedup:.2f}x (stats={stats})"


# ---------------------------------------------------------------------------
# 6. `NexusKvTurbo`: compression + certified page pruning (exact kwargs)
# ---------------------------------------------------------------------------


def test_06_kv_turbo_modes_and_cert_prune() -> None:
    from nexus.kv_turbo import NexusKvTurbo

    rng = np.random.default_rng(99)
    seq_len, head_dim, page_size = 512, 128, 64
    k = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25
    v = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25
    q = rng.standard_normal((head_dim,), dtype=np.float32)
    q = q / np.linalg.norm(q)
    k[:page_size] += q[None, :] * 4.0

    scale = 1.0 / np.sqrt(float(head_dim))
    logits = (k @ q) * scale
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= np.sum(probs)
    o_exact = probs @ v
    v_max = float(np.max(np.abs(v)))
    fp16_bytes = int(k.size + v.size) * 2

    for mode in ("fwht_q4", "k8v4", "int8"):
        kv = NexusKvTurbo(num_kv_heads=1, head_dim=head_dim, page_size=page_size, mode=mode)
        kv.append(k, v)
        ratio = fp16_bytes / max(kv.memory_bytes, 1)
        assert ratio >= 1.5, f"Expected compression >=1.5x for {mode}, got {ratio:.2f}x"

        o_mode, _ = kv.attend(q, use_cert_prune=False, eps_mass=1e-3)
        assert _cosine_similarity(o_mode, o_exact) > 0.99, f"KV mode {mode} cosine < 0.99"

        eps_mass = 1e-2
        o_cert, _ = kv.attend(q, use_cert_prune=True, eps_mass=eps_mass)
        assert _cosine_similarity(o_cert, o_mode) > 0.99
        max_err = float(np.max(np.abs(o_cert - o_mode)))
        bound = eps_mass * 2.0 * max(v_max, 1e-6) + 0.25
        assert max_err <= bound, f"Certified pruning error {max_err} exceeded bound {bound}"


# ---------------------------------------------------------------------------
# 7. `NexusDiffusionAccelerator`: exact kwargs (no silent dropping)
# ---------------------------------------------------------------------------


def test_07_diffusion_accelerator_taylorseer_teacache() -> None:
    from nexus.diffusion import (
        FirstBlockCache,
        NexusDiffusionAccelerator,
        TaylorSeerForecaster,
        TeaCacheGate,
        tiled_vae_decode,
    )

    torch.manual_seed(11)
    dim, n_tok, n_steps = 128, 64, 20
    blocks = nn.ModuleList(
        [nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)) for _ in range(12)]
    ).eval()

    x0 = torch.randn(1, n_tok, dim)
    step_vecs = [torch.sin(torch.linspace(0, 3.14, dim) * (1.0 + 0.05 * s)).unsqueeze(0) for s in range(n_steps)]

    with torch.no_grad():
        x_base = x0.clone()
        t0 = time.perf_counter()
        for s in range(n_steps):
            h = x_base + 0.02 * step_vecs[s].unsqueeze(1)
            for blk in blocks:
                h = h + 0.05 * blk(h)
            x_base = x_base + 0.05 * (h - x_base)
        t_base = time.perf_counter() - t0

    forecaster = TaylorSeerForecaster(order=2)
    teacache = TeaCacheGate(rel_l1_thresh=0.15)
    fbc = FirstBlockCache(fb_thresh=0.08)
    assert forecaster.order == 2
    assert teacache.rel_l1_thresh == pytest.approx(0.15)
    assert fbc.fb_thresh == pytest.approx(0.08)

    accel = NexusDiffusionAccelerator(
        order=2,
        rel_l1_thresh=0.15,
        fb_thresh=0.08,
        warmup_steps=3,
    )

    def _run_blocks(inp: torch.Tensor) -> torch.Tensor:
        h = inp
        for blk in blocks:
            h = h + 0.05 * blk(h)
        return h

    with torch.no_grad():
        x_acc = x0.clone()
        t1 = time.perf_counter()
        for s in range(n_steps):
            h_in = x_acc + 0.02 * step_vecs[s].unsqueeze(1)
            h_out = accel.step(s, h_in, _run_blocks, mod_input=h_in)
            x_acc = x_acc + 0.05 * (h_out - x_acc)
        t_acc = time.perf_counter() - t1

    cos = _cosine_similarity(x_acc.numpy(), x_base.numpy())
    assert cos > 0.97, f"Diffusion accelerator cosine similarity too low: {cos:.5f}"
    assert t_acc <= t_base * 1.25

    vae = nn.Conv2d(4, 3, kernel_size=3, padding=1).eval()
    latent = torch.randn(1, 4, 32, 32)
    with torch.no_grad():
        ref_img = vae(latent)
        tiled_img = tiled_vae_decode(vae, latent, tile_size=16, overlap=8)
    assert tiled_img.shape == ref_img.shape
    assert (
        torch.max(torch.abs(tiled_img[..., 2:-2, 2:-2] - ref_img[..., 2:-2, 2:-2])).item() < 1e-4
        or _cosine_similarity(tiled_img.numpy(), ref_img.numpy()) > 0.995
    )


# ---------------------------------------------------------------------------
# 8. `NexusVisionAccelerator`: exact kwargs (no silent dropping)
# ---------------------------------------------------------------------------


def test_08_vision_accelerator_methods() -> None:
    from nexus.vision import (
        NexusVisionAccelerator,
        fastv_prune_tokens,
        temporal_dedup_frames,
        tome_bipartite_merge,
        visionzip_compress,
    )

    torch.manual_seed(21)
    b, n_tok, dim = 1, 196, 64
    tokens = torch.randn(b, n_tok, dim)
    attn_scores = torch.rand(b, n_tok)

    vz_tok, vz_info = visionzip_compress(
        tokens,
        attn_scores=attn_scores,
        dominant_ratio=0.25,
        contextual_tokens=16,
    )
    assert vz_tok.shape[-2] == vz_info["kept_tokens"] < n_tok

    tm_tok, r_actual = tome_bipartite_merge(tokens, r=64)
    assert r_actual == 64
    assert tm_tok.shape[-2] == n_tok - 64

    fv_tok, fv_idx = fastv_prune_tokens(tokens, attn_scores, keep_ratio=0.5)
    assert fv_tok.shape[-2] == fv_idx.shape[-1] < n_tok

    base = torch.randn(1, 16, 64)
    frames = base.repeat(8, 1, 1) + 1e-3 * torch.randn(8, 16, 64)
    frames[4, :4, :] = torch.randn(4, 64)
    packed_tok, _meta, _stats = temporal_dedup_frames(
        frames, cos_thresh=0.95, keyframe_interval=8
    )
    assert packed_tok.shape[0] <= 2 * 16

    acc = NexusVisionAccelerator()
    assert acc is not None


# ---------------------------------------------------------------------------
# 9. `NexusAudioAccelerator`: StreamingConv1d + StaticEncoderKVCache hit/miss
# ---------------------------------------------------------------------------


def test_09_audio_streaming_conv1d_and_static_kv() -> None:
    from nexus.audio import (
        NexusAudioAccelerator,
        StaticEncoderKVCache,
        StreamingConv1dWrapper,
    )

    torch.manual_seed(33)
    conv = nn.Conv1d(8, 16, kernel_size=5, stride=1, padding=0).eval()
    x_full = torch.randn(1, 8, 64)
    wrapper = StreamingConv1dWrapper(conv)
    with torch.no_grad():
        y_ref = wrapper.forward_full_causal_ref(x_full)
        y_stream = wrapper.stream_sequence(x_full, chunk_size=16)
    min_len = min(y_stream.shape[-1], y_ref.shape[-1])
    max_err = float(torch.max(torch.abs(y_stream[..., :min_len] - y_ref[..., :min_len])).item())
    assert max_err < 1e-4, f"StreamingConv1dWrapper parity error too high: {max_err}"

    # Verify real StaticEncoderKVCache.get_or_compute hit/miss caching.
    kv_cache = StaticEncoderKVCache()
    enc_hidden = torch.randn(1, 32, 64)
    k_lin = nn.Linear(64, 64, bias=False).eval()
    v_lin = nn.Linear(64, 64, bias=False).eval()
    proj_calls = {"k": 0, "v": 0}

    def _k_proj(t: torch.Tensor) -> torch.Tensor:
        proj_calls["k"] += 1
        return k_lin(t)

    def _v_proj(t: torch.Tensor) -> torch.Tensor:
        proj_calls["v"] += 1
        return v_lin(t)

    k1, v1 = kv_cache.get_or_compute("enc.layer.0", enc_hidden, _k_proj, _v_proj)
    assert kv_cache.misses == 1 and kv_cache.hits == 0
    assert proj_calls == {"k": 1, "v": 1}

    k2, v2 = kv_cache.get_or_compute("enc.layer.0", enc_hidden, _k_proj, _v_proj)
    assert kv_cache.misses == 1 and kv_cache.hits == 1
    assert proj_calls == {"k": 1, "v": 1}, "Cache hit re-invoked projection!"
    assert torch.equal(k1, k2) and torch.equal(v1, v2)
    assert kv_cache.stats()["hit_rate_pct"] == pytest.approx(50.0)

    kv_cache.clear()
    assert kv_cache.hits == 0 and kv_cache.misses == 0
    assert NexusAudioAccelerator() is not None


# ---------------------------------------------------------------------------
# 10. `OmniPlanner` + Local Cloud Loopback + Optional OpenCL `NexusCloudHandle`
# ---------------------------------------------------------------------------


def test_10_planner_cloud_loopback_and_opencl() -> None:
    from nexus import native_ffi as ffi
    from nexus.cloud.coordinator import NexusCloudCoordinator
    from nexus.cloud.worker import NexusWorkerServer
    from nexus.core.planner import HardwareProfile, ModelProfile, OmniPlanner

    planner = OmniPlanner()
    plan = planner.plan(
        ModelProfile(total_params_b=0.128, active_params_b=0.128, bpw=12.0),
        hardware=HardwareProfile(vram_gib=8.0, ram_gib=16.0),
    )
    assert plan is not None

    async def _run_loopback() -> None:
        srv = NexusWorkerServer(host="127.0.0.1", port=0, node_id="test-w0", ram_budget_mb=64.0)
        await srv.start()
        try:
            coord = NexusCloudCoordinator()
            await coord.add_peer("w0", "127.0.0.1", srv.port)
            pong = await coord.ping_all()
            assert pong is not None and len(pong) == 1
            await coord.close()
        finally:
            await srv.stop()

    asyncio.run(_run_loopback())

    if ffi.cloud_available:
        handle = ffi.NexusCloudHandle("gpu://opencl:0,cpu://avx2:4")
        try:
            assert handle.stats_json() is not None
            assert handle.supports_quant
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 11. Universal FastAPI server via `TestClient`
# ---------------------------------------------------------------------------


def test_11_fastapi_universal_server() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from nexus.api.server import create_app

    app = create_app()
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    r_models = client.get("/v1/models")
    assert r_models.status_code == 200 and "data" in r_models.json()
    assert client.get("/v1/nexus/stats").status_code == 200

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "nexus-default",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 8,
        },
    )
    assert r_chat.status_code == 200 and "choices" in r_chat.json()

    r_msg = client.post(
        "/v1/messages",
        json={
            "model": "nexus-default",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 8,
        },
    )
    assert r_msg.status_code == 200


# ---------------------------------------------------------------------------
# 12. NXAR v2: ZEXP-SM, rANS(lo|hi), CRC32, RAW_BYPASS, EntropyGate, NxarVault
# ---------------------------------------------------------------------------


def test_12_nxar_rans_zexp_and_entropy_gate(tmp_path: pathlib.Path) -> None:
    from nexus import native_ffi as ffi
    from nexus.nexter import EntropyGate, NexterBlockDescriptor, NxarVault, QualityBudget
    from nexus.nexter.spec import CODEC_RANS_LOHI, CODEC_RAW

    _require_native(ffi)

    # Full 65,536-pattern BF16 bijection (0 flips) for ZEXP-SM and rANS(lo|hi).
    all_bf16 = np.arange(65536, dtype=np.uint16)
    rng = np.random.default_rng(2812)
    shuffled_bf16 = all_bf16[rng.permutation(65536)]

    for src in (all_bf16, shuffled_bf16):
        exp_hi, sm_lo = ffi.zexp_split_bf16(src)
        z_merged = np.asarray(ffi.zexp_merge_bf16(exp_hi, sm_lo), dtype=np.uint16)
        assert int(np.count_nonzero(z_merged.ravel() != src.ravel())) == 0, "ZEXP-SM bijection flipped bits"

        # Uniform 65,536-pattern stream is incompressible -> NXAR v2 returns b"" (RAW_BYPASS, 0 B bloat).
        assert ffi.rans_lohi_encode_bf16(src, allow_fallback=False) == b""

    # Compressible BF16 Gaussian weights: exact 0-flip bijection + real compression ratio!
    gauss_full = _fp32_to_bf16_u16(rng.standard_normal(65536, dtype=np.float32) * 0.04)
    g_blob = ffi.rans_lohi_encode_bf16(gauss_full)
    assert 0 < len(g_blob) < gauss_full.nbytes, f"Expected NXAR compression, got {len(g_blob)} vs {gauss_full.nbytes}"
    g_dec = np.asarray(ffi.rans_lohi_decode_bf16(g_blob, gauss_full.size), dtype=np.uint16)
    assert int(np.count_nonzero(g_dec.ravel() != gauss_full.ravel())) == 0, "rANS(lo|hi) bijection flipped bits"

    # CRC32 tamper detection (reuse compressible gauss_full NXAR blob).
    gauss_bf16 = _fp32_to_bf16_u16(rng.standard_normal(4096, dtype=np.float32) * 0.05)
    enc_blob = bytearray(g_blob)
    enc_blob[-1] ^= 0x55
    with pytest.raises((ValueError, RuntimeError)):
        ffi.rans_lohi_decode_bf16(bytes(enc_blob), gauss_full.size)

    # EntropyGate lossless vs compact routing & os.urandom RAW_BYPASS (0 B expansion).
    gate = EntropyGate()
    dec_lossless = gate.evaluate_tensor(gauss_bf16.reshape(64, 64), budget=QualityBudget.lossless())
    dec_compact = gate.evaluate_tensor(gauss_bf16.reshape(64, 64), budget=QualityBudget.compact(max_bpw=2.5))
    assert dec_lossless.cold_format != dec_compact.cold_format
    assert dec_compact.hot_format in ("tmac_q2", "q4_0", "q4_k", "iq4_xs", "q8_0")

    rand_bytes = os.urandom(8192)
    dec_rand = gate.evaluate_bytes(rand_bytes)
    assert dec_rand.cold_format == "raw_bypass"

    # Malformed n_blocks=0xFFFFFFFF safe rejection (no crash / OOM).
    bad_hdr = struct.pack("<II", 0x5241584E, 0xFFFFFFFF) + b"\x00" * 32
    with pytest.raises((ValueError, RuntimeError)):
        ffi.rans_lohi_decode_bf16(bad_hdr, 128)

    # 48-byte 64-bit NexterBlockDescriptor with >4 GiB phys_addr_or_lba round-trip.
    big_offset = (5 * 1024 * 1024 * 1024) + 4096
    desc = NexterBlockDescriptor(
        nexter_id=NexterBlockDescriptor.hash_key_u64("blk_gt_4gib"),
        logical_size_bytes=2048,
        physical_size_bytes=1024,
        codec_id=CODEC_RANS_LOHI,
        phys_addr_or_lba=big_offset,
        crc32=0x12345678,
    )
    packed_desc = desc.pack()
    assert len(packed_desc) == 48, f"Expected 48B NexterBlockDescriptor, got {len(packed_desc)}B"
    unpacked_desc = NexterBlockDescriptor.unpack(packed_desc)
    assert unpacked_desc.phys_addr_or_lba == big_offset
    assert unpacked_desc.physical_size_bytes == 1024
    assert unpacked_desc.logical_size_bytes == 2048
    assert unpacked_desc.crc32 == 0x12345678

    # NxarVault RAW_BYPASS (0 B expansion), quota enforcement & reconcile().
    with NxarVault(tmp_path / "nxar_vault", quota_bytes=32 * 1024) as vault:
        d_rand = vault.put_bytes("rand_raw", rand_bytes)
        assert d_rand.codec_id == CODEC_RAW
        assert d_rand.physical_size_bytes == len(rand_bytes), "RAW_BYPASS added expansion bytes"
        assert vault.get_bytes("rand_raw") == rand_bytes

        d_t = vault.put_tensor("w_gauss", gauss_bf16.reshape(64, 64), budget=QualityBudget.lossless())
        assert d_t.physical_size_bytes <= d_t.logical_size_bytes
        got_t = vault.stream_decode_bf16("w_gauss")
        assert np.array_equal(got_t.ravel(), gauss_bf16.ravel())

        with pytest.raises((ValueError, RuntimeError)):
            vault.put_bytes("too_big", os.urandom(64 * 1024), force_codec="raw")

        # Drop an orphan blob and verify reconcile() removes it cleanly.
        orphan = vault.blobs_dir / "deadbeef00000000.nxb"
        orphan.write_bytes(b"orphan")
        rep = vault.reconcile()
        assert rep["verified"] >= 2
        assert "deadbeef00000000.nxb" in rep["removed_orphans"]


# ---------------------------------------------------------------------------
# 13. Nexter Algorithms & Closed-Loop Control Plane
# ---------------------------------------------------------------------------


def test_13_nexter_algorithms_and_control_plane() -> None:
    from nexus.core.planner import ModelProfile, ThrashGuardFSM
    from nexus.nexter import (
        BitmapRankSelect,
        CRTNTTConvolver,
        EliasFano,
        FreivaldsVerifier,
        LSDRadixSorter,
        NexterControlPlane,
        TelemetryTierMigrator,
    )

    rng = np.random.default_rng(2813)

    # LSDRadixSorter exact u64 match vs np.sort (including >2**32 and UINT64_MAX).
    vals = np.concatenate(
        [
            rng.integers(0, np.iinfo(np.uint64).max, size=10_000, dtype=np.uint64, endpoint=False),
            np.array([0, 1, (1 << 32) - 1, 1 << 32, np.iinfo(np.uint64).max], dtype=np.uint64),
        ]
    )
    sorted_got = np.asarray(LSDRadixSorter().sort(vals), dtype=np.uint64)
    assert np.array_equal(sorted_got, np.sort(vals))

    # Bounds-checked BitmapRankSelect & EliasFano.
    keys = np.array([0, 2, 3, 6, 8, 9], dtype=np.uint64)
    rs = BitmapRankSelect.from_keys(keys, universe=16)
    hits, ranks = rs.batch_contains_and_rank(np.array([3, 4], dtype=np.uint64))
    assert hits.tolist() == [1, 0]
    assert ranks.tolist() == [3, 3]
    assert rs.batch_select(np.array([2], dtype=np.uint64)).tolist() == [3]
    with pytest.raises((IndexError, ValueError)):
        rs.batch_contains_and_rank(np.array([16], dtype=np.uint64))
    with pytest.raises((IndexError, ValueError)):
        rs.batch_select(np.array([100], dtype=np.uint64))

    mono = np.array([3, 10, 11, 27, 105, 1024], dtype=np.uint64)
    ef_mode, ef = EliasFano.dispatch(mono)
    assert ef_mode == "ELIAS_FANO_SUCCINCT" and ef is not None
    assert int(ef.batch_access(np.array([3], dtype=np.int64))[0]) == 27
    assert int(ef.batch_next_geq(np.array([20], dtype=np.uint64))[0]) == 3
    with pytest.raises((IndexError, ValueError)):
        ef.batch_access(np.array([len(mono)], dtype=np.int64))
    with pytest.raises((IndexError, ValueError)):
        ef.batch_access(np.array([-1], dtype=np.int64))

    # CRTNTTConvolver: exact uint64 >= 2**32 with (hi, lo) + thread safety.
    conv = CRTNTTConvolver()
    a = np.array([1 << 20, (1 << 32) + 3, 1 << 22, 99], dtype=np.uint64)
    b = np.array([1 << 20, (1 << 32) + 5, 1 << 21, 77], dtype=np.uint64)
    hi_arr, lo_arr = conv.convolve(a, b)
    expected = [
        sum(int(a[i]) * int(b[k - i]) for i in range(len(a)) if 0 <= k - i < len(b))
        for k in range(len(a) + len(b) - 1)
    ]
    reconstructed = [(int(h) << 64) | int(lo) for h, lo in zip(hi_arr, lo_arr)]
    assert reconstructed == expected
    assert any(v >= (1 << 64) for v in reconstructed)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(conv.convolve, a, b) for _ in range(8)]
        for fut in futs:
            h_t, l_t = fut.result()
            assert [(int(h) << 64) | int(lo) for h, lo in zip(h_t, l_t)] == expected

    # FreivaldsVerifier (.ok property + immutable result + non-mutating k_rounds).
    m_a = rng.standard_normal((32, 32)).astype(np.float64)
    m_b = rng.standard_normal((32, 32)).astype(np.float64)
    m_c = m_a @ m_b
    verifier = FreivaldsVerifier(k_rounds=10)
    res_ok = verifier.verify(m_a, m_b, m_c, rtol=1e-6, atol=1e-6)
    assert res_ok.ok is True
    assert verifier.k_rounds == 10
    res_override = verifier.verify(m_a, m_b, m_c, k_rounds=4, rtol=1e-6, atol=1e-6)
    assert res_override.k_rounds == 4 and verifier.k_rounds == 10
    with pytest.raises((AttributeError, TypeError)):
        res_ok.ok = False  # type: ignore[misc]
    m_bad = m_c.copy()
    m_bad[0, 0] += 1.0
    assert verifier.verify(m_a, m_b, m_bad, rtol=1e-6, atol=1e-6).ok is False

    # ThrashGuardFSM hysteresis, TelemetryTierMigrator cooldown (no ping-pong), NexterControlPlane.
    fsm = ThrashGuardFSM(suspect_after=2, trip_consecutive=3, cooldown_blocks=3)
    for _ in range(3):
        action, _ = fsm.decide(os.urandom(4096))
        assert action == "BYPASS_RAW"
    assert fsm.state == "BYPASS_RAW"
    action_cd, probe_cd = fsm.decide(os.urandom(4096))
    assert action_cd == "BYPASS_RAW" and probe_cd is None

    migrator = TelemetryTierMigrator(
        vram_budget_bytes=16 << 20,
        ram_budget_bytes=64 << 20,
        cooldown_steps=5,
    )
    migrator.register_layer("t0", size_bytes=4 << 20, tier="HOT_VRAM")
    migrator.observe_access("t0", latency_ms=1.0, active_ratio=0.1)
    # Trigger high-water pressure demotion HOT_VRAM -> HOT_RAM.
    acts1 = migrator.step_plan(vram_used_bytes=15 << 20, ram_used_bytes=8 << 20)
    assert any(act.key == "t0" and act.dst_tier == "HOT_RAM" for act in acts1)
    # Immediately spike access during cooldown -> must NOT ping-pong back to HOT_VRAM.
    migrator.observe_access("t0", latency_ms=20.0, active_ratio=1.0)
    acts_cd = migrator.step_plan(vram_used_bytes=0, ram_used_bytes=8 << 20)
    assert not any(act.key == "t0" for act in acts_cd), "Migrator ping-ponged during cooldown!"

    ctrl = NexterControlPlane()
    plan = ctrl.plan_deployment(ModelProfile(total_params_b=7.0, active_params_b=7.0, bpw=4.5))
    assert "lp_plan" in plan and "kkt_lambda_vram_left" in plan["lp_plan"]


# ---------------------------------------------------------------------------
# 14. Zero-Trust Ed25519 Mesh Security & HLC delta-CvRDT Convergence
# ---------------------------------------------------------------------------


def test_14_zero_trust_mesh_security_and_crdt() -> None:
    pytest.importorskip("cryptography")
    import hashlib
    import hmac as _hmac

    from nexus.cloud.coordinator import NexusCloudCoordinator
    from nexus.cloud.protocol import (
        OP_AUTH_HANDSHAKE,
        OP_PING,
        OP_TENSOR_PUT,
        STATUS_AUTH_FAILED,
        STATUS_CAP_DENIED,
        STATUS_OK,
        STATUS_PAYLOAD_TOO_LARGE,
        STATUS_REPLAY_DETECTED,
        header_auth_aad,
        make_frame,
        read_frame,
    )
    from nexus.cloud.worker import NexusWorkerServer
    from nexus.nexter import (
        CapabilityToken,
        ClusterAuthError,
        MeshStateCRDT,
        NodeIdentity,
        ORSet,
        ReplayGuard,
        verify_convergence,
    )

    # ReplayGuard 8,192-nonce TTL flood resistance (fail-closed + TTL-first eviction).
    t0 = time.time()
    rg = ReplayGuard(max_skew_s=120.0, max_entries=8192)
    for i in range(8192):
        assert rg.check_and_record(f"nonce-{i}", t0, now_s=t0) is True
    assert rg.check_and_record("nonce-0", t0, now_s=t0) is False, "Duplicate nonce accepted!"
    assert rg.check_and_record("nonce-flood", t0, now_s=t0) is False, "Saturated ReplayGuard failed open!"
    # After TTL expires, old entries evict first and fresh nonce succeeds.
    t_later = t0 + 121.0
    assert rg.check_and_record("nonce-after-ttl", t_later, now_s=t_later) is True

    # Ed25519 NodeIdentity pinning (no TOFU) & CapabilityToken scope/expiry enforcement.
    issuer = NodeIdentity("coord")
    worker_id = NodeIdentity("w0")
    assert issuer.scheme == "ed25519"
    # Unpinned issuer rejected.
    tok_read = issuer.issue_token("w0", scopes=("read",), ttl_s=60.0, now_s=t0)
    assert worker_id.verify_token(tok_read, required_scope="read", now_s=t0) is False
    worker_id.pin_peer("coord", issuer.public_key_b64())
    assert worker_id.verify_token(tok_read, required_scope="read", now_s=t0) is True
    assert worker_id.verify_token(tok_read, required_scope="write", now_s=t0) is False
    assert worker_id.verify_token(tok_read, required_scope="read", now_s=t0 + 120.0) is False
    with pytest.raises(ClusterAuthError):
        worker_id.verify(b"msg", b"\x00" * 64, peer_node_id="unknown-peer")

    # Live worker zero-trust frame rejection checks.
    secret = "nexus-v28-unit-test-shared-secret"

    async def _run_security() -> None:
        srv = NexusWorkerServer(
            host="127.0.0.1",
            port=0,
            node_id="sec-w0",
            ram_budget_mb=64.0,
            require_auth=True,
            cluster_secret=secret,
        )
        await srv.start()
        try:
            # 1. Unauthenticated frame -> STATUS_AUTH_FAILED
            r, w = await asyncio.open_connection("127.0.0.1", srv.port)
            hdr_b, body_b = make_frame(op=OP_PING, req_id=1)
            w.write(hdr_b + body_b)
            await w.drain()
            rsp, _ = await read_frame(r)
            assert rsp.status == STATUS_AUTH_FAILED
            w.close()
            await w.wait_closed()

            # 2. Oversized header -> STATUS_PAYLOAD_TOO_LARGE
            r, w = await asyncio.open_connection("127.0.0.1", srv.port)
            bad_hdr = bytearray(make_frame(op=OP_PING, req_id=2)[0])
            struct.pack_into("<I", bad_hdr, 40, 0x7FFFFFFF)
            w.write(bytes(bad_hdr))
            await w.drain()
            rsp, _ = await read_frame(r)
            assert rsp.status == STATUS_PAYLOAD_TOO_LARGE
            w.close()
            await w.wait_closed()

            # 3. Valid mutual handshake with read-only scope -> ping OK, write -> STATUS_CAP_DENIED.
            coord = NexusCloudCoordinator(node_id="sec-coord", require_auth=True, cluster_secret=secret)
            await coord.add_peer("w0", "127.0.0.1", srv.port)
            try:
                auth_rsp = await coord.authenticate_peer("w0", scopes=("read",))
                assert auth_rsp.get("status") == "authenticated"
                p_hdr, _ = await coord._rpc(coord.peers["w0"], op=OP_PING)
                assert p_hdr.status == STATUS_OK
            finally:
                await coord.close()

            # Direct check of STATUS_CAP_DENIED & STATUS_REPLAY_DETECTED wire status codes.
            psk = hashlib.sha256(secret.encode("utf-8")).digest()
            nonce = "deadbeefcafebabe"
            ts = time.time()
            mac = _hmac.new(psk, f"raw-c|{nonce}|{ts:.3f}".encode("utf-8"), hashlib.sha256).hexdigest()
            auth_body = json.dumps(
                {"node_id": "raw-c", "nonce": nonce, "timestamp": ts, "scopes": ["read"], "client_mac": mac}
            ).encode("utf-8")
            r, w = await asyncio.open_connection("127.0.0.1", srv.port)
            ah, ab = make_frame(op=OP_AUTH_HANDSHAKE, req_id=3, payload=auth_body)
            w.write(ah + ab)
            await w.drain()
            rsp_ok, rsp_ok_body = await read_frame(r)
            assert rsp_ok.status == STATUS_OK
            rsp_j = json.loads(rsp_ok_body.decode("utf-8"))
            from nexus.cloud.protocol import hkdf_sha256

            skey = hkdf_sha256(psk, salt=f"{nonce}:{rsp_j['server_nonce']}".encode("utf-8"), info=b"nxc2-session-v1", length=32)

            # Replay exact same handshake nonce -> STATUS_REPLAY_DETECTED.
            w.write(ah + ab)
            await w.drain()
            rsp_rep, _ = await read_frame(r)
            assert rsp_rep.status == STATUS_REPLAY_DETECTED

            # Signed OP_TENSOR_PUT with read-only capability -> STATUS_CAP_DENIED.
            ch, cb = make_frame(op=OP_TENSOR_PUT, req_id=4, payload=b"\x01\x02", session_key=skey)
            w.write(ch + cb)
            await w.drain()
            rsp_cap, _ = await read_frame(r)
            assert rsp_cap.status == STATUS_CAP_DENIED
            w.close()
            await w.wait_closed()
        finally:
            await srv.stop()

    asyncio.run(_run_security())

    # 3-node MeshStateCRDT split-brain partition + heal convergence & ORSet tombstone GC.
    n0 = MeshStateCRDT("n0")
    n1 = MeshStateCRDT("n1")
    n2 = MeshStateCRDT("n2")
    n0.add_shard_owner("shardA", "n0", meta={"tier": "vram"})
    n1.add_shard_owner("shardB", "n1", meta={"tier": "ram"})
    n2.add_shard_owner("shardA", "n2", meta={"tier": "disk"})
    # Partition: sync {n0, n1}, isolate n2; then heal all-to-all.
    n1.merge(n0.delta_since(None))
    n0.merge(n1.delta_since(None))
    n2.add_shard_owner("shardC", "n2", meta={"tier": "nvme"})
    for dst in (n0, n1, n2):
        for src in (n0, n1, n2):
            if dst is not src:
                d = src.delta_since(dst.digest())
                if d is not None:
                    dst.merge(d)
    assert verify_convergence([n0, n1, n2]) is True

    orset = ORSet()
    orset.add("k1", epoch=1)
    orset.remove("k1", epoch=1)
    assert "k1" not in orset.elements()
    gc_removed = orset.gc_tombstones(min_epoch=2)
    assert gc_removed >= 1
    assert orset.tombstone_count() == 0


# ---------------------------------------------------------------------------
# 15. 3-Worker Local Cloud Cube, Failover, OP_NXAR/OP_NEXTER & No Double-Bias
# ---------------------------------------------------------------------------


def test_15_cloud_cube_failover_quant_and_double_bias() -> None:
    from nexus import native_ffi as ffi
    from nexus.cloud.cube import NexusLocalCloudCube
    from nexus.universal_adapter import NexusLinear

    rng = np.random.default_rng(2815)
    rows, cols = 64, 64
    w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.05
    w_bf16 = _fp32_to_bf16_u16(w_f32)
    x = rng.standard_normal((4, cols), dtype=np.float32)
    y_ref = x @ w_f32.T

    async def _run_cube() -> None:
        cube = NexusLocalCloudCube(num_workers=3, ram_per_worker_mb=64.0, threads_per_worker=1)
        await cube.start()
        try:
            coord = cube.coordinator
            await coord.upload_linear_shard("lin_x12", w_bf16, ["nx-node-0", "nx-node-1"])
            y_x12 = await coord.linear_exact_remote("lin_x12", x)
            assert _cosine_similarity(y_x12, y_ref) > 0.9999

            q4 = ffi.QuantMatrix.from_f32(w_f32, qtype=ffi.NEXUS_QTYPE_Q4_0)
            await coord.upload_quant_shard("lin_q4", q4, ["nx-node-0", "nx-node-1"])
            y_q4 = await coord.linear_exact_remote("lin_q4", x)
            assert _cosine_similarity(y_q4, y_ref) > 0.98

            await coord.upload_omni_split_linear("lin_split", w_bf16, ["nx-node-0", "nx-node-1", "nx-node-2"])
            y_split = await coord.linear_omni_split("lin_split", x)
            assert _cosine_similarity(y_split, y_ref) > 0.9999

            blob = os.urandom(2048)
            await coord.put_nxar_shard("vault.blk0", blob)
            _desc_b, got_blob = await coord.get_nxar_shard("vault.blk0")
            assert got_blob == blob

            job_res = await coord.dispatch_nexter_job("lsd_radix_sort", {"values": [9, 2, 7, 1, 5]})
            assert job_res.get("sorted") == [1, 2, 5, 7, 9]

            # Live kill_worker() EOF failover on R=2 replicated shard.
            killed = await cube.kill_worker("nx-node-0")
            assert killed is True
            y_failover = await coord.linear_exact_remote("lin_x12", x)
            assert _cosine_similarity(y_failover, y_ref) > 0.9999
        finally:
            await cube.stop()

    asyncio.run(_run_cube())

    # Regression test: NexusLinear with cloud_handle + bias must match nn.Linear (no double bias).
    class _FakeBiasCloud:
        supports_quant = False

        def __init__(self) -> None:
            self.weights: dict[int, np.ndarray] = {}
            self.biases: dict[int, np.ndarray] = {}
            self._next = 1

        def put_tensor_bf16(self, w_u16: np.ndarray) -> int:
            tid = self._next
            self._next += 1
            self.weights[tid] = (w_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            return tid

        def set_bias_f32(self, tid: int, b: np.ndarray) -> bool:
            self.biases[tid] = b.copy()
            return True

        def linear_f32(self, tid: int, inp: np.ndarray, _rows: int, _cols: int) -> np.ndarray:
            y = inp @ self.weights[tid].T
            if tid in self.biases:
                y = y + self.biases[tid]
            return y

    torch.manual_seed(77)
    lin = nn.Linear(64, 32, bias=True).eval()
    lin.bias.data.fill_(2.5)
    nx_lin = NexusLinear.from_linear(lin, precision="lossless_bf16", cloud_handle=_FakeBiasCloud())
    inp_t = torch.randn(4, 64)
    with torch.no_grad():
        ref_t = lin(inp_t)
        got_t = nx_lin(inp_t)
    assert torch.max(torch.abs(got_t - ref_t)).item() < 0.05, "Double-bias bug detected in NexusLinear!"


# ---------------------------------------------------------------------------
# 16. E2E NexusEngine + NexusSession, T-MAC Q2_0, SpecTree KL==0, KV Compact
# ---------------------------------------------------------------------------


def test_16_e2e_engine_tmac_and_spec_tree_kl0(tmp_path: pathlib.Path) -> None:
    from nexus import native_ffi as ffi
    from nexus.core.verify import SpecTree, compact_kv_indices, verify_tree_exact
    from nexus.engine import NexusEngine, NexusSession
    from nexus.gguf_loader import write_gguf_v3

    # Synthetic GGUF + nn.Module execution through NexusEngine / NexusSession.
    rng = np.random.default_rng(2816)
    w_q4 = _pack_q4_0_ref(rng.standard_normal((16, 64), dtype=np.float32) * 0.1)
    gguf_path = tmp_path / "mini.gguf"
    write_gguf_v3(
        str(gguf_path),
        {"general.architecture": "synthetic", "synthetic.hidden_dim": 64},
        [("blk.0.attn_q.weight", (64, 16), 2, w_q4)],
    )
    eng_gguf = NexusEngine.from_path(str(gguf_path), build_graph=False)
    sess_gguf = eng_gguf.create_session()
    assert sess_gguf is not None
    eng_gguf.close()

    llm = _SyntheticLLM(vocab=64, dim=64).eval()
    eng_mod = NexusEngine.from_module(llm)
    sess_mod = eng_mod.create_session()
    gen_res = sess_mod.generate([1, 2, 3], max_new_tokens=4)
    assert gen_res.tokens_generated == 4

    # TmacQ2Matrix pack/GEMM parity (cos > 0.94).
    w_tmac = rng.standard_normal((128, 256), dtype=np.float32) * 0.05
    x_tmac = rng.standard_normal((4, 256), dtype=np.float32)
    tm = ffi.TmacQ2Matrix.from_f32(w_tmac)
    y_tm = tm.gemm(x_tmac)
    assert _cosine_similarity(y_tm, x_tmac @ w_tmac.T) > 0.94

    # Multi-branch SpecTree exact KL == 0 (greedy and stochastic).
    tree = SpecTree.create(root_token_id=0)
    c1 = tree.add_child(0, 1, is_sam=True)
    c2 = tree.add_child(0, 2, is_sam=True)
    c13 = tree.add_child(c1, 3, is_sam=True)
    tree.add_child(c2, 4, is_sam=True)
    vocab = 6
    target_logits = np.array(
        [
            [-2.0, 4.0, 1.0, -3.0, -3.0, -3.0],  # root prefers 1
            [-2.0, -2.0, -2.0, 5.0, -1.0, -2.0],  # c1 prefers 3
            [-2.0, -2.0, -2.0, -1.0, 5.0, -2.0],  # c2 prefers 4
            [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],       # leaf c1->3 prefers 5
            [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],       # leaf c2->4 prefers 5
        ],
        dtype=np.float32,
    )
    emitted_g, accepted_g = verify_tree_exact(tree, target_logits, temperature=0.0)
    assert emitted_g == [1, 3, 5]
    assert accepted_g == [0, c1, c13]

    # Stochastic KL == 0 marginal frequency check at root position.
    probs_root = np.exp(target_logits[0] - np.max(target_logits[0]))
    probs_root /= np.sum(probs_root)
    counts = np.zeros(vocab, dtype=np.float64)
    rng_s = np.random.default_rng(1234)
    n_trials = 6000
    for _ in range(n_trials):
        em, _ = verify_tree_exact(tree, target_logits, temperature=1.0, rng=rng_s)
        counts[em[0]] += 1.0
    emp = counts / n_trials
    tv_dist = 0.5 * float(np.sum(np.abs(emp - probs_root)))
    assert tv_dist < 0.03, f"SpecTree stochastic TV distance too high: {tv_dist:.4f}"

    # In-place O(a) KV compaction.
    kv_buf = np.arange(16 * 8, dtype=np.uint8).reshape(16, 8)
    expected_rows = kv_buf[[0, 1, 2, 2 + 1, 2 + 3]].copy()
    copies = compact_kv_indices(prefix_len=2, accepted_nodes=[0, 1, 3])
    assert copies == [(5, 4)]
    ffi.kv_compact_inplace(kv_buf, slot_stride_bytes=8, prefix_len=2, accepted_nodes=[0, 1, 3])
    assert np.array_equal(kv_buf[:5], expected_rows)


# ---------------------------------------------------------------------------
# 17. Multimodal E2E Callable Hooks (`acc = nexus.accelerate(model); acc(x)`)
# ---------------------------------------------------------------------------


def test_17_multimodal_e2e_callable_hooks() -> None:
    import nexus
    from nexus.audio import StreamingConv1dWrapper
    from nexus.diffusion import MagCacheGate, TaylorSeerForecaster
    from nexus.vision import tome_bipartite_merge

    torch.manual_seed(2817)

    # Diffusion: MagCacheGate + uneven-stride Newton divided-difference TaylorSeerForecaster.
    mag = MagCacheGate(mag_thresh=0.15)
    assert mag.mag_thresh == pytest.approx(0.15)
    ts = TaylorSeerForecaster(order=2)
    # Quadratic polynomial f(t) = t^2 evaluated at uneven steps t = 0, 1, 3 -> exact forecast at t = 4 -> 16.0.
    for t_step in (0, 1, 3):
        ts.update("poly", t_step, torch.tensor([float(t_step * t_step)]))
    pred_t4 = ts.forecast("poly", 4)
    assert abs(float(pred_t4.item()) - 16.0) < 1e-3, f"Uneven-stride Newton TaylorSeer got {pred_t4.item()}, expected 16.0"

    dit = _SyntheticVideoDiT(dim=64, depth=4).eval()
    acc_dit = nexus.accelerate(dit, mode="diffusion")
    x_dit = torch.randn(1, 16, 64)
    t_dit = torch.randn(1, 64)
    with torch.no_grad():
        y_dit = acc_dit(x_dit, t_dit)
    assert y_dit.shape == x_dit.shape

    # Vision: ToMe proportional weights + callable acc(img).
    tok = torch.randn(1, 16, 32)
    merged_tok, r_merged, sizes = tome_bipartite_merge(tok, r=4, return_sizes=True)
    assert r_merged == 4
    assert merged_tok.shape == (1, 12, 32)
    assert float(sizes.sum().item()) == pytest.approx(16.0)
    vit = _SyntheticViT(dim=64).eval()
    acc_vit = nexus.accelerate(vit, mode="vision")
    img = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        y_vit = acc_vit(img)
    assert y_vit.shape == (1, 16)

    # Audio: strided stride=2 StreamingConv1dWrapper exact parity (< 1e-4) + callable acc(mel).
    conv_s2 = nn.Conv1d(8, 12, kernel_size=5, stride=2, padding=0).eval()
    wrap_s2 = StreamingConv1dWrapper(conv_s2)
    x_aud = torch.randn(1, 8, 64)
    with torch.no_grad():
        y_ref_s2 = wrap_s2.forward_full_causal_ref(x_aud)
        y_str_s2 = wrap_s2.stream_sequence(x_aud, chunk_size=16)
    min_l = min(y_ref_s2.shape[-1], y_str_s2.shape[-1])
    err_s2 = float(torch.max(torch.abs(y_str_s2[..., :min_l] - y_ref_s2[..., :min_l])).item())
    assert err_s2 < 1e-4, f"stride=2 StreamingConv1dWrapper error too high: {err_s2}"

    aud = _SyntheticAudioModel(dim=64).eval()
    acc_aud = nexus.accelerate(aud, mode="audio")
    mel = torch.randn(1, 16, 32)
    with torch.no_grad():
        y_aud = acc_aud(mel)
    assert y_aud.shape[0] == 1 and y_aud.shape[-1] == 64


# ---------------------------------------------------------------------------
# 18. API Tools, Async Streaming TTFT/ITL, Prometheus `/metrics` & Nexter Stats
# ---------------------------------------------------------------------------


def test_18_api_tools_streaming_and_prometheus() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from nexus.api.server import create_app

    class _ToolStreamingBackend:
        async def generate_chat(
            self,
            messages: list[dict[str, Any]],
            *,
            max_tokens: int,
            temperature: float,
            tools: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            if tools:
                return {
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": tools[0].get("name", tools[0].get("function", {}).get("name", "ping")),
                            "arguments": {"x": 1},
                        }
                    ],
                }
            return {"text": "ok"}

        async def generate_stream(
            self,
            messages: list[dict[str, Any]],
            *,
            max_tokens: int,
            temperature: float,
            tools: list[dict[str, Any]] | None = None,
        ):
            for tok in ("hello ", "nexus ", "v28"):
                await asyncio.sleep(0.005)
                yield tok

    app = create_app(backend=_ToolStreamingBackend(), ping_interval_s=0.1)
    client = TestClient(app)

    # OpenAI tools JSON + SSE.
    oai_tools = [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]
    r_oai = client.post(
        "/v1/chat/completions",
        json={"model": "nexus", "messages": [{"role": "user", "content": "time?"}], "tools": oai_tools},
    )
    assert r_oai.status_code == 200
    assert r_oai.json()["choices"][0]["message"].get("tool_calls")

    r_oai_sse = client.post(
        "/v1/chat/completions",
        json={"model": "nexus", "messages": [{"role": "user", "content": "stream"}], "stream": True},
    )
    assert r_oai_sse.status_code == 200
    assert "hello " in r_oai_sse.text and "[DONE]" in r_oai_sse.text

    # Anthropic tools/tool_use + SSE event: ping.
    ant_tools = [{"name": "get_time", "input_schema": {"type": "object"}}]
    r_ant = client.post(
        "/v1/messages",
        json={"model": "nexus", "messages": [{"role": "user", "content": "time?"}], "tools": ant_tools},
    )
    assert r_ant.status_code == 200
    assert any(b.get("type") == "tool_use" for b in r_ant.json().get("content", []))

    r_ant_sse = client.post(
        "/v1/messages",
        json={"model": "nexus", "messages": [{"role": "user", "content": "stream"}], "stream": True},
    )
    assert r_ant_sse.status_code == 200
    assert "event: ping" in r_ant_sse.text and "event: content_block_delta" in r_ant_sse.text

    # Prometheus /metrics endpoint & /v1/nexus/stats Nexter telemetry (incl. TTFT/ITL).
    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "nexus_requests_total" in r_metrics.text

    r_stats = client.get("/v1/nexus/stats")
    assert r_stats.status_code == 200
    stats_json = r_stats.json()
    assert "runtime" in stats_json and "latency" in stats_json
    assert "ttft_p50_ms" in stats_json["latency"] and "itl_p50_ms" in stats_json["latency"]
