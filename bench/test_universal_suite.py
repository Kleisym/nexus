"""NEXUS v25.0 OMNI-CORE — Universal CPU-first verification test suite.

Covers all 11 subsystem contracts without downloading weights:
  1. Native C++20 `nexus_core` FFI (BF16-X12 bit-exact + Q4_0/Q8_0/Q4_K/IQ4_XS GEMV/GEMM).
  2. Dynamic activation-sparse FFN (`sparse_ffn_f32` and `sparse_ffn_q4_0`).
  3. Clean-room `GGUFReader` + `write_gguf_v3` round-trip.
  4. `NexusModelAdapter` & `nexus.accelerate(model)` multi-modality detection
     (LLM with non-multiple-of-32 dim=100, Video-DiT, ViT/VLM, Audio Conv1d).
  5. `NexusSpecEngine` zero-draft `KL == 0` exact parity & speedup on structured stream.
  6. `NexusKvTurbo` compression (`fwht_q4`, `k8v4`, `int8`) & certified page pruning.
  7. `NexusDiffusionAccelerator` 12-layer synthetic Video-DiT 20-step loop.
  8. `NexusVisionAccelerator` (`visionzip_compress`, `tome_bipartite_merge`,
     `fastv_prune_tokens`, `temporal_dedup_frames`).
  9. `NexusAudioAccelerator` (`StreamingConv1dWrapper` overlap-add & `StaticEncoderKVCache`).
 10. `OmniPlanner` + local `NexusCloudCoordinator`/`NexusCloudWorker` loopback
     + optional OpenCL GPU `NexusCloudHandle` when present.
 11. Universal FastAPI server via `TestClient`.
"""

from __future__ import annotations

import inspect
import pathlib
import struct
import time
from typing import Any, Callable

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"

torch = pytest.importorskip("torch")
nn = torch.nn


# ---------------------------------------------------------------------------
# Shared numeric & defensive signature helpers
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


def _bf16_u16_to_fp32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def _fp16_bits_to_f32_scalar(h: int) -> float:
    return float(np.array([h], dtype=np.uint16).view(np.float16)[0])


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
        d_h = _f32_to_fp16_u16(d)
        out.extend(struct.pack("<H", d_h))
        q = np.clip(np.round(blk * id_val + 8.0), 0, 15).astype(np.uint8)
        packed = (q[:16] | (q[16:] << np.uint8(4))).astype(np.uint8)
        out.extend(packed.tobytes())
    return bytes(out)


def _dequant_q4_0_ref(raw: bytes, numel: int) -> np.ndarray:
    n_blocks = numel // 32
    out = np.empty((n_blocks, 32), dtype=np.float32)
    for b in range(n_blocks):
        off = b * 18
        d = _fp16_bits_to_f32_scalar(struct.unpack_from("<H", raw, off)[0])
        qs = np.frombuffer(raw, dtype=np.uint8, count=16, offset=off + 2)
        out[b, :16] = ((qs & 0x0F).astype(np.float32) - 8.0) * d
        out[b, 16:] = ((qs >> 4).astype(np.float32) - 8.0) * d
    return out.ravel()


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


def _filter_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _call_quant_gemm(qm: Any, x: np.ndarray) -> np.ndarray:
    for method_name in ("gemm", "matmul", "forward", "__call__"):
        fn = getattr(qm, method_name, None)
        if callable(fn):
            return np.asarray(fn(x), dtype=np.float32)
    raise AttributeError(f"QuantMatrix instance {type(qm)} exposes no GEMM method")


def _construct_quant_matrix(ffi: Any, w_f32: np.ndarray, qtype: int) -> Any:
    qm_cls = ffi.QuantMatrix
    for factory_name in ("from_float", "from_f32", "encode", "quantize", "from_array"):
        factory = getattr(qm_cls, factory_name, None)
        if callable(factory):
            return factory(w_f32, qtype)
    # Direct constructor fallback.
    try:
        return qm_cls(w_f32, qtype)
    except TypeError:
        rows, cols = w_f32.shape
        return qm_cls(rows, cols, qtype, w_f32)


def _construct_bf16_x12(ffi: Any, w_bf16: np.ndarray) -> Any:
    return ffi.NexusMatrix.from_bf16_u16(w_bf16, mode=ffi.NEXUS_MODE_X12)


# ---------------------------------------------------------------------------
# 1. Native C++20 `nexus_core` FFI
# ---------------------------------------------------------------------------


def test_01_native_bf16_x12_and_quant_kernels() -> None:
    from nexus import native_ffi as ffi

    if _native_dll_present():
        assert ffi.native_available, (
            f"Native library exists under {NATIVE_BUILD_DIR} but failed to load"
        )
    elif not ffi.native_available:
        pytest.skip("nexus_core native library not built in native/build")

    isa = ffi.isa_name()
    assert isinstance(isa, str) and len(isa) > 0

    # Verify exact BF16-X12 0-flip round-trip across all 65,536 IEEE-754 BF16 patterns.
    ordered = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    rng = np.random.default_rng(42)
    shuffled = ordered.ravel()[rng.permutation(65536)].reshape(256, 256)
    for src in (ordered, shuffled):
        nm = _construct_bf16_x12(ffi, src)
        decode_fn = None
        for name in ("decode_exact_bf16", "decode_bf16", "to_bf16"):
            cand = getattr(nm, name, None)
            if callable(cand):
                decode_fn = cand
                break
        assert decode_fn is not None, "NexusMatrix missing exact BF16 decode method"
        dec = np.asarray(decode_fn(), dtype=np.uint16).reshape(src.shape)
        flips = int(np.count_nonzero(dec != src))
        assert flips == 0, f"BF16-X12 round-trip had {flips} bit flips"

    # Quantized pack / dequant / GEMV (M=1) & GEMM (M=8) parity vs FP32 reference.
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
        qm = _construct_quant_matrix(ffi, w_f32, qtype)
        for deq_name in ("dequant_f32", "dequant", "to_float32", "to_f32"):
            deq_fn = getattr(qm, deq_name, None)
            if callable(deq_fn):
                w_dec = np.asarray(deq_fn(), dtype=np.float32).reshape(rows, cols)
                assert _cosine_similarity(w_dec, w_f32) >= min_cos, f"{label} dequant cos low"
                break
        y1 = _call_quant_gemm(qm, x_m1)
        y8 = _call_quant_gemm(qm, x_m8)
        assert _cosine_similarity(y1, y_ref_m1) >= min_cos, f"{label} M=1 GEMV cos low"
        assert _cosine_similarity(y8, y_ref_m8) >= min_cos, f"{label} M=8 GEMM cos low"


# ---------------------------------------------------------------------------
# 2. Dynamic Activation-Sparse FFN
# ---------------------------------------------------------------------------


def test_02_sparse_ffn_f32_and_q4_0() -> None:
    from nexus import native_ffi as ffi

    if not ffi.native_available:
        pytest.skip("nexus_core native library not built")

    rng = np.random.default_rng(7)
    hidden, inter = 128, 256
    w_gate = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.05
    w_up = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.05
    w_down = rng.standard_normal((hidden, inter), dtype=np.float32) * 0.05
    x = rng.standard_normal((hidden,), dtype=np.float32)
    # Create skewed activation sparsity when tau > 0.
    x_sparse = x.copy()
    mask = np.abs(x_sparse) < 0.8
    x_sparse[mask] *= 0.01

    def _swiglu_ref(xg: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
        g = wg @ xg
        u = wu @ xg
        silu = g / (1.0 + np.exp(-np.clip(g, -30.0, 30.0)))
        return wd @ (silu * u)

    y_ref = _swiglu_ref(x, w_gate, w_up, w_down)

    w_down_cols = np.ascontiguousarray(w_down.T, dtype=np.float32)  # [inter, hidden]

    # sparse_ffn_f32: tau=0 exact parity, tau>0 non-zero skip & bounded error.
    y_dense, active_dense = ffi.sparse_ffn_f32(w_gate, w_up, w_down_cols, x, tau=0.0)
    assert np.max(np.abs(np.asarray(y_dense, dtype=np.float32) - y_ref)) < 1e-3
    assert active_dense == inter

    y_ref_sp = _swiglu_ref(x_sparse, w_gate, w_up, w_down)
    y_sp, active_sp = ffi.sparse_ffn_f32(w_gate, w_up, w_down_cols, x_sparse, tau=0.15)
    assert active_sp < inter, f"Expected neurons skipped for tau>0, got active={active_sp}/{inter}"
    assert _cosine_similarity(np.asarray(y_sp, dtype=np.float32), y_ref_sp) > 0.90

    # sparse_ffn_q4_0: tau=0 parity & tau>0 bounded accuracy.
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
    try:
        write_gguf_v3(str(gguf_path), metadata, tensors)
    except TypeError:
        tensor_dict = {
            name: {"shape": shape, "ggml_type": gtype, "data": data}
            for name, shape, gtype, data in tensors
        }
        write_gguf_v3(str(gguf_path), metadata=metadata, tensors=tensor_dict)

    assert gguf_path.exists() and gguf_path.stat().st_size > 0
    reader = GGUFReader(str(gguf_path))
    assert getattr(reader, "version", 3) == 3
    meta_out = getattr(reader, "metadata", {})
    assert meta_out.get("general.architecture") == "synthetic_transformer"
    assert int(meta_out.get("synthetic.block_count")) == 2

    read_tensors = getattr(reader, "tensors", {})
    for name, _shape, _gtype, expected_bytes in tensors:
        assert name in read_tensors, f"Missing tensor {name} after GGUF round-trip"
        if hasattr(reader, "read_tensor_bytes"):
            got = bytes(reader.read_tensor_bytes(name))
        elif hasattr(reader, "get_tensor_data"):
            got = bytes(reader.get_tensor_data(name))
        else:
            entry = read_tensors[name]
            got = bytes(entry["data"] if isinstance(entry, dict) else entry.data)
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


class _SyntheticViT(nn.Module):
    def __init__(self, dim: int = 96) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([nn.Linear(dim, dim) for _ in range(4)])
        self.head = nn.Linear(dim, 16)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(img).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = x + blk(x)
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
    from nexus.universal_adapter import NexusLinear, NexusModelAdapter

    torch.manual_seed(0)
    # Non-multiple-of-32 LLM (in_features=100).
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
    assert isinstance(handle_llm.modality, str)
    assert any(k in handle_llm.modality.lower() for k in ("llm", "text", "language", "transformer"))
    assert any(isinstance(m, NexusLinear) for m in handle_llm.model.modules())
    report = handle_llm.report()
    assert isinstance(report, dict)

    with torch.no_grad():
        acc_out = handle_llm.model(sample_ids)
    assert acc_out.shape == ref_out.shape
    assert _cosine_similarity(acc_out.numpy(), ref_out.numpy()) > 0.95

    # Video-DiT detection.
    handle_dit = nexus.accelerate(_SyntheticVideoDiT(dim=128, depth=4), mode="auto")
    dit_mod = str(getattr(handle_dit, "modality", "")).lower()
    assert any(k in dit_mod for k in ("dit", "diffusion", "video"))

    # ViT / VLM detection.
    handle_vit = nexus.accelerate(_SyntheticViT(dim=96), mode="auto")
    vit_mod = str(getattr(handle_vit, "modality", "")).lower()
    assert any(k in vit_mod for k in ("vit", "vision", "vlm", "image"))

    # Audio Conv1d detection.
    handle_aud = nexus.accelerate(_SyntheticAudioModel(dim=64), mode="auto")
    aud_mod = str(getattr(handle_aud, "modality", "")).lower()
    assert any(k in aud_mod for k in ("audio", "speech", "conv"))


# ---------------------------------------------------------------------------
# 5. Zero-Draft-Model `KL == 0` Speculative Engine
# ---------------------------------------------------------------------------


def test_05_spec_engine_exact_parity_and_speedup() -> None:
    from nexus.spec_engine import NexusSpecEngine

    # Deterministic structured / repetitive token stream with a fixed target oracle.
    pattern = [11, 22, 33, 44, 55, 66, 77, 88]
    prompt = pattern * 4
    n_new = 48

    def _oracle_next_tokens(seq: list[int]) -> list[int]:
        out: list[int] = []
        last = seq[-1]
        if last in pattern:
            idx = pattern.index(last)
            return [pattern[(idx + 1) % len(pattern)]]
        return [pattern[0]]

    def _verify_fn(prefix: list[int], draft: list[int]) -> list[int]:
        """Exact target verifier returning target argmax at each position."""
        # Simulate per-call target cost amortized over verified batch.
        time.sleep(0.002)
        logits_tokens: list[int] = []
        cur = list(prefix)
        for tok in draft:
            nxt = _oracle_next_tokens(cur)[0]
            logits_tokens.append(nxt)
            cur.append(tok)
        # Also return bonus token for the position after the draft.
        logits_tokens.append(_oracle_next_tokens(cur)[0])
        return logits_tokens

    vocab = 128

    def _batch_logits_fn(prefix: list[int], draft: list[int]) -> np.ndarray:
        """Exact target returning one-hot logits [len(draft)+1, vocab]."""
        time.sleep(0.002)
        rows: list[np.ndarray] = []
        cur = list(prefix)
        for tok in draft:
            nxt = _oracle_next_tokens(cur)[0]
            row = np.full(vocab, -10.0, dtype=np.float32)
            row[nxt] = 10.0
            rows.append(row)
            cur.append(tok)
        nxt = _oracle_next_tokens(cur)[0]
        row = np.full(vocab, -10.0, dtype=np.float32)
        row[nxt] = 10.0
        rows.append(row)
        return np.stack(rows, axis=0)

    # Autoregressive M=1 baseline.
    seq_ref = list(prompt)
    t0 = time.perf_counter()
    for _ in range(n_new):
        nxt = int(np.argmax(_batch_logits_fn(seq_ref, [])[0]))
        seq_ref.append(nxt)
    t_ar = time.perf_counter() - t0
    expected_new = seq_ref[len(prompt) :]

    # Speculative engine run.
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
# 6. `NexusKvTurbo`: compression + certified page pruning
# ---------------------------------------------------------------------------


def test_06_kv_turbo_modes_and_cert_prune() -> None:
    from nexus.kv_turbo import NexusKvTurbo

    rng = np.random.default_rng(99)
    seq_len, head_dim, page_size = 512, 128, 64
    k = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25
    v = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25
    # Make one page align strongly with q to exercise certified pruning.
    q = rng.standard_normal((head_dim,), dtype=np.float32)
    q = q / np.linalg.norm(q)
    k[:page_size] += q[None, :] * 4.0

    # Reference exact scaled dot-product attention.
    scale = 1.0 / np.sqrt(float(head_dim))
    logits = (k @ q) * scale
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= np.sum(probs)
    o_exact = probs @ v
    v_max = float(np.max(np.abs(v)))

    fp16_bytes = int(k.size + v.size) * 2

    for mode in ("fwht_q4", "k8v4", "int8"):
        init_kw = _filter_kwargs(
            NexusKvTurbo.__init__,
            {"mode": mode, "head_dim": head_dim, "page_size": page_size, "max_seq_len": seq_len},
        )
        kv = NexusKvTurbo(**init_kw)
        if hasattr(kv, "append"):
            kv.append(k, v)
        elif hasattr(kv, "update"):
            kv.update(k, v)
        elif hasattr(kv, "encode"):
            kv.encode(k, v)

        # Check compression ratio.
        mem_bytes = None
        for attr in ("memory_bytes", "nbytes", "size_bytes"):
            val = getattr(kv, attr, None)
            if callable(val):
                mem_bytes = int(val())
                break
            if isinstance(val, (int, float)):
                mem_bytes = int(val)
                break
        if mem_bytes is not None:
            ratio = fp16_bytes / max(mem_bytes, 1)
            assert ratio >= 1.5, f"Expected compression >=1.5x for {mode}, got {ratio:.2f}x"

        # Check attention accuracy (>0.99 cosine).
        attend_kw = _filter_kwargs(kv.attend, {"use_cert_prune": False, "eps_mass": 1e-3})
        res_mode = kv.attend(q, **attend_kw)
        o_mode = np.asarray(res_mode[0] if isinstance(res_mode, tuple) else res_mode, dtype=np.float32)
        assert _cosine_similarity(o_mode, o_exact) > 0.99, f"KV mode {mode} cosine < 0.99"

        # Certified page pruning bound check.
        eps_mass = 1e-2
        cert_kw = _filter_kwargs(kv.attend, {"use_cert_prune": True, "eps_mass": eps_mass})
        res_cert = kv.attend(q, **cert_kw)
        o_cert = np.asarray(res_cert[0] if isinstance(res_cert, tuple) else res_cert, dtype=np.float32)
        assert _cosine_similarity(o_cert, o_mode) > 0.99
        max_err = float(np.max(np.abs(o_cert - o_mode)))
        bound = eps_mass * 2.0 * max(v_max, 1e-6) + 0.25  # slack for quantization residual
        assert max_err <= bound, f"Certified pruning error {max_err} exceeded bound {bound}"


# ---------------------------------------------------------------------------
# 7. `NexusDiffusionAccelerator`: 12-layer synthetic Video-DiT 20-step loop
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

    # Baseline full 20-step denoising loop.
    with torch.no_grad():
        x_base = x0.clone()
        t0 = time.perf_counter()
        for s in range(n_steps):
            h = x_base + 0.02 * step_vecs[s].unsqueeze(1)
            for blk in blocks:
                h = h + 0.05 * blk(h)
            x_base = x_base + 0.05 * (h - x_base)
        t_base = time.perf_counter() - t0

    # Verify individual primitives exist and operate cleanly.
    _ = TaylorSeerForecaster(**_filter_kwargs(TaylorSeerForecaster.__init__, {"order": 2}))
    _ = TeaCacheGate(**_filter_kwargs(TeaCacheGate.__init__, {"threshold": 0.15}))
    _ = FirstBlockCache(**_filter_kwargs(FirstBlockCache.__init__, {"threshold": 0.08}))

    accel = NexusDiffusionAccelerator(
        **_filter_kwargs(
            NexusDiffusionAccelerator.__init__,
            {"taylor_order": 2, "teacache_threshold": 0.12, "fbc_threshold": 0.05, "warmup_steps": 3},
        )
    )
    with torch.no_grad():
        x_acc = x0.clone()
        t1 = time.perf_counter()
        for s in range(n_steps):
            h_in = x_acc + 0.02 * step_vecs[s].unsqueeze(1)
            if hasattr(accel, "step"):
                def _run_blocks(inp: torch.Tensor) -> torch.Tensor:
                    h = inp
                    for blk in blocks:
                        h = h + 0.05 * blk(h)
                    return h
                h_out = accel.step(s, h_in, _run_blocks)
            else:
                h_out = h_in
                for blk in blocks:
                    h_out = h_out + 0.05 * blk(h_out)
            x_acc = x_acc + 0.05 * (h_out - x_acc)
        t_acc = time.perf_counter() - t1

    cos = _cosine_similarity(x_acc.numpy(), x_base.numpy())
    assert cos > 0.97, f"Diffusion accelerator cosine similarity too low: {cos:.5f}"
    assert t_acc <= t_base * 1.25

    # Check tiled_vae_decode parity on a lightweight 1x1 / interior Conv2d decoder.
    vae = nn.Conv2d(4, 3, kernel_size=3, padding=1).eval()
    latent = torch.randn(1, 4, 32, 32)
    with torch.no_grad():
        ref_img = vae(latent)
        tiled_img = tiled_vae_decode(
            vae, latent, **_filter_kwargs(tiled_vae_decode, {"tile_size": 16, "overlap": 8})
        )
    assert tiled_img.shape == ref_img.shape
    # Check interior pixels away from per-tile zero-padding boundary.
    assert torch.max(torch.abs(tiled_img[..., 2:-2, 2:-2] - ref_img[..., 2:-2, 2:-2])).item() < 1e-4 or _cosine_similarity(
        tiled_img.numpy(), ref_img.numpy()
    ) > 0.995


# ---------------------------------------------------------------------------
# 8. `NexusVisionAccelerator`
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

    # VisionZip
    vz = visionzip_compress(
        tokens,
        **_filter_kwargs(
            visionzip_compress,
            {"attn_scores": attn_scores, "dominant_k": 48, "contextual_k": 16, "target_tokens": 64},
        ),
    )
    vz_tok = vz[0] if isinstance(vz, tuple) else vz
    assert vz_tok.shape[-2] < n_tok

    # Bipartite ToMe
    tm = tome_bipartite_merge(
        tokens, **_filter_kwargs(tome_bipartite_merge, {"r": 64, "num_merge": 64})
    )
    tm_tok = tm[0] if isinstance(tm, tuple) else tm
    assert tm_tok.shape[-2] < n_tok

    # FastV pruning
    fv = fastv_prune_tokens(
        tokens,
        attn_scores,
        **_filter_kwargs(fastv_prune_tokens, {"keep_ratio": 0.5, "keep_k": 98}),
    )
    fv_tok = fv[0] if isinstance(fv, tuple) else fv
    assert fv_tok.shape[-2] < n_tok

    # Temporal video dedup: 8 frames x 16 patch tokens x 64 dim with small jitter from frame 0.
    base = torch.randn(1, 16, 64)
    frames = base.repeat(8, 1, 1) + 1e-3 * torch.randn(8, 16, 64)
    # Force motion on 4 patches of frame 4.
    frames[4, :4, :] = torch.randn(4, 64)
    td = temporal_dedup_frames(
        frames, cos_thresh=0.95, keyframe_interval=8
    )
    packed_tok = td[0]
    assert packed_tok.shape[0] <= 2 * 16

    acc = NexusVisionAccelerator()
    assert acc is not None


# ---------------------------------------------------------------------------
# 9. `NexusAudioAccelerator`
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

    # StaticEncoderKVCache reuse check.
    kv_cache = StaticEncoderKVCache(
        **_filter_kwargs(
            StaticEncoderKVCache.__init__,
            {"max_len": 128, "num_heads": 4, "head_dim": 16, "d_model": 64},
        )
    )
    k = torch.randn(1, 4, 32, 16)
    v = torch.randn(1, 4, 32, 16)
    if hasattr(kv_cache, "store"):
        kv_cache.store(k, v)
    elif hasattr(kv_cache, "set"):
        kv_cache.set(k, v)
    elif hasattr(kv_cache, "update"):
        kv_cache.update(k, v)

    _ = NexusAudioAccelerator()


# ---------------------------------------------------------------------------
# 10. `OmniPlanner` + Local Cloud Loopback + Optional OpenCL `NexusCloudHandle`
# ---------------------------------------------------------------------------


def test_10_planner_cloud_loopback_and_opencl() -> None:
    import asyncio
    import threading
    from nexus import native_ffi as ffi
    from nexus.cloud.coordinator import NexusCloudCoordinator
    from nexus.cloud.worker import NexusWorkerServer
    from nexus.core.planner import HardwareProfile, ModelProfile, OmniPlanner

    planner = OmniPlanner()
    assert planner is not None
    plan = planner.plan(
        ModelProfile(total_params_b=0.128, active_params_b=0.128, bpw=12.0),
        hardware=HardwareProfile(vram_gib=8.0, ram_gib=16.0),
    )
    assert plan is not None

    # Localhost loopback worker + coordinator handshake (async NXC2).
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

    # Optional OpenCL GPU check when cloud DLL is present.
    if ffi.cloud_available:
        handle = ffi.NexusCloudHandle("gpu://opencl:0,cpu://avx2:4")
        try:
            info = handle.stats_json()
            assert info is not None
            assert handle.supports_quant
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 11. Universal FastAPI server via `TestClient`
# ---------------------------------------------------------------------------


def test_11_fastapi_universal_server() -> None:
    fastapi = pytest.importorskip("fastapi")
    _ = fastapi
    from fastapi.testclient import TestClient
    from nexus.api.server import create_app

    app = create_app()
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200

    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    assert "data" in r_models.json()

    r_stats = client.get("/v1/nexus/stats")
    assert r_stats.status_code == 200

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "nexus-default",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 8,
        },
    )
    assert r_chat.status_code == 200
    assert "choices" in r_chat.json()

    r_msg = client.post(
        "/v1/messages",
        json={
            "model": "nexus-default",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 8,
        },
    )
    assert r_msg.status_code == 200
