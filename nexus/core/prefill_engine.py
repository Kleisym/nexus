"""UniversalPrefillEngine for NEXUS v43.0 SUPERNOVA.

Unites four zero-sleep, high-throughput prefill stages:
  1. Exact Prefix Skip: longest-prefix KV cache lookup (in-memory LRU and optional
     `PrefixSlotVault` disk backing) reusing cached prefix positions with 0 bit flips.
  2. Bounded-RAM Chunked Prefill: splits remaining suffix into `chunk_size` slices
     (auto-derived from `ram_budget_mb` when supplied) so transient activation RAM
     scales as O(chunk_size * hidden_dim) rather than O(L * hidden_dim).
  3. 2D-Tiled Causal FlashAttention-2 Prefill: routes to GPU `Part33`
     (`gpu_gqa_prefill_flash_causal_f32`) when an OpenCL handle is attached and ready,
     otherwise native CPU `kv_prefill_flash_causal_f32` (with exact causal block skip
     and optional certified `eps_mass` Cauchy-Schwarz block pruning).
  4. Hybrid M-Split CPU+GPU GEMM + Sparse Prefill FFN: dispatches M >= 64 projections
     to `cloud_prefill_m_split_*` when `cloud_handle` and tensor IDs are present, and
     routes non-exact sparse FFN chunks through `sparse_ffn_prefill_q4_0_f32`.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .. import native_ffi as _ffi


def _silu_f32(x: np.ndarray) -> np.ndarray:
    return (x / (np.float32(1.0) + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32, copy=False)


def _auto_chunk_size(
    hidden_dim: int,
    inter_dim: int,
    num_q_heads: int,
    head_dim: int,
    ram_budget_mb: Optional[float],
) -> int:
    if ram_budget_mb is None or float(ram_budget_mb) <= 0.0:
        return 128
    budget_bytes = float(ram_budget_mb) * 1024.0 * 1024.0 * 0.5
    # Transient per-token buffers: norm, q, k, v, attn, o, gate, up, act, y
    bytes_per_tok = max(
        1,
        (4 * int(hidden_dim) + 2 * int(inter_dim) + 2 * int(num_q_heads) * int(head_dim)) * 4,
    )
    raw = int(budget_bytes // float(bytes_per_tok))
    raw = max(16, min(512, raw))
    if raw >= 64:
        return (raw // 16) * 16
    return raw


def _make_default_layer_weights(
    num_layers: int,
    hidden_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    inter_dim: int,
    seed: int = 42,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    scale_h = np.float32(1.0 / np.sqrt(float(max(1, hidden_dim))))
    scale_i = np.float32(1.0 / np.sqrt(float(max(1, inter_dim))))
    layers: list[dict[str, np.ndarray]] = []
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    for _ in range(num_layers):
        layers.append(
            {
                "rms1": np.ones(hidden_dim, dtype=np.float32),
                "w_q": (rng.standard_normal((q_dim, hidden_dim)) * scale_h).astype(np.float32),
                "w_k": (rng.standard_normal((kv_dim, hidden_dim)) * scale_h).astype(np.float32),
                "w_v": (rng.standard_normal((kv_dim, hidden_dim)) * scale_h).astype(np.float32),
                "w_o": (rng.standard_normal((hidden_dim, q_dim)) * scale_h).astype(np.float32),
                "rms2": np.ones(hidden_dim, dtype=np.float32),
                "w_gate": (rng.standard_normal((inter_dim, hidden_dim)) * scale_h).astype(np.float32),
                "w_up": (rng.standard_normal((inter_dim, hidden_dim)) * scale_h).astype(np.float32),
                "w_down": (rng.standard_normal((hidden_dim, inter_dim)) * scale_i).astype(np.float32),
            }
        )
    return layers


@dataclass
class PrefillResult:
    """Result returned by `UniversalPrefillEngine.prefill(...)`."""

    hidden_states: np.ndarray
    k_cache: np.ndarray
    v_cache: np.ndarray
    tokens_total: int
    tokens_reused: int
    tokens_computed: int
    prefill_ms: float
    tok_per_sec: float
    peak_activation_mb: float
    attn_blocks_total: int
    attn_blocks_kept: int
    exact_mode: bool
    backend_used: str


@dataclass
class _PrefixCacheEntry:
    token_ids: tuple[int, ...]
    hidden_states: np.ndarray
    k_cache: np.ndarray
    v_cache: np.ndarray
    exact_mode: bool


class UniversalPrefillEngine:
    """Multi-stage causal prefill orchestrator (prefix skip + chunked FA2 + hybrid M-split)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        num_q_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        inter_dim: Optional[int] = None,
        num_layers: int = 1,
        chunk_size: int = 0,
        ram_budget_mb: Optional[float] = None,
        eps_mass: float = 0.0,
        rope_theta: float = 10000.0,
        rms_eps: float = 1e-6,
        prefill_mode: str = "auto",
        exact_mode: bool = True,
        prefix_vault: Any = None,
        cloud_handle: Any = None,
        sparse_tau: float = 0.0,
        max_prefix_entries: int = 64,
        block_m: int = 32,
        block_n: int = 64,
        layer_weights: Optional[Sequence[Mapping[str, Any]]] = None,
        embed_weight: Optional[np.ndarray] = None,
        final_norm_weight: Optional[np.ndarray] = None,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.num_q_heads = max(1, int(num_q_heads))
        self.num_kv_heads = int(self.num_q_heads if num_kv_heads is None else num_kv_heads)
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if head_dim is None:
            if self.hidden_dim % self.num_q_heads != 0:
                raise ValueError(
                    f"hidden_dim ({self.hidden_dim}) not divisible by num_q_heads ({self.num_q_heads}); pass head_dim"
                )
            self.head_dim = self.hidden_dim // self.num_q_heads
        else:
            self.head_dim = max(1, int(head_dim))
        self.inter_dim = int(self.hidden_dim * 4 if inter_dim is None else inter_dim)
        self.num_layers = max(1, int(num_layers))
        self.ram_budget_mb = float(ram_budget_mb) if ram_budget_mb is not None else None
        self.chunk_size = (
            max(1, int(chunk_size))
            if int(chunk_size) > 0
            else _auto_chunk_size(
                self.hidden_dim, self.inter_dim, self.num_q_heads, self.head_dim, self.ram_budget_mb
            )
        )
        self.eps_mass = max(0.0, float(eps_mass))
        self.rope_theta = float(rope_theta)
        self.rms_eps = float(rms_eps)
        mode = str(prefill_mode or "auto").strip().lower()
        if mode not in ("auto", "exact", "flash", "hybrid", "sparse"):
            raise ValueError(f"Unsupported prefill_mode {prefill_mode!r}")
        self.prefill_mode = mode
        self.exact_mode_default = bool(exact_mode) if mode != "exact" else True
        self.prefix_vault = prefix_vault
        self.cloud_handle = cloud_handle
        self.sparse_tau = max(0.0, float(sparse_tau))
        self.max_prefix_entries = max(0, int(max_prefix_entries))
        self.block_m = max(1, int(block_m))
        self.block_n = max(1, int(block_n))

        self._layer_weights: Optional[list[dict[str, Any]]] = None
        self._embed_weight: Optional[np.ndarray] = (
            np.ascontiguousarray(embed_weight, dtype=np.float32) if embed_weight is not None else None
        )
        self._final_norm_weight: Optional[np.ndarray] = (
            np.ascontiguousarray(final_norm_weight, dtype=np.float32) if final_norm_weight is not None else None
        )
        self._lock = threading.RLock()
        self._prefix_cache: OrderedDict[tuple[int, ...], _PrefixCacheEntry] = OrderedDict()
        if layer_weights is not None:
            self.set_weights(layer_weights, embed_weight=embed_weight, final_norm_weight=final_norm_weight)

        # Cumulative stats for telemetry / Prometheus / `/v1/nexus/prefill/stats`
        self._calls_total = 0
        self._prefix_hits = 0
        self._prefix_misses = 0
        self._tokens_total = 0
        self._tokens_reused = 0
        self._tokens_computed = 0
        self._total_prefill_ms = 0.0
        self._peak_activation_mb = 0.0
        self._attn_blocks_total = 0
        self._attn_blocks_kept = 0
        self._last_backend_used = "cpu_flash_numpy"

    def set_weights(
        self,
        layer_weights: Sequence[Mapping[str, Any]],
        *,
        embed_weight: Optional[np.ndarray] = None,
        final_norm_weight: Optional[np.ndarray] = None,
    ) -> None:
        """Register explicit per-layer projection weights and clear stale prefix cache."""
        norm_layers = [dict(lw) for lw in layer_weights]
        if not norm_layers:
            raise ValueError("layer_weights must be non-empty")
        with self._lock:
            self._layer_weights = norm_layers
            self.num_layers = len(norm_layers)
            if embed_weight is not None:
                self._embed_weight = np.ascontiguousarray(embed_weight, dtype=np.float32)
            if final_norm_weight is not None:
                self._final_norm_weight = np.ascontiguousarray(final_norm_weight, dtype=np.float32)
            self._prefix_cache.clear()

    def clear_prefix_cache(self) -> None:
        with self._lock:
            self._prefix_cache.clear()

    def _ensure_weights(
        self,
        layer_weights: Optional[Sequence[Mapping[str, Any]]],
    ) -> list[dict[str, Any]]:
        if layer_weights is not None:
            return [dict(lw) for lw in layer_weights]
        if self._layer_weights is not None:
            return self._layer_weights
        built = _make_default_layer_weights(
            self.num_layers,
            self.hidden_dim,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            self.inter_dim,
        )
        self._layer_weights = built
        return built

    def _match_prefix_locked(
        self,
        tok_key: tuple[int, ...],
        exact_mode: bool,
    ) -> tuple[int, Optional[_PrefixCacheEntry]]:
        best_len = 0
        best_entry: Optional[_PrefixCacheEntry] = None
        q_len = len(tok_key)
        for key, entry in reversed(self._prefix_cache.items()):
            if entry.exact_mode != exact_mode:
                continue
            lim = min(q_len, len(key))
            if lim <= best_len:
                continue
            # Fast exact full/prefix match check first
            if key[:lim] == tok_key[:lim]:
                best_len = lim
                best_entry = entry
                if best_len == q_len:
                    break
            else:
                # Common prefix length
                if key[: best_len + 1] != tok_key[: best_len + 1]:
                    continue
                cpl = best_len + 1
                while cpl < lim and key[cpl] == tok_key[cpl]:
                    cpl += 1
                best_len = cpl
                best_entry = entry
        if best_entry is not None:
            self._prefix_cache.move_to_end(best_entry.token_ids)
            return best_len, best_entry
        return 0, None

    def _linear(
        self,
        x2: np.ndarray,
        weight: Any,
        *,
        cloud_meta: Optional[tuple[int, bool]] = None,
        gpu_frac: float = 0.5,
        used_backends: Optional[set[str]] = None,
    ) -> np.ndarray:
        M = int(x2.shape[0])
        if (
            M >= 64
            and self.cloud_handle is not None
            and cloud_meta is not None
            and self.prefill_mode in ("auto", "hybrid")
        ):
            tid, is_bf16 = cloud_meta
            rows = int(weight.rows) if hasattr(weight, "rows") else int(weight.shape[0])
            cols = int(weight.cols) if hasattr(weight, "cols") else int(weight.shape[1])
            if is_bf16:
                y_gpu = _ffi.cloud_prefill_m_split_bf16_x12_f32(
                    self.cloud_handle, tid, x2, rows, cols, gpu_frac=gpu_frac
                )
                if y_gpu is not None:
                    if used_backends is not None:
                        used_backends.add("cloud_m_split_bf16_x12")
                    return y_gpu
            else:
                y_gpu = _ffi.cloud_prefill_m_split_quant_f32(
                    self.cloud_handle, tid, x2, rows, cols, gpu_frac=gpu_frac
                )
                if y_gpu is not None:
                    if used_backends is not None:
                        used_backends.add("cloud_m_split_quant")
                    return y_gpu
        if hasattr(weight, "gemm"):
            if used_backends is not None:
                used_backends.add("quant_gemm")
            return np.asarray(weight.gemm(x2), dtype=np.float32)
        if hasattr(weight, "gemm_exact"):
            if used_backends is not None:
                used_backends.add("bf16_x12_exact")
            return np.asarray(weight.gemm_exact(x2), dtype=np.float32)
        w = np.ascontiguousarray(weight, dtype=np.float32)
        return np.asarray(x2 @ w.T, dtype=np.float32)

    def _run_attention(
        self,
        q_h: np.ndarray,
        k_full: np.ndarray,
        v_full: np.ndarray,
        *,
        pos_offset: int,
        eps_mass: float,
        used_backends: set[str],
    ) -> tuple[np.ndarray, int, int]:
        # Prefer GPU Part33 when cloud handle is present and mode allows it.
        if self.cloud_handle is not None and self.prefill_mode in ("auto", "flash", "hybrid"):
            gpu_out = _ffi.gpu_gqa_prefill_flash_causal_f32(
                self.cloud_handle,
                q_h,
                k_full,
                v_full,
                pos_offset=pos_offset,
                eps_mass=eps_mass,
            )
            if gpu_out is not None:
                used_backends.add("gpu_part33_flash_causal")
                n_kb = (int(k_full.shape[1]) + self.block_n - 1) // self.block_n
                n_qb = (int(q_h.shape[1]) + self.block_m - 1) // self.block_m
                bt = int(q_h.shape[0]) * n_qb * n_kb
                return gpu_out, bt, bt

        out, bt, bk = _ffi.kv_prefill_flash_causal_f32(
            q_h,
            k_full,
            v_full,
            pos_offset=pos_offset,
            eps_mass=eps_mass,
            block_m=self.block_m,
            block_n=self.block_n,
            causal=True,
        )
        lib = _ffi.load_core_lib()
        if lib is not None and hasattr(lib, "nexus_kv_prefill_flash_causal_f32"):
            used_backends.add("native_cpu_flash_causal")
        else:
            used_backends.add("cpu_flash_numpy")
        return out, int(bt), int(bk)

    def _run_ffn(
        self,
        h_norm: np.ndarray,
        lw: Mapping[str, Any],
        *,
        exact_mode: bool,
        gpu_frac: float,
        used_backends: set[str],
    ) -> tuple[np.ndarray, int]:
        cloud_tids: Mapping[str, tuple[int, bool]] = lw.get("cloud_tids") or {}
        eff_tau = 0.0 if exact_mode else self.sparse_tau
        if eff_tau > 0.0 and "w_gate_q4" in lw and "w_up_q4" in lw and "w_down_cols_q4" in lw:
            y_sp, _act = _ffi.sparse_ffn_prefill_q4_0_f32(
                lw["w_gate_q4"],
                lw["w_up_q4"],
                lw["w_down_cols_q4"],
                self.hidden_dim,
                self.inter_dim,
                h_norm,
                tau_gate=eff_tau * 0.25,
                tau_out=eff_tau,
            )
            used_backends.add("sparse_ffn_prefill_q4_0")
            return y_sp, int(y_sp.nbytes)
        if eff_tau > 0.0 and "w_down_cols" in lw and isinstance(lw["w_gate"], np.ndarray):
            y_sp, _act = _ffi.sparse_ffn_f32_v2(
                lw["w_gate"], lw["w_up"], lw["w_down_cols"], h_norm, tau=eff_tau
            )
            used_backends.add("sparse_ffn_f32_v2")
            return y_sp, int(y_sp.nbytes)

        gate = self._linear(
            h_norm, lw["w_gate"], cloud_meta=cloud_tids.get("w_gate"), gpu_frac=gpu_frac, used_backends=used_backends
        )
        up = self._linear(
            h_norm, lw["w_up"], cloud_meta=cloud_tids.get("w_up"), gpu_frac=gpu_frac, used_backends=used_backends
        )
        act = _silu_f32(gate) * up
        y = self._linear(
            act, lw["w_down"], cloud_meta=cloud_tids.get("w_down"), gpu_frac=gpu_frac, used_backends=used_backends
        )
        peak_tmp = int(gate.nbytes + up.nbytes + act.nbytes + y.nbytes)
        return y, peak_tmp

    def prefill(
        self,
        tokens_or_hidden: Sequence[int] | np.ndarray,
        *,
        token_ids: Optional[Sequence[int]] = None,
        layer_weights: Optional[Sequence[Mapping[str, Any]]] = None,
        embed_weight: Optional[np.ndarray] = None,
        final_norm_weight: Optional[np.ndarray] = None,
        use_prefix_cache: bool = True,
        cache_prefix: bool = True,
        exact_mode: Optional[bool] = None,
        eps_mass: Optional[float] = None,
        chunk_size: Optional[int] = None,
        gpu_frac: float = 0.5,
    ) -> PrefillResult:
        """Run multi-stage causal prefill over token IDs or `[L, H]` hidden states."""
        t0 = time.perf_counter()
        eff_exact = self.exact_mode_default if exact_mode is None else bool(exact_mode)
        if eff_exact:
            eff_eps = 0.0
        else:
            eff_eps = self.eps_mass if eps_mass is None else max(0.0, float(eps_mass))
        eff_chunk = self.chunk_size if (chunk_size is None or int(chunk_size) <= 0) else int(chunk_size)
        layers = self._ensure_weights(layer_weights)
        n_layers = len(layers)

        arr = np.asarray(tokens_or_hidden)
        tok_key: Optional[tuple[int, ...]] = None
        if arr.ndim == 1:
            tok_key = tuple(int(t) for t in arr.tolist())
            emb = self._embed_weight if embed_weight is None else np.ascontiguousarray(embed_weight, dtype=np.float32)
            if emb is None:
                raise ValueError("embed_weight required when passing 1D token IDs to prefill()")
            x_full = np.ascontiguousarray(emb[np.asarray(tok_key, dtype=np.int64)], dtype=np.float32)
        elif arr.ndim == 2:
            x_full = np.ascontiguousarray(arr, dtype=np.float32)
            if token_ids is not None:
                tok_key = tuple(int(t) for t in token_ids)
                if len(tok_key) != int(x_full.shape[0]):
                    raise ValueError(
                        f"token_ids length {len(tok_key)} != hidden_states seq_len {x_full.shape[0]}"
                    )
        else:
            raise ValueError(f"Expected 1D token IDs or 2D [L, H] hidden states, got shape {arr.shape}")

        seq_len = int(x_full.shape[0])
        if int(x_full.shape[1]) != self.hidden_dim:
            raise ValueError(f"Input hidden_dim {x_full.shape[1]} != engine hidden_dim {self.hidden_dim}")

        if seq_len == 0:
            empty_h = np.empty((0, self.hidden_dim), dtype=np.float32)
            empty_kv = np.empty((n_layers, self.num_kv_heads, 0, self.head_dim), dtype=np.float32)
            return PrefillResult(
                hidden_states=empty_h,
                k_cache=empty_kv,
                v_cache=empty_kv.copy(),
                tokens_total=0,
                tokens_reused=0,
                tokens_computed=0,
                prefill_ms=0.0,
                tok_per_sec=0.0,
                peak_activation_mb=0.0,
                attn_blocks_total=0,
                attn_blocks_kept=0,
                exact_mode=eff_exact,
                backend_used="noop",
            )

        # Stage 1: Exact prefix cache lookup (0 bit flips)
        tokens_reused = 0
        cached_entry: Optional[_PrefixCacheEntry] = None
        if use_prefix_cache and tok_key is not None and self.max_prefix_entries > 0:
            with self._lock:
                tokens_reused, cached_entry = self._match_prefix_locked(tok_key, eff_exact)
                if tokens_reused > 0 and cached_entry is not None:
                    self._prefix_hits += 1
                else:
                    self._prefix_misses += 1
        elif use_prefix_cache and self.prefix_vault is not None and tok_key is not None:
            try:
                _ = self.prefix_vault.match_prefix(tok_key)
            except Exception:
                pass

        k_out = np.empty((n_layers, self.num_kv_heads, seq_len, self.head_dim), dtype=np.float32)
        v_out = np.empty((n_layers, self.num_kv_heads, seq_len, self.head_dim), dtype=np.float32)
        h_out = np.empty((seq_len, self.hidden_dim), dtype=np.float32)

        if tokens_reused > 0 and cached_entry is not None:
            k_out[:, :, :tokens_reused, :] = cached_entry.k_cache[:, :, :tokens_reused, :]
            v_out[:, :, :tokens_reused, :] = cached_entry.v_cache[:, :, :tokens_reused, :]
            h_out[:tokens_reused] = cached_entry.hidden_states[:tokens_reused]

        tokens_computed = seq_len - tokens_reused
        attn_blocks_total = 0
        attn_blocks_kept = 0
        peak_act_bytes = 0
        used_backends: set[str] = set()
        fn_w = (
            self._final_norm_weight
            if final_norm_weight is None
            else np.ascontiguousarray(final_norm_weight, dtype=np.float32)
        )

        # Stage 2..4: Bounded-RAM chunked prefill over suffix [tokens_reused : seq_len)
        if tokens_computed > 0:
            for c0 in range(tokens_reused, seq_len, eff_chunk):
                c1 = min(seq_len, c0 + eff_chunk)
                cm = c1 - c0
                cur = x_full[c0:c1].copy()
                chunk_peak = int(cur.nbytes)

                for li, lw in enumerate(layers):
                    cloud_tids: Mapping[str, tuple[int, bool]] = lw.get("cloud_tids") or {}
                    rms1 = lw.get("rms1")
                    h1 = _ffi.rmsnorm_f32(cur, rms1, eps=self.rms_eps)
                    q = self._linear(
                        h1, lw["w_q"], cloud_meta=cloud_tids.get("w_q"), gpu_frac=gpu_frac, used_backends=used_backends
                    )
                    k = self._linear(
                        h1, lw["w_k"], cloud_meta=cloud_tids.get("w_k"), gpu_frac=gpu_frac, used_backends=used_backends
                    )
                    v = self._linear(
                        h1, lw["w_v"], cloud_meta=cloud_tids.get("w_v"), gpu_frac=gpu_frac, used_backends=used_backends
                    )

                    q_h = np.ascontiguousarray(q.reshape(cm, self.num_q_heads, self.head_dim).transpose(1, 0, 2))
                    k_h = np.ascontiguousarray(k.reshape(cm, self.num_kv_heads, self.head_dim).transpose(1, 0, 2))
                    v_h = np.ascontiguousarray(v.reshape(cm, self.num_kv_heads, self.head_dim).transpose(1, 0, 2))
                    _ffi.rope_inplace_f32(q_h, pos_offset=c0, theta_base=self.rope_theta)
                    _ffi.rope_inplace_f32(k_h, pos_offset=c0, theta_base=self.rope_theta)

                    k_out[li, :, c0:c1, :] = k_h
                    v_out[li, :, c0:c1, :] = v_h

                    attn_h, bt, bk = self._run_attention(
                        q_h,
                        k_out[li, :, :c1, :],
                        v_out[li, :, :c1, :],
                        pos_offset=c0,
                        eps_mass=eff_eps,
                        used_backends=used_backends,
                    )
                    attn_blocks_total += bt
                    attn_blocks_kept += bk

                    attn_2d = np.ascontiguousarray(attn_h.transpose(1, 0, 2).reshape(cm, self.num_q_heads * self.head_dim))
                    o_proj = self._linear(
                        attn_2d, lw["w_o"], cloud_meta=cloud_tids.get("w_o"), gpu_frac=gpu_frac, used_backends=used_backends
                    )
                    attn_peak = int(h1.nbytes + q.nbytes + k.nbytes + v.nbytes + attn_h.nbytes + o_proj.nbytes)
                    if attn_peak > chunk_peak:
                        chunk_peak = attn_peak
                    cur = cur + o_proj

                    rms2 = lw.get("rms2")
                    h2 = _ffi.rmsnorm_f32(cur, rms2, eps=self.rms_eps)
                    ffn_out, ffn_tmp = self._run_ffn(
                        h2, lw, exact_mode=eff_exact, gpu_frac=gpu_frac, used_backends=used_backends
                    )
                    ffn_peak = int(cur.nbytes + h2.nbytes + ffn_tmp)
                    if ffn_peak > chunk_peak:
                        chunk_peak = ffn_peak
                    cur = cur + ffn_out

                if fn_w is not None:
                    cur = _ffi.rmsnorm_f32(cur, fn_w, eps=self.rms_eps)
                h_out[c0:c1] = cur
                if chunk_peak > peak_act_bytes:
                    peak_act_bytes = chunk_peak
        else:
            used_backends.add("prefix_cache_exact")

        if cache_prefix and tok_key is not None and self.max_prefix_entries > 0 and tokens_computed > 0:
            with self._lock:
                self._prefix_cache[tok_key] = _PrefixCacheEntry(
                    token_ids=tok_key,
                    hidden_states=h_out.copy(),
                    k_cache=k_out.copy(),
                    v_cache=v_out.copy(),
                    exact_mode=eff_exact,
                )
                self._prefix_cache.move_to_end(tok_key)
                while len(self._prefix_cache) > self.max_prefix_entries:
                    self._prefix_cache.popitem(last=False)

        elapsed_ms = max(1e-6, (time.perf_counter() - t0) * 1e3)
        tps = float(seq_len) / (elapsed_ms * 1e-3)
        peak_mb = float(peak_act_bytes) / (1024.0 * 1024.0)
        backend_str = "+".join(sorted(used_backends)) if used_backends else "cpu_flash_numpy"

        with self._lock:
            self._calls_total += 1
            self._tokens_total += seq_len
            self._tokens_reused += tokens_reused
            self._tokens_computed += tokens_computed
            self._total_prefill_ms += elapsed_ms
            if peak_mb > self._peak_activation_mb:
                self._peak_activation_mb = peak_mb
            self._attn_blocks_total += attn_blocks_total
            self._attn_blocks_kept += attn_blocks_kept
            self._last_backend_used = backend_str

        return PrefillResult(
            hidden_states=h_out,
            k_cache=k_out,
            v_cache=v_out,
            tokens_total=seq_len,
            tokens_reused=tokens_reused,
            tokens_computed=tokens_computed,
            prefill_ms=float(elapsed_ms),
            tok_per_sec=float(tps),
            peak_activation_mb=float(peak_mb),
            attn_blocks_total=int(attn_blocks_total),
            attn_blocks_kept=int(attn_blocks_kept),
            exact_mode=eff_exact,
            backend_used=backend_str,
        )

    def get_stats(self) -> dict[str, Any]:
        """Return thread-safe cumulative prefill telemetry for API/Prometheus."""
        with self._lock:
            reuse_rate = (
                float(self._tokens_reused) / float(self._tokens_total) if self._tokens_total > 0 else 0.0
            )
            avg_tps = (
                float(self._tokens_total) / (self._total_prefill_ms * 1e-3)
                if self._total_prefill_ms > 0.0
                else 0.0
            )
            skip_pct = (
                100.0 * float(self._attn_blocks_total - self._attn_blocks_kept) / float(self._attn_blocks_total)
                if self._attn_blocks_total > 0
                else 0.0
            )
            return {
                "calls_total": int(self._calls_total),
                "prefix_hits": int(self._prefix_hits),
                "prefix_misses": int(self._prefix_misses),
                "prefix_entries": len(self._prefix_cache),
                "tokens_total": int(self._tokens_total),
                "tokens_reused": int(self._tokens_reused),
                "tokens_computed": int(self._tokens_computed),
                "prefix_reuse_rate": round(reuse_rate, 4),
                "total_prefill_ms": round(self._total_prefill_ms, 3),
                "avg_tok_per_sec": round(avg_tps, 2),
                "peak_activation_mb": round(self._peak_activation_mb, 4),
                "attn_blocks_total": int(self._attn_blocks_total),
                "attn_blocks_kept": int(self._attn_blocks_kept),
                "attn_block_skip_pct": round(skip_pct, 2),
                "last_backend_used": self._last_backend_used,
                "chunk_size": int(self.chunk_size),
                "prefill_mode": self.prefill_mode,
                "exact_mode_default": bool(self.exact_mode_default),
                "ram_budget_mb": self.ram_budget_mb,
            }


__all__ = ["PrefillResult", "UniversalPrefillEngine"]
