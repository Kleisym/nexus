"""HuggingFace ``Cache`` bridge keeping <=1 layer materialized in RAM at once.

Lazily subclasses ``transformers.cache_utils.Cache`` when ``transformers`` is
installed, otherwise falls back cleanly to ``object`` with identical API.
Includes ``patch_hf_attention_streaming(model, cache)`` supporting RoPE,
``q_norm``/``k_norm``, ``attention_mask``, ``past_key_values`` (``transformers>=4.49``),
and 2-tuple vs 3-tuple return arity.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from ..codecs import MODE_BF16_EXACT
from ..engine import DiskContextConfig, DiskContextStore, MultiLayerDiskContext
from .pytorch import numpy_to_tensor_like, tensor_to_numpy_exact

try:
    from transformers.cache_utils import Cache as _HFCacheBase  # type: ignore[import-not-found]

    _HAS_TRANSFORMERS = True
except Exception:
    _HFCacheBase = object  # type: ignore[assignment,misc]
    _HAS_TRANSFORMERS = False


class _LayerProxy:
    """Minimal proxy object stored in ``self.layers`` so HF helpers see real attributes."""

    __slots__ = ("cache", "layer_idx", "is_sliding")

    def __init__(self, cache: DiskOffloadHFCache, layer_idx: int) -> None:
        self.cache = cache
        self.layer_idx = int(layer_idx)
        self.is_sliding = False

    def get_seq_length(self) -> int:
        return self.cache.get_seq_length(self.layer_idx)

    def get_max_cache_shape(self) -> int:
        return -1

    @property
    def is_initialized(self) -> bool:
        return self.get_seq_length() > 0


def _subdir_cfg(cfg: DiskContextConfig, tag: str) -> DiskContextConfig:
    assert cfg.vault_dir is not None
    return replace(cfg, vault_dir=Path(cfg.vault_dir) / tag)


def _clone_context(src_ctx: MultiLayerDiskContext, tag: str) -> MultiLayerDiskContext:
    """Clone a ``MultiLayerDiskContext`` (BLAKE2b-128 dedup shares identical slab blocks!)."""
    cfg = src_ctx.config if src_ctx.config.vault_dir is None else _subdir_cfg(src_ctx.config, tag)
    clone = MultiLayerDiskContext(
        num_layers=src_ctx.num_layers,
        num_kv_heads=src_ctx.num_kv_heads,
        head_dim=src_ctx.head_dim,
        config=cfg,
    )
    for li, src in enumerate(src_ctx.layers):
        for pi in range(src.num_pages):
            if src.mode == MODE_BF16_EXACT:
                ku, vu = src.get_page_bf16_u16(pi)
                clone.layers[li].append(ku, vu)
            else:
                kp, vp = src.get_page_kv(pi)
                clone.layers[li].append(kp, vp)
    return clone


class DiskOffloadHFCache(_HFCacheBase):  # type: ignore[misc]
    """Drop-in HuggingFace KV cache backed by ``MultiLayerDiskContext``."""

    def __init__(
        self,
        config: Optional[DiskContextConfig] = None,
        *,
        num_layers: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
    ) -> None:
        self.layers: list[_LayerProxy] = []
        self.layer_class_to_replicate: Any = None
        self.offloading: bool = False
        self.only_non_sliding: bool = True

        self.config = config if config is not None else DiskContextConfig.zero_ram_exact()
        self._num_layers_hint = int(num_layers) if num_layers is not None else None
        self._num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else None
        self._head_dim = int(head_dim) if head_dim is not None else None
        self._batch_size: int = 1
        self._contexts: list[MultiLayerDiskContext] = []
        self._streaming_active: bool = False
        self._clone_seq: int = 0

        self._active_layer_idx: Optional[int] = None
        self._active_kv: Optional[tuple[Any, Any]] = None
        self._last_device: Any = None
        self._last_dtype: Any = None

    def _ensure_contexts(
        self, batch_size: int, num_kv_heads: int, head_dim: int, layer_idx: int
    ) -> None:
        if self._num_kv_heads is None:
            self._num_kv_heads = int(num_kv_heads)
        if self._head_dim is None:
            self._head_dim = int(head_dim)
        bsz = int(batch_size)
        if not self._contexts:
            self._batch_size = bsz
            n_layers = max(layer_idx + 1, self._num_layers_hint or (layer_idx + 1))
            for bi in range(self._batch_size):
                cfg = self.config
                if self.config.vault_dir is not None and self._batch_size > 1:
                    cfg = _subdir_cfg(self.config, f"batch_{bi}")
                self._contexts.append(
                    MultiLayerDiskContext(
                        num_layers=n_layers,
                        num_kv_heads=self._num_kv_heads,
                        head_dim=self._head_dim,
                        config=cfg,
                    )
                )
        else:
            if bsz != self._batch_size:
                raise ValueError(
                    f"DiskOffloadHFCache batch size changed mid-session: "
                    f"existing={self._batch_size}, incoming={bsz}. Call reset() or create a new cache."
                )
            for ctx in self._contexts:
                while len(ctx.layers) <= layer_idx:
                    new_li = len(ctx.layers)
                    ctx.layers.append(
                        DiskContextStore(
                            num_kv_heads=ctx.num_kv_heads,
                            head_dim=ctx.head_dim,
                            config=ctx.config,
                            layer_idx=new_li,
                            vault=ctx.vault,
                            radix=ctx.radix,
                            executor=ctx.executor,
                        )
                    )
                    ctx.num_layers = len(ctx.layers)

        while len(self.layers) <= layer_idx:
            self.layers.append(_LayerProxy(self, len(self.layers)))

    def _drop_active_layer(self) -> None:
        self._active_layer_idx = None
        self._active_kv = None

    def _materialize_layer(self, layer_idx: int, *, device: Any, dtype: Any) -> tuple[Any, Any]:
        import torch  # type: ignore[import-not-found]

        k_batches = []
        v_batches = []
        for ctx in self._contexts:
            store = ctx.layers[layer_idx]
            ks: list[np.ndarray] = []
            vs: list[np.ndarray] = []
            for pi in range(store.num_pages):
                kp, vp = store.get_page_kv(pi)
                ks.append(kp)
                vs.append(vp)
            if ks:
                k_batches.append(np.concatenate(ks, axis=1))
                v_batches.append(np.concatenate(vs, axis=1))
            else:
                k_batches.append(
                    np.zeros((store.num_kv_heads, 0, store.head_dim), dtype=np.float32)
                )
                v_batches.append(
                    np.zeros((store.num_kv_heads, 0, store.head_dim), dtype=np.float32)
                )
        k_np = np.stack(k_batches, axis=0)
        v_np = np.stack(v_batches, axis=0)
        k_t = numpy_to_tensor_like(
            k_np, device=device, dtype=dtype if dtype is not None else torch.float32
        )
        v_t = numpy_to_tensor_like(
            v_np, device=device, dtype=dtype if dtype is not None else torch.float32
        )
        self._active_layer_idx = layer_idx
        self._active_kv = (k_t, v_t)
        return k_t, v_t

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, Any]:
        """Append incoming ``[B, H_kv, T, D]`` KV states to disk."""
        B, H_kv, _T, D = (int(x) for x in key_states.shape)
        self._ensure_contexts(B, H_kv, D, layer_idx)
        self._drop_active_layer()

        k_np_all, dev, dt = tensor_to_numpy_exact(key_states, mode=self.config.kv_mode)
        v_np_all, _, _ = tensor_to_numpy_exact(value_states, mode=self.config.kv_mode)
        self._last_device = dev
        self._last_dtype = dt

        for bi in range(B):
            self._contexts[bi].layers[layer_idx].append(k_np_all[bi], v_np_all[bi])

        if self._streaming_active:
            return key_states, value_states
        return self._materialize_layer(layer_idx, device=dev, dtype=dt)

    def attend_streaming(
        self,
        query_states: Any,
        layer_idx: int,
        *,
        causal: bool = True,
        scaling: Optional[float] = None,
        eps_mass: Optional[float] = None,
        use_cert_prune: Optional[bool] = None,
    ) -> Any:
        """Execute double-buffered O(1)-RAM streaming attention for ``[B, H_q, Q, D]`` queries."""
        self._drop_active_layer()
        B = int(query_states.shape[0])
        if not self._contexts or layer_idx >= len(self._contexts[0].layers):
            import torch  # type: ignore[import-not-found]

            return torch.zeros_like(query_states)
        if B != self._batch_size:
            raise ValueError(
                f"attend_streaming batch size mismatch: cache={self._batch_size}, query={B}"
            )
        q_np_all, dev, dt = tensor_to_numpy_exact(query_states, mode="fp32_exact")
        outs = []
        for bi in range(B):
            out_b, _ = self._contexts[bi].layers[layer_idx].attend(
                q_np_all[bi].astype(np.float32, copy=False),
                causal=causal,
                inv_sqrt_d=scaling,
                eps_mass=eps_mass,
                use_cert_prune=use_cert_prune,
            )
            outs.append(out_b)
        out_np = np.stack(outs, axis=0)
        return numpy_to_tensor_like(out_np, device=dev, dtype=dt)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if not self._contexts or layer_idx >= len(self._contexts[0].layers):
            return 0
        return self._contexts[0].layers[layer_idx].num_tokens

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self.get_seq_length(layer_idx) + int(query_length), 0

    def crop(self, max_length: int) -> None:
        self._drop_active_layer()
        for ctx in self._contexts:
            for store in ctx.layers:
                store.crop(int(max_length))

    def batch_repeat_interleave(self, repeats: int) -> None:
        self._drop_active_layer()
        rep = max(1, int(repeats))
        if rep == 1 or not self._contexts:
            return
        new_ctxs: list[MultiLayerDiskContext] = []
        for ctx in self._contexts:
            new_ctxs.append(ctx)
            for _ in range(rep - 1):
                self._clone_seq += 1
                new_ctxs.append(_clone_context(ctx, f"rep_{self._clone_seq}"))
        self._contexts = new_ctxs
        self._batch_size = len(new_ctxs)

    def batch_select_indices(self, indices: Any) -> None:
        """Select (and deep-clone duplicates of) batch slots cleanly without aliasing contexts."""
        self._drop_active_layer()
        idx_list = [int(i) for i in (indices.tolist() if hasattr(indices, "tolist") else indices)]
        seen_orig: set[int] = set()
        selected: list[MultiLayerDiskContext] = []
        for idx in idx_list:
            if idx < 0 or idx >= len(self._contexts):
                raise IndexError(f"Batch index {idx} out of range (batch_size={len(self._contexts)})")
            if idx not in seen_orig:
                seen_orig.add(idx)
                selected.append(self._contexts[idx])
            else:
                # Deep-clone duplicate indices (identical blocks deduplicate via BLAKE2b-128!)
                self._clone_seq += 1
                selected.append(_clone_context(self._contexts[idx], f"sel_{self._clone_seq}"))
        for i, ctx in enumerate(self._contexts):
            if i not in seen_orig:
                ctx.close()
        self._contexts = selected
        self._batch_size = len(selected)

    def compact_vault(
        self,
        *,
        min_dead_ratio: Optional[float] = None,
        verify_crc: bool = True,
        fsync: Optional[bool] = None,
    ) -> list[dict[str, Any]]:
        return [
            ctx.compact_vault(min_dead_ratio=min_dead_ratio, verify_crc=verify_crc, fsync=fsync)
            for ctx in self._contexts
        ]

    def reset(self) -> None:
        self._drop_active_layer()
        for ctx in self._contexts:
            for store in ctx.layers:
                store.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "batch_size": self._batch_size,
            "has_transformers_base": _HAS_TRANSFORMERS,
            "active_materialized_layers": 1 if self._active_kv is not None else 0,
            "streaming_active": self._streaming_active,
            "contexts": [ctx.stats() for ctx in self._contexts],
        }

    def close(self) -> None:
        self._drop_active_layer()
        for ctx in self._contexts:
            ctx.close()
        self._contexts.clear()

    def __enter__(self) -> DiskOffloadHFCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _find_attention_modules(model: Any) -> list[tuple[int, Any]]:
    mods: list[tuple[int, Any]] = []
    for _name, mod in model.named_modules():
        if all(hasattr(mod, attr) for attr in ("q_proj", "k_proj", "v_proj", "o_proj")):
            li = int(getattr(mod, "layer_idx", len(mods)))
            mods.append((li, mod))
    return mods


def _resolve_apply_rotary(mod: Any) -> Any:
    mod_py = inspect.getmodule(type(mod))
    if mod_py is not None:
        fn = getattr(mod_py, "apply_rotary_pos_emb", None)
        if callable(fn):
            return fn
    return None


@contextlib.contextmanager
def patch_hf_attention_streaming(model: Any, cache: DiskOffloadHFCache) -> Iterator[int]:
    """Reversibly patch standard HF attention modules to call ``cache.attend_streaming()``.

    Handles RoPE (``apply_rotary_pos_emb`` when present), ``q_norm``/``k_norm``,
    ``attention_mask``, ``past_key_values`` (``transformers>=4.49``), and preserves
    2-tuple vs 3-tuple return arity. Yields the number of patched modules.
    """
    targets = _find_attention_modules(model)
    originals: list[tuple[Any, Any]] = []
    prev_streaming = cache._streaming_active
    cache._streaming_active = True

    def _make_wrapper(layer_idx: int, mod: Any, orig_forward: Any) -> Any:
        apply_rope = _resolve_apply_rotary(mod)
        sig = None
        try:
            sig = inspect.signature(orig_forward)
        except (TypeError, ValueError):
            sig = None
        accepts_pkvs = sig is not None and "past_key_values" in sig.parameters
        accepts_pkv = sig is not None and "past_key_value" in sig.parameters
        returns_3 = False
        ann = getattr(orig_forward, "__annotations__", {}).get("return", "")
        if "tuple" in str(ann).lower() and str(ann).count(",") >= 2:
            returns_3 = True

        @functools.wraps(orig_forward)
        def _streaming_forward(
            hidden_states: Any,
            position_embeddings: Any = None,
            attention_mask: Any = None,
            past_key_values: Any = None,
            *args: Any,
            past_key_value: Any = None,
            position_ids: Any = None,
            use_cache: bool = True,
            output_attentions: bool = False,
            **kwargs: Any,
        ) -> Any:
            active_cache = (
                past_key_values
                if past_key_values is not None
                else past_key_value
            )
            # Fall back cleanly when cache differs, cache disabled, or custom mask / attention weights requested
            if (
                active_cache is not cache
                or not use_cache
                or output_attentions
                or attention_mask is not None
            ):
                call_kwargs = dict(kwargs)
                if position_embeddings is not None:
                    call_kwargs["position_embeddings"] = position_embeddings
                if attention_mask is not None:
                    call_kwargs["attention_mask"] = attention_mask
                if position_ids is not None:
                    call_kwargs["position_ids"] = position_ids
                if accepts_pkvs and past_key_values is not None:
                    call_kwargs["past_key_values"] = past_key_values
                elif accepts_pkv and active_cache is not None:
                    call_kwargs["past_key_value"] = active_cache
                elif past_key_values is not None:
                    call_kwargs["past_key_values"] = past_key_values
                call_kwargs["use_cache"] = use_cache
                if output_attentions:
                    call_kwargs["output_attentions"] = output_attentions
                return orig_forward(hidden_states, *args, **call_kwargs)

            bsz, q_len, _ = hidden_states.shape
            head_dim = int(
                getattr(
                    mod,
                    "head_dim",
                    mod.q_proj.out_features // max(1, getattr(mod, "num_heads", 1)),
                )
            )
            num_heads = int(mod.q_proj.out_features // max(1, head_dim))
            num_kv_heads = int(mod.k_proj.out_features // max(1, head_dim))

            q = mod.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim)
            k = mod.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
            v = mod.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)

            # Optional QK RMSNorm (generic transformer style)
            q_norm = getattr(mod, "q_norm", None)
            k_norm = getattr(mod, "k_norm", None)
            if callable(q_norm):
                q = q_norm(q)
            if callable(k_norm):
                k = k_norm(k)

            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # Apply RoPE if available (uses module apply_rotary_pos_emb or standard half-split fallback)
            def _apply_rope_fallback(qt: Any, kt: Any, cos_t: Any, sin_t: Any) -> tuple[Any, Any]:
                import torch  # noqa: PLC0415

                def _rot_half(x: Any) -> Any:
                    half = x.shape[-1] // 2
                    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)
                if cos_t.ndim == 3:
                    cos_t = cos_t.unsqueeze(1)
                    sin_t = sin_t.unsqueeze(1)
                return (
                    qt * cos_t + _rot_half(qt) * sin_t,
                    kt * cos_t + _rot_half(kt) * sin_t,
                )

            if position_embeddings is not None:
                cos, sin = position_embeddings
                q, k = apply_rope(q, k, cos, sin) if callable(apply_rope) else _apply_rope_fallback(q, k, cos, sin)
            elif hasattr(mod, "rotary_emb") and position_ids is not None:
                cos, sin = mod.rotary_emb(hidden_states, position_ids)
                q, k = apply_rope(q, k, cos, sin) if callable(apply_rope) else _apply_rope_fallback(q, k, cos, sin)

            scaling = float(getattr(mod, "scaling", head_dim ** -0.5))
            cache.update(k, v, layer_idx)
            attn_out = cache.attend_streaming(q, layer_idx, causal=True, scaling=scaling)
            attn_out = (
                attn_out.transpose(1, 2).contiguous().view(bsz, q_len, num_heads * head_dim)
            )
            out_proj = mod.o_proj(attn_out)
            if returns_3:
                return out_proj, None, cache
            return out_proj, None

        return _streaming_forward

    try:
        for li, mod in targets:
            orig = mod.forward
            originals.append((mod, orig))
            mod.forward = _make_wrapper(li, mod, orig)
        yield len(originals)
    finally:
        for mod, orig in originals:
            mod.forward = orig
        cache._streaming_active = prev_streaming


__all__ = ["DiskOffloadHFCache", "patch_hf_attention_streaming"]
