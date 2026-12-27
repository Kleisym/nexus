"""HuggingFace ``Cache`` bridge keeping <=1 layer materialized in RAM at once.

Lazily subclasses ``transformers.cache_utils.Cache`` when ``transformers`` is
installed, otherwise falls back cleanly to ``object`` with identical API.
Includes ``patch_hf_attention_streaming(model, cache)`` for true O(1)-RAM
streaming attention across standard transformer attention blocks.
"""

from __future__ import annotations

import contextlib
import functools
from typing import Any, Iterator, Optional

import numpy as np

from ..engine import DiskContextConfig, MultiLayerDiskContext
from .pytorch import numpy_to_tensor_like, tensor_to_numpy_exact

try:
    from transformers.cache_utils import Cache as _HFCacheBase  # type: ignore[import-not-found]

    _HAS_TRANSFORMERS = True
except Exception:
    _HFCacheBase = object  # type: ignore[assignment,misc]
    _HAS_TRANSFORMERS = False


class DiskOffloadHFCache(_HFCacheBase):  # type: ignore[misc]
    """Drop-in HuggingFace KV cache backed by ``MultiLayerDiskContext``.

    Guarantees at most ONE layer's materialized ``(K, V)`` tensor pair is held
    in RAM at a time during standard ``update()`` calls, and zero materialized
    history tensors when running under ``patch_hf_attention_streaming()``.
    """

    def __init__(
        self,
        config: Optional[DiskContextConfig] = None,
        *,
        num_layers: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
    ) -> None:
        # Deliberately bypass transformers 5.x Cache.__init__ which requires
        # pre-built CacheLayerMixin lists, while keeping all expected attributes.
        self.layers: list[Any] = []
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

        # Strictly <= 1 materialized layer held in RAM during non-streaming update()
        self._active_layer_idx: Optional[int] = None
        self._active_kv: Optional[tuple[Any, Any]] = None
        self._last_device: Any = None
        self._last_dtype: Any = None

    def _ensure_contexts(self, batch_size: int, num_kv_heads: int, head_dim: int, layer_idx: int) -> None:
        if self._num_kv_heads is None:
            self._num_kv_heads = int(num_kv_heads)
        if self._head_dim is None:
            self._head_dim = int(head_dim)
        if not self._contexts:
            self._batch_size = int(batch_size)
            n_layers = max(layer_idx + 1, self._num_layers_hint or (layer_idx + 1))
            for bi in range(self._batch_size):
                cfg = self.config
                if self.config.vault_dir is not None and self._batch_size > 1:
                    from dataclasses import replace
                    from pathlib import Path

                    cfg = replace(self.config, vault_dir=Path(self.config.vault_dir) / f"batch_{bi}")
                self._contexts.append(
                    MultiLayerDiskContext(
                        num_layers=n_layers,
                        num_kv_heads=self._num_kv_heads,
                        head_dim=self._head_dim,
                        config=cfg,
                    )
                )
        else:
            # Lazily grow layer list inside existing contexts if needed
            for ctx in self._contexts:
                while len(ctx.layers) <= layer_idx:
                    from ..engine import DiskContextStore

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

        # Keep placeholder layer list length synced for len(cache) checks
        while len(self.layers) <= layer_idx:
            self.layers.append(None)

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
                k_batches.append(np.zeros((store.num_kv_heads, 0, store.head_dim), dtype=np.float32))
                v_batches.append(np.zeros((store.num_kv_heads, 0, store.head_dim), dtype=np.float32))
        k_np = np.stack(k_batches, axis=0)
        v_np = np.stack(v_batches, axis=0)
        k_t = numpy_to_tensor_like(k_np, device=device, dtype=dtype if dtype is not None else torch.float32)
        v_t = numpy_to_tensor_like(v_np, device=device, dtype=dtype if dtype is not None else torch.float32)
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
        """Append incoming ``[B, H_kv, T, D]`` KV states to disk.

        In streaming mode, returns only the incoming chunk without materializing
        history. Outside streaming mode, drops any previous layer's materialized
        tensors first so at most ONE layer is resident in RAM at a time.
        """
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
            for _ in range(rep):
                clone = MultiLayerDiskContext(
                    num_layers=ctx.num_layers,
                    num_kv_heads=ctx.num_kv_heads,
                    head_dim=ctx.head_dim,
                    config=ctx.config if ctx.config.vault_dir is None else _subdir_cfg(ctx.config, len(new_ctxs)),
                )
                for li, src in enumerate(ctx.layers):
                    for pi in range(src.num_pages):
                        kp, vp = src.get_page_kv(pi)
                        clone.layers[li].append(kp, vp)
                new_ctxs.append(clone)
        for ctx in self._contexts:
            ctx.close()
        self._contexts = new_ctxs
        self._batch_size = len(new_ctxs)

    def batch_select_indices(self, indices: Any) -> None:
        self._drop_active_layer()
        idx_list = [int(i) for i in (indices.tolist() if hasattr(indices, "tolist") else indices)]
        keep_set = set(idx_list)
        selected = [self._contexts[i] for i in idx_list]
        for i, ctx in enumerate(self._contexts):
            if i not in keep_set:
                ctx.close()
        self._contexts = selected
        self._batch_size = len(selected)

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


def _subdir_cfg(cfg: DiskContextConfig, idx: int) -> DiskContextConfig:
    from dataclasses import replace
    from pathlib import Path

    assert cfg.vault_dir is not None
    return replace(cfg, vault_dir=Path(cfg.vault_dir) / f"rep_{idx}")


def _find_attention_modules(model: Any) -> list[tuple[int, Any]]:
    mods: list[tuple[int, Any]] = []
    for _name, mod in model.named_modules():
        if all(hasattr(mod, attr) for attr in ("q_proj", "k_proj", "v_proj", "o_proj")):
            li = int(getattr(mod, "layer_idx", len(mods)))
            mods.append((li, mod))
    return mods


@contextlib.contextmanager
def patch_hf_attention_streaming(model: Any, cache: DiskOffloadHFCache) -> Iterator[int]:
    """Reversibly patch standard HF attention modules to call ``cache.attend_streaming()``.

    Yields the number of patched attention modules and restores every original
    ``forward`` method on exit.
    """
    targets = _find_attention_modules(model)
    originals: list[tuple[Any, Any]] = []
    prev_streaming = cache._streaming_active
    cache._streaming_active = True

    def _make_wrapper(layer_idx: int, mod: Any, orig_forward: Any) -> Any:
        @functools.wraps(orig_forward)
        def _streaming_forward(
            hidden_states: Any,
            *args: Any,
            attention_mask: Any = None,
            position_ids: Any = None,
            past_key_value: Any = None,
            past_key_values: Any = None,
            use_cache: bool = True,
            **kwargs: Any,
        ) -> Any:
            active_cache = past_key_value if past_key_value is not None else past_key_values
            if active_cache is not cache or not use_cache:
                return orig_forward(
                    hidden_states,
                    *args,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    **kwargs,
                )
            bsz, q_len, _ = hidden_states.shape
            head_dim = int(getattr(mod, "head_dim", mod.q_proj.out_features // max(1, getattr(mod, "num_heads", 1))))
            num_heads = int(mod.q_proj.out_features // max(1, head_dim))
            num_kv_heads = int(mod.k_proj.out_features // max(1, head_dim))

            q = mod.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
            k = mod.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
            v = mod.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
            scaling = float(getattr(mod, "scaling", head_dim ** -0.5))

            cache.update(k, v, layer_idx)
            attn_out = cache.attend_streaming(q, layer_idx, causal=True, scaling=scaling)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, num_heads * head_dim)
            return mod.o_proj(attn_out), None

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
