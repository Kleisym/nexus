"""PyTorch zero-copy BF16/FP32/FP16 bridge for ``DiskContextStore``.

``torch`` is imported lazily on use so ``disk_context`` has zero hard
dependencies beyond ``numpy`` and the Python standard library.
Compatible with PyTorch <= 2.2 (uses ``torch.int16`` view when ``torch.uint16``
is unsupported) and guards against read-only NumPy arrays.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ..codecs import MODE_BF16_EXACT, bf16_u16_to_f32
from ..engine import DiskContextConfig, DiskContextStore


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorchDiskKVCache requires 'torch' to be installed."
        ) from exc


def _bf16_tensor_to_u16_np(cpu_t: Any, torch: Any) -> np.ndarray:
    """Zero-copy BF16 -> NumPy ``uint16`` compatible with PyTorch <= 2.2."""
    # torch.int16 view works on every PyTorch version; .view(np.uint16) is zero-copy!
    i16_np = cpu_t.view(torch.int16).numpy()
    return i16_np.view(np.uint16)


def _u16_np_to_bf16_tensor(arr: np.ndarray, torch: Any) -> Any:
    """Convert NumPy ``uint16`` BF16 bits to ``torch.bfloat16`` compatible with PyTorch <= 2.2."""
    u16_c = np.ascontiguousarray(arr, dtype=np.uint16)
    if not u16_c.flags.writeable:
        u16_c = u16_c.copy()
    i16_c = u16_c.view(np.int16)
    return torch.from_numpy(i16_c).view(torch.bfloat16)


def tensor_to_numpy_exact(t: Any, *, mode: str) -> tuple[np.ndarray, Any, Any]:
    """Convert a PyTorch tensor to NumPy using zero-copy BF16 bit view on CPU.

    Returns ``(np_array, original_device, original_dtype)``.
    """
    torch = _require_torch()
    dev = t.device
    dt = t.dtype
    cpu_t = t.detach()
    if dev.type != "cpu":
        cpu_t = cpu_t.cpu()
    if not cpu_t.is_contiguous():
        cpu_t = cpu_t.contiguous()

    if dt == torch.bfloat16:
        u16_np = _bf16_tensor_to_u16_np(cpu_t, torch)
        if mode == MODE_BF16_EXACT:
            return u16_np, dev, dt
        return bf16_u16_to_f32(u16_np), dev, dt
    if dt in (torch.float32, torch.float16):
        return cpu_t.numpy(), dev, dt
    return cpu_t.to(torch.float32).numpy(), dev, dt


def numpy_to_tensor_like(arr: np.ndarray, *, device: Any, dtype: Any) -> Any:
    """Convert a NumPy array back to a PyTorch tensor with exact target dtype & device."""
    torch = _require_torch()
    if dtype == torch.bfloat16:
        if arr.dtype == np.uint16:
            t = _u16_np_to_bf16_tensor(arr, torch)
        else:
            f32_c = np.ascontiguousarray(arr, dtype=np.float32)
            if not f32_c.flags.writeable:
                f32_c = f32_c.copy()
            t = torch.from_numpy(f32_c).to(torch.bfloat16)
    else:
        c_arr = np.ascontiguousarray(arr)
        if not c_arr.flags.writeable:
            c_arr = c_arr.copy()
        t = torch.from_numpy(c_arr).to(dtype)
    if device is not None and device.type != "cpu":
        t = t.to(device)
    return t


def _unwrap_single_batch(t: Any, name: str) -> tuple[Any, bool]:
    if t.ndim == 4:
        b = int(t.shape[0])
        if b != 1:
            raise ValueError(
                f"PyTorchDiskKVCache stores a single sequence (B=1); got {name} with batch size B={b}. "
                "Use DiskOffloadHFCache for batched B>1 sequences."
            )
        return t[0], True
    return t, False


class PyTorchDiskKVCache:
    """PyTorch tensor wrapper around ``DiskContextStore`` (handles CPU & CUDA tensors)."""

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        config: Optional[DiskContextConfig] = None,
        *,
        store: Optional[DiskContextStore] = None,
    ) -> None:
        _require_torch()
        self.store = (
            store
            if store is not None
            else DiskContextStore(num_kv_heads=num_kv_heads, head_dim=head_dim, config=config)
        )
        self._owns_store = store is None
        self._last_device: Any = None
        self._last_dtype: Any = None

    @property
    def num_tokens(self) -> int:
        return self.store.num_tokens

    @property
    def num_pages(self) -> int:
        return self.store.num_pages

    def append(
        self,
        key_states: Any,
        value_states: Any,
        *,
        token_ids: Optional[Sequence[int]] = None,
        flush_partial: bool = False,
    ) -> list[int]:
        """Append ``[H_kv, T, D]`` (or ``[B=1, H_kv, T, D]``) PyTorch tensors."""
        k_t, _ = _unwrap_single_batch(key_states, "key_states")
        v_t, _ = _unwrap_single_batch(value_states, "value_states")
        k_np, dev, dt = tensor_to_numpy_exact(k_t, mode=self.store.mode)
        v_np, _, _ = tensor_to_numpy_exact(v_t, mode=self.store.mode)
        self._last_device = dev
        self._last_dtype = dt
        return self.store.append(k_np, v_np, token_ids=token_ids, flush_partial=flush_partial)

    def attend(
        self,
        query_states: Any,
        *,
        eps_mass: Optional[float] = None,
        use_cert_prune: Optional[bool] = None,
        causal: bool = False,
        pos_offset: Optional[int] = None,
        inv_sqrt_d: Optional[float] = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Run streaming disk attention directly for a PyTorch query tensor."""
        q_t, squeeze_b = _unwrap_single_batch(query_states, "query_states")
        q_np, dev, dt = tensor_to_numpy_exact(q_t, mode="fp32_exact")
        out_np, stats = self.store.attend(
            q_np.astype(np.float32, copy=False),
            eps_mass=eps_mass,
            use_cert_prune=use_cert_prune,
            causal=causal,
            pos_offset=pos_offset,
            inv_sqrt_d=inv_sqrt_d,
        )
        out_t = numpy_to_tensor_like(out_np, device=dev, dtype=dt)
        if squeeze_b:
            out_t = out_t.unsqueeze(0)
        return out_t, stats

    def get_page_tensors(
        self, page_idx: int, *, device: Any = None, dtype: Any = None
    ) -> tuple[Any, Any]:
        """Load one page preserving exact raw BF16 ``uint16`` patterns without FP32 roundtrip."""
        torch = _require_torch()
        dev = self._last_device if device is None else device
        dt = self._last_dtype if dtype is None else dtype
        if dt is None:
            dt = torch.float32
        if self.store.mode == MODE_BF16_EXACT and dt == torch.bfloat16:
            k_u16, v_u16 = self.store.get_page_bf16_u16(page_idx)
            return (
                numpy_to_tensor_like(k_u16, device=dev, dtype=dt),
                numpy_to_tensor_like(v_u16, device=dev, dtype=dt),
            )
        k_np, v_np = self.store.get_page_kv(page_idx)
        return (
            numpy_to_tensor_like(k_np, device=dev, dtype=dt),
            numpy_to_tensor_like(v_np, device=dev, dtype=dt),
        )

    def crop(self, max_length: int) -> int:
        return self.store.crop(max_length)

    def compact_tree_slots(self, prefix_len: int, accepted_nodes: Sequence[int]) -> int:
        return self.store.compact_tree_slots(prefix_len, accepted_nodes)

    def clear(self) -> None:
        self.store.clear()

    def seal(self) -> Optional[int]:
        return self.store.seal()

    def prefetch_pages_async(self, page_indices: Sequence[int]) -> int:
        return self.store.prefetch_pages_async(page_indices)

    def compact_vault(
        self,
        *,
        min_dead_ratio: Optional[float] = None,
        verify_crc: bool = True,
        fsync: Optional[bool] = None,
    ) -> dict[str, Any]:
        return self.store.compact_vault(
            min_dead_ratio=min_dead_ratio,
            verify_crc=verify_crc,
            fsync=fsync,
        )

    def flush_to_disk(self) -> None:
        self.store.flush_to_disk()

    def verify_all_crc32(self, *, raise_on_error: bool = False) -> dict[str, Any]:
        return self.store.verify_all_crc32(raise_on_error=raise_on_error)

    def stats(self) -> dict[str, Any]:
        return self.store.stats()

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    def __enter__(self) -> PyTorchDiskKVCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["PyTorchDiskKVCache", "numpy_to_tensor_like", "tensor_to_numpy_exact"]
