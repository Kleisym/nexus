"""PyTorch zero-copy BF16/FP32/FP16 bridge for ``DiskContextStore``.

``torch`` is imported lazily on use so ``disk_context`` has zero hard
dependencies beyond ``numpy`` and the Python standard library.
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


def tensor_to_numpy_exact(t: Any, *, mode: str) -> tuple[np.ndarray, Any, Any]:
    """Convert a PyTorch tensor to NumPy using zero-copy BF16 uint16 view on CPU.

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
        # Zero-copy uint16 bit view on CPU for bit-exact BF16 storage
        u16_np = cpu_t.view(torch.uint16).numpy()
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
            t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.uint16)).view(torch.bfloat16)
        else:
            t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(torch.bfloat16)
    else:
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype)
    if device is not None and device.type != "cpu":
        t = t.to(device)
    return t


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
        k_t = key_states[0] if key_states.ndim == 4 and key_states.shape[0] == 1 else key_states
        v_t = value_states[0] if value_states.ndim == 4 and value_states.shape[0] == 1 else value_states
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
        squeeze_b = False
        q_t = query_states
        if q_t.ndim == 4 and q_t.shape[0] == 1:
            q_t = q_t[0]
            squeeze_b = True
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

    def get_page_tensors(self, page_idx: int, *, device: Any = None, dtype: Any = None) -> tuple[Any, Any]:
        k_np, v_np = self.store.get_page_kv(page_idx)
        dev = self._last_device if device is None else device
        dt = self._last_dtype if dtype is None else dtype
        torch = _require_torch()
        if dt is None:
            dt = torch.float32
        return (
            numpy_to_tensor_like(k_np, device=dev, dtype=dt),
            numpy_to_tensor_like(v_np, device=dev, dtype=dt),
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
