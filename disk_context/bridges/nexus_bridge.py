"""Drop-in ``NexusSession.kv_caches[li]`` adapter for ``disk_context``.

Matches the exact surface used by ``NexusEngine`` and ``NexusSession``:
``append``, ``attend``, ``num_tokens``, ``num_pages``, ``compact_tree_slots``,
``stats``, ``verify_all_crc32``, ``save_vault``, and ``close``, plus
``crc32_checks`` / ``crc32_failures`` counters for ``FidelityCertificate``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..engine import DiskContextConfig, DiskContextStore, MultiLayerDiskContext


class NexusDiskSessionAdapter:
    """Drop-in replacement for one ``NexusKvTurbo`` slot in ``NexusSession.kv_caches``."""

    def __init__(
        self,
        num_kv_heads: int = 1,
        head_dim: int = 64,
        page_size: int = 64,
        mode: str = "bf16_exact",
        *,
        config: Optional[DiskContextConfig] = None,
        store: Optional[DiskContextStore] = None,
    ) -> None:
        if store is not None:
            self.store = store
            self._owns_store = False
        else:
            cfg = config if config is not None else DiskContextConfig.zero_ram_exact(
                kv_mode=mode, page_size=page_size
            )
            self.store = DiskContextStore(num_kv_heads=num_kv_heads, head_dim=head_dim, config=cfg)
            self._owns_store = True

    @property
    def num_kv_heads(self) -> int:
        return self.store.num_kv_heads

    @property
    def head_dim(self) -> int:
        return self.store.head_dim

    @property
    def page_size(self) -> int:
        return self.store.page_size

    @property
    def mode(self) -> str:
        return self.store.mode

    @property
    def num_tokens(self) -> int:
        return self.store.num_tokens

    @property
    def num_pages(self) -> int:
        return self.store.num_pages

    @property
    def crc32_checks(self) -> int:
        return self.store.crc32_checks

    @property
    def crc32_failures(self) -> int:
        return self.store.crc32_failures

    @property
    def memory_bytes(self) -> int:
        st = self.store.stats()
        return int(st["l1_bytes"] + st["l2_bytes"] + st["open_tail_bytes"])

    @property
    def fp16_equiv_bytes(self) -> int:
        return self.num_tokens * self.num_kv_heads * self.head_dim * 4

    def append(self, k: np.ndarray, v: np.ndarray) -> None:
        self.store.append(k, v)

    def attend(
        self,
        q_f32: np.ndarray,
        *,
        eps_mass: Optional[float] = None,
        use_cert_prune: Optional[bool] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        out, stats = self.store.attend(
            q_f32,
            eps_mass=eps_mass,
            use_cert_prune=use_cert_prune,
            causal=False,
        )
        # Include counters expected by NexusSession / FidelityCertificate callers
        stats.setdefault("crc32_checks", self.crc32_checks)
        stats.setdefault("crc32_failures", self.crc32_failures)
        stats.setdefault("memory_bytes", self.memory_bytes)
        stats.setdefault("fp16_equiv_bytes", self.fp16_equiv_bytes)
        return out, stats

    def compact_tree_slots(self, prefix_len: int, accepted_nodes: Sequence[int]) -> int:
        return self.store.compact_tree_slots(prefix_len, accepted_nodes)

    def flush_to_disk(self) -> None:
        self.store.flush_to_disk()

    def save_vault(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        """Flush live slab & WAL and report vault location metadata."""
        self.store.flush_to_disk()
        return {
            "path": str(Path(path) if path else self.store.vault_dir),
            "vault_dir": str(self.store.vault_dir),
            "pages": self.num_pages,
            "tokens": self.num_tokens,
            "format": "kv29_lba",
        }

    def verify_all_crc32(self, *, raise_on_error: bool = False) -> dict[str, Any]:
        return self.store.verify_all_crc32(raise_on_error=raise_on_error)

    def stats(self) -> dict[str, Any]:
        st = self.store.stats()
        st["crc32_checks"] = self.crc32_checks
        st["crc32_failures"] = self.crc32_failures
        return st

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    def __enter__(self) -> NexusDiskSessionAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def attach_disk_context_to_session(
    session: Any,
    config: Optional[DiskContextConfig] = None,
) -> MultiLayerDiskContext:
    """Replace ``session.kv_caches`` with ``NexusDiskSessionAdapter`` instances sharing one vault."""
    eng = session.engine
    n_layers = max(1, int(getattr(eng, "num_layers", len(getattr(session, "kv_caches", ())) or 1)))
    n_kv_h = int(getattr(eng, "num_kv_heads", 1))
    head_dim = int(getattr(eng, "head_dim", 64))
    page_size = int(getattr(eng, "page_size", 64))
    cfg = (
        config
        if config is not None
        else DiskContextConfig.zero_ram_exact(page_size=page_size)
    )
    multi = MultiLayerDiskContext(
        num_layers=n_layers,
        num_kv_heads=n_kv_h,
        head_dim=head_dim,
        config=cfg,
    )
    session.kv_caches = [NexusDiskSessionAdapter(store=store) for store in multi.layers]
    session.kv_mode = cfg.kv_mode
    return multi


__all__ = ["NexusDiskSessionAdapter", "attach_disk_context_to_session"]
