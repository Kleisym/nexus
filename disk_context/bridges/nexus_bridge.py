"""Drop-in ``NexusSession.kv_caches[li]`` adapter for ``disk_context``.

Matches the exact surface used by ``NexusEngine`` and ``NexusSession``:
``append``, ``attend``, ``truncate_to``, ``clear``, ``num_tokens``, ``num_pages``,
``compact_tree_slots``, ``compact_vault``, ``stats``, ``verify_all_crc32``,
``save_vault``, and ``close``, plus O(1) ``memory_bytes`` and
``crc32_checks`` / ``crc32_failures`` counters for ``FidelityCertificate``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..engine import DiskContextConfig, DiskContextStore, MultiLayerDiskContext
from ..lba_vault import SLAB_FILENAME, WAL_FILENAME
from ..radix_tree import RADIX_FILENAME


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
            cfg = (
                config
                if config is not None
                else DiskContextConfig.zero_ram_exact(kv_mode=mode, page_size=page_size)
            )
            self.store = DiskContextStore(
                num_kv_heads=num_kv_heads, head_dim=head_dim, config=cfg
            )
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
        """O(1) resident RAM bytes (no ``os.stat()`` or page scan inside hot paths)."""
        s = self.store
        tail_b = 0
        if s._tail_k is not None and s._tail_v is not None:
            tail_b = int(s._tail_k.nbytes + s._tail_v.nbytes)
        l1_b = 0
        if s._l1:
            # Estimate O(1) using first entry geometry x count when L1 active
            k0, v0 = next(iter(s._l1.values()))
            l1_b = int((k0.nbytes + v0.nbytes) * len(s._l1))
        return int(l1_b + s._l2_used_bytes + tail_b)

    @property
    def fp16_equiv_bytes(self) -> int:
        return self.num_tokens * self.num_kv_heads * self.head_dim * 4

    def append(
        self,
        k: np.ndarray,
        v: np.ndarray,
        *,
        token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.store.append(k, v, token_ids=token_ids)

    def attend(
        self,
        q_f32: np.ndarray,
        *,
        eps_mass: Optional[float] = None,
        use_cert_prune: Optional[bool] = None,
        causal: bool = False,
        pos_offset: Optional[int] = None,
        query_pos: Optional[int] = None,
        token_ids: Optional[Sequence[int]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _ = token_ids  # accepted for parity with session callers
        eff_pos_offset = query_pos if (pos_offset is None and query_pos is not None) else pos_offset
        out, stats = self.store.attend(
            q_f32,
            eps_mass=eps_mass,
            use_cert_prune=use_cert_prune,
            causal=causal,
            pos_offset=eff_pos_offset,
        )
        stats.setdefault("crc32_checks", self.crc32_checks)
        stats.setdefault("crc32_failures", self.crc32_failures)
        stats.setdefault("memory_bytes", self.memory_bytes)
        stats.setdefault("fp16_equiv_bytes", self.fp16_equiv_bytes)
        return out, stats

    def truncate_to(self, n_tokens: int) -> int:
        return self.store.crop(int(n_tokens))

    def clear(self) -> None:
        self.store.clear()

    def compact_tree_slots(self, prefix_len: int, accepted_nodes: Sequence[int]) -> int:
        return self.store.compact_tree_slots(prefix_len, accepted_nodes)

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

    def save_vault(
        self,
        path: str | os.PathLike[str],
        *,
        compact: bool = False,
    ) -> dict[str, Any]:
        """Flush (optionally compact) and persist a complete vault copy to ``path``."""
        self.store.flush_to_disk()
        if compact:
            self.store.compact_vault(min_dead_ratio=0.0, verify_crc=True, fsync=True)

        src_dir = self.store.vault_dir.resolve()
        dst_dir = Path(path).resolve() if path else src_dir
        copied_files: list[str] = []
        if dst_dir != src_dir:
            dst_dir.mkdir(parents=True, exist_ok=True)
            for fname in (SLAB_FILENAME, WAL_FILENAME, RADIX_FILENAME):
                src_f = src_dir / fname
                if src_f.is_file():
                    dst_f = dst_dir / fname
                    tmp_f = dst_dir / f"{fname}.save.tmp"
                    shutil.copy2(src_f, tmp_f)
                    os.replace(tmp_f, dst_f)
                    copied_files.append(fname)

        return {
            "path": str(dst_dir),
            "vault_dir": str(src_dir),
            "copied_files": copied_files,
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
    """Replace ``session.kv_caches`` with ``NexusDiskSessionAdapter`` instances sharing one vault.

    Stores ``session._disk_context = multi`` so callers & teardown can cleanly
    close the shared ``MultiLayerDiskContext``.
    """
    eng = session.engine
    n_layers = max(
        1, int(getattr(eng, "num_layers", len(getattr(session, "kv_caches", ())) or 1))
    )
    n_kv_h = int(getattr(eng, "num_kv_heads", 1))
    head_dim = int(getattr(eng, "head_dim", 64))
    page_size = int(getattr(eng, "page_size", 64))
    cfg = config if config is not None else DiskContextConfig.zero_ram_exact(page_size=page_size)
    multi = MultiLayerDiskContext(
        num_layers=n_layers,
        num_kv_heads=n_kv_h,
        head_dim=head_dim,
        config=cfg,
    )
    session._disk_context = multi
    session.kv_caches = [NexusDiskSessionAdapter(store=store) for store in multi.layers]
    session.kv_mode = cfg.kv_mode
    return multi


__all__ = ["NexusDiskSessionAdapter", "attach_disk_context_to_session"]
