"""Optional framework bridges for ``disk_context`` (PyTorch, HuggingFace, NEXUS).

All third-party dependencies (``torch``, ``transformers``, ``nexus``) are
imported lazily so the core ``disk_context`` package requires only ``numpy``
and the Python standard library.
"""

from __future__ import annotations

from .hf_cache import DiskOffloadHFCache, patch_hf_attention_streaming
from .nexus_bridge import NexusDiskSessionAdapter, attach_disk_context_to_session
from .pytorch import PyTorchDiskKVCache

__all__ = [
    "DiskOffloadHFCache",
    "NexusDiskSessionAdapter",
    "PyTorchDiskKVCache",
    "attach_disk_context_to_session",
    "patch_hf_attention_streaming",
]
