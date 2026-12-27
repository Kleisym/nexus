# `disk_context` — Standalone Zero-RAM Disk Context Offloader

An optional, self-contained package that keeps model KV context out of RAM on
disk/NVMe with bit-exact lossless storage, per-page CRC32 integrity verification,
a persistent Blake2b-128 Radix Prefix Tree, pre-disk certified Hybrid
Sphere+AABB pruning, and double-buffered `O(1)`-RAM FlashAttention-2 streaming.

- **Hard dependencies:** `numpy` + Python stdlib only.
- **Optional accelerators / bridges:** lazily probes `nexus.native_ffi`,
  `torch`, and `transformers`. Works unchanged if copied standalone.

## Quickstart

```python
import numpy as np
from disk_context import DiskContextConfig, DiskContextStore, f32_to_bf16_u16

cfg = DiskContextConfig.zero_ram_certified(vault_dir="./kv_vault", page_size=64)
with DiskContextStore(num_kv_heads=4, head_dim=64, config=cfg) as store:
    k_u16 = f32_to_bf16_u16(np.random.randn(4, 256, 64).astype(np.float32))
    v_u16 = f32_to_bf16_u16(np.random.randn(4, 256, 64).astype(np.float32))
    store.append(k_u16, v_u16)
    store.flush_to_disk()

    q = np.random.randn(4, 1, 64).astype(np.float32)
    out, stats = store.attend(q, causal=False)
    print(stats["ssd_bypass_pct"], stats["ram_resident_pages"])
```

## Presets

| Preset | `kv_mode` | `ram_pages` | `l2_budget_mb` | `eps_mass` | `use_cert_prune` |
| --- | --- | --- | --- | --- | --- |
| `zero_ram_exact` | `bf16_exact` | `0` | `0.0` | `0.0` | `False` |
| `zero_ram_certified` | `bf16_exact` | `0` | `0.0` | `1e-3` | `True` |
| `tiered_lossless` | `bf16_exact` | `16` | `64.0` | `1e-3` | `True` |
| `tiered_q4_dense` | `fwht_q4` | `16` | `32.0` | `1e-3` | `True` |

## Supported Modes

- `bf16_exact`: 0 bit flips on BF16 tensors; `NXAR_RANS_LOHI` with `RAW_BYPASS` fallback on incompressible data; stats computed on the exact BF16-rounded keys.
- `fp32_exact`: 0 bit flips on IEEE-754 FP32 tensors (exact `hi16` NXAR + `lo16` zlib/`RAW_BYPASS` split).
- `fwht_q4`: FWHT rotation + symmetric group-32 INT4.
- `k8v4`: FWHT rotation + group-32 INT8 keys & INT4 values.
- `int8`: Group-32 symmetric INT8.
- `fp16`: IEEE-754 FP16.

## Architecture

- `codecs.py`: Lossless and quantized page codecs, CRC32 check before decode, hybrid Sphere+AABB pruning, lazy native FFI dispatch.
- `lba_vault.py`: Append-only 64-bit LBA slab (`context.nxkv`, 40-byte `KV29` header) + crash-safe WAL (`index.nxki`, 48-byte `<QIIHBBBBHIQQI` descriptor + 16-byte envelope) with atomic periodic checkpointing, torn-tail truncation, quota LRU eviction, and header+payload CRC32 check on every read.
- `radix_tree.py`: Persistent Blake2b-128 chained block-hash prefix tree (`kv_radix.nxrt`) with pinning and atomic save.
- `engine.py`: `DiskContextConfig`, `DiskContextStore` (`ram_pages=0` zero-RAM mode, optional L1/L2 tiers, `metadata_tier="ram"|"disk_mmap"`, tail-only `compact_tree_slots`, double-buffered streaming FlashAttention-2), and `MultiLayerDiskContext`.
- `bridges/pytorch.py`: Zero-copy CPU BF16 `uint16` PyTorch tensor wrapper.
- `bridges/hf_cache.py`: `DiskOffloadHFCache` (`<= 1` materialized layer in RAM) + reversible `patch_hf_attention_streaming(model, cache)`.
- `bridges/nexus_bridge.py`: Drop-in `NexusSession.kv_caches[li]` adapter (`NexusDiskSessionAdapter`).

## CLI

```powershell
python -m disk_context info
python -m disk_context verify
python -m disk_context bench --tokens 4096 --heads 4 --head-dim 64 --mode bf16_exact
python -m disk_context demo-zero-ram
python -m disk_context inspect .\kv_vault --verify-crc
```
