# `disk_context` — Standalone Zero-RAM Disk Context Offloader (NEXUS v32.0 AETHER)

An optional, self-contained package that keeps model KV context out of RAM on
disk/NVMe with bit-exact lossless storage (`0` bit flips across all 65,536
BF16 patterns), BLAKE2b-128 block deduplication, crash-safe atomic slab
compaction, per-page CRC32 integrity verification, a persistent Blake2b-128
Radix Prefix Tree, pre-disk certified Hybrid Sphere+AABB pruning, and fused
native C++20 / double-buffered `O(1)`-RAM FlashAttention-2 streaming.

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
    print(stats["ssd_bypass_pct"], stats["cumulative_ssd_bypass_pct"], stats["ram_resident_pages"])

    # Reclaim dead frames atomically if pages were cropped/compacted/evicted
    compact_report = store.compact_vault(min_dead_ratio=0.35)
    print(compact_report)
```

## Presets

| Preset | `kv_mode` | `compression_profile` | `ram_pages` | `l2_budget_mb` | `eps_mass` | `use_cert_prune` |
| --- | --- | --- | --- | --- | --- | --- |
| `zero_ram_exact` | `bf16_exact` | `fast` | `0` | `0.0` | `0.0` | `False` |
| `zero_ram_certified` | `bf16_exact` | `fast` | `0` | `0.0` | `1e-3` | `True` |
| `tiered_lossless` | `bf16_exact` | `balanced` | `16` | `64.0` | `1e-3` | `True` |
| `tiered_q4_dense` | `fwht_q4` | `balanced` | `16` | `32.0` | `1e-3` | `True` |

## v30–v32.0 Lossless Codecs & Profiles

- **`CODEC_ZEXP_COMPACT = 11` (`NXZC3001`, 32B header `<8sBBBBQIII`):**
  Splits BF16 into `(exp8, sm8)` byte planes with zero table bloat (`exp_codec`,
  `sm_codec` in `{0=RAW, 1=COMPACT_RANS8_12B (legacy), 2=ZLIB (pure-Python), 3=COMPACT_RANS16_12B (v32 native)}`).
  Used by `compression_profile="fast"` and fully compatible with native fused
  `nexus_disk_kv_attend_f32`!
- **`CODEC_DELTA_BP = 4` (`NXDB3001`, 32B header `<8sBBBB4BIIII` + plane lens):**
  Independently transposes K and V `[H, T, D] -> [H, D, T]` (exact bijection),
  races 4 bit-exact temporal predictors (`P0=ZEXP`, `P1=CH_XOR`,
  `P2=CH_MONO_DELTA`, and v32 **`P3=COMPACT_MONO_DELTA`** using distinct 8-bit
  exponent ranks `K*128 <= 32768` to eliminate zero-crossing gap blowup), and
  entropy-gates each byte plane across `{0=RAW, 1=zlib(6), 2=lzma(0), 3=RANS16 (native)}`.
  Achieves `1.8332×` on correlated 8K KV pages (`pred_id=3`, `0` bit flips) and
  falls back strictly to `RAW_BYPASS` (0 expansion, 0 bit flips) on incompressible data.
- **Legacy compatibility:** continues decoding `CODEC_RANS_LOHI = 5`
  (`NXRANS01` and native NXAR v1–v4), `CODEC_RAW = 0`, `CODEC_ZLIB = 1`,
  `CODEC_ZEXP_SPLIT = 3`, `fwht_q4`, `k8v4`, `int8`, and `fp16`.

## Crash-Safe Storage & Compaction

- **Content-addressed BLAKE2b-128 deduplication:** hashes
  `(mode_id, codec_id, H, T, D, payload)` so duplicate pages append **0 bytes**
  to `context.nxkv` (only a 64B WAL record) and maintain per-offset refcounts.
- **Atomic `compact_vault()`:** coordinates readers and writers via a
  reader-writer epoch gate, closes all Python & native slab handles safely on
  Windows, writes verified `context.nxkv.compact.tmp` + `index.nxki.compact.tmp`,
  persists & `fsync`s `compact.commit` (`NXCM2900`, `<8sQQI`), atomically swaps
  via `os.replace`, and rolls forward automatically on crash recovery.
- **Index rebuild:** if `index.nxki` is missing or corrupt,
  `rebuild_index_from_slab()` scans and verifies every `KV29` frame linearly.

## Supported Modes

- `bf16_exact`: 0 bit flips on BF16 tensors (`uint16` direct path, no FP32 sNaN quietening).
- `fp32_exact`: 0 bit flips on IEEE-754 FP32 tensors (`ZEXP_SPLIT` / `DELTA_BP` / `RAW_BYPASS`).
- `fwht_q4`: FWHT rotation + symmetric group-32 INT4.
- `k8v4`: FWHT rotation + group-32 INT8 keys & INT4 values.
- `int8`: Group-32 symmetric INT8.
- `fp16`: IEEE-754 FP16.

## Architecture

- `codecs.py`: `ZEXP_COMPACT`, `DELTA_BP`, legacy `NXAR_RANS_LOHI`, quantized codecs, zero-copy `memoryview` slicing, skip-redundant-CRC support, hybrid Sphere+AABB pruning.
- `lba_vault.py`: Append-only 64-bit LBA slab (`context.nxkv`, 40B `KV29` header), 64B WAL (`index.nxki`), BLAKE2b-128 dedup, coalesced `read_pages_batch()`, atomic `compact_vault()`, `compact.commit` recovery, multi-listener eviction callbacks, cached native slab handle.
- `radix_tree.py`: Persistent Blake2b-128 chained block-hash prefix tree (`kv_radix.nxrt`) with `fsync` before replace, recursive descendant eviction, and mode-safe load.
- `engine.py`: `DiskContextConfig`, `DiskContextStore`, and `MultiLayerDiskContext` with fused native `disk_kv_attend_f32` fast path, batched FP32 matmul + FP64 online softmax fallback, atomic tail-only `compact_tree_slots()`/`crop()`, and per-call + cumulative `ssd_bypass_pct`.
- `bridges/pytorch.py`: PyTorch `<= 2.2`-safe zero-copy BF16 `int16`/`uint16` bridge with writable guards.
- `bridges/hf_cache.py`: `DiskOffloadHFCache` (layer proxy objects, dedup cloning) + `patch_hf_attention_streaming()` with RoPE, `q_norm`/`k_norm`, `attention_mask`, `past_key_values`, and 2/3-tuple arity.
- `bridges/nexus_bridge.py`: Drop-in `NexusSession.kv_caches[li]` adapter with `O(1)` `memory_bytes`, `truncate_to`, `clear`, and real copy/compact `save_vault(path)`.

## CLI

```powershell
python -m disk_context info
python -m disk_context verify
python -m disk_context bench --tokens 4096 --heads 4 --head-dim 64 --mode bf16_exact --profile fast
python -m disk_context demo-zero-ram --profile fast
python -m disk_context compact .\kv_vault --min-dead-ratio 0.35
python -m disk_context inspect .\kv_vault --verify-crc
```
