# `disk_context` — Standalone Zero-RAM Disk Context Offloader (NEXUS v48.0 OMNISCIENCE)

> **v48.0 OMNISCIENCE (`48.0.0`) Note:** Fixed causal, tail-merge (`has_tail`), and non-homogeneous `page_q_mask` streaming in `disk_context`, wired real vectorized 4Q-tiled **`nexus_disk_kv_attend64_masked_f32`** (`g`-outer `accum_nxq_parseval`, `compute_tile_exp2_sum`, `tiered_nxq*` L1/L2 packed Parseval, native `nexus_prefix_chain_blake2b128` + `crc32_ieee_fast`), and verified `157`-token causal + tail (`2` sealed pages + `29` tail tokens, `parseval_domain_used=true, native_attn_hits=1`, `disk_ctx_causal_cosine=0.934101` in `nexus refutation`). **`python -m disk_context verify` passed `29/29` checks** (`PACKAGE_VERSION="48.0.0"`).

> **v45.0 HYPERNOVA (`45.0.0`) Note:** Added block-32 FWHT + Lloyd-Max KV modes **`nxq4_kv`** (`mode_id=8`, `CODEC_NXQ4_H=21`, **`7.044×` vs FP32 / `3.522×` vs BF16, `attn_cos=0.995044`**) and **`nxq2_kv`** (`mode_id=9`, `CODEC_NXQ2_H=22`, **`12.584×` vs FP32 / `6.292×` vs BF16, `attn_cos=0.937203`**) with aliases `fwht_nxq4`/`fwht_nxq2`, exact per-head `r_quant` certified pruning, and `tiered_nxq{4,2}_kv` presets. Bumped `disk_context/cli.py` to `45.0.0` (all `%` escaped as `%%`). `python -m disk_context verify` passed **`29/29`** checks on v45.0.

> **v44.0 SINGULARITY (`44.0.0`) Note:** Escaped `%` → `%%` in `disk_context/cli.py` argparse `help=` strings (fixes Python 3.14 `argparse._check_help` crash), and paired with `PrefixStableCompactor` and native frontier hybrid `NexusEngine`.

> **v43.0 SUPERNOVA (`43.0.0`) Note:** `disk_context` pairs with the 11th base native TU `AsyncLayerStreamer` (`NXLS4300`, double-buffered NVMe layer streaming with real `NXAR v9` lossless + CRC32 tamper detection), `UniversalPrefillEngine` (exact prefix skip + bounded-RAM chunked prefill), and `ElasticModelHypervisor` (`7.938×` oversub / `11.094×` wave `Q4_0_4X4`; `5.519×` oversub / `12.681×` wave `FP32` `KL=0.0`).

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
| `mobile_fast_l1` | `bf16_exact` | `fast` | `>=4` (L1 RAM) | `0.0` | `1e-3` | `True` (async bg write, zero sync `fsync`) |

## v42.0 OMEGA — `PrefixSlotVault` (`NXPS4200`), 1M-Token Zero-RAM SSD-KV & `NxarVault` v6 Integration

- **`PrefixSlotVault` (`NXPS4200`, `CODEC_NXPS4200 = 20`) & Cold-Prefill Elimination:** Persists shared system/agent prefix KV + recurrent states with parent-chain delta links (`[0, 1024, 2560]`), BLAKE2b-128 block deduplication (`0` duplicate KV bytes, `ssm_dedup_bytes_saved: 29,830 B`), and per-slot CRC32 tamper detection (`tamper_crc_caught: true`). Measured in [`v42_omega.json`](../bench/results/v42_omega.json) (`bench_14` Workload F): `3,940` tokens, `85.29 ms → 2.6463 ms` (**`32.23×` TTFT speedup**, `0` bit flips, `delta_page_links: 244`).
- **2-Level Hierarchical 1M-Token Zero-RAM SSD-KV Streaming (`ram_pages=0`):** Streams **`1,048,576` tokens (`16,384` pages)** across `256` superblocks with `ram_pages=0`, keeping `sb_kept: 1/256` and `pages_kept: 1/16,384` (**`99.994%` SSD bypass**, `prune_ms: 1.0647 ms`, `max_abs_err: 2.399e-05`).
- **`bench_10_disk_context_zero_ram` (`v42_omega.json`, `quick=false`, `ram_pages=0`, `8K` seq):** `rss_delta_mb: 0.16 MB`, `bf16_exact_eps0: 2.0614 ms` (`0` flips, `err=1.2e-07`), `landmark: 0.2269 ms` (`99.22%` bypass, `err=8e-07`), `correlated_8k balanced/ultra: 1.8384×` (`2,286,656 B`, `0` flips), `pred_id=3: 1.8332×`, `pred_id=4: 1.8879×`, `mobile_fast_l1_async_put_ms: 7.2246 ms`, **`hot_l1_get_ms: 0.0009 ms`**, **`compact_vault: 4.942 ms`** (`details.elapsed_ms: 4.637 ms`, `1,393,545 B` reclaimed, CRC OK, `fast_native_slab: true`), **`radix_prefix_hit: 0.0239 ms` (`2,598.36×`)**.
- **Nexter v6.0 OMEGA `NxarVault` & `DELTA_BP_P5` (`CODEC_DELTA_BP_P5 = 19`):** `NxarVault.put_kv_page()` / `get_kv_page()` routes temporal-delta KV pages through `DELTA_BP_P5` (`0` bit flips, legacy zlib `CODEC_DELTA_BP` read compatibility retained) and integrates content-addressed refcounted dedup (`put_bytes_dedup()`). `delta_bp_ex_pred5`: `1.9898×` (`364.01 / 223.77 MB/s`, `0` flips); `delta_bp_ex_p3p4`: `2.0523×` (`80.54 / 161.46 MB/s`).

## v41.0 TITAN Verification (`v41_titan.json`, `27/27` Verify Suite)

- Measured in [`v41_titan.json`](../bench/results/v41_titan.json) (`quick=false`, `ram_pages=0`, `8K` seq): `rss_delta_mb: 0.086 MB`, `bf16_exact_eps0: 1.9725 ms` (`0` flips, `err=1.2e-07`), `landmark: 0.2138 ms` (`99.22%` bypass, `err=8e-07`), **`correlated_8k` `balanced`/`ultra`: `1.8384×` (`2,286,656 B`, `0` flips)**, `pred_id=3: 1.8332×`, `pred_id=4: 1.8879×`, `mobile_fast_l1_async_put_ms: 3.9475 ms`, **`hot_l1_get_ms: 0.0009 ms`**, `compact_vault: 7.347 ms` (`details.elapsed_ms: 7.098 ms`, `1,393,545 B` reclaimed, CRC OK), **`radix_prefix_hit: 0.0176 ms` (`2,495.92×`)**.
- `python -m disk_context verify`: **`27/27` checks passed**; `DELTA_BP_EX pred_id=5`: **`2.0195×` (`267.04 / 332.09 MB/s`, `0` flips)**.

## v40.0 CHRONOS `VaultCompactSession`, `DELTA_BP_EX pred_id=5` & Native Fixes

- **Session-Based Compaction (`VaultCompactSession`) & Verified `27/27` Suite:** Fixed structured-array `_as_readonly_u8` casting in `nexus/native_ffi.py` (`.view(np.uint8)`), `eb_ao[2048]` AVX2 buffer overflow, single-thread `enc_part5`/`dec_part5` loops, and `P3`/`P4`/`P5` byte-size racing in `native/nexus_nexter.cpp` (strict smallest wins; ties keep `P4`/`P3`). Measured in [`v40_chronos.json`](../bench/results/v40_chronos.json): `rss_delta_mb: 0.109 MB`, `bf16_exact_eps0: 4.9994 ms` (`0` flips), `landmark: 0.2122 ms` (`99.22%` bypass), **`correlated_8k` `balanced`/`ultra`: `1.8384×` (`2,286,656 B`, `0` flips)**, `pred_id=3: 1.8332×`, `pred_id=4: 1.8879×`, `mobile_fast_l1_async_put_ms: 4.6742 ms`, `hot_l1_get_ms: 0.0009 ms`, **`compact_vault: 4.443 ms`** (`details.elapsed_ms: 4.198 ms`, `1,393,545 B` reclaimed, CRC OK), `radix_prefix_hit: 0.0291 ms` (`1,367.33×`).
- **SIMD `DELTA_BP_EX pred_id=5`:** Verified `65,536`-pattern bijection (`0` flips), **`2.0317×` compression**, **`336.25 MB/s` encode**, **`729.93 MB/s` decode**.

## v39.0 ECLIPSE Incremental Compaction, Native `DELTA_BP_EX` & Masked GQA

- **Incremental Copy-Only Slab Compaction (`nexus_vault_compact_copy_step`, `NEXUS_COMPACT_FLAG_COPY_ONLY=16u`):** Copies live frames in bounded `NexusVaultCopyCursor` chunks so background compaction never stalls latency-critical reads (`compact_vault: 4.296 ms`, `details.elapsed_ms: 4.057 ms`, `1,393,031 B` reclaimed, CRC OK).
- **Native `DELTA_BP_EX` (`nexus_delta_bp_{encode,decode}_bf16_ex`):** Zero-concat native `P3`/`P4` encode/decode with optional `verify_crc` (`pred_id=4`: `1.8879×` on 8K correlated KV, `0` flips; `delta_bp_ex_p3p4`: `2.0523×`, `109.52 / 168.29 MB/s`).
- **Masked GQA Disk Attention (`nexus_disk_kv_attend64_masked_f32` / `nexus_zexp_compact_attend_page_gqa_f32_u64`):** Per-page `uint64_t` query masks skip inactive pages/query-head groups directly before decoding (`diff=0.00e+00` vs unmasked reference in `nexus_tests.exe`).

## v38.0 HELIOS In-Place Tail-Truncate Compaction & In-Register `Desc64`

- **Crash-Safe Tail-Truncate Fast Path (`NEXUS_COMPACT_FLAG_ALLOW_TRUNCATE=8`):** Reclaims dead tail slab frames in-place via `nexus_vault_compact_slab` using TLS buffers, zero-copy run writes, and a 1-flush commit; `fsync=None` inherits `self.sync_on_checkpoint` (`compact_vault: 5.07 ms`, `details.elapsed_ms: 4.729 ms`, `1,393,031 B` reclaimed, CRC OK — `2.67×` faster vs v37 `13.536 ms` even under ~80–90% concurrent host load).
- **In-Register `G_all==1` `Desc64` K/V Fusion:** Fuses single-group K/V decode and dot products directly in registers inside `nexus_kv_kernels.cpp` / `nexus_nexter.cpp` (`hot_l1_get_ms: 0.0008 ms`, `radix_prefix_hit: 0.022 ms` / `2,198.8×`).

## v37.0 SOLARIS Native Compactor & `Desc64` Additions

- **Packed 48B `NexusVaultLiveEntry` & `nexus_vault_compact_slab`:** Native slab compaction API inside `nexus_core` eliminates Python loop overhead when reclaiming dead slab frames (`rss_delta_mb: 0.027 MB`, `mobile_fast_l1_async_put_ms: 3.2717 ms`, `hot_l1_get_ms: 0.0009 ms`, `radix_prefix_hit: 0.017 ms` / `1,579.86×`, `compact_ms: 13.536 ms` under 6C/6T scheduling jitter vs `5.874 ms` in v36).
- **Zero-Padding 32B `NexusDiskPageDesc64`:** Added `nexus_disk_kv_attend64_f32` and `nexus_zexp_compact_attend_page_bf16_f32_u64` with explicit 64-bit offsets and `start_tok` overflow guard.

## v36.0 HYPERION Multi-Model Additions

- **`GlobalBudgetManager`:** Enforces a shared L1 RAM / disk budget across multiple concurrent model vaults inside `NexusModelPool` / multi-tenant servers.
- **Packed single-file mmap metadata & crash-safe streaming `compact_vault()`:** Keeps resident metadata compact while reclaiming dead slab frames atomically (`hot_l1_get_ms: 0.0009 ms`, `hot_l1_get_concurrent_ms: 0.0011 ms`, `hot_l1_get_bf16_ms: 0.0018 ms`, `compact_ms: 5.874 ms`, `bf16_exact_eps0: 3.6494 ms`, `landmark: 0.2046 ms` / `99.22%` bypass in `v36_hyperion.json`).
- **Verification:** `27/27` checks pass via `disk_context.cli.main(['verify'])` (`python -c "from disk_context.cli import main; raise SystemExit(main(['verify']))"`).

## v30–v33.0 Lossless Codecs & Profiles

- **`CODEC_ZEXP_COMPACT = 11` (`NXZC3001`, 32B header `<8sBBBBQIII`):**
  Splits BF16 into `(exp8, sm8)` byte planes with zero table bloat (`exp_codec`,
  `sm_codec` in `{0=RAW, 1=COMPACT_RANS8_12B (legacy), 2=ZLIB (pure-Python), 3=COMPACT_RANS16_12B (v32 native)}`).
  Used by `compression_profile="fast"` and accelerated directly by the fused
  native in-register `nexus_zexp_compact_attend_page_bf16_f32` kernel inside
  `nexus_disk_kv_attend_f32` (`128 KiB` run coalescing, per-thread slab handles).
- **`CODEC_DELTA_BP = 4` (`NXDB3001`, 32B header `<8sBBBB4BIIII` + plane lens):**
  Independently transposes K and V `[H, T, D] -> [H, D, T]` (exact bijection),
  races 5 bit-exact temporal predictors (`P0=ZEXP`, `P1=CH_XOR`,
  `P2=CH_MONO_DELTA`, `P3=COMPACT_MONO_DELTA` using distinct 8-bit exponent
  ranks `K*128 <= 32768`, and **v33.0 `P4=PRED_ZERO_COLLAPSE_RICE_BF16`**) and
  entropy-gates each byte plane across `{0=RAW, 1=zlib(6), 2=lzma(0), 3=RANS16 (native), 4=RANS16_4L (v33 sparse/dense 12-bit)}`.
  Enabled across `balanced`/`ultra` profiles (**`1.8384×`** vault ratio,
  **`1.8879×`** with `pred_id=4` on correlated 8K KV pages, `0` bit flips) and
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
- **Async L1-RAM write path (`mobile_fast_l1`, v35.0 QUASAR):** Stores BF16
  `uint16` directly in L1 RAM (`2×` lower memory) and uses
  `append_pages_deferred_batch()` (single lock, single wakeup, zero per-page
  closures or snapshots) plus lazy geometry stats on `attend()` to move
  `ZEXP-COMPACT`, `CRC32`, `BLAKE2b-128`, framing, and WAL packing off the
  caller thread onto `dkv-async-writer`
  (**`mobile_fast_l1_async_put_ms: 3.2226 ms`**, **`8.50×` faster vs v34 `27.4067 ms`**,
  **`hot_l1_get_ms: 0.0848 ms`** on resident page 127; `do_fsync` opt-in on
  `compact_vault()`, `6.211 ms`).
  For raw/FP32 recurrent states in C/C++, use `nexus_async_vault_*` (bounded
  `BlobPool` `8` blobs / `256 MiB` freelist + zero-copy `write_file_atomic_2vec`
  on ROI-bypass, **`async_vault_l1_get_23mb_ms: 2.6389 ms`**) and
  `nexus_state_compress_fast` (`NXST3301` + fused `memcpy_crc32_ieee_parallel`).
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
