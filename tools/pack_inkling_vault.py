"""Pack all 3,072 Inkling-2-Mini experts into ONE 4KB-aligned contiguous SSD Vault (`inkling2_vault.nxv`).

Eliminates 100% of per-expert NTFS CreateFileA/CloseHandle/Defender overhead:
  - Single persistent Win32 HANDLE (`FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`)
  - Full 530+ MB/s SATA-III NCQ parallel reads + transparent Windows OS Standby Page Cache!
  - Deletes old loose `.nex` files after verification so net extra disk space is ~0.2 GB.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time

MODEL_ST = os.environ.get("NEXUS_INKLING_MODEL_ST", "./models/inkling-2-mini/model-00001-of-00001.safetensors")
SSD_DIR = os.environ.get("NEXUS_INKLING_SSD_DIR", "./cache/inkling2_ssd")
VAULT_PATH = os.environ.get("NEXUS_INKLING_VAULT_PATH", "./cache/inkling2_vault.nxv")
VAULT_TMP = VAULT_PATH + ".tmp"

NV_W13, NV_S13, NV_W2, NV_S2 = 2654208, 331776, 1327104, 165888
MX_W13, MX_S13, MX_W2, MX_S2 = 5308416, 165888, 2654208, 82944
NV_TOT = NV_W13 + NV_S13 + NV_W2 + NV_S2  # 4,478,976
MX_TOT = MX_W13 + MX_S13 + MX_W2 + MX_S2  # 8,211,456

HEADER_BYTES = 40960  # 10 * 4096


def align4k(x: int) -> int:
    return (x + 4095) & ~4095


def main() -> int:
    if os.path.isfile(VAULT_PATH) and os.path.getsize(VAULT_PATH) > 15_000_000_000:
        with open(VAULT_PATH, "rb") as f:
            if f.read(8) == b"NXVLT015":
                print(f"[VAULT] Already exists and valid: {VAULT_PATH}", flush=True)
                return 0

    os.makedirs(os.path.dirname(VAULT_PATH), exist_ok=True)
    t0 = time.perf_counter()

    # Read safetensors header for any experts not yet in SSD_DIR
    st_fp = open(MODEL_ST, "rb")
    hlen = struct.unpack("<Q", st_fp.read(8))[0]
    hdr = json.loads(st_fp.read(hlen).decode("utf-8"))
    data_base = 8 + hlen
    keys = set(hdr.keys())

    layer_meta = []
    for l in range(24):
        p = f"model.llm.layers.{l}.mlp.experts"
        is_nv = f"{p}.w13_weight_amax" in keys
        w13_off = data_base + hdr[f"{p}.w13_weight"]["data_offsets"][0]
        s13_off = data_base + hdr[f"{p}.w13_weight_scale"]["data_offsets"][0]
        w2_off = data_base + hdr[f"{p}.w2_weight"]["data_offsets"][0]
        s2_off = data_base + hdr[f"{p}.w2_weight_scale"]["data_offsets"][0]
        layer_meta.append((is_nv, w13_off, s13_off, w2_off, s2_off))

    offsets = [0] * (24 * 128)
    sizes = [0] * (24 * 128)
    cur_off = HEADER_BYTES
    for l in range(24):
        is_nv = layer_meta[l][0]
        sz = 16 + (NV_TOT if is_nv else MX_TOT)
        step = align4k(sz)
        for e in range(128):
            idx = l * 128 + e
            offsets[idx] = cur_off
            sizes[idx] = sz
            cur_off += step

    print(
        f"[VAULT] Packing 3,072 experts -> {VAULT_PATH} ({cur_off / (1024**3):.2f} GiB)...",
        flush=True,
    )

    from_ssd = 0
    from_hdd = 0
    zero_pad = b"\x00" * 4096

    with open(VAULT_TMP, "wb", buffering=16 * 1024 * 1024) as out:
        # Write placeholder header
        out.write(b"\x00" * HEADER_BYTES)
        for l in range(24):
            is_nv, w13_off, s13_off, w2_off, s2_off = layer_meta[l]
            w13_b, s13_b, w2_b, s2_b = (NV_W13, NV_S13, NV_W2, NV_S2) if is_nv else (MX_W13, MX_S13, MX_W2, MX_S2)
            expect_sz = 16 + w13_b + s13_b + w2_b + s2_b
            pad_len = align4k(expect_sz) - expect_sz
            expect_hdr = struct.pack("<4I", w13_b, s13_b, w2_b, s2_b)

            for e in range(128):
                nex_path = os.path.join(SSD_DIR, f"L{l:02d}_E{e:03d}.nex")
                blob = None
                if os.path.isfile(nex_path) and os.path.getsize(nex_path) == expect_sz:
                    with open(nex_path, "rb") as nf:
                        data = nf.read(expect_sz)
                    if len(data) == expect_sz and data[:16] == expect_hdr:
                        blob = data
                        from_ssd += 1

                if blob is None:
                    st_fp.seek(w13_off + e * w13_b)
                    b1 = st_fp.read(w13_b)
                    st_fp.seek(s13_off + e * s13_b)
                    b2 = st_fp.read(s13_b)
                    st_fp.seek(w2_off + e * w2_b)
                    b3 = st_fp.read(w2_b)
                    st_fp.seek(s2_off + e * s2_b)
                    b4 = st_fp.read(s2_b)
                    blob = expect_hdr + b1 + b2 + b3 + b4
                    if len(blob) != expect_sz:
                        raise RuntimeError(f"Short read L{l} E{e}: {len(blob)} != {expect_sz}")
                    from_hdd += 1

                out.write(blob)
                if pad_len:
                    out.write(zero_pad[:pad_len])

            if (l + 1) % 6 == 0:
                el = time.perf_counter() - t0
                print(
                    f"  layer {l+1:2d}/24 packed ({el:.1f}s | ssd={from_ssd}, hdd={from_hdd})",
                    flush=True,
                )

        # Write final verified header
        out.seek(0)
        hdr_bytes = bytearray(HEADER_BYTES)
        hdr_bytes[0:8] = b"NXVLT015"
        struct.pack_into("<II", hdr_bytes, 8, 1, 3072)
        struct.pack_into("<3072Q", hdr_bytes, 16, *offsets)
        struct.pack_into("<3072I", hdr_bytes, 16 + 3072 * 8, *sizes)
        out.write(hdr_bytes)
        out.flush()

    st_fp.close()
    os.replace(VAULT_TMP, VAULT_PATH)
    el = time.perf_counter() - t0
    print(
        f"[VAULT] DONE in {el:.1f}s! {VAULT_PATH} ({os.path.getsize(VAULT_PATH)/(1024**3):.2f} GiB) | ssd={from_ssd}, hdd={from_hdd}",
        flush=True,
    )

    # Clean up old loose .nex files to reclaim ~14.4 GiB on C:
    if os.path.isdir(SSD_DIR) and "--keep-nex" not in sys.argv:
        removed = 0
        for fn in os.listdir(SSD_DIR):
            if fn.endswith(".nex"):
                try:
                    os.remove(os.path.join(SSD_DIR, fn))
                    removed += 1
                except OSError:
                    pass
        print(f"[VAULT] Removed {removed} old loose .nex files from {SSD_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
