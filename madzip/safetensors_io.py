"""
Full bit-exact lossless .safetensors container codec (.mzip).

Container layout (version 1):
  - Magic (8B):         b"MADZIPST"
  - Version (u32):      1
  - OrigFileSize (u64): exact original .safetensors file size
  - OrigSHA256 (32B):   exact SHA-256 of the entire original .safetensors file
  - OrigHeaderLen (u64): exact 8-byte safetensors header length value
  - OrigHeaderBytes:    exact original JSON header bytes (preserved verbatim!)
  - NumRecords (u32):   number of stored tensor payload records
  - Records (sequential):
      [name_len u16][name utf-8][codec u8 (0=raw, 1=madzip_bf16)][orig_offset u64][orig_len u64][comp_len u64][payload...]

Guarantee:
  unpack_safetensors() restores the exact byte-for-byte original .safetensors file
  and verifies its full SHA-256 digest before returning.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path

from ._native import compress_bf16, decompress_bf16_into

CONTAINER_MAGIC = b"MADZIPST"
CONTAINER_VERSION = 1
CODEC_RAW = 0
CODEC_MADZIP_BF16 = 1

# Contiguous BF16 runs smaller than 16 KB are stored verbatim
MIN_COMPRESS_BYTES = 16384
# Coalesce contiguous BF16 tensors into 32 MB super-chunks:
#   - Amortizes K-cluster frequency table headers across small tensors
#   - Feeds 8 x 4MB internal blocks into OpenMP so all CPU cores stay saturated
#   - Bounds peak RAM at ~64 MB even on multi-GB LLM shards
MAX_SLICE_BYTES = 32 * 1024 * 1024


def _build_coalesced_segments(
    tensors: list[tuple[int, int, str, str]],
    payload_total: int,
) -> list[tuple[int, int, str, str]]:
    """
    Merge contiguous BF16 tensors into up to MAX_SLICE_BYTES (32 MB) 2-byte-aligned super-chunks,
    while preserving every non-BF16 tensor and any alignment padding byte-for-byte.
    """
    raw_spans: list[tuple[int, int, str, str]] = []
    cursor = 0
    for s, e, name, dtype in tensors:
        if s > cursor:
            raw_spans.append((cursor, s, f"__pad_{cursor}", "RAW"))
        if e > s:
            raw_spans.append((s, e, name, dtype))
        cursor = e
    if cursor < payload_total:
        raw_spans.append((cursor, payload_total, f"__tail_{cursor}", "RAW"))

    # Coalesce adjacent BF16 spans (keeping strict 2-byte alignment)
    merged: list[tuple[int, int, str, str]] = []
    bf16_start: int | None = None
    bf16_end: int = 0
    bf16_count: int = 0

    def _flush_bf16():
        nonlocal bf16_start, bf16_end, bf16_count
        if bf16_start is None:
            return
        cur = bf16_start
        part = 0
        while cur < bf16_end:
            nxt = min(bf16_end, cur + MAX_SLICE_BYTES)
            if (nxt - cur) & 1:
                nxt -= 1
            if nxt == cur:
                # Odd trailing byte (should never happen for valid BF16)
                merged.append((cur, bf16_end, f"__bf16_odd_{cur}", "RAW"))
                break
            merged.append((cur, nxt, f"bf16_chunk_{cur}#{part}({bf16_count}t)", "BF16"))
            cur = nxt
            part += 1
        bf16_start = None
        bf16_end = 0
        bf16_count = 0

    for s, e, name, dtype in raw_spans:
        is_bf16 = (dtype == "BF16") and (((e - s) & 1) == 0)
        if is_bf16:
            if bf16_start is None:
                bf16_start = s
                bf16_end = e
                bf16_count = 1
            elif s == bf16_end:
                bf16_end = e
                bf16_count += 1
            else:
                _flush_bf16()
                bf16_start = s
                bf16_end = e
                bf16_count = 1
        else:
            _flush_bf16()
            merged.append((s, e, name, dtype))
    _flush_bf16()
    return merged


def pack_safetensors(
    src_path: str | Path,
    dst_path: str | Path,
    preset: str = "fast",
    threads: int = 0,
) -> dict:
    """Losslessly compress a .safetensors file into a .mzip container (single-pass I/O)."""
    src = Path(src_path)
    dst = Path(dst_path)
    t0 = time.perf_counter()

    orig_size = src.stat().st_size
    h_in = hashlib.sha256()

    with src.open("rb") as fin:
        hlen_bytes = fin.read(8)
        if len(hlen_bytes) < 8:
            raise ValueError("Invalid safetensors file (too small)")
        hlen = struct.unpack("<Q", hlen_bytes)[0]
        hdr_bytes = fin.read(hlen)
        h_in.update(hlen_bytes)
        h_in.update(hdr_bytes)

        hdr = json.loads(hdr_bytes.decode("utf-8"))
        data_base = 8 + hlen

        tensors = []
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            tensors.append((s, e, name, meta["dtype"]))
        tensors.sort()

        payload_total = orig_size - data_base
        segments = _build_coalesced_segments(tensors, payload_total)

        dst.parent.mkdir(parents=True, exist_ok=True)
        bf16_orig = 0
        bf16_comp = 0
        n_compressed = 0

        with dst.open("wb") as fout:
            fout.write(CONTAINER_MAGIC)
            fout.write(struct.pack("<IQ", CONTAINER_VERSION, orig_size))
            sha_pos = fout.tell()
            fout.write(b"\x00" * 32)  # patched with final single-pass SHA-256 at close
            fout.write(struct.pack("<Q", hlen))
            fout.write(hdr_bytes)
            fout.write(struct.pack("<I", len(segments)))

            for s, e, name, dtype in segments:
                seg_len = e - s
                raw = fin.read(seg_len)
                if len(raw) != seg_len:
                    raise RuntimeError(f"Unexpected EOF reading segment {name}")
                h_in.update(raw)

                if dtype == "BF16" and seg_len >= MIN_COMPRESS_BYTES and (seg_len & 1) == 0:
                    comp = compress_bf16(raw, preset=preset, threads=threads)
                    if len(comp) < seg_len:
                        codec = CODEC_MADZIP_BF16
                        payload = comp
                        bf16_orig += seg_len
                        bf16_comp += len(comp)
                        n_compressed += 1
                    else:
                        codec = CODEC_RAW
                        payload = raw
                        bf16_orig += seg_len
                        bf16_comp += seg_len
                else:
                    codec = CODEC_RAW
                    payload = raw

                name_b = name.encode("utf-8")
                fout.write(struct.pack("<H", len(name_b)))
                fout.write(name_b)
                fout.write(struct.pack("<BQQQ", codec, s, seg_len, len(payload)))
                fout.write(payload)

            orig_sha = h_in.digest()
            fout.seek(sha_pos)
            fout.write(orig_sha)

    elapsed = time.perf_counter() - t0
    comp_size = dst.stat().st_size
    return {
        "src": str(src),
        "dst": str(dst),
        "preset": preset,
        "orig_bytes": orig_size,
        "comp_bytes": comp_size,
        "savings_pct": (1.0 - comp_size / orig_size) * 100.0 if orig_size else 0.0,
        "ratio": orig_size / comp_size if comp_size else 1.0,
        "bf16_orig_bytes": bf16_orig,
        "bf16_comp_bytes": bf16_comp,
        "bf16_savings_pct": (1.0 - bf16_comp / bf16_orig) * 100.0 if bf16_orig else 0.0,
        "compressed_segments": n_compressed,
        "total_segments": len(segments),
        "elapsed_s": elapsed,
        "throughput_mb_s": (orig_size / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0,
        "sha256": orig_sha.hex(),
    }


def unpack_safetensors(
    src_path: str | Path,
    dst_path: str | Path,
    threads: int = 0,
    verify_hash: bool = True,
) -> dict:
    """Restore the exact bit-for-bit original .safetensors file from a .mzip container."""
    src = Path(src_path)
    dst = Path(dst_path)
    t0 = time.perf_counter()

    with src.open("rb") as fin:
        magic = fin.read(8)
        if magic != CONTAINER_MAGIC:
            raise ValueError("Not a valid MadZip safetensors container (.mzip)")
        version, orig_size = struct.unpack("<IQ", fin.read(12))
        if version != CONTAINER_VERSION:
            raise ValueError(f"Unsupported MadZip container version: {version}")
        expected_sha = fin.read(32)
        hlen = struct.unpack("<Q", fin.read(8))[0]
        hdr_bytes = fin.read(hlen)
        num_records = struct.unpack("<I", fin.read(4))[0]

        dst.parent.mkdir(parents=True, exist_ok=True)
        h_out = hashlib.sha256()
        decode_buf = bytearray()

        with dst.open("wb") as fout:
            hlen_raw = struct.pack("<Q", hlen)
            fout.write(hlen_raw)
            fout.write(hdr_bytes)
            if verify_hash:
                h_out.update(hlen_raw)
                h_out.update(hdr_bytes)

            written_payload = 0
            for _ in range(num_records):
                name_len = struct.unpack("<H", fin.read(2))[0]
                _name = fin.read(name_len)
                codec, orig_off, orig_len, comp_len = struct.unpack("<BQQQ", fin.read(25))
                if orig_off != written_payload:
                    raise RuntimeError(f"Non-contiguous record offset {orig_off} != {written_payload}")
                payload = fin.read(comp_len)
                if codec == CODEC_RAW:
                    if len(payload) != orig_len:
                        raise RuntimeError(f"Raw size mismatch: {len(payload)} != {orig_len}")
                    fout.write(payload)
                    if verify_hash:
                        h_out.update(payload)
                elif codec == CODEC_MADZIP_BF16:
                    if len(decode_buf) < orig_len:
                        decode_buf = bytearray(orig_len)
                    out_n = decompress_bf16_into(payload, decode_buf, threads=threads)
                    if out_n != orig_len:
                        raise RuntimeError(f"Decompressed size mismatch: {out_n} != {orig_len}")
                    view = memoryview(decode_buf)[:orig_len]
                    fout.write(view)
                    if verify_hash:
                        h_out.update(view)
                    view.release()
                else:
                    raise ValueError(f"Unknown codec id {codec}")
                written_payload += orig_len

    elapsed = time.perf_counter() - t0
    if verify_hash and h_out.digest() != expected_sha:
        raise RuntimeError("SHA-256 verification FAILED after unpack!")

    return {
        "src": str(src),
        "dst": str(dst),
        "orig_bytes": orig_size,
        "comp_bytes": src.stat().st_size,
        "elapsed_s": elapsed,
        "throughput_mb_s": (orig_size / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0,
        "sha256_verified": verify_hash,
        "sha256": expected_sha.hex(),
    }


def inspect_mzip(path: str | Path) -> dict:
    """Read metadata of a .mzip safetensors container without decompressing."""
    p = Path(path)
    with p.open("rb") as fin:
        if fin.read(8) != CONTAINER_MAGIC:
            raise ValueError("Not a valid .mzip file")
        version, orig_size = struct.unpack("<IQ", fin.read(12))
        expected_sha = fin.read(32)
        hlen = struct.unpack("<Q", fin.read(8))[0]
        fin.seek(hlen, 1)
        num_records = struct.unpack("<I", fin.read(4))[0]
        n_comp = 0
        for _ in range(num_records):
            name_len = struct.unpack("<H", fin.read(2))[0]
            fin.seek(name_len, 1)
            codec, _off, _olen, clen = struct.unpack("<BQQQ", fin.read(25))
            if codec == CODEC_MADZIP_BF16:
                n_comp += 1
            fin.seek(clen, 1)
    csize = p.stat().st_size
    return {
        "version": version,
        "orig_bytes": orig_size,
        "comp_bytes": csize,
        "savings_pct": (1.0 - csize / orig_size) * 100.0 if orig_size else 0.0,
        "ratio": orig_size / csize if csize else 1.0,
        "num_records": num_records,
        "compressed_records": n_comp,
        "sha256": expected_sha.hex(),
    }
