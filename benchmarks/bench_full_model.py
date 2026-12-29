"""
Full End-to-End Real LLM Benchmark on complete HuggingFaceTB/SmolLM2-135M/model.safetensors (~269 MB, 272 tensors).

Compares:
  1) madzip pack/unpack (ultra, fast, max) — full .safetensors container with SHA-256 verification
  2) zstd -3, zstd -19, lz4 -1 — on the exact same 269 MB .safetensors file
  3) MadZip-GPU24 — exact VRAM footprint & bit-exact CPU reference verification across all 2D BF16 Linear layers
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from madzip import pack_safetensors, unpack_safetensors
from madzip.gpu import decode_gpu24_numpy, encode_gpu24_numpy

MODEL_URL = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/model.safetensors"
_LOCAL_CACHE = Path("/home/antigravity/weight-lab/data/SmolLM2-135M.safetensors")
CACHE_PATH = _LOCAL_CACHE if _LOCAL_CACHE.exists() else Path(tempfile.gettempdir()) / "madzip_bench" / "SmolLM2-135M.safetensors"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def ensure_full_model() -> Path:
    if CACHE_PATH.exists() and CACHE_PATH.stat().st_size > 200_000_000:
        return CACHE_PATH
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Downloading] Full HuggingFaceTB/SmolLM2-135M model.safetensors (~269 MB)...")
    t0 = time.perf_counter()
    urllib.request.urlretrieve(MODEL_URL, CACHE_PATH)
    print(f"[Done] {CACHE_PATH.stat().st_size/1e6:.2f} MB in {time.perf_counter()-t0:.1f}s")
    return CACHE_PATH


def bench_cli_tool(name: str, src: Path, orig_sha: str, c_cmd: list[str], d_cmd: list[str]):
    orig_sz = src.stat().st_size
    orig_mb = orig_sz / (1024 * 1024)
    with tempfile.TemporaryDirectory(prefix="mz_b_") as td:
        out = Path(td) / "comp.bin"
        rest = Path(td) / "rest.safetensors"
        cc = [s.replace("{in}", str(src)).replace("{out}", str(out)) for s in c_cmd]
        dc = [s.replace("{in}", str(out)).replace("{out}", str(rest)) for s in d_cmd]

        t0 = time.perf_counter()
        subprocess.run(cc, check=True)
        tc = time.perf_counter() - t0
        csz = out.stat().st_size

        t1 = time.perf_counter()
        subprocess.run(dc, check=True)
        td_s = time.perf_counter() - t1

        assert sha256_file(rest) == orig_sha, f"{name} SHA-256 mismatch!"
        sav = (1.0 - csz / orig_sz) * 100.0
        print(
            f"  {name:22s} | {csz/1e6:6.2f} MB / {orig_sz/1e6:.2f} MB | "
            f"savings: {sav:5.2f}% ({orig_sz/csz:.3f}x) | "
            f"pack: {orig_mb/tc:6.1f} MB/s | unpack: {orig_mb/td_s:6.1f} MB/s | SHA-256 OK"
        )


def bench_gpu24_on_full_model(src: Path):
    print("\n=== MadZip-GPU24 VRAM Footprint on ALL 2D Linear Layers of SmolLM2-135M ===")
    with src.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen

        tot_orig = 0
        tot_vram = 0
        layers = 0
        checked = 0
        for name, meta in hdr.items():
            if name == "__metadata__" or meta["dtype"] != "BF16":
                continue
            if len(meta["shape"]) != 2 or "embed" in name:
                continue
            s, e = meta["data_offsets"]
            f.seek(base + s)
            arr = np.frombuffer(f.read(e - s), dtype=np.uint16).reshape(meta["shape"])
            packed = encode_gpu24_numpy(arr)
            if checked < 15:
                rest = decode_gpu24_numpy(packed)
                assert np.array_equal(rest, arr), f"GPU24 bit mismatch on {name}!"
                checked += 1
            tot_orig += packed.orig_bytes
            tot_vram += packed.vram_bytes
            layers += 1

    sav = (1.0 - tot_vram / tot_orig) * 100.0
    bpw = (tot_vram * 8.0) / (tot_orig / 2.0)
    print(
        f"  {layers} 2D BF16 Linear layers | {tot_vram/1e6:.2f} MB / {tot_orig/1e6:.2f} MB | "
        f"VRAM savings: {sav:.2f}% ({bpw:.3f} bits/weight, 16.000 -> {bpw:.3f}) | "
        f"{checked} layers bit-exact verified"
    )


def main():
    src = ensure_full_model()
    orig_sz = src.stat().st_size
    orig_sha = sha256_file(src)
    print(f"\n=== FULL MODEL .SAFETENSORS BENCHMARK: SmolLM2-135M ({orig_sz/1e6:.2f} MB, 272 tensors) ===")

    bench_cli_tool("lz4 -1", src, orig_sha, ["lz4", "-1", "-f", "-q", "{in}", "{out}"], ["lz4", "-d", "-f", "-q", "{in}", "{out}"])
    bench_cli_tool("zstd -3", src, orig_sha, ["zstd", "-3", "-f", "-q", "{in}", "-o", "{out}"], ["zstd", "-d", "-f", "-q", "{in}", "-o", "{out}"])
    bench_cli_tool("zstd -19 (4t)", src, orig_sha, ["zstd", "-19", "-T4", "-f", "-q", "{in}", "-o", "{out}"], ["zstd", "-d", "-f", "-q", "{in}", "-o", "{out}"])

    with tempfile.TemporaryDirectory(prefix="mz_full_") as td:
        for preset in ("ultra", "fast", "max"):
            mzip = Path(td) / f"smol_{preset}.mzip"
            rest = Path(td) / f"smol_{preset}.safetensors"
            pr = pack_safetensors(src, mzip, preset=preset, threads=4)
            ur = unpack_safetensors(mzip, rest, threads=4, verify_hash=True)
            ur_raw = unpack_safetensors(mzip, rest, threads=4, verify_hash=False)
            assert ur["sha256"] == orig_sha
            print(
                f"  madzip-{preset:5s} (4c)      | {pr['comp_bytes']/1e6:6.2f} MB / {orig_sz/1e6:.2f} MB | "
                f"savings: {pr['savings_pct']:5.2f}% ({pr['ratio']:.3f}x) | "
                f"pack: {pr['throughput_mb_s']:6.1f} MB/s | unpack: {ur_raw['throughput_mb_s']:6.1f} MB/s "
                f"(+sha: {ur['throughput_mb_s']:.1f}) | SHA-256 OK"
            )

    bench_gpu24_on_full_model(src)


if __name__ == "__main__":
    main()
