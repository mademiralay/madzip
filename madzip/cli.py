"""Command-line interface for madzip."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from .safetensors_io import inspect_mzip, pack_safetensors, unpack_safetensors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="madzip",
        description="Zero-Quantization, Bit-Exact Lossless Compression for BF16 LLMs (.safetensors)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Compress a .safetensors file into .mzip")
    p_pack.add_argument("input", help="Input .safetensors path")
    p_pack.add_argument("-o", "--output", help="Output .mzip path (default: <input>.mzip)")
    p_pack.add_argument("-p", "--preset", choices=["ultra", "fast", "max"], default="fast")
    p_pack.add_argument("-t", "--threads", type=int, default=0, help="CPU threads (0 = auto)")

    p_unp = sub.add_parser("unpack", help="Restore exact original .safetensors from .mzip")
    p_unp.add_argument("input", help="Input .mzip path")
    p_unp.add_argument("-o", "--output", help="Output .safetensors path")
    p_unp.add_argument("-t", "--threads", type=int, default=0)
    p_unp.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification")

    p_ver = sub.add_parser("verify", help="Decompress .mzip to a temp file and verify bit-exact SHA-256")
    p_ver.add_argument("input", help="Input .mzip path")
    p_ver.add_argument("-t", "--threads", type=int, default=0)

    p_ins = sub.add_parser("inspect", help="Inspect .mzip metadata without decompressing")
    p_ins.add_argument("input", help="Input .mzip path")

    args = parser.parse_args(argv)

    if args.cmd == "pack":
        inp = Path(args.input)
        out = Path(args.output) if args.output else inp.with_suffix(inp.suffix + ".mzip")
        res = pack_safetensors(inp, out, preset=args.preset, threads=args.threads)
        print(
            f"[madzip pack] {res['orig_bytes']/1e6:.2f} MB -> {res['comp_bytes']/1e6:.2f} MB "
            f"(savings: {res['savings_pct']:.2f}%, {res['ratio']:.3f}x, "
            f"BF16-only: {res['bf16_savings_pct']:.2f}%) | "
            f"{res['throughput_mb_s']:.1f} MB/s | SHA-256: {res['sha256'][:16]}..."
        )
        return 0

    if args.cmd == "unpack":
        inp = Path(args.input)
        if args.output:
            out = Path(args.output)
        elif inp.name.endswith(".mzip"):
            out = inp.with_name(inp.name[:-5])
        else:
            out = inp.with_suffix(".safetensors")
        res = unpack_safetensors(inp, out, threads=args.threads, verify_hash=not args.no_verify)
        tag = "SHA-256 VERIFIED" if res["sha256_verified"] else "unverified"
        print(
            f"[madzip unpack] Restored {res['orig_bytes']/1e6:.2f} MB -> {out} "
            f"| {res['throughput_mb_s']:.1f} MB/s | {tag}"
        )
        return 0

    if args.cmd == "verify":
        with tempfile.TemporaryDirectory(prefix="madzip_v_") as td:
            tmp_out = Path(td) / "restored.safetensors"
            res = unpack_safetensors(args.input, tmp_out, threads=args.threads, verify_hash=True)
            print(
                f"[VERIFIED - 0 BIT ERRORS] {args.input} | "
                f"{res['comp_bytes']/1e6:.2f} MB -> {res['orig_bytes']/1e6:.2f} MB | "
                f"decode: {res['throughput_mb_s']:.1f} MB/s | SHA-256: {res['sha256']}"
            )
        return 0

    if args.cmd == "inspect":
        info = inspect_mzip(args.input)
        print(
            f"MadZip v{info['version']} | {info['comp_bytes']/1e6:.2f} MB / {info['orig_bytes']/1e6:.2f} MB "
            f"(savings: {info['savings_pct']:.2f}%, {info['ratio']:.3f}x) | "
            f"segments: {info['compressed_records']}/{info['num_records']} compressed | "
            f"SHA-256: {info['sha256']}"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
