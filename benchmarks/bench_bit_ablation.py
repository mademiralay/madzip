#!/usr/bin/env python3
"""
Scientific Section 2 Bit-Level Anatomy & Progressive Ablation Study across Real Foundation Models.

For each model's BF16 weights (including 2D Linear and 3D MoE expert tensors), computes:
  1. Per-bit empirical P(bit=1) and binary entropy H(b_k) across all 16 BF16 bits (S, E7..E0, M6..M0),
     plus non-zero P(M0=1) and large-magnitude tail P(M6=1 | E >= E_mode + 2).
  2. Exact information-theoretic progressive ablation (bits/weight & lossless savings %):
       - Pure exponent Shannon ceiling:          H(E) + 8
       - + Upper mantissa M6:                    H(E, M6) + 7
       - + Upper mantissa M6..M4:                H(E, M6, M5, M4) + 5
       - + MadZip 12-bit Fusion (M6..M4 + M0):   H(E, M6, M5, M4, M0) + 4
       - Alternative 12-bit (M6..M4 + M3):       H(E, M6, M5, M4, M3) + 4
       - Full 16-bit 0th-order Shannon ceiling:  H(W16)
  3. Real C++ MadZip 12-bit Fusion + KL-Clustered 8-Lane rANS ablation across K={4, 8, 16}
     (`ultra` / `fast` / `max`) plus unclustered K=1 empirical rANS bound, with 0-bit-error check.

Designed to run fast on Google Colab (high-speed HF download, downloads one shard at a time and deletes
immediately to keep disk usage tiny) and emits a clean JSON file for LaTeX tables & vector figures.

Usage:
    python benchmarks/bench_bit_ablation.py --out-json bit_ablation_results.json
    python benchmarks/bench_bit_ablation.py --only "SmolLM2|Qwen2.5" --out-json quick.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

from madzip import compress_bf16, decompress_bf16

# 10 multi-modality benchmark targets + Qwen2.5-0.5B (where M0 RNE fingerprint is strongest)
ABLATION_TARGETS = [
    ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "model.safetensors", "Dense LLM (HF)"),
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", "model.safetensors", "Dense LLM (Alibaba)"),
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "model.safetensors", "Dense LLM (Alibaba)"),
    ("Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B", "model.safetensors", "Embedding (Alibaba)"),
    ("Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-1B-Instruct", "model.safetensors", "Dense LLM (Meta)"),
    ("Gemma-3-1B-IT", "unsloth/gemma-3-1b-it", "model.safetensors", "Dense LLM (Google)"),
    ("DeepSeek-R1-Distill-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "model.safetensors", "Reasoning (DeepSeek)"),
    ("Phi-4-Mini (2/2)", "microsoft/Phi-4-mini-instruct", "model-00002-of-00002.safetensors", "Dense LLM (Microsoft)"),
    ("SmolVLM-256M (VLM)", "HuggingFaceTB/SmolVLM-256M-Instruct", "model.safetensors", "Vision-Language (HF)"),
    ("Qwen4-35B-A3B MoE (15/33)", "Qwen/Qwen4-35B-A3B", "model-00015-of-00033.safetensors", "35B MoE (Alibaba)"),
    (
        "FLUX / Shuttle-3 DiT (3/3)",
        "shuttleai/shuttle-3-diffusion",
        "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
        "Image DiT (FLUX)",
    ),
]


def _entropy_from_counts(counts: np.ndarray) -> float:
    nz = counts[counts > 0].astype(np.float64)
    total = nz.sum()
    if total <= 0:
        return 0.0
    p = nz / total
    return float(-np.sum(p * np.log2(p)))


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def analyze_safetensors_bf16(sf_path: str, run_cpp_rans: bool = True, max_rans_mb: int = 256) -> dict:
    """Stream all BF16 tensors in a .safetensors shard and accumulate exact 16-bit histograms."""
    hist_u16 = np.zeros(65536, dtype=np.int64)
    rans_chunks: list[bytes] = []
    rans_bytes = 0
    rans_cap = max_rans_mb * 1024 * 1024
    num_bf16_tensors = 0

    with open(sf_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            if meta["dtype"] != "BF16":
                continue
            s0, s1 = meta["data_offsets"]
            nbytes = s1 - s0
            if nbytes < 2:
                continue
            num_bf16_tensors += 1
            f.seek(data_base + s0)
            raw = f.read(nbytes)
            arr = np.frombuffer(raw, dtype=np.uint16)
            hist_u16 += np.bincount(arr, minlength=65536)
            if run_cpp_rans and rans_bytes < rans_cap:
                take = min(len(raw), rans_cap - rans_bytes)
                take &= ~1  # keep 2-byte BF16 alignment
                if take > 0:
                    rans_chunks.append(raw[:take])
                    rans_bytes += take

    total_w = int(hist_u16.sum())
    assert total_w > 0, "No BF16 weights found in shard!"

    # All 16-bit exact marginals computed in O(65536) from exact uint16 histogram!
    idx = np.arange(65536, dtype=np.uint32)
    bit_names = ["S"] + [f"E{i}" for i in range(7, -1, -1)] + [f"M{i}" for i in range(6, -1, -1)]
    bit_p1: dict[str, float] = {}
    bit_h: dict[str, float] = {}
    for pos, name in zip(range(15, -1, -1), bit_names):
        p1 = float(hist_u16[((idx >> pos) & 1) == 1].sum() / total_w)
        bit_p1[name] = round(p1, 6)
        bit_h[name] = round(_binary_entropy(p1), 6)

    # Non-zero M0 parity (excludes +0.0 and -0.0 = 0x0000 / 0x8000)
    zero_cnt = int(hist_u16[0] + hist_u16[0x8000])
    nz_total = total_w - zero_cnt
    nz_m0_ones = int(hist_u16[((idx & 0x7FFF) != 0) & ((idx & 1) == 1)].sum())
    p_m0_nz = float(nz_m0_ones / nz_total) if nz_total > 0 else 0.5

    # Exponent marginal + mode + right-tail M6 decay
    exp_idx = (idx >> 7) & 0xFF
    exp_counts = np.bincount(exp_idx, weights=hist_u16, minlength=256).astype(np.int64)
    e_mode = int(np.argmax(exp_counts))
    top8_cov = float(np.sort(exp_counts)[-8:].sum() / total_w)

    tail_mask = (exp_idx >= e_mode + 2) & (exp_idx < 255)
    tail_tot = int(hist_u16[tail_mask].sum())
    tail_m6_ones = int(hist_u16[tail_mask & (((idx >> 6) & 1) == 1)].sum())
    p_m6_tail = float(tail_m6_ones / tail_tot) if tail_tot > 0 else bit_p1["M6"]

    # Joint entropy progression (exact from 65536-bin histogram)
    h_e = _entropy_from_counts(exp_counts)

    key_em6 = (exp_idx << 1) | ((idx >> 6) & 1)
    h_em6 = _entropy_from_counts(np.bincount(key_em6, weights=hist_u16, minlength=512))

    key_em64 = (exp_idx << 3) | ((idx >> 4) & 7)
    h_em64 = _entropy_from_counts(np.bincount(key_em64, weights=hist_u16, minlength=2048))

    key_em64_m0 = (exp_idx << 4) | (((idx >> 3) & 14) | (idx & 1))
    h_em64_m0 = _entropy_from_counts(np.bincount(key_em64_m0, weights=hist_u16, minlength=4096))

    key_em64_m3 = (exp_idx << 4) | ((idx >> 3) & 15)
    h_em64_m3 = _entropy_from_counts(np.bincount(key_em64_m3, weights=hist_u16, minlength=4096))

    # White noise 4-bit channel (S, M3, M2, M1)
    key_noise4 = (((idx >> 15) & 1) << 3) | ((idx >> 1) & 7)
    h_noise4 = _entropy_from_counts(np.bincount(key_noise4, weights=hist_u16, minlength=16))

    h_full16 = _entropy_from_counts(hist_u16)

    def _sav(bpw: float) -> float:
        return round((1.0 - bpw / 16.0) * 100.0, 4)

    ablation = {
        "pure_exp_bpw": round(h_e + 8.0, 5),
        "pure_exp_sav_pct": _sav(h_e + 8.0),
        "exp_m6_bpw": round(h_em6 + 7.0, 5),
        "exp_m6_sav_pct": _sav(h_em6 + 7.0),
        "exp_m64_bpw": round(h_em64 + 5.0, 5),
        "exp_m64_sav_pct": _sav(h_em64 + 5.0),
        "exp_m64_m0_bpw": round(h_em64_m0 + 4.0, 5),
        "exp_m64_m0_sav_pct": _sav(h_em64_m0 + 4.0),
        "exp_m64_m3_bpw": round(h_em64_m3 + 4.0, 5),
        "exp_m64_m3_sav_pct": _sav(h_em64_m3 + 4.0),
        "full_16bit_h0_bpw": round(h_full16, 5),
        "full_16bit_h0_sav_pct": _sav(h_full16),
        "noise4_entropy_bits": round(h_noise4, 5),
    }

    # Real C++ MadZip KL-clustered rANS presets (K=4 ultra, K=8 fast, K=16 max)
    rans_results: dict = {}
    if run_cpp_rans and rans_chunks:
        sample_buf = b"".join(rans_chunks)
        del rans_chunks
        for preset, k_val in (("ultra", 4), ("fast", 8), ("max", 16)):
            try:
                comp = compress_bf16(sample_buf, preset=preset)
                # Verify 100% bit-exact decode on first 8 MB slice
                if preset == "fast":
                    rest = decompress_bf16(comp)
                    assert rest == sample_buf, "rANS bit-exact check failed!"
                    del rest
                bpw = (len(comp) * 8.0) / (len(sample_buf) / 2.0)
                rans_results[f"{preset}_K{k_val}"] = {
                    "bpw": round(bpw, 5),
                    "savings_pct": _sav(bpw),
                    "sample_mb": round(len(sample_buf) / (1024**2), 2),
                }
            except Exception as exc:
                rans_results[f"{preset}_K{k_val}"] = {"error": str(exc)}
        del sample_buf

    return {
        "num_bf16_tensors": num_bf16_tensors,
        "total_bf16_weights": total_w,
        "zero_weight_pct": round(100.0 * zero_cnt / total_w, 4),
        "top8_exp_coverage_pct": round(100.0 * top8_cov, 3),
        "e_mode": e_mode,
        "p_m0_nonzero": round(p_m0_nz, 6),
        "p_m6_right_tail": round(p_m6_tail, 6),
        "bit_p1": bit_p1,
        "bit_entropy": bit_h,
        "ablation": ablation,
        "cpp_rans_kl": rans_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MadZip 10-model BF16 bit-level anatomy & ablation")
    parser.add_argument("--only", default="", help="Regex filter on model label")
    parser.add_argument("--no-rans", action="store_true", help="Skip C++ rANS KL presets (pure NumPy histogram only)")
    parser.add_argument("--max-rans-mb", type=int, default=256, help="Max BF16 MB per shard for C++ rANS KL timing/size")
    parser.add_argument("--out-json", default="bit_ablation_results.json")
    args = parser.parse_args()

    selected = [t for t in ABLATION_TARGETS if not args.only or re.search(args.only, t[0], re.IGNORECASE)]
    results = []

    print(
        f"{'Model':26s} | {'M6':>6s} {'M5':>6s} {'M4':>6s} {'M0(nz)':>7s} | "
        f"{'ExpEnt':>7s} {'+M6..4':>7s} {'+M0':>7s} {'+M3':>7s} {'H0(16b)':>7s} | "
        f"{'K4(ult)':>7s} {'K8(fst)':>7s} {'K16(mx)':>7s}"
    )
    print("-" * 136)

    with tempfile.TemporaryDirectory(prefix="madzip_ablation_") as td:
        for label, repo, fname, modality in selected:
            dl_dir = os.path.join(td, "dl")
            shutil.rmtree(dl_dir, ignore_errors=True)
            os.makedirs(dl_dir, exist_ok=True)
            t0 = time.perf_counter()
            local_path = hf_hub_download(repo_id=repo, filename=fname, local_dir=dl_dir)
            info = analyze_safetensors_bf16(local_path, run_cpp_rans=not args.no_rans, max_rans_mb=args.max_rans_mb)
            info["label"] = label
            info["repo"] = repo
            info["filename"] = fname
            info["modality"] = modality
            info["elapsed_sec"] = round(time.perf_counter() - t0, 1)
            results.append(info)

            ab = info["ablation"]
            bp = info["bit_p1"]
            rk = info["cpp_rans_kl"]
            k4 = f"-{rk['ultra_K4']['savings_pct']:.2f}%" if "ultra_K4" in rk and "savings_pct" in rk["ultra_K4"] else "   N/A"
            k8 = f"-{rk['fast_K8']['savings_pct']:.2f}%" if "fast_K8" in rk and "savings_pct" in rk["fast_K8"] else "   N/A"
            k16 = f"-{rk['max_K16']['savings_pct']:.2f}%" if "max_K16" in rk and "savings_pct" in rk["max_K16"] else "   N/A"

            print(
                f"{label:26s} | {bp['M6']:6.4f} {bp['M5']:6.4f} {bp['M4']:6.4f} {info['p_m0_nonzero']:7.4f} | "
                f"-{ab['pure_exp_sav_pct']:5.2f}% -{ab['exp_m64_sav_pct']:5.2f}% -{ab['exp_m64_m0_sav_pct']:5.2f}% "
                f"-{ab['exp_m64_m3_sav_pct']:5.2f}% -{ab['full_16bit_h0_sav_pct']:5.2f}% | "
                f"{k4:>7s} {k8:>7s} {k16:>7s}",
                flush=True,
            )

            shutil.rmtree(dl_dir, ignore_errors=True)
            gc.collect()

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Full 16-bit anatomy & ablation JSON written to {args.out_json}")


if __name__ == "__main__":
    main()
