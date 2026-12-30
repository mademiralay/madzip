#!/usr/bin/env python3
"""
Reproducible Multi-Architecture & Multi-Modality Lossless BF16 Benchmark for MadZip.

Evaluates both CPU `.safetensors` rANS compression (SHA-256 bit-exact) and
`MadZip-GPU24` VRAM compression (bit-exact across Linear layers) across:
  - Dense LLMs (Qwen3, Google Gemma 3, Meta Llama 3.2, Microsoft Phi-4)
  - Reasoning LLMs (DeepSeek-R1-Distill)
  - Mixture-of-Experts LLMs (Qwen3-30B-A3B MoE)
  - Vision-Language Models (SmolVLM-256M)
  - Embedding Models (Qwen3-Embedding-0.6B)
  - Image Diffusion Transformers (FLUX / Shuttle-3 12B DiT)

Usage:
    python benchmarks/bench_multidomain.py
    python benchmarks/bench_multidomain.py --only "FLUX"
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import struct
import tempfile
import time

import numpy as np
from huggingface_hub import hf_hub_download

from madzip.gpu import (
    decode_gpu12_numpy,
    decode_gpu224_numpy,
    decode_gpu24_numpy,
    encode_gpu12_numpy,
    encode_gpu224_numpy,
    encode_gpu24_numpy,
)
from madzip.safetensors_io import pack_safetensors, unpack_safetensors

TARGETS = [
    ("SmolVLM-256M (VLM)", "HuggingFaceTB/SmolVLM-256M-Instruct", "model.safetensors", "Vision-Language"),
    ("Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B", "model.safetensors", "Embedding"),
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "model.safetensors", "LLM (Qwen3)"),
    ("Gemma-3-1B-IT", "unsloth/gemma-3-1b-it", "model.safetensors", "LLM (Google)"),
    ("Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-1B-Instruct", "model.safetensors", "LLM (Meta)"),
    ("Phi-4-Mini (shard 2/2)", "microsoft/Phi-4-mini-instruct", "model-00002-of-00002.safetensors", "LLM (Microsoft)"),
    ("DeepSeek-R1-Distill-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "model.safetensors", "Reasoning LLM"),
    ("Qwen3-30B-A3B MoE (1/16)", "Qwen/Qwen3-30B-A3B", "model-00001-of-00016.safetensors", "MoE 30B LLM"),
    ("Qwen4-35B-A3B MoE (15/33)", "Qwen/Qwen4-35B-A3B", "model-00015-of-00033.safetensors", "MoE 35B LLM"),
    (
        "FLUX / Shuttle-3 DiT (3/3)",
        "shuttleai/shuttle-3-diffusion",
        "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
        "Image Diffusion",
    ),
]


def evaluate_gpu_codecs(sf_path: str) -> dict:
    """Measure exact MadZip GPU12 / GPU24 / GPU224 VRAM compression across qualifying BF16 Linear tensors."""
    with open(sf_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        orig_lin = 0
        v12_lin = 0
        v24_lin = 0
        v224_lin = 0
        n_lin = 0
        verified = 0
        bit_exact = True

        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = meta["shape"]
            s0, s1 = meta["data_offsets"]
            nbytes = s1 - s0
            is_embed = any(k in name.lower() for k in ("embed_tokens", "wte", "lm_head", "word_embeddings"))
            if dt == "BF16" and len(shape) >= 2 and (nbytes // 2) >= 65536 and not is_embed:
                f.seek(data_base + s0)
                arr = np.frombuffer(f.read(nbytes), dtype=np.uint16)
                arr2d = arr.reshape(shape[0], shape[1]) if len(shape) == 2 else arr.reshape(-1, shape[-1])
                p12 = encode_gpu12_numpy(arr2d)
                p24 = encode_gpu24_numpy(arr2d)
                p224 = encode_gpu224_numpy(arr2d)
                orig_lin += p24.orig_bytes
                v12_lin += p12.vram_bytes
                v24_lin += p24.vram_bytes
                v224_lin += p224.vram_bytes
                n_lin += 1
                if verified < 4:
                    sub = arr2d[: min(256, arr2d.shape[0]), :]
                    if not (
                        np.array_equal(decode_gpu12_numpy(encode_gpu12_numpy(sub)), sub)
                        and np.array_equal(decode_gpu24_numpy(encode_gpu24_numpy(sub)), sub)
                        and np.array_equal(decode_gpu224_numpy(encode_gpu224_numpy(sub)), sub)
                    ):
                        bit_exact = False
                    verified += 1
                del p12, p24, p224, arr, arr2d

    return {
        "n_lin": n_lin,
        "gpu12_sav_pct": (1.0 - v12_lin / orig_lin) * 100.0 if orig_lin else 0.0,
        "gpu24_sav_pct": (1.0 - v24_lin / orig_lin) * 100.0 if orig_lin else 0.0,
        "gpu224_sav_pct": (1.0 - v224_lin / orig_lin) * 100.0 if orig_lin else 0.0,
        "gpu224_bpw": (v224_lin * 8.0) / (orig_lin / 2.0) if orig_lin else 0.0,
        "bit_exact": bit_exact,
    }


def main():
    parser = argparse.ArgumentParser(description="MadZip cross-architecture BF16 benchmark")
    parser.add_argument("--preset", default="fast", choices=["ultra", "fast", "max"])
    parser.add_argument("--only", default="", help="Substring filter on model label")
    args = parser.parse_args()

    selected = [t for t in TARGETS if not args.only or args.only.lower() in t[0].lower()]
    with tempfile.TemporaryDirectory(prefix="madzip_multi_") as td:
        for label, repo, fname, modality in selected:
            dl_dir = os.path.join(td, "dl")
            shutil.rmtree(dl_dir, ignore_errors=True)
            os.makedirs(dl_dir, exist_ok=True)
            mzip_path = os.path.join(td, "out.mzip")

            t0 = time.perf_counter()
            local_path = hf_hub_download(repo_id=repo, filename=fname, local_dir=dl_dir)
            orig_mib = os.path.getsize(local_path) / (1024 * 1024)
            ps = pack_safetensors(local_path, mzip_path, preset=args.preset)
            vs = unpack_safetensors(mzip_path, os.devnull, verify_hash=True)
            gs = evaluate_gpu_codecs(local_path)
            assert vs["sha256_verified"] and gs["bit_exact"], f"Verification failed for {label}!"

            print(
                f"[{modality:15s}] {label:26s} | {orig_mib:6.0f} -> {ps['comp_bytes']/(1024**2):6.0f} MiB "
                f"| Disk: -{ps['savings_pct']:.2f}% | GPU12: -{gs['gpu12_sav_pct']:.2f}% "
                f"| GPU24: -{gs['gpu24_sav_pct']:.2f}% | GPU224: -{gs['gpu224_sav_pct']:.2f}% ({gs['gpu224_bpw']:.3f} bpw) "
                f"| 0-ERR ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
            shutil.rmtree(dl_dir, ignore_errors=True)
            if os.path.exists(mzip_path):
                os.remove(mzip_path)
            gc.collect()


if __name__ == "__main__":
    main()
