# MadZip

**Zero-Quantization, Bit-Exact Lossless Compression for BF16 LLMs**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mademiralay/madzip/blob/main/notebooks/madzip_colab_gpu_demo.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![C++17 + OpenMP](https://img.shields.io/badge/C%2B%2B17-OpenMP-00599C.svg)
![Triton GPU](https://img.shields.io/badge/GPU-Triton%20Kernel-76B900.svg)

**MadZip** shrinks `bfloat16` Large Language Model weights by **~34.1% on disk/network** (`.safetensors` → `.mzip`, **1.0–1.7 GB/s** CPU RAM decode) and **~30% directly inside GPU VRAM** (`MadZip-GPU24` Triton kernel) with **0 bit errors (`SHA-256` bit-exact)** — no quantization, no calibration dataset, no perplexity drop.

Created by **Muhammet Ali Demiralay** ([@mademiralay](https://github.com/mademiralay)).

---

## Why MadZip Works (The Physics of Trained BF16 Weights)

A `bfloat16` weight has 16 bits: `S(1) | E(8) | M(7)`. In trained neural networks:

1. **Extreme Exponent Skew**: ~97.5% of weights fall into just 8 exponents (~2.7 bits of entropy instead of 8 bits).
2. **Hidden Mantissa Biases (`M6, M5, M4` and `M0`)**:
   - The Gaussian bell curve decays across each exponent bucket, heavily biasing the top mantissa bits (`M6` is only ~41.6% ones overall, and ~20.9% at large exponents).
   - IEEE-754 **Round-to-Nearest-Even (RNE)** during `FP32 → BF16` training leaves a permanent statistical fingerprint on the least-significant bit **`M0`** (~42.7% ones instead of 50%).
3. **Pure Noise Floor (`S, M3, M2, M1`)**: The remaining 4 bits carry `3.999 / 4.000` bits of entropy (incompressible white noise), so spending entropy coding cycles on them only wastes speed.

MadZip exploits this exact structure with two purpose-built engines:

- **Engine 1 — Storage & Transfer (`madzip` CPU C++17 / OpenMP)**:
  - **12-bit Fusion Symbol**: fuses `(E[7:0], M6, M5, M4, M0)` into a single 12-bit symbol and stores `(S, M3, M2, M1)` raw as packed 4-bit nibbles.
  - **KL-Clustered 512-Weight Stripes**: groups 512-weight stripes into `K` dynamic codebooks (`K=4/8/16`) via KL-divergence + 1st-order Markov cluster-ID coding, adapting automatically across attention, MLP, norm, and embedding distributions.
  - **8-Lane Branchless rANS**: 16-bit renormalization with L1-resident LUTs (`16 KB/cluster` in `ultra`/`fast`) and 32 MB `.safetensors` BF16 super-chunk coalescing.
- **Engine 2 — GPU VRAM Inference (`MadZip-GPU24` Triton Kernel)**:
  - Warp-parallel, power-of-2 aligned hierarchical exponent encoding (`2-bit Tier-0 + 4-bit Tier-1 + 8-bit Tier-2` per 1024-weight tile + coalesced 8-bit `S+M`).
  - Zero bit-chasing Huffman state machines; decompresses directly inside VRAM into a reusable scratch buffer before `F.linear` via drop-in `MadZipLinear`.
  - Runs on NVIDIA **T4 (`sm_75`), L4 (`sm_89`), A100 (`sm_80`), and H100 (`sm_90`)**.

---

## Verified Benchmarks

### 1. Full Model `.safetensors` Container (`HuggingFaceTB/SmolLM2-135M`, 269.06 MB, 272 tensors)

Measured end-to-end on a 4-vCPU Intel Xeon VM (full file including JSON header and all 272 tensors, bit-exact `SHA-256` verified):

| Compressor | Output Size | Savings | Ratio | Pack (disk) | Unpack (disk) | RAM Unpack (4c) | Bit-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Uncompressed `.safetensors` | 269.06 MB | 0.00% | 1.000x | — | — | — | Baseline |
| `lz4 -1` | 269.04 MB | 0.01% | 1.000x | 169.7 MB/s | 585.3 MB/s | — | SHA-256 |
| `zstd -3` | 210.49 MB | 21.77% | 1.278x | 147.5 MB/s | 462.7 MB/s | — | SHA-256 |
| `zstd -19 -T4` | 206.33 MB | 23.32% | 1.304x | 4.3 MB/s | 122.9 MB/s | — | SHA-256 |
| **`madzip-ultra` (4c)** | **177.57 MB** | **34.00%** | **1.515x** | 56.9 MB/s | 375.1 MB/s | **1,153 MB/s** | **SHA-256** |
| **`madzip-fast` (4c)** | **177.55 MB** | **34.01%** | **1.515x** | 64.2 MB/s | **440.5 MB/s** | **1,041 MB/s** | **SHA-256** |
| **`madzip-max` (4c)** | **177.35 MB** | **34.09%** | **1.517x** | 56.8 MB/s | 383.5 MB/s | **887 MB/s** | **SHA-256** |

> Compared to `zstd -19`, **`madzip-max` produces a 29 MB smaller file (34.09% vs 23.32%), packs 13x faster, and unpacks 3.1x faster.**

### 2. Raw BF16 Weights vs IBM ZipNN 0.5.4 & `xz`

Measured on `Qwen/Qwen2.5-0.5B` Layer 0 (29.82 MB BF16) and unseen zero-tuning `SmolLM2-135M` Layers 0–3 (28.32 MB BF16) on the same 4-vCPU Xeon host:

| Compressor | Qwen2.5-0.5B L0 (29.82 MB) | Bits / Weight | Unseen SmolLM2 L0–3 (28.32 MB) | RAM Unpack (Qwen) |
| :--- | ---: | ---: | ---: | ---: |
| `zstd -19` | 23.32 MB (21.80%) | 12.512 | — | 257.4 MB/s |
| `xz -6` | 21.16 MB (29.05%) | 11.352 | — | 14.8 MB/s |
| `IBM ZipNN 0.5.4` (Huffman, 1c)* | 19.89 MB (33.31%) | 10.670 | 18.87 MB (33.37%) | 415.0 MB/s (1c) |
| **`madzip-ultra` (4c)** | **19.65 MB (34.13%)** | **10.539** | **18.68 MB (34.03%)** | **1,538.1 MB/s (4c)** |
| **`madzip-fast` (4c)** | **19.63 MB (34.19%)** | **10.529** | **18.66 MB (34.10%)** | **1,204.9 MB/s (4c) / 416.6 (1c)** |
| **`madzip-max` (4c)** | **19.60 MB (34.28%)** | **10.515** | **18.64 MB (34.18%)** | **1,042.8 MB/s (4c)** |

*\*Note: IBM ZipNN 0.5.4 was benchmarked in pure-byte CPU mode (`input_format="byte"`, Huffman, 1 thread) with SHA-256 verification. The empirical Shannon entropy ceiling of these BF16 weights is ~34.5% (~10.48 bits/weight); `madzip-max` lands within ~0.2% of the information-theoretic limit.*

### 3. Live NVIDIA L4 (22 GB, `sm_89`) GPU Benchmarks (`MadZip-GPU24` Triton Kernel)

Verified end-to-end on Google Colab **NVIDIA L4 (22.0 GB VRAM, `sm_89`, PyTorch 2.14.1+cu130, Triton 3.8.0)**:

#### A. Raw Triton Kernel Speed & Bit-Exactness (`4096 × 14336` BF16 MLP Matrix, 58.7M weights)

| Operation | Footprint | Latency | Effective Output | Total HBM R+W | Bit Errors |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Raw BF16 HBM `memcpy` (`copy_`) | 117.44 MB (16.000 bpw) | 1.022 ms | 114.9 GB/s | 229.7 GB/s | Baseline |
| **`MadZip-GPU24` Triton Decode** | **81.42 MB (11.093 bpw, -30.67%)** | **0.836 ms** | **140.5 GB/s** | **237.9 GB/s** | **0 / 58,720,256** |

> `MadZip-GPU24` decompresses **22% faster than raw uncompressed BF16 `memcpy`** on the exact same L4 GPU while cutting VRAM by 30.67% with zero bit errors.

#### B. End-to-End Lossless LLM Inference on a Single 22 GB L4 GPU

| Model | Uncompressed BF16 VRAM | MadZip-GPU24 Linear VRAM | Total / Peak GPU VRAM | Speed (`batch=1`) | Output Parity |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | 2.876 GB (`17.9 tok/s`) | 2.440 → **1.699 GB (-30.36%)** | **2.176 GB** | **18.0 tok/s** | **100% token-exact (`True`)** |
| **`Qwen/Qwen2.5-14B-Instruct`** | **29.54 GB (OOM on 22 GB L4)** | 26.06 → **18.37 GB (-29.50%)** | **20.05 GB / 20.21 GB Peak** | **2.3 tok/s** *(v0.1 two-pass)* | **0 bit weight loss** |

- Across all 210 2D BF16 Linear layers of `SmolLM2-135M`, `MadZip-GPU24` similarly cuts VRAM from `212.34 MB` → **`148.89 MB`** (`-29.88%`, `11.219 bits/weight`).
- Giant vocabulary heads (such as `Qwen2.5-14B`'s 152k-vocab `lm_head`, `1.45 GiB`) are automatically row-chunked into `<= 128 MiB` slices inside `MadZipLinear`, keeping scratch peak overhead at just `~0.16 GB` across the entire 14B model.
- Fast **C++17 + OpenMP `madzip_encode_gpu24`** accelerates CPU model packing by **28x** over pure NumPy (`590 MB/s` vs `21 MB/s`, verified 100% byte-for-byte identical).

Reproduce every number above in 1 click on Google Colab (L4 or T4):  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mademiralay/madzip/blob/main/notebooks/madzip_colab_gpu_demo.ipynb)

---

## Quickstart

### Installation

Requires Python 3.10+, NumPy, and a C++17 compiler with OpenMP (`g++` or `clang++`). For GPU VRAM inference, install PyTorch and Triton (`pip install -e ".[gpu]"`).

```bash
git clone https://github.com/mademiralay/madzip.git
cd madzip
make
pip install --no-build-isolation --no-deps -e .
```

### CLI: Compress & Verify `.safetensors`

```bash
# Compress any BF16 .safetensors shard (presets: ultra | fast | max)
madzip pack model.safetensors -p fast

# Inspect container metadata without decompressing
madzip inspect model.safetensors.mzip

# Verify 0-bit-error SHA-256 integrity
madzip verify model.safetensors.mzip

# Restore byte-for-byte identical original .safetensors
madzip unpack model.safetensors.mzip -o restored.safetensors
```

### Python API (CPU `.safetensors` & Raw Buffers)

```python
from madzip import pack_safetensors, unpack_safetensors, compress_bf16, decompress_bf16

# Full .safetensors container (preserves exact header, padding, and SHA-256)
stats = pack_safetensors("model.safetensors", "model.safetensors.mzip", preset="fast")
print(f"Saved {stats['savings_pct']:.2f}% ({stats['ratio']:.3f}x)")

unpack_safetensors("model.safetensors.mzip", "restored.safetensors", verify_hash=True)
```

### PyTorch GPU VRAM Lossless Inference (`MadZipLinear`)

```python
import torch
from transformers import AutoModelForCausalLM
from madzip.gpu import compress_model_vram

# Load on CPU in exact BF16, then stream compressed Linear layers onto a single GPU
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-14B-Instruct",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map="cpu",
).eval()

skip = ("lm_head",) if getattr(model.config, "tie_word_embeddings", True) else ()
stats = compress_model_vram(model, device="cuda", skip_names=skip)
print(f"VRAM: {stats['orig_linear_gb']:.2f} GB -> {stats['vram_linear_gb']:.2f} GB (-{stats['savings_pct']:.2f}%)")
```

---

## Running Tests & Benchmarks

```bash
# Run unit test suite (CPU rANS presets/edge cases, .safetensors container, C++ vs NumPy GPU24 parity)
python -m unittest discover -s tests -v

# Run full 269 MB SmolLM2-135M benchmark against lz4 & zstd
python benchmarks/bench_full_model.py
```

---

## Repository Structure

```text
madzip/
├── csrc/
│   ├── madzip_core.hpp          # C++17 + OpenMP 12-bit fusion KL-clustered 8-lane rANS engine
│   └── madzip_capi.cpp          # C ABI exports (rANS + 28x faster OpenMP GPU24 encoder)
├── madzip/
│   ├── _native.py               # Zero-copy ctypes loader & native bindings
│   ├── safetensors_io.py        # Bit-exact .safetensors <-> .mzip super-chunk container codec
│   ├── cli.py                   # CLI: pack / unpack / verify / inspect
│   └── gpu/
│       ├── format.py            # MadZip-GPU24 tile-aligned hierarchical VRAM codec + CPU verifier
│       ├── triton_kernels.py    # Warp-parallel Triton GPU decompression kernel
│       └── linear.py            # Drop-in PyTorch MadZipLinear (with row-chunking) + compress_model_vram()
├── notebooks/
│   └── madzip_colab_gpu_demo.ipynb  # 1-click Google Colab GPU benchmark & 7B/14B LLM demo
├── benchmarks/
│   └── bench_full_model.py      # Reproducible 269 MB SmolLM2-135M full-model benchmark
├── tests/
│   └── test_madzip.py           # Bit-exact unit test suite
├── Makefile
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

---

## Honest Status, Related Work & Roadmap

MadZip sits in an active 2025–2026 research area alongside **IBM ZipNN** (CPU byte-split + Huffman/Zstd, ~33.3–33.7%), **Brevis** (program-synthesis checkpoint archives, ~33.93%), **DFloat11** (GPU Huffman ~30% VRAM savings), and **ZipServ / Cloudflare Unweight** (fused decompression-GEMM).

**Verified today (v0.1.0):**
- **CPU `.safetensors` engine (`madzip`)**: Verified bit-exact (`SHA-256`) on real HuggingFace models (`SmolLM2-135M`, `Qwen2.5-0.5B`), achieving **34.09%–34.28%** savings (~10.52 bits/weight, within ~0.2% of the BF16 Shannon limit) and **0.9–1.7 GB/s** 4-core RAM decode.
- **GPU VRAM engine (`MadZip-GPU24`)**: Verified live on **NVIDIA L4 (22 GB, `sm_89`)** — **0 bit errors** across 58.7M weights (`0.836 ms` vs `1.022 ms` raw `memcpy`), token-for-token identical on `Qwen2.5-1.5B` (`18.0` vs `17.9 tok/s`, `-30.36%` Linear VRAM), and runs **29.54 GB BF16 `Qwen2.5-14B-Instruct` losslessly inside 20.21 GB peak VRAM** on a single 22 GB L4.

**Known limitations & v0.2 roadmap:**
- **Two-pass GPU decode (v0.1)**: `MadZipLinear` currently decompresses one layer into a shared scratch buffer before `F.linear` (~3.8x HBM traffic on 14B decode → `2.3 tok/s` on L4). **v0.2 target**: fused Triton decompression-GEMV kernel (`batch=1..4`) decoding weights directly in registers without writing the scratch matrix to HBM — targeting **3x–4x faster 14B decode** and potentially beating uncompressed BF16 throughput on memory-bound GPUs.
- **Data types**: Currently specialized for `BF16` tensors (other dtypes such as `F32`/`FP16` are stored verbatim with zero loss); `FP8` and `FP16` codecs are planned.
- **Ecosystem hooks**: Direct `transformers` / `vLLM` / `huggingface_hub` streaming loader integration.

---

## Citation

If you use **MadZip** in your work, please cite it using [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{demiralay2026madzip,
  author       = {Demiralay, Muhammet Ali},
  title        = {MadZip: Zero-Quantization, Bit-Exact Lossless Compression for BF16 LLMs},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/mademiralay/madzip},
  license      = {Apache-2.0}
}
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
