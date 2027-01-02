# MadZip

**Zero-Quantization, Bit-Exact Lossless Compression for BF16 LLMs**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mademiralay/madzip/blob/main/notebooks/madzip_colab_gpu_demo.ipynb)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-SmolLM2--135M--MadZip-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/mademiralay/SmolLM2-135M-MadZip)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Version 0.3.0](https://img.shields.io/badge/Release-v0.3.0-2E7D32.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![C++17 + OpenMP](https://img.shields.io/badge/C%2B%2B17-OpenMP-00599C.svg)
![CUDA C++ & Triton](https://img.shields.io/badge/GPU-CUDA%20C%2B%2B%20%26%20Triton-76B900.svg)

**MadZip** shrinks `bfloat16` AI model weights (Dense LLMs, MoE, VLMs, Embeddings, and Diffusion Transformers) by **~34.1–34.3% on disk/network** (`.safetensors` → `.mzip`, **1.0–1.7 GB/s** CPU RAM decode — **surpassing the pure-exponent Shannon entropy ceiling on 10/10 tested architectures**) and **24.8%–32.6% directly inside GPU VRAM** via a **3-tier Pareto GPU suite (`GPU12` / `GPU24` / `GPU224`) powered by 5 native CUDA C++ warp-`__popc()` fused kernels** (with automatic Triton fallback) and **0 bit errors (`SHA-256` bit-exact, `0.000000` GEMV diff vs cuBLAS)**. On an **NVIDIA L4 (`300 GB/s` GDDR6)**, fused CUDA decoding reaches **`1.24x` (`320.1 GB/s` effective)** with `GPU12` (`-24.8%` VRAM) and **`1.20x` (`311.9 GB/s` effective)** with `GPU24` (`-30.7%` VRAM) — **faster than uncompressed cuBLAS BF16 and faster than physical VRAM bandwidth**, with no quantization, no calibration dataset, and zero quality drop.

Created by **Muhammet Ali Demiralay** ([@mademiralay](https://github.com/mademiralay)).

![MadZip v0.3.0 Live NVIDIA L4 Pareto Benchmark](assets/madzip_v03_pareto_en.png)

---

## Why MadZip Works (Beyond Pure-Exponent Entropy)

A `bfloat16` weight has 16 bits: `S(1) | E(8) | M(7)`. Most lossless BF16 systems assume sign and mantissa bits are uniform noise and compress only the exponent (`E[7:0]`). In trained neural networks, three distinct structures actually exist:

1. **Extreme Exponent Skew**: ~97.5% of weights fall into just 8 exponents (~2.7 bits of entropy instead of 8 bits).
2. **Hidden Mantissa Biases (`M6, M5, M4` and `M0`)**:
   - The Gaussian bell curve decays across each exponent bucket, heavily biasing the upper mantissa bits (`M6` is only ~41.6% ones overall, and ~20.9% at large exponents).
   - IEEE-754 **Round-to-Nearest-Even (RNE)** during `FP32 → BF16` training leaves a permanent statistical fingerprint on the least-significant bit **`M0`** (~42.7% ones instead of 50%).
3. **Pure Noise Floor (`S, M3, M2, M1`)**: The remaining 4 bits carry `3.999 / 4.000` bits of entropy (incompressible white noise), so spending entropy coding cycles on them only wastes throughput.

MadZip exploits this exact bit-level physics with two purpose-built engines:

- **Engine 1 — Storage & Transfer (`madzip` CPU C++17 / OpenMP)**:
  - **12-bit Fusion Symbol**: fuses `(E[7:0], M6, M5, M4, M0)` into a single 12-bit symbol and stores `(S, M3, M2, M1)` raw as packed 4-bit nibbles — beating the pure-exponent Shannon limit on every tested model.
  - **KL-Clustered 512-Weight Stripes**: groups 512-weight stripes into `K` dynamic codebooks (`K=4/8/16`) via KL-divergence + 1st-order Markov cluster-ID coding, adapting automatically across attention, MLP, norm, and embedding distributions.
  - **8-Lane Branchless rANS**: 16-bit renormalization with L1-resident LUTs (`16 KB/cluster` in `ultra`/`fast`) and 32 MB `.safetensors` BF16 super-chunk coalescing.
- **Engine 2 — 3-Tier Pareto GPU VRAM Inference (`v0.3` Native CUDA C++ + Triton)**:
  - **`MadZip-GPU12` (Speed Mode, `-24.8%` VRAM, `12.03 bpw`)**: 4-bit nibble top-15 exponent table + sparse escape (`0.026%` on real weights; `86.85%` of tiles run completely branchless with **zero prefix sum and zero warp shuffle**). OpenMP CPU encode at **`991 MB/s`**.
  - **`MadZip-GPU24` (Balanced Mode, `-30.7%` VRAM, `11.09 bpw`)**: `2+4+8`-bit hierarchical tile exponent encoding — Ada Lovelace sweet spot (**`1.20x` cuBLAS** at **`-30.7%` VRAM** on L4).
  - **`MadZip-GPU224` (Compact Mode, `-32.6%` VRAM, `10.78 bpw`, default)**: row-aligned `2+2+4+8` hierarchical codec with 21-entry codebook (`0.0007%` Tier-3 rate, `99.58%` fast-path tiles, supports arbitrary non-1024 `K` shapes such as `5120×13824`).
  - **5 Native CUDA C++ Kernels (`madzip/gpu/madzip_cuda.cu`)**: SWAR + hardware `__popc()` + 5-step `__shfl_up_sync()`, coalesced `uint4` (128-bit) / `uint2` (64-bit) loads, hardware `__funnelshift_r()`, and conflict-free shared input tile `x_s[64][17]`. Verified with `40/40` verbatim 128-thread `std::barrier` + ASAN/UBSAN stress tests (`0` bit errors, `0` UB/OOB). Automatically falls back to Triton when `nvcc` is absent.
  - Runs on NVIDIA **T4 (`sm_75`), L4 / RTX 40-series (`sm_89`), A100 (`sm_80`), H100 (`sm_90`), and Blackwell (`sm_120`)**.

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

*\*Note: IBM ZipNN 0.5.4 was benchmarked in pure-byte CPU mode (`input_format="byte"`, Huffman, 1 thread) with SHA-256 verification. The empirical 16-bit Shannon entropy ceiling of these BF16 weights is ~34.5% (~10.48 bits/weight); `madzip-max` lands within ~0.2% of the information-theoretic limit.*

### 3. Live GPU Benchmarks (v0.3 Native CUDA C++ on Ada Lovelace L4 & Turing T4)

#### A. v0.3 Live NVIDIA L4 (`22.0 GB`, `sm_89` Ada Lovelace, `300 GB/s` GDDR6, PyTorch `2.14.1+cu130`)

Verified live with **`0 / 58,720,256` bit errors** and **`0.000000` max GEMV diff vs cuBLAS** across all kernels. Both `CUDA GPU12` and `CUDA GPU24` beat uncompressed PyTorch cuBLAS BF16 and **exceed the L4's 300 GB/s physical memory bandwidth ceiling**:

| Fused Decode GEMV (`4096 × 14336` BF16, 117.44 MB) | VRAM Footprint | Savings | Latency | Eff. Bandwidth | Speed vs cuBLAS | Max `|y - y_cuBLAS|` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Raw PyTorch BF16 `cuBLAS` (`F.linear`) | 117.44 MB (16.000 bpw) | 0.00% | 0.454 ms | 259.0 GB/s | 1.00x | Baseline |
| `MadZip` v0.2 Triton `GPU24` | 81.42 MB (11.093 bpw) | -30.67% | 0.563 ms | 208.7 GB/s | 0.81x | `0.000000` |
| **`MadZip` v0.3 CUDA `GPU12` (Speed)** | **88.32 MB (12.032 bpw)** | **-24.80%** | **0.367 ms** | **320.1 GB/s** | **1.24x faster!** | **`0.000000`** |
| **`MadZip` v0.3 CUDA `GPU24` (Balanced)** | **81.42 MB (11.093 bpw)** | **-30.67%** | **0.377 ms** | **311.9 GB/s** | **1.20x faster!** | **`0.000000`** |
| **`MadZip` v0.3 CUDA `GPU224` (Compact)** | **79.15 MB (10.783 bpw)** | **-32.60%** | **0.532 ms** | **220.7 GB/s** | **0.85x** | **`0.000000`** |

- **Prefill full-matrix decompression (`4096 × 14336`, L4):** All three codecs beat raw BF16 HBM `memcpy` (`1.018 ms`) — `Triton GPU24` **`0.822 ms` (`+24%`)**, `CUDA GPU224` **`0.837 ms` (`+22%`)**, `CUDA GPU12` **`0.866 ms` (`+18%`)**.
- **Arbitrary non-1024 `K` (`5120 × 13824` `Qwen2.5-14B down_proj`, L4, `0` bit errors):** `cuBLAS` `0.546 ms` · **`CUDA GPU12` (`-24.79%`) `0.458 ms` (`1.19x` faster than raw BF16!, `0.000000` diff)** · **`CUDA GPU224` (`-32.58%`) `0.601 ms` (`0.91x`, `0.000000` diff)**.
- **Live End-to-End LLMs on a Single 22 GB L4 (`v0.3`, `codec="gpu224"`, `backend="cuda"`):**

| Model (L4 `22.0 GB`) | Uncompressed BF16 VRAM | MadZip v0.3 `GPU224` Linear | Total / Peak VRAM | Decode Speed (`batch=1`) |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | 2.884 GB (`28.5 tok/s`) | 2.440 → **1.660 GB (-31.96%)** | **2.150 GB** | **`29.0 tok/s` (`1.02x` vs raw BF16)** |
| **`Qwen/Qwen2.5-14B-Instruct`** | **29.54 GB (OOM on 22 GB L4)** | 26.06 → **17.83 GB (-31.57%)** | **19.51 / 19.66 GB** | **`7.2 tok/s`** *(vs v0.2 `6.33`, v0.1 `2.3`)* |

- Giant vocabulary heads (such as `Qwen2.5-14B`'s 152k-vocab `lm_head`, `1.45 GiB`) are automatically row-chunked into `<= 128 MiB` slices inside `MadZipLinear`, keeping scratch overhead at `0 MB` during decode and `~0.16 GB` during prefill.

#### B. v0.3 Live NVIDIA Tesla T4 (`14.6 GB`, `sm_75` Turing, PyTorch `2.14.1+cu130`)

Even on a 2018 Turing **Tesla T4** (no native BF16 Tensor Cores, 40 SMs @ 1.59 GHz), **all 5 native CUDA C++ kernels pass with `0 / 58,720,256` bit errors and `0.000000` GEMV max diff vs cuBLAS**:

| Fused Decode GEMV (`4096 × 14336` BF16, 117.44 MB) | VRAM Footprint | Savings | Latency | Eff. Bandwidth | Speed vs cuBLAS | Max `|y - y_cuBLAS|` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Raw PyTorch BF16 `cuBLAS` (`F.linear`) | 117.44 MB (16.000 bpw) | 0.00% | 0.460 ms | 255.2 GB/s | 1.00x | Baseline |
| `MadZip` v0.2 Triton `GPU24` | 81.42 MB (11.093 bpw) | -30.67% | 1.180 ms | 99.5 GB/s | 0.39x | `0.000061` |
| **`MadZip` v0.3 CUDA `GPU12` (Speed)** | **88.32 MB (12.032 bpw)** | **-24.80%** | **0.473 ms** | **248.2 GB/s** | **0.97x** *(2.50x vs Triton)* | **`0.000000`** |
| **`MadZip` v0.3 CUDA `GPU24` (Balanced)** | **81.42 MB (11.093 bpw)** | **-30.67%** | **0.746 ms** | **157.4 GB/s** | **0.62x** *(1.58x vs Triton)* | **`0.000000`** |
| **`MadZip` v0.3 CUDA `GPU224` (Compact)** | **79.15 MB (10.783 bpw)** | **-32.60%** | **1.042 ms** | **112.7 GB/s** | **0.44x** *(1.13x vs Triton)* | **`0.000000`** |

- **Prefill decompression (`T4`):** **`CUDA GPU12` (`0.963 ms`) beats raw BF16 `memcpy` (`0.973 ms`)**. Non-1024 `K` (`5120×13824`): `GPU12` `0.688 ms` (`0.87x`), `GPU224` `1.158 ms` (`0.52x`), `0.000000` diff.
- **Live End-to-End LLMs (`T4`, `GPU224` CUDA):** `Qwen2.5-1.5B-Instruct` `2.884 → 2.150 GB` (`-31.96%` Linear) at **`22.5 tok/s` (`1.03x` faster than raw BF16 `21.8 tok/s`, token-for-token exact match `True`)**; `Qwen2.5-3B-Instruct` `5.17 → 3.55 GB` (`-31.34%`, peak `4.26 GB`) at `13.5 tok/s`.

Reproduce every GPU benchmark in 1 click on Google Colab (L4 or T4):  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mademiralay/madzip/blob/main/notebooks/madzip_colab_gpu_demo.ipynb)

### 4. Cross-Architecture, Multi-Modality & Information-Theoretic Proof (10 Models, 6 Vendors, 5 Modalities — `0` Bit Errors)

MadZip operates directly at the IEEE-754 `BF16` bit level and is **100% architecture-agnostic**. Verified bit-exact across every GPU codec (`GPU12` / `GPU24` / `GPU224`) and `.safetensors` Disk 12-bit Fusion (`fast`) against the **theoretical pure-exponent Huffman (`ExpHuff`) and Shannon entropy (`ExpEnt`) ceilings** via [`benchmarks/bench_multidomain.py`](benchmarks/bench_multidomain.py):

| Model | Modality / Vendor | GPU12 (Speed) | GPU24 (Bal.) | GPU224 (Max) | Pure Exp Huffman | Pure Exp Shannon | **MadZip Disk 12b** | Bit Errors |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `microsoft/Phi-4-mini-instruct` *(2/2)* | Dense LLM (Microsoft) | -24.79% | -30.69% | **-32.45%** | -33.65% | -33.88% | **-34.34%** | **0** |
| `unsloth/Llama-3.2-1B-Instruct` | Dense LLM (Meta) | -24.79% | -30.25% | **-32.19%** | -33.48% | -33.72% | **-34.30%** | **0** |
| **`Qwen/Qwen4-35B-A3B`** *(MoE 15/33)* | **35B MoE** (Alibaba) | -24.73% | -30.67% | **-32.21%** | -33.79% | -33.97% | **-34.28%** | **0** |
| `unsloth/gemma-3-1b-it` | Dense LLM (Google) | -24.69% | -30.36% | **-31.86%** | -33.52% | -33.74% | **-34.21%** | **0** |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | Reasoning (DeepSeek) | -24.75% | -30.22% | **-32.18%** | -33.59% | -33.84% | **-34.18%** | **0** |
| `Qwen/Qwen3-0.6B` | Dense LLM (Alibaba) | -24.79% | -29.87% | **-31.82%** | -33.27% | -33.49% | **-34.17%** | **0** |
| `Qwen/Qwen3-Embedding-0.6B` | **Embedding** (Alibaba) | -24.79% | -29.90% | **-31.83%** | -33.27% | -33.49% | **-34.12%** | **0** |
| `HuggingFaceTB/SmolLM2-135M` | Dense LLM (HF) | -24.66% | -29.88% | **-31.63%** | -33.45% | -33.69% | **-34.09%** | **0** |
| `shuttleai/shuttle-3-diffusion` *(DiT 3/3)* | **Image Diffusion** (FLUX) | -24.78% | -28.91% | **-30.93%** | -32.71% | -32.96% | **-34.07%** | **0** |
| `HuggingFaceTB/SmolVLM-256M-Instruct` | **Vision-Language** (HF) | -24.67% | -30.23% | **-31.84%** | -33.48% | -33.72% | **-34.01%** | **0** |

> **Breaking the Pure-Exponent Shannon Ceiling:** On **10 out of 10** architectures, MadZip Disk 12-bit Fusion beats not only pure-exponent Huffman (`+0.49` to `+1.36` percentage points) but the **theoretical pure-exponent Shannon entropy limit itself (`+0.29` to `+1.11` percentage points)** by capturing upper-mantissa (`M6, M5, M4`) Gaussian decay and the `M0` IEEE-754 RNE fingerprint. Also verified on `Qwen/Qwen3-30B-A3B` MoE shard 1/16 (`-34.12%` disk / `-29.75%` GPU24, `0` bit errors). On `Qwen/Qwen4-35B-A3B` (256-expert MoE, `105.8 GB` BF16), `madzip fast` beats `zstd -3 -T4` (`-21.68%`) by **`+12.60` percentage points** and shrinks the model to `~73.4 GB`, fitting on a single `80 GB` H100/A100 with `0` bit loss.

---

## Quickstart

### Installation

Requires Python 3.10+, NumPy, and a C++17 compiler with OpenMP (`g++` or `clang++`). For GPU VRAM inference with native CUDA C++ JIT compilation, install PyTorch, Triton, and Ninja (`pip install -e ".[gpu]"`).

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

### PyTorch GPU VRAM Lossless Inference (`MadZipLinear`, v0.3)

Works transparently on **any** PyTorch `nn.Module` containing `BF16` `nn.Linear` layers — Dense LLMs (`Qwen3/4`, `Llama 3`, `Gemma 3/4`, `DeepSeek-R1`, `Phi-4`), **MoE**, **VLMs**, and **Image/Video Diffusion Transformers** (`FLUX` / `DiT`). By default `only_bf16=True` leaves `FP32`/`FP16` routers or norms untouched for strict 0-bit-loss safety.

```python
import torch
from transformers import AutoModelForCausalLM
from madzip.gpu import compress_model_vram

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-14B",
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map="cpu",
).eval()

skip = ("lm_head",) if getattr(model.config, "tie_word_embeddings", True) else ()

# Pick your VRAM-vs-speed Pareto point:
#   codec="gpu224" -> Max compression (-32.6% VRAM, default)
#   codec="gpu24"  -> Balanced (-30.7% VRAM)
#   codec="gpu12"  -> Max speed (-24.8% VRAM, branchless nibble kernel)
stats = compress_model_vram(model, device="cuda", skip_names=skip, codec="gpu224", backend="auto")
print(f"VRAM ({stats['codec']}/{stats['backend']}): {stats['orig_linear_gb']:.2f} -> {stats['vram_linear_gb']:.2f} GB (-{stats['savings_pct']:.2f}%)")
```

---

## Running Tests & Benchmarks

```bash
# Run unit test suite (10 tests: CPU rANS presets/edge cases, .safetensors container,
# C++ vs NumPy GPU12/GPU24/GPU224 parity, fused GEMV tile math)
python -m unittest discover -s tests -v

# Run full 269 MB SmolLM2-135M benchmark against lz4 & zstd
python benchmarks/bench_full_model.py

# Run 10-model multi-architecture & multi-modality Pareto benchmark
python benchmarks/bench_multidomain.py
```

---

## Repository Structure

```text
madzip/
├── csrc/
│   ├── madzip_core.hpp          # C++17 + OpenMP 12-bit fusion KL-clustered 8-lane rANS engine
│   └── madzip_capi.cpp          # C ABI exports (rANS + OpenMP GPU12 / GPU24 / GPU224 encoders)
├── madzip/
│   ├── _native.py               # Zero-copy ctypes loader & native bindings
│   ├── safetensors_io.py        # Bit-exact .safetensors <-> .mzip super-chunk container codec
│   ├── cli.py                   # CLI: pack / unpack / verify / inspect
│   └── gpu/
│       ├── format12.py          # MadZip-GPU12 branchless 12-bit nibble speed codec (-24.8% VRAM)
│       ├── format.py            # MadZip-GPU24 tile-aligned balanced codec (-30.7% VRAM)
│       ├── format224.py         # MadZip-GPU224 row-aligned 2+2+4+8 compact codec (-32.6% VRAM)
│       ├── madzip_cuda.cu       # 5 native CUDA C++ warp-__popc() / uint4 / shared-x kernels
│       ├── cuda_ext.py          # Auto-JIT CUDA extension loader with clean Triton fallback
│       ├── triton_kernels.py    # Warp-parallel Triton decode & fused GEMV kernels
│       └── linear.py            # Drop-in PyTorch MadZipLinear + compress_model_vram()
├── notebooks/
│   └── madzip_colab_gpu_demo.ipynb  # 1-click Google Colab v0.3 5-way Pareto & LLM demo
├── benchmarks/
│   ├── bench_full_model.py      # Reproducible 269 MB SmolLM2-135M full-model benchmark
│   └── bench_multidomain.py     # Cross-architecture & multi-modality (LLMs, MoE, VLM, FLUX DiT) benchmark
├── tests/
│   └── test_madzip.py           # Bit-exact unit test suite (10 tests)
├── Makefile
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

---

## Honest Status, Related Work & Roadmap

MadZip sits in an active 2025–2026 lossless inference research ecosystem alongside **IBM ZipNN** (CPU byte-split + Huffman/Zstd, ~33.3–33.7%), **Brevis** (checkpoint archives, ~33.93%), **DFloat11** (GPU Huffman ~30% VRAM), **ZipServ** (ASPLOS'26 Tensor Core `ZipGEMM`), **ZipFusion** (Dec 2026 12-bit Nibble weight + KV compression), and **AmaFloat** (Dec 2026 Rust persistent megakernel).

**Verified today (`v0.3.0`):**
- **CPU `.safetensors` engine (`madzip`):** Verified bit-exact (`SHA-256`) across 10+ real Hugging Face architectures, achieving **34.01%–34.34%** savings (`~10.52` bpw, beating the pure-exponent Shannon ceiling on 10/10 models) and **0.9–1.7 GB/s** 4-core RAM decode.
- **GPU VRAM engine (`v0.3` Native CUDA C++ `GPU12` / `GPU24` / `GPU224` + Triton):**
  - Verified live on **NVIDIA L4 (`22.0 GB`, `sm_89` Ada Lovelace, `300 GB/s` GDDR6):** **`0` bit errors** across `58.7M` weights and **`0.000000`** max GEMV diff vs cuBLAS across all kernels; **`CUDA GPU12` runs `1.24x` faster than raw cuBLAS BF16 (`0.367` vs `0.454 ms`, `320.1 GB/s` effective — exceeding physical VRAM bandwidth!)**, **`CUDA GPU24` runs `1.20x` faster (`0.377 ms`, `311.9 GB/s` effective) while cutting `-30.67%` VRAM**, and `CUDA GPU12` hits **`1.19x`** even on non-1024 `K` (`5120×13824`). End-to-end **`Qwen2.5-14B-Instruct`** (`29.54 GB` BF16, OOM natively) fits inside **`19.51 GB` (`19.66 GB` peak, `-31.57%` linear)** at **`7.2 tok/s`**, while `Qwen2.5-1.5B` runs **`1.02x` faster than raw BF16** (`29.0` vs `28.5 tok/s`).
  - Verified live on **NVIDIA Tesla T4 (`14.6 GB`, `sm_75` Turing):** **`0` bit errors**, **`0.000000`** GEMV diff; `CUDA GPU12` reaches **`0.97x` cuBLAS** (`2.50x` faster than Triton v0.2) and beats raw `memcpy` on prefill decompression (`0.963` vs `0.973 ms`); end-to-end `Qwen2.5-1.5B` with `GPU224` (`-31.96%` linear) runs **`1.03x` faster than raw BF16** (`22.5` vs `21.8 tok/s`) with exact token-for-token parity.
- **Numerical note:** All weights are reconstructed with **0 bit error**. In `use_fused_gemv=True` (default), FP32 accumulation happens inside CUDA registers (`0.000000` max diff vs cuBLAS on tested `4096×14336` and `5120×13824` matrices); across long greedy generation chains, tiny FP32 reduction-order differences (`<= 1 BF16 ULP`) can occasionally flip a tie-break token on some GPUs — set `use_fused_gemv=False` if strict cuBLAS floating-point reduction order is required.

**Roadmap (`v0.4+`):**
- **`v0.4` (`@torch.library.custom_op` + CUDA Graphs + `A100` / `Blackwell` / `RTX 4060 Ti` sweep):** Eliminate per-layer eager Python dispatch overhead (~10 ms/token) to turn our `1.24x` single-kernel speedup into full end-to-end `tok/s` wins on 7B–14B models, and split FP16/FP32 CUDA templates to cut first-run JIT compile time by ~3x.
- **`v0.5` (Tensor Core Fused Batched GEMM `mma.m16n8k16` + `.mzip-gpu`):** Accelerate `batch > 1` / prefill directly from compressed weights and cut model load time to `<3s`.
- **`v0.6+`:** Lossless KV Cache (`MadZip-KV12`), Base→Fine-Tune delta compression (`Ordered-BF16 ZigZag`, preliminary `-51.52%` on `SmolLM2-135M`), and `vLLM` / `SGLang` / `llama.cpp` integration.

---

## Citation

If you use **MadZip** in your work, please cite it using [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{demiralay2027madzip,
  author       = {Demiralay, Muhammet Ali},
  title        = {MadZip: Zero-Quantization, Bit-Exact Lossless Compression for BF16 LLMs},
  year         = {2027},
  version      = {0.3.0},
  url          = {https://github.com/mademiralay/madzip},
  license      = {Apache-2.0}
}
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
