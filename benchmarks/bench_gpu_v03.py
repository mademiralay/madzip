#!/usr/bin/env python3
"""
Standalone MadZip v0.3 GPU Pareto Benchmark (Linux, WSL2, & Windows RTX/Datacenter GPUs).

Works with or without Triton installed: runs the full native CUDA C++ v0.3 shootout
(cuBLAS BF16 vs CUDA GPU12 / GPU24 / GPU224 + optional Triton GPU24) with strict
0-bit-error decompression and GEMV parity verification.

Usage:
    python benchmarks/bench_gpu_v03.py
    python benchmarks/bench_gpu_v03.py --llm Qwen/Qwen2.5-1.5B-Instruct --codec gpu24
    python benchmarks/bench_gpu_v03.py --llm Qwen/Qwen3-8B --codec gpu24
"""

from __future__ import annotations

import argparse
import gc
import time

import numpy as np
import torch
import torch.nn.functional as F

from madzip.gpu import (
    HAS_TRITON,
    cuda_ext_error,
    decompress_gpu12_cuda,
    decompress_gpu224_cuda,
    decompress_gpu24_triton,
    encode_gpu12_numpy,
    encode_gpu224_numpy,
    encode_gpu24_numpy,
    gemv_gpu12_cuda,
    gemv_gpu224_cuda,
    gemv_gpu24_cuda,
    gemv_gpu24_triton,
    has_cuda_ext,
)


def bench_ms(fn, warmup: int = 20, iters: int = 120) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def run_kernel_shootout() -> None:
    assert torch.cuda.is_available(), "CUDA GPU not detected by PyTorch!"
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    print(f"GPU: {props.name} | VRAM: {vram_gb:.1f} GB | SM: {props.major}.{props.minor}")
    print(f"PyTorch: {torch.__version__} | Native BF16: {torch.cuda.is_bf16_supported()} | Triton: {HAS_TRITON}")

    t0 = time.perf_counter()
    if not has_cuda_ext(verbose=False):
        raise RuntimeError(f"Native CUDA C++ extension failed to build: {cuda_ext_error()}")
    print(f"[READY] Native CUDA C++ v0.3 extension ready in {time.perf_counter() - t0:.1f}s\n")

    dev = torch.device("cuda")
    rng = np.random.default_rng(42)

    # --- Test A: 4096 x 14336 BF16 MLP Matrix (117.44 MB) ---
    ROWS, COLS = 4096, 14336
    w_bf16_cpu = torch.from_numpy(rng.normal(0.0, 0.025, size=(ROWS, COLS)).astype(np.float32)).to(torch.bfloat16).contiguous()
    w_u16 = w_bf16_cpu.view(torch.int16).numpy().view(np.uint16)

    p12 = encode_gpu12_numpy(w_u16)
    p24 = encode_gpu24_numpy(w_u16)
    p224 = encode_gpu224_numpy(w_u16)
    print(f"Matrix: {ROWS} x {COLS} BF16 ({p24.orig_bytes / 1e6:.2f} MB | 16.000 bits/weight)")
    print(f"  MadZip-GPU12  (v0.3 Speed   ) : {p12.vram_bytes / 1e6:.2f} MB ({p12.bits_per_weight:.3f} bpw | -{p12.savings_pct:.2f}% VRAM)")
    print(f"  MadZip-GPU24  (v0.2 Balanced) : {p24.vram_bytes / 1e6:.2f} MB ({p24.bits_per_weight:.3f} bpw | -{p24.savings_pct:.2f}% VRAM)")
    print(f"  MadZip-GPU224 (v0.3 Compact ) : {p224.vram_bytes / 1e6:.2f} MB ({p224.bits_per_weight:.3f} bpw | -{p224.savings_pct:.2f}% VRAM)")

    w_ref = w_bf16_cpu.to(dev)
    scratch = torch.empty(p24.numel, dtype=torch.int16, device=dev)

    sm12, nib12, esc12, oe12, cb12 = [torch.from_numpy(a).to(dev) for a in (p12.sm, p12.nibbles, p12.esc_raw, p12.tile_esc_offsets, p12.codebook)]
    sm24, t0_24, t1_24, t2_24, o1_24, o2_24, cb24 = [torch.from_numpy(a).to(dev) for a in (p24.sm, p24.tier0_packed, p24.tier1_packed, p24.tier2_raw, p24.tile_t1_offsets, p24.tile_t2_offsets, p24.codebook)]
    sm224, t0_224, t1_224, t2_224, t3_224, o1_224, o2_224, o3_224, cb224 = [torch.from_numpy(a).to(dev) for a in (p224.sm, p224.tier0_packed, p224.tier1_packed, p224.tier2_packed, p224.tier3_raw, p224.tile_t1_offsets, p224.tile_t2_offsets, p224.tile_t3_offsets, p224.codebook)]

    assert torch.equal(decompress_gpu12_cuda(sm12, nib12, esc12, oe12, cb12, p12.shape, p12.rows, p12.cols, p12.cols_pad, p12.tiles_per_row, out_buf=scratch).view(torch.int16), w_ref.view(torch.int16)), "GPU12 BIT MISMATCH!"
    assert torch.equal(decompress_gpu224_cuda(sm224, t0_224, t1_224, t2_224, t3_224, o1_224, o2_224, o3_224, cb224, p224.shape, p224.rows, p224.cols, p224.cols_pad, p224.tiles_per_row, out_buf=scratch).view(torch.int16), w_ref.view(torch.int16)), "GPU224 BIT MISMATCH!"
    if HAS_TRITON:
        assert torch.equal(decompress_gpu24_triton(sm24, t0_24, t1_24, t2_24, o1_24, o2_24, cb24, p24.shape, out_buf=scratch).view(torch.int16), w_ref.view(torch.int16)), "GPU24 Triton BIT MISMATCH!"
    print(f"\n[VERIFIED] 100% BIT-EXACT (0 bit errors across {p24.numel:,} weights)!")

    copy_dst = torch.empty_like(w_ref)
    ms_copy = bench_ms(lambda: copy_dst.copy_(w_ref))
    ms_dec12 = bench_ms(lambda: decompress_gpu12_cuda(sm12, nib12, esc12, oe12, cb12, p12.shape, p12.rows, p12.cols, p12.cols_pad, p12.tiles_per_row, out_buf=scratch))
    ms_dec224 = bench_ms(lambda: decompress_gpu224_cuda(sm224, t0_224, t1_224, t2_224, t3_224, o1_224, o2_224, o3_224, cb224, p224.shape, p224.rows, p224.cols, p224.cols_pad, p224.tiles_per_row, out_buf=scratch))
    print("\n--- Full-Matrix Decompression (Prefill Path) ---")
    print(f"Raw BF16 HBM memcpy        : {ms_copy:.3f} ms ({(2*p24.orig_bytes/1e9)/(ms_copy/1e3):.1f} GB/s R+W)")
    print(f"MadZip-GPU12  CUDA   v0.3  : {ms_dec12:.3f} ms (Eff out: {(p12.orig_bytes/1e9)/(ms_dec12/1e3):.1f} GB/s | R+W: {((p12.vram_bytes+p12.orig_bytes)/1e9)/(ms_dec12/1e3):.1f} GB/s)")
    if HAS_TRITON:
        ms_dec24 = bench_ms(lambda: decompress_gpu24_triton(sm24, t0_24, t1_24, t2_24, o1_24, o2_24, cb24, p24.shape, out_buf=scratch))
        print(f"MadZip-GPU24  Triton v0.2  : {ms_dec24:.3f} ms (Eff out: {(p24.orig_bytes/1e9)/(ms_dec24/1e3):.1f} GB/s | R+W: {((p24.vram_bytes+p24.orig_bytes)/1e9)/(ms_dec24/1e3):.1f} GB/s)")
    print(f"MadZip-GPU224 CUDA   v0.3  : {ms_dec224:.3f} ms (Eff out: {(p224.orig_bytes/1e9)/(ms_dec224/1e3):.1f} GB/s | R+W: {((p224.vram_bytes+p224.orig_bytes)/1e9)/(ms_dec224/1e3):.1f} GB/s)")

    x_vec = torch.randn(COLS, dtype=torch.bfloat16, device=dev)
    y_ref = F.linear(x_vec.unsqueeze(0), w_ref).squeeze(0)
    y_cu12 = gemv_gpu12_cuda(x_vec, sm12, nib12, esc12, oe12, cb12, p12.rows, p12.cols, p12.cols_pad, p12.tiles_per_row)
    y_cu24 = gemv_gpu24_cuda(x_vec, sm24, t0_24, t1_24, t2_24, o1_24, o2_24, cb24, p24.shape)
    y_cu224 = gemv_gpu224_cuda(x_vec, sm224, t0_224, t1_224, t2_224, t3_224, o1_224, o2_224, o3_224, cb224, p224.rows, p224.cols, p224.cols_pad, p224.tiles_per_row)

    print("\n--- Fused GEMV Accuracy (max |y - y_cuBLAS| in BF16) ---")
    if HAS_TRITON:
        y_tr24 = gemv_gpu24_triton(x_vec, sm24, t0_24, t1_24, t2_24, o1_24, o2_24, cb24, p24.shape)
        print(f"  Triton v0.2 GPU24  : {(y_tr24.float() - y_ref.float()).abs().max().item():.6f}")
    print(f"  CUDA   v0.3 GPU12  : {(y_cu12.float() - y_ref.float()).abs().max().item():.6f}")
    print(f"  CUDA   v0.3 GPU24  : {(y_cu24.float() - y_ref.float()).abs().max().item():.6f}")
    print(f"  CUDA   v0.3 GPU224 : {(y_cu224.float() - y_ref.float()).abs().max().item():.6f}")

    ms_cublas = bench_ms(lambda: F.linear(x_vec.unsqueeze(0), w_ref))
    ms_cu12 = bench_ms(lambda: gemv_gpu12_cuda(x_vec, sm12, nib12, esc12, oe12, cb12, p12.rows, p12.cols, p12.cols_pad, p12.tiles_per_row))
    ms_cu24 = bench_ms(lambda: gemv_gpu24_cuda(x_vec, sm24, t0_24, t1_24, t2_24, o1_24, o2_24, cb24, p24.shape))
    ms_cu224 = bench_ms(lambda: gemv_gpu224_cuda(x_vec, sm224, t0_224, t1_224, t2_224, t3_224, o1_224, o2_224, o3_224, cb224, p224.rows, p224.cols, p224.cols_pad, p224.tiles_per_row))

    print("\n=== Fused Decode GEMV Pareto Shootout (4096 x 14336 BF16) ===")
    print(f"Raw PyTorch BF16 cuBLAS          : {ms_cublas:.3f} ms | {(p24.orig_bytes/1e9)/(ms_cublas/1e3):5.1f} GB/s eff | 1.00x |  0.00% VRAM saved")
    if HAS_TRITON:
        ms_tr24 = bench_ms(lambda: gemv_gpu24_triton(x_vec, sm24, t0_24, t1_24, t2_24, o1_24, o2_24, cb24, p24.shape))
        print(f"MadZip v0.2 Triton GPU24         : {ms_tr24:.3f} ms | {(p24.orig_bytes/1e9)/(ms_tr24/1e3):5.1f} GB/s eff | {ms_cublas/ms_tr24:.2f}x | -{p24.savings_pct:.2f}% VRAM")
    print(f"MadZip v0.3 CUDA   GPU12 (Speed) : {ms_cu12:.3f} ms | {(p12.orig_bytes/1e9)/(ms_cu12/1e3):5.1f} GB/s eff | {ms_cublas/ms_cu12:.2f}x | -{p12.savings_pct:.2f}% VRAM")
    print(f"MadZip v0.3 CUDA   GPU24 (Bal. ) : {ms_cu24:.3f} ms | {(p24.orig_bytes/1e9)/(ms_cu24/1e3):5.1f} GB/s eff | {ms_cublas/ms_cu24:.2f}x | -{p24.savings_pct:.2f}% VRAM")
    print(f"MadZip v0.3 CUDA   GPU224(Max  ) : {ms_cu224:.3f} ms | {(p224.orig_bytes/1e9)/(ms_cu224/1e3):5.1f} GB/s eff | {ms_cublas/ms_cu224:.2f}x | -{p224.savings_pct:.2f}% VRAM")

    # --- Test B: Non-1024 K (5120 x 13824 BF16 = 141.56 MB) ---
    del w_ref, copy_dst, sm12, nib12, esc12, oe12, cb12, sm24, t0_24, t1_24, t2_24, o1_24, o2_24, cb24
    del sm224, t0_224, t1_224, t2_224, t3_224, o1_224, o2_224, o3_224, cb224, scratch
    torch.cuda.empty_cache()

    R2, C2 = 5120, 13824
    w2_bf16 = torch.from_numpy(rng.normal(0.0, 0.025, size=(R2, C2)).astype(np.float32)).to(torch.bfloat16).contiguous()
    w2_u16 = w2_bf16.view(torch.int16).numpy().view(np.uint16)
    q12 = encode_gpu12_numpy(w2_u16)
    q2 = encode_gpu224_numpy(w2_u16)
    w2_ref = w2_bf16.to(dev)
    x2 = torch.randn(C2, dtype=torch.bfloat16, device=dev)
    s12, n12, e12, oe2, c12 = [torch.from_numpy(a).to(dev) for a in (q12.sm, q12.nibbles, q12.esc_raw, q12.tile_esc_offsets, q12.codebook)]
    sm2, t0_2, t1_2, t2_2, t3_2 = [torch.from_numpy(a).to(dev) for a in (q2.sm, q2.tier0_packed, q2.tier1_packed, q2.tier2_packed, q2.tier3_raw)]
    o1_2, o2_2, o3_2, cb2 = [torch.from_numpy(a).to(dev) for a in (q2.tile_t1_offsets, q2.tile_t2_offsets, q2.tile_t3_offsets, q2.codebook)]

    assert torch.equal(decompress_gpu12_cuda(s12, n12, e12, oe2, c12, q12.shape, q12.rows, q12.cols, q12.cols_pad, q12.tiles_per_row).view(torch.int16), w2_ref.view(torch.int16))
    assert torch.equal(decompress_gpu224_cuda(sm2, t0_2, t1_2, t2_2, t3_2, o1_2, o2_2, o3_2, cb2, q2.shape, q2.rows, q2.cols, q2.cols_pad, q2.tiles_per_row).view(torch.int16), w2_ref.view(torch.int16))
    y2_ref = F.linear(x2.unsqueeze(0), w2_ref).squeeze(0)
    y2_12 = gemv_gpu12_cuda(x2, s12, n12, e12, oe2, c12, q12.rows, q12.cols, q12.cols_pad, q12.tiles_per_row)
    y2_cu = gemv_gpu224_cuda(x2, sm2, t0_2, t1_2, t2_2, t3_2, o1_2, o2_2, o3_2, cb2, q2.rows, q2.cols, q2.cols_pad, q2.tiles_per_row)
    ms2_cublas = bench_ms(lambda: F.linear(x2.unsqueeze(0), w2_ref))
    ms2_cu12 = bench_ms(lambda: gemv_gpu12_cuda(x2, s12, n12, e12, oe2, c12, q12.rows, q12.cols, q12.cols_pad, q12.tiles_per_row))
    ms2_cu224 = bench_ms(lambda: gemv_gpu224_cuda(x2, sm2, t0_2, t1_2, t2_2, t3_2, o1_2, o2_2, o3_2, cb2, q2.rows, q2.cols, q2.cols_pad, q2.tiles_per_row))

    print("\n=== Non-1024 K Test (Qwen2.5-14B down_proj 5120 x 13824, 0 bit errors) ===")
    print(f"Raw PyTorch BF16 cuBLAS          : {ms2_cublas:.3f} ms")
    print(f"MadZip v0.3 CUDA   GPU12 (-{q12.savings_pct:.2f}%): {ms2_cu12:.3f} ms -> {ms2_cublas/ms2_cu12:.2f}x vs raw BF16! (max_diff={(y2_12.float()-y2_ref.float()).abs().max().item():.6f})")
    print(f"MadZip v0.3 CUDA   GPU224(-{q2.savings_pct:.2f}%): {ms2_cu224:.3f} ms -> {ms2_cublas/ms2_cu224:.2f}x vs raw BF16! (max_diff={(y2_cu.float()-y2_ref.float()).abs().max().item():.6f})")


def run_llm_demo(model_id: str, codec: str, max_new_tokens: int) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from madzip.gpu import compress_model_vram

    print(f"\n=== Live LLM Test: {model_id} (codec={codec}) ===")
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu"
    ).eval()
    skip = ("lm_head",) if getattr(model.config, "tie_word_embeddings", True) else ()
    stats = compress_model_vram(model, device="cuda", skip_names=skip, codec=codec, backend="cuda")
    gc.collect()
    torch.cuda.empty_cache()

    alloc_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"[Loaded in {time.perf_counter() - t_load:.1f}s] codec={stats['codec']} backend={stats['backend']} | "
        f"Linear: {stats['orig_linear_gb']:.2f} -> {stats['vram_linear_gb']:.2f} GB (-{stats['savings_pct']:.2f}%) | "
        f"Total VRAM: {alloc_gb:.2f} GB"
    )
    prompt = "Explain why lossless BF16 compression can run faster than uncompressed weights on modern GPUs in 3 short bullets:"
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=2, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    new_toks = gen.shape[1] - inputs["input_ids"].shape[1]
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"Generated {new_toks} tokens in {dt:.2f}s ({new_toks/dt:.1f} tok/s) | Peak VRAM: {peak_gb:.2f} GB")


def main() -> None:
    parser = argparse.ArgumentParser(description="MadZip v0.3 GPU Pareto Benchmark")
    parser.add_argument("--llm", default="", help="Optional HF model ID for live end-to-end inference (e.g. Qwen/Qwen3-8B)")
    parser.add_argument("--codec", default="gpu224", choices=["gpu12", "gpu24", "gpu224"])
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()

    run_kernel_shootout()
    if args.llm:
        torch.cuda.empty_cache()
        run_llm_demo(args.llm, args.codec, args.tokens)


if __name__ == "__main__":
    main()
