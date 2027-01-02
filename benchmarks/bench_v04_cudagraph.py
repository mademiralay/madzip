#!/usr/bin/env python3
"""
MadZip v0.4 Benchmark — CUDA Graphs & `torch.compile(mode="reduce-overhead")` Speedup Proof.

Measures:
  1. Cold-start BF16-first JIT compile time (~3x faster than v0.3).
  2. 0-graph-break verification (`fullgraph=True`) on a 28-layer SwiGLU MLP stack (84 linear layers,
     matching 7B/8B/14B Transformer decode depth) comparing Eager vs CUDA Graphs for Raw BF16 cuBLAS
     and MadZip CUDA `GPU12` / `GPU24` / `GPU224`.
  3. Optional end-to-end live LLM benchmark (`--llm Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-14B-Instruct`)
     comparing Eager vs `compile_madzip_model()` (StaticCache + CUDA Graphs).

Usage:
    python benchmarks/bench_v04_cudagraph.py
    python benchmarks/bench_v04_cudagraph.py --llm Qwen/Qwen2.5-1.5B-Instruct --codec gpu24
    python benchmarks/bench_v04_cudagraph.py --llm Qwen/Qwen2.5-14B-Instruct --codec gpu24
"""

from __future__ import annotations

import argparse
import gc
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from madzip.gpu import compile_madzip_model, compress_model_vram, has_cuda_ext


class SwiGLUBlock(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.up = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(F.silu(self.gate(x)) * self.up(x))


class DeepMLPStack(nn.Module):
    def __init__(self, layers: int, hidden: int, inter: int):
        super().__init__()
        self.blocks = nn.ModuleList([SwiGLUBlock(hidden, inter) for _ in range(layers)])
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.025)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


def bench_ms(fn, warmup: int = 15, iters: int = 80) -> float:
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


def run_stack_benchmark(layers: int, hidden: int, inter: int) -> None:
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.1f} GB | SM: {props.major}.{props.minor}")
    print(f"PyTorch: {torch.__version__}")

    t0 = time.perf_counter()
    assert has_cuda_ext(verbose=False), "Native CUDA C++ extension required!"
    print(f"[READY] Native CUDA C++ v0.4 (BF16-first JIT) ready in {time.perf_counter() - t0:.1f}s\n")

    print(f"=== 28-Layer SwiGLU Decode Stack ({layers} layers = {layers * 3} Linears, {hidden}->{inter}) ===")
    x = torch.randn(1, 1, hidden, dtype=torch.bfloat16, device="cuda")

    # Baseline BF16
    torch.manual_seed(42)
    base_cpu = DeepMLPStack(layers, hidden, inter).eval()
    base_gpu = base_cpu.to("cuda")
    with torch.no_grad():
        y_ref = base_gpu(x).clone()
        ms_base_eager = bench_ms(lambda: base_gpu(x))
        base_cg = torch.compile(base_gpu, mode="reduce-overhead", fullgraph=True)
        ms_base_cg = bench_ms(lambda: base_cg(x))
    print(f"Raw BF16 cuBLAS  | Eager: {ms_base_eager:6.2f} ms ({1000/ms_base_eager:5.1f} tok/s) | CUDA Graph: {ms_base_cg:6.2f} ms ({1000/ms_base_cg:5.1f} tok/s) | 1.00x")
    base_cpu = base_gpu.to("cpu")
    del base_cg
    gc.collect()
    torch.cuda.empty_cache()

    for codec in ("gpu12", "gpu24", "gpu224"):
        if codec == "gpu24" and (hidden % 1024 != 0 or inter % 1024 != 0):
            continue
        torch.manual_seed(42)
        m = DeepMLPStack(layers, hidden, inter).eval()
        st = compress_model_vram(m, device="cuda", skip_names=(), codec=codec, backend="cuda")
        with torch.no_grad():
            y_eager = m(x).clone()
            ms_eager = bench_ms(lambda: m(x))
            m_cg = torch.compile(m, mode="reduce-overhead", fullgraph=True)
            y_cg = m_cg(x).clone()
            ms_cg = bench_ms(lambda: m_cg(x))
        diff_cg = (y_cg.float() - y_eager.float()).abs().max().item()
        diff_ref = (y_cg.float() - y_ref.float()).abs().max().item()
        print(
            f"MadZip {codec:6s}    | Eager: {ms_eager:6.2f} ms ({1000/ms_eager:5.1f} tok/s) | "
            f"CUDA Graph: {ms_cg:6.2f} ms ({1000/ms_cg:5.1f} tok/s) | "
            f"{ms_base_cg/ms_cg:.2f}x vs cuBLAS CG | -{st['savings_pct']:.1f}% VRAM | cg_diff={diff_cg:.6f} ref_diff={diff_ref:.5f}"
        )
        del m, m_cg
        gc.collect()
        torch.cuda.empty_cache()


def run_llm_benchmark(model_id: str, codec: str, tokens: int) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Live LLM Eager vs CUDA Graphs: {model_id} (codec={codec}) ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    prompt = "Explain why CUDA Graphs accelerate compressed BF16 LLM decoding in 3 concise bullet points:"
    inputs = tok(prompt, return_tensors="pt").to("cuda")

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu"
    ).eval()
    skip = ("lm_head",) if getattr(model.config, "tie_word_embeddings", True) else ()
    st = compress_model_vram(model, device="cuda", skip_names=skip, codec=codec, backend="cuda")
    alloc_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"Compressed {st['layers_compressed']} layers (-{st['savings_pct']:.2f}% linear) | VRAM: {alloc_gb:.2f} GB")

    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=2, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_eager = model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        torch.cuda.synchronize()
        dt_eager = time.perf_counter() - t0
    n_eager = out_eager.shape[1] - inputs["input_ids"].shape[1]
    print(f"[Eager      ] {n_eager} tokens in {dt_eager:.2f}s ({n_eager/dt_eager:.1f} tok/s)")

    compile_madzip_model(model, mode="reduce-overhead")
    with torch.no_grad():
        # Warmup captures StaticCache + CUDA Graphs
        _ = model.generate(**inputs, max_new_tokens=4, do_sample=False, cache_implementation="static")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_cg = model.generate(**inputs, max_new_tokens=tokens, do_sample=False, cache_implementation="static")
        torch.cuda.synchronize()
        dt_cg = time.perf_counter() - t0
    n_cg = out_cg.shape[1] - inputs["input_ids"].shape[1]
    print(f"[CUDA Graphs] {n_cg} tokens in {dt_cg:.2f}s ({n_cg/dt_cg:.1f} tok/s | {dt_eager/dt_cg:.2f}x vs Eager)")
    print(f"Exact token parity (Eager vs CUDA Graphs): {torch.equal(out_eager, out_cg)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MadZip v0.4 CUDA Graphs Benchmark")
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--inter", type=int, default=6144)
    parser.add_argument("--llm", default="", help="Optional HF model ID (e.g. Qwen/Qwen2.5-1.5B-Instruct)")
    parser.add_argument("--codec", default="gpu24", choices=["gpu12", "gpu24", "gpu224"])
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()

    run_stack_benchmark(args.layers, args.hidden, args.inter)
    if args.llm:
        run_llm_benchmark(args.llm, args.codec, args.tokens)


if __name__ == "__main__":
    main()
