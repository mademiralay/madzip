#!/usr/bin/env python3
"""
Head-to-Head Same-GPU Benchmark: MadZip v0.4 (GPU12 / GPU24 / GPU224) vs DFloat11 vs Raw BF16.

Runs on the exact same GPU, PyTorch build, prompt, and greedy token count (`batch=1`), measuring:
  - Allocated & Peak VRAM (GB)
  - End-to-end greedy decode throughput (`tok/s`)
  - Exact generated text & token-for-token parity across Raw BF16, DFloat11, and MadZip v0.4

Recommended pairs on a single 22-24 GB NVIDIA L4:
  - Qwen/Qwen3-8B vs DFloat11/Qwen3-8B-DF11  (fits Raw BF16 too! All K divisible by 1024)
  - Qwen/Qwen2.5-14B-Instruct vs DFloat11/Qwen2.5-14B-Instruct-DF11  (Raw BF16 OOM -> lossless head-to-head)

Usage:
    python benchmarks/bench_dfloat11_compare.py \
        --base-model Qwen/Qwen3-8B \
        --df11-model DFloat11/Qwen3-8B-DF11 \
        --codecs gpu12,gpu24,gpu224 --with-raw --out-json df11_vs_madzip_8b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from madzip.gpu import compress_model_vram, has_cuda_ext


def _mark_step() -> None:
    comp = getattr(torch, "compiler", None)
    fn = getattr(comp, "cudagraph_mark_step_begin", None) if comp is not None else None
    if fn is not None:
        fn()


def _bench_generate_eager(model, inputs: dict, tokens: int) -> tuple[float, float, float, list[int]]:
    alloc_gb = torch.cuda.memory_allocated() / (1024**3)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=2, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    n_new = int(out.shape[1] - inputs["input_ids"].shape[1])
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    return n_new / dt, alloc_gb, peak_gb, out[0].tolist()


def _bench_static_cg(model, input_ids: torch.Tensor, tokens: int) -> tuple[float, float, list[int]]:
    from transformers.cache_utils import StaticCache

    @torch.compile(mode="reduce-overhead", fullgraph=False, dynamic=False)
    def _decode_one(token_ids, past_key_values, cache_position):
        return model(
            input_ids=token_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            use_cache=True,
        ).logits

    def _run(n_steps: int) -> torch.Tensor:
        bsz, prompt_len = input_ids.shape
        max_len = prompt_len + n_steps + 8
        try:
            cache = StaticCache(
                config=model.config,
                max_batch_size=bsz,
                max_cache_len=max_len,
                device=input_ids.device,
                dtype=torch.bfloat16,
            )
        except TypeError:
            cache = StaticCache(config=model.config, max_cache_len=max_len)
        cache_pos = torch.arange(prompt_len, device=input_ids.device, dtype=torch.long)
        logits = model(input_ids=input_ids, past_key_values=cache, cache_position=cache_pos, use_cache=True).logits
        nxt = logits[:, -1:, :].argmax(dim=-1)
        gen = [nxt]
        cur = torch.tensor([prompt_len], device=input_ids.device, dtype=torch.long)
        for _ in range(n_steps - 1):
            _mark_step()
            logits = _decode_one(nxt, cache, cur)
            nxt = logits[:, -1:, :].argmax(dim=-1)
            gen.append(nxt.clone())
            cur = cur + 1
        return torch.cat([input_ids] + gen, dim=1)

    with torch.no_grad():
        _ = _run(6)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = _run(tokens)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    n_new = int(out.shape[1] - input_ids.shape[1])
    return n_new / dt, peak_gb, out[0].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Same-GPU MadZip v0.4 vs DFloat11 comparison")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--df11-model", default="DFloat11/Qwen3-8B-DF11")
    parser.add_argument("--codecs", default="gpu12,gpu24,gpu224")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--with-raw", action="store_true")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / (1024**3):.1f} GB, SM {props.major}.{props.minor})")
    print(f"PyTorch: {torch.__version__} | Base: {args.base_model} | DFloat11: {args.df11_model}\n")
    assert has_cuda_ext(verbose=False), "MadZip native CUDA extension required"

    tok = AutoTokenizer.from_pretrained(args.base_model)
    prompt = "Summarize how lossless BFloat16 weight compression saves GPU memory in 3 concise sentences:"
    inputs = tok(prompt, return_tensors="pt").to("cuda")

    report: dict = {
        "gpu": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "pytorch": torch.__version__,
        "base_model": args.base_model,
        "df11_model": args.df11_model,
        "tokens": args.tokens,
        "entries": [],
    }
    ref_tokens: list[int] | None = None

    # 1) Optional Raw BF16 baseline
    if args.with_raw:
        try:
            t0 = time.perf_counter()
            m = AutoModelForCausalLM.from_pretrained(
                args.base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cuda"
            ).eval()
            load_s = time.perf_counter() - t0
            tps_e, alloc_gb, peak_e, out_e = _bench_generate_eager(m, inputs, args.tokens)
            ref_tokens = out_e
            entry = {
                "method": "Raw BF16",
                "load_sec": round(load_s, 1),
                "vram_alloc_gb": round(alloc_gb, 3),
                "vram_peak_eager_gb": round(peak_e, 3),
                "eager_tok_s": round(tps_e, 2),
            }
            try:
                tps_cg, peak_cg, out_cg = _bench_static_cg(m, inputs["input_ids"], args.tokens)
                entry["cg_tok_s"] = round(tps_cg, 2)
                entry["vram_peak_cg_gb"] = round(peak_cg, 3)
            except Exception as exc:
                entry["cg_error"] = str(exc)
            print(f"[Raw BF16       ] VRAM={alloc_gb:.2f} GB (peak {peak_e:.2f}) | Eager={tps_e:.1f} tok/s | CG={entry.get('cg_tok_s', 'N/A')} tok/s")
            report["entries"].append(entry)
            del m
            gc.collect()
            torch.cuda.empty_cache()
            torch._dynamo.reset()
        except torch.cuda.OutOfMemoryError:
            print("[Raw BF16       ] OOM on this GPU — skipping.")
            gc.collect()
            torch.cuda.empty_cache()

    # 2) DFloat11 competitor on the exact same GPU
    try:
        from dfloat11 import DFloat11Model

        t0 = time.perf_counter()
        df_model = DFloat11Model.from_pretrained(args.df11_model, device="cuda").eval()
        load_s = time.perf_counter() - t0
        tps_e, alloc_gb, peak_e, out_df = _bench_generate_eager(df_model, inputs, args.tokens)
        if ref_tokens is None:
            ref_tokens = out_df
        entry = {
            "method": "DFloat11",
            "load_sec": round(load_s, 1),
            "vram_alloc_gb": round(alloc_gb, 3),
            "vram_peak_eager_gb": round(peak_e, 3),
            "eager_tok_s": round(tps_e, 2),
            "exact_match_ref": bool(out_df == ref_tokens),
        }
        print(
            f"[DFloat11       ] VRAM={alloc_gb:.2f} GB (peak {peak_e:.2f}) | "
            f"Eager={tps_e:.1f} tok/s | load={load_s:.1f}s | exact_match={entry['exact_match_ref']}"
        )
        report["entries"].append(entry)
        del df_model
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        print(f"[DFloat11       ] SKIPPED / ERROR: {exc}")
        report["df11_error"] = str(exc)

    # 3) MadZip v0.4 across requested codecs (Eager + CUDA Graphs)
    for codec in [c.strip() for c in args.codecs.split(",") if c.strip()]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        t0 = time.perf_counter()
        m = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu"
        ).eval()
        skip = ("lm_head",) if getattr(m.config, "tie_word_embeddings", True) else ()
        st = compress_model_vram(m, device="cuda", skip_names=skip, codec=codec, backend="cuda")
        load_s = time.perf_counter() - t0
        tps_e, alloc_gb, peak_e, out_e = _bench_generate_eager(m, inputs, args.tokens)
        entry = {
            "method": f"MadZip-{codec.upper()}",
            "codec": codec,
            "load_sec": round(load_s, 1),
            "linear_savings_pct": round(st["savings_pct"], 2),
            "vram_alloc_gb": round(alloc_gb, 3),
            "vram_peak_eager_gb": round(peak_e, 3),
            "eager_tok_s": round(tps_e, 2),
            "exact_match_ref_eager": bool(out_e == ref_tokens) if ref_tokens is not None else None,
        }
        try:
            tps_cg, peak_cg, out_cg = _bench_static_cg(m, inputs["input_ids"], args.tokens)
            entry["cg_tok_s"] = round(tps_cg, 2)
            entry["vram_peak_cg_gb"] = round(peak_cg, 3)
            entry["exact_match_ref_cg"] = bool(out_cg == ref_tokens) if ref_tokens is not None else None
        except Exception as exc:
            entry["cg_error"] = str(exc)

        print(
            f"[MadZip {codec:6s}  ] VRAM={alloc_gb:.2f} GB (peak {peak_e:.2f}, -{st['savings_pct']:.2f}% lin) | "
            f"Eager={tps_e:.1f} tok/s | CG={entry.get('cg_tok_s', 'N/A')} tok/s | load={load_s:.1f}s"
        )
        report["entries"].append(entry)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[SAVED] Head-to-head report written to {args.out_json}")


if __name__ == "__main__":
    main()
