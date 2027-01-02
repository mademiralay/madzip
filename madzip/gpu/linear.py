"""
Drop-in PyTorch nn.Module for Zero-Quantization Lossless VRAM Inference: MadZipLinear.

Supports the full MadZip v0.3 3-tier Pareto codec suite:
  - `gpu12`  (Speed Mode, branchless 12-bit Nibble, ~24.7-24.8% VRAM reduction, zero prefix-sum hot path)
  - `gpu24`  (Balanced, 2+4+8, ~29-31% VRAM reduction)
  - `gpu224` (Compact, row-aligned 2+2+4+8, ~31.6-32.7% VRAM reduction)
with automatic native CUDA C++ warp-__popc backend selection and seamless Triton fallback.
"""

from __future__ import annotations

import numpy as np

from .cuda_ext import (
    decompress_gpu12_cuda,
    decompress_gpu224_cuda,
    decompress_gpu24_cuda,
    gemv_gpu12_cuda,
    gemv_gpu224_cuda,
    gemv_gpu24_cuda,
    has_cuda_ext,
)
from .format import GPU24Packed, encode_gpu24_numpy
from .format12 import GPU12Packed, encode_gpu12_numpy
from .format224 import GPU224Packed, encode_gpu224_numpy
from .triton_kernels import (
    HAS_TRITON,
    decompress_gpu224_triton,
    decompress_gpu24_triton,
    gemv_gpu224_triton,
    gemv_gpu24_triton,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# Global per-device reusable scratch buffer so prefill/large-batch inference never fragments VRAM
_SCRATCH_POOL: dict[str, "torch.Tensor"] = {}

# Giant linear layers (e.g. 152k-vocab lm_head = 1.45 GiB) are split along out_features
# into <=128 MiB row chunks so scratch peak stays bounded by standard MLP layer size (~135 MiB).
CHUNK_TRIGGER_BYTES = 256 * 1024 * 1024
MAX_SCRATCH_CHUNK_BYTES = 128 * 1024 * 1024


def _get_scratch(device: "torch.device", min_numel: int) -> "torch.Tensor":
    key = str(device)
    buf = _SCRATCH_POOL.get(key)
    if buf is None or buf.numel() < min_numel:
        if buf is not None:
            _SCRATCH_POOL.pop(key, None)
            del buf
        buf = torch.empty(min_numel, dtype=torch.int16, device=device)
        _SCRATCH_POOL[key] = buf
    return buf


def _resolve_backend(backend: str, codec: str) -> str:
    if backend not in ("auto", "cuda", "triton"):
        raise ValueError(f"Unknown backend '{backend}'. Choose from: 'auto', 'cuda', 'triton'.")
    if codec not in ("gpu12", "gpu24", "gpu224"):
        raise ValueError(f"Unknown codec '{codec}'. Choose from: 'gpu12', 'gpu24', 'gpu224'.")
    if backend == "cuda":
        if not has_cuda_ext(verbose=True):
            raise RuntimeError("Native CUDA C++ backend requested, but nvcc JIT build is unavailable.")
        return "cuda"
    if backend == "triton":
        if codec == "gpu12":
            raise ValueError("codec='gpu12' requires native CUDA C++ backend ('auto' or 'cuda').")
        if not HAS_TRITON:
            raise ImportError("Triton backend requested, but Triton is not installed.")
        return "triton"
    # auto: prefer native CUDA C++ warp-__popc extension, fall back gracefully to Triton
    if has_cuda_ext():
        return "cuda"
    if HAS_TRITON and codec != "gpu12":
        return "triton"
    raise ImportError("CUDA C++ (nvcc) or Triton is required for MadZip GPU inference.")


if HAS_TORCH:

    class _MadZipChunk(nn.Module):
        """Single compressed weight slice decoded into scratch (prefill) or fused GEMV (decode)."""

        def __init__(
            self,
            w_u16: np.ndarray,
            bias: torch.Tensor | None,
            target_dev: torch.device | str,
            codec: str = "gpu224",
            backend: str = "auto",
        ):
            super().__init__()
            self.backend = _resolve_backend(backend, codec)
            self.weight_shape = (int(w_u16.shape[0]), int(w_u16.shape[1]))
            # GPU24 native CUDA requires K % 1024 == 0; automatically promote non-1024-K
            # layers (e.g., Qwen2.5-14B down_proj K=13824 or 1.5B K=1536) to row-aligned
            # GPU224 CUDA so every layer stays 100% native CUDA & 0-graph-break CUDA Graphs.
            if codec == "gpu24" and self.backend == "cuda" and (self.weight_shape[1] % 1024 != 0):
                codec = "gpu224"
            self.codec = codec

            if codec == "gpu12":
                packed12: GPU12Packed = encode_gpu12_numpy(w_u16)
                self.orig_bytes = packed12.orig_bytes
                self.vram_bytes = packed12.vram_bytes
                self.rows = packed12.rows
                self.cols = packed12.cols
                self.cols_pad = packed12.cols_pad
                self.tiles_per_row = packed12.tiles_per_row

                self.register_buffer("sm", torch.from_numpy(packed12.sm).to(target_dev))
                self.register_buffer("nibbles", torch.from_numpy(packed12.nibbles).to(target_dev))
                self.register_buffer("esc_raw", torch.from_numpy(packed12.esc_raw).to(target_dev))
                self.register_buffer("tile_esc_offsets", torch.from_numpy(packed12.tile_esc_offsets).to(target_dev))
                self.register_buffer("codebook", torch.from_numpy(packed12.codebook).to(target_dev))
            elif codec == "gpu224":
                packed: GPU224Packed = encode_gpu224_numpy(w_u16)
                self.orig_bytes = packed.orig_bytes
                self.vram_bytes = packed.vram_bytes
                self.rows = packed.rows
                self.cols = packed.cols
                self.cols_pad = packed.cols_pad
                self.tiles_per_row = packed.tiles_per_row

                self.register_buffer("sm", torch.from_numpy(packed.sm).to(target_dev))
                self.register_buffer("tier0_packed", torch.from_numpy(packed.tier0_packed).to(target_dev))
                self.register_buffer("tier1_packed", torch.from_numpy(packed.tier1_packed).to(target_dev))
                self.register_buffer("tier2_packed", torch.from_numpy(packed.tier2_packed).to(target_dev))
                self.register_buffer("tier3_raw", torch.from_numpy(packed.tier3_raw).to(target_dev))
                self.register_buffer("tile_t1_offsets", torch.from_numpy(packed.tile_t1_offsets).to(target_dev))
                self.register_buffer("tile_t2_offsets", torch.from_numpy(packed.tile_t2_offsets).to(target_dev))
                self.register_buffer("tile_t3_offsets", torch.from_numpy(packed.tile_t3_offsets).to(target_dev))
                self.register_buffer("codebook", torch.from_numpy(packed.codebook).to(target_dev))
            else:
                packed24: GPU24Packed = encode_gpu24_numpy(w_u16)
                self.orig_bytes = packed24.orig_bytes
                self.vram_bytes = packed24.vram_bytes
                self.rows = self.weight_shape[0]
                self.cols = self.weight_shape[1]
                self.cols_pad = self.cols
                self.tiles_per_row = 0

                self.register_buffer("sm", torch.from_numpy(packed24.sm).to(target_dev))
                self.register_buffer("tier0_packed", torch.from_numpy(packed24.tier0_packed).to(target_dev))
                self.register_buffer("tier1_packed", torch.from_numpy(packed24.tier1_packed).to(target_dev))
                self.register_buffer("tier2_raw", torch.from_numpy(packed24.tier2_raw).to(target_dev))
                self.register_buffer("tile_t1_offsets", torch.from_numpy(packed24.tile_t1_offsets).to(target_dev))
                self.register_buffer("tile_t2_offsets", torch.from_numpy(packed24.tile_t2_offsets).to(target_dev))
                self.register_buffer("codebook", torch.from_numpy(packed24.codebook).to(target_dev))

            if bias is not None:
                self.register_buffer("bias", bias.detach().to(target_dev))
            else:
                self.bias = None

        def decompress_weight(self) -> torch.Tensor:
            compiler = getattr(torch, "compiler", None)
            compiling = bool(compiler is not None and hasattr(compiler, "is_compiling") and compiler.is_compiling())
            numel = self.rows * self.cols
            scratch = None if compiling else _get_scratch(self.sm.device, numel)
            if self.codec == "gpu12":
                return decompress_gpu12_cuda(
                    self.sm,
                    self.nibbles,
                    self.esc_raw,
                    self.tile_esc_offsets,
                    self.codebook,
                    self.weight_shape,
                    self.rows,
                    self.cols,
                    self.cols_pad,
                    self.tiles_per_row,
                    out_buf=scratch,
                )
            if self.codec == "gpu224":
                if self.backend == "cuda":
                    return decompress_gpu224_cuda(
                        self.sm,
                        self.tier0_packed,
                        self.tier1_packed,
                        self.tier2_packed,
                        self.tier3_raw,
                        self.tile_t1_offsets,
                        self.tile_t2_offsets,
                        self.tile_t3_offsets,
                        self.codebook,
                        self.weight_shape,
                        self.rows,
                        self.cols,
                        self.cols_pad,
                        self.tiles_per_row,
                        out_buf=scratch,
                    )
                return decompress_gpu224_triton(
                    self.sm,
                    self.tier0_packed,
                    self.tier1_packed,
                    self.tier2_packed,
                    self.tier3_raw,
                    self.tile_t1_offsets,
                    self.tile_t2_offsets,
                    self.tile_t3_offsets,
                    self.codebook,
                    self.weight_shape,
                    self.rows,
                    self.cols,
                    self.cols_pad,
                    self.tiles_per_row,
                    out_buf=scratch,
                )
            if self.backend == "cuda" and ((self.rows * self.cols) % 1024 == 0):
                return decompress_gpu24_cuda(
                    self.sm,
                    self.tier0_packed,
                    self.tier1_packed,
                    self.tier2_raw,
                    self.tile_t1_offsets,
                    self.tile_t2_offsets,
                    self.codebook,
                    self.weight_shape,
                    out_buf=scratch,
                )
            return decompress_gpu24_triton(
                self.sm,
                self.tier0_packed,
                self.tier1_packed,
                self.tier2_raw,
                self.tile_t1_offsets,
                self.tile_t2_offsets,
                self.codebook,
                self.weight_shape,
                out_buf=scratch,
            )

        def gemv(self, x_1d: torch.Tensor) -> torch.Tensor:
            if self.codec == "gpu12":
                return gemv_gpu12_cuda(
                    x_1d,
                    self.sm,
                    self.nibbles,
                    self.esc_raw,
                    self.tile_esc_offsets,
                    self.codebook,
                    self.rows,
                    self.cols,
                    self.cols_pad,
                    self.tiles_per_row,
                    bias=self.bias,
                )
            if self.codec == "gpu224":
                if self.backend == "cuda":
                    return gemv_gpu224_cuda(
                        x_1d,
                        self.sm,
                        self.tier0_packed,
                        self.tier1_packed,
                        self.tier2_packed,
                        self.tier3_raw,
                        self.tile_t1_offsets,
                        self.tile_t2_offsets,
                        self.tile_t3_offsets,
                        self.codebook,
                        self.rows,
                        self.cols,
                        self.cols_pad,
                        self.tiles_per_row,
                        bias=self.bias,
                    )
                return gemv_gpu224_triton(
                    x_1d,
                    self.sm,
                    self.tier0_packed,
                    self.tier1_packed,
                    self.tier2_packed,
                    self.tier3_raw,
                    self.tile_t1_offsets,
                    self.tile_t2_offsets,
                    self.tile_t3_offsets,
                    self.codebook,
                    self.rows,
                    self.cols,
                    self.cols_pad,
                    self.tiles_per_row,
                    bias=self.bias,
                )
            if self.backend == "cuda" and (self.cols % 1024 == 0):
                return gemv_gpu24_cuda(
                    x_1d,
                    self.sm,
                    self.tier0_packed,
                    self.tier1_packed,
                    self.tier2_raw,
                    self.tile_t1_offsets,
                    self.tile_t2_offsets,
                    self.codebook,
                    self.weight_shape,
                    bias=self.bias,
                )
            return gemv_gpu24_triton(
                x_1d,
                self.sm,
                self.tier0_packed,
                self.tier1_packed,
                self.tier2_raw,
                self.tile_t1_offsets,
                self.tile_t2_offsets,
                self.codebook,
                self.weight_shape,
                bias=self.bias,
            )

    class MadZipLinear(nn.Module):
        """Drop-in replacement for nn.Linear storing BF16 weights losslessly in MadZip VRAM format."""

        def __init__(
            self,
            linear: nn.Linear,
            device: torch.device | str | None = None,
            use_fused_gemv: bool = True,
            codec: str = "gpu224",
            backend: str = "auto",
        ):
            super().__init__()
            self.in_features = linear.in_features
            self.out_features = linear.out_features
            self.weight_shape = (int(linear.weight.shape[0]), int(linear.weight.shape[1]))
            self.use_fused_gemv = use_fused_gemv
            self.codec = codec
            self.backend = _resolve_backend(backend, codec)
            target_dev = device if device is not None else linear.weight.device

            w_cpu = linear.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            w_u16 = w_cpu.view(torch.int16).numpy().view(np.uint16)
            total_bytes = int(w_u16.size) * 2

            if total_bytes > CHUNK_TRIGGER_BYTES and self.in_features > 0:
                rows_per_chunk = max(1, MAX_SCRATCH_CHUNK_BYTES // (self.in_features * 2))
                chunks = []
                orig_sum = 0
                vram_sum = 0
                for r0 in range(0, self.out_features, rows_per_chunk):
                    r1 = min(self.out_features, r0 + rows_per_chunk)
                    b_slice = linear.bias.detach()[r0:r1] if linear.bias is not None else None
                    ch = _MadZipChunk(
                        w_u16[r0:r1],
                        b_slice,
                        target_dev,
                        codec=self.codec,
                        backend=self.backend,
                    )
                    orig_sum += ch.orig_bytes
                    vram_sum += ch.vram_bytes
                    chunks.append(ch)
                self._chunks: nn.ModuleList | None = nn.ModuleList(chunks)
                self.orig_bytes = orig_sum
                self.vram_bytes = vram_sum
                self.bias = None
            else:
                self._chunks = None
                self._single = _MadZipChunk(
                    w_u16,
                    linear.bias,
                    target_dev,
                    codec=self.codec,
                    backend=self.backend,
                )
                self.orig_bytes = self._single.orig_bytes
                self.vram_bytes = self._single.vram_bytes

        def decompress_weight(self) -> torch.Tensor:
            if self._chunks is not None:
                return torch.cat([ch.decompress_weight().clone() for ch in self._chunks], dim=0)
            return self._single.decompress_weight()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Fast Path: Fused warp-__popc register-only decompression + GEMV for batch=1 token decoding
            if self.use_fused_gemv and x.numel() == self.in_features:
                x_1d = x.reshape(self.in_features).contiguous()
                if self._chunks is not None:
                    y_1d = torch.cat([ch.gemv(x_1d) for ch in self._chunks], dim=0)
                else:
                    y_1d = self._single.gemv(x_1d)
                return y_1d.reshape(*x.shape[:-1], self.out_features)

            # Prefill / multi-token batch path: decompress into shared scratch & run Tensor Core GEMM
            if self._chunks is not None:
                outs = []
                for ch in self._chunks:
                    w = ch.decompress_weight()
                    if w.dtype != x.dtype:
                        w = w.to(x.dtype)
                    b = ch.bias.to(x.dtype) if (ch.bias is not None and ch.bias.dtype != x.dtype) else ch.bias
                    outs.append(F.linear(x, w, b))
                return torch.cat(outs, dim=-1)

            w = self._single.decompress_weight()
            if w.dtype != x.dtype:
                w = w.to(x.dtype)
            b = self._single.bias
            if b is not None and b.dtype != x.dtype:
                b = b.to(x.dtype)
            return F.linear(x, w, b)

    def compress_model_vram(
        model: nn.Module,
        device: str | torch.device = "cuda",
        min_params: int = 65536,
        skip_names: tuple[str, ...] = ("lm_head",),
        use_fused_gemv: bool = True,
        only_bf16: bool = True,
        codec: str = "gpu224",
        backend: str = "auto",
    ) -> dict:
        """
        Replace qualifying BF16 nn.Linear layers in-place with MadZipLinear (0-loss VRAM storage).
        Works transparently on any PyTorch nn.Module: LLMs (Qwen3/4, Llama, Gemma 3/4, DeepSeek, Phi-4),
        MoE models, Vision-Language Models (VLMs), and Diffusion Transformers (FLUX / DiT).

        v0.3 defaults:
          - `codec="gpu224"` (row-aligned 2+2+4+8, ~32.0-32.7% linear VRAM savings, 0 bit errors)
          - `backend="auto"` (uses native CUDA C++ warp-__popc kernels when nvcc is available, else Triton)
        """
        active_backend = _resolve_backend(backend, codec)
        _SCRATCH_POOL.clear()
        total_orig = 0
        total_comp = 0
        replaced = 0
        skipped_non_bf16 = 0

        def _walk(module: nn.Module, prefix: str = ""):
            nonlocal total_orig, total_comp, replaced, skipped_non_bf16
            for name, child in list(module.named_children()):
                full = f"{prefix}.{name}" if prefix else name
                if isinstance(child, nn.Linear) and child.weight.numel() >= min_params:
                    if any(sk in full for sk in skip_names):
                        continue
                    if only_bf16 and child.weight.dtype != torch.bfloat16:
                        skipped_non_bf16 += 1
                        continue
                    mz = MadZipLinear(
                        child,
                        device=device,
                        use_fused_gemv=use_fused_gemv,
                        codec=codec,
                        backend=active_backend,
                    )
                    setattr(module, name, mz)
                    total_orig += mz.orig_bytes
                    total_comp += mz.vram_bytes
                    replaced += 1
                    del child
                else:
                    _walk(child, full)

        _walk(model)
        # Move remaining non-Linear modules (embeddings, norms, rotary buffers, untied/tied lm_head) to device
        model.to(device)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "codec": codec,
            "backend": active_backend,
            "layers_compressed": replaced,
            "skipped_non_bf16": skipped_non_bf16,
            "orig_linear_gb": total_orig / (1024**3),
            "vram_linear_gb": total_comp / (1024**3),
            "savings_pct": (1.0 - total_comp / total_orig) * 100.0 if total_orig else 0.0,
        }

    def compile_madzip_model(
        model: nn.Module,
        mode: str = "reduce-overhead",
        fullgraph: bool = False,
        dynamic: bool = False,
        static_cache: bool = True,
    ) -> nn.Module:
        """
        Enable `torch.compile` + CUDA Graphs (`mode="reduce-overhead"`) on a MadZip-compressed model.

        Pre-warms the native CUDA C++ extension and `torch.ops.madzip.*` custom ops before graph
        capture, marks each autoregressive step boundary for PyTorch CUDAGraphTrees, configures
        Hugging Face `generation_config.cache_implementation = "static"` when present, and
        compiles `model.forward` to eliminate per-layer eager Python dispatch overhead.
        """
        from .ops import register_madzip_ops

        has_cuda_ext()
        register_madzip_ops()
        if static_cache and hasattr(model, "generation_config") and model.generation_config is not None:
            try:
                model.generation_config.cache_implementation = "static"
            except Exception:
                pass
        compiled_fwd = torch.compile(model.forward, mode=mode, fullgraph=fullgraph, dynamic=dynamic)
        compiler_mod = getattr(torch, "compiler", None)
        mark_step = getattr(compiler_mod, "cudagraph_mark_step_begin", None) if compiler_mod is not None else None

        if mark_step is not None and mode in ("reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"):
            def _guarded_forward(*args, **kwargs):
                mark_step()
                return compiled_fwd(*args, **kwargs)

            model.forward = _guarded_forward  # type: ignore[method-assign]
        else:
            model.forward = compiled_fwd  # type: ignore[method-assign]
        return model
