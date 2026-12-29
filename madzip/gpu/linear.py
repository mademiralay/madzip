"""
Drop-in PyTorch nn.Module for Zero-Quantization Lossless VRAM Inference: MadZipLinear.

Keeps BF16 linear weights compressed in GPU VRAM (~29-31% smaller, 0 bit loss),
decompresses one weight matrix at a time into a shared reusable scratch buffer
immediately before F.linear, and preserves bit-exact BF16 weight values.
"""

from __future__ import annotations

import numpy as np

from .format import GPU24Packed, encode_gpu24_numpy
from .triton_kernels import HAS_TRITON, decompress_gpu24_triton, gemv_gpu24_triton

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


if HAS_TORCH:

    class _MadZipChunk(nn.Module):
        """Single GPU24-compressed weight slice decoded into scratch (prefill) or fused GEMV (decode)."""

        def __init__(
            self,
            w_u16: np.ndarray,
            bias: torch.Tensor | None,
            target_dev: torch.device | str,
        ):
            super().__init__()
            self.weight_shape = (int(w_u16.shape[0]), int(w_u16.shape[1]))
            packed: GPU24Packed = encode_gpu24_numpy(w_u16)
            self.orig_bytes = packed.orig_bytes
            self.vram_bytes = packed.vram_bytes

            self.register_buffer("sm", torch.from_numpy(packed.sm).to(target_dev))
            self.register_buffer("tier0_packed", torch.from_numpy(packed.tier0_packed).to(target_dev))
            self.register_buffer("tier1_packed", torch.from_numpy(packed.tier1_packed).to(target_dev))
            self.register_buffer("tier2_raw", torch.from_numpy(packed.tier2_raw).to(target_dev))
            self.register_buffer("tile_t1_offsets", torch.from_numpy(packed.tile_t1_offsets).to(target_dev))
            self.register_buffer("tile_t2_offsets", torch.from_numpy(packed.tile_t2_offsets).to(target_dev))
            self.register_buffer("codebook", torch.from_numpy(packed.codebook).to(target_dev))

            if bias is not None:
                self.register_buffer("bias", bias.detach().to(target_dev))
            else:
                self.bias = None

        def decompress_weight(self) -> torch.Tensor:
            scratch = _get_scratch(self.sm.device, int(self.sm.numel()))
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
        """Drop-in replacement for nn.Linear storing BF16 weights losslessly in MadZip-GPU24."""

        def __init__(
            self,
            linear: nn.Linear,
            device: torch.device | str | None = None,
            use_fused_gemv: bool = True,
        ):
            super().__init__()
            self.in_features = linear.in_features
            self.out_features = linear.out_features
            self.weight_shape = (int(linear.weight.shape[0]), int(linear.weight.shape[1]))
            self.use_fused_gemv = use_fused_gemv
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
                    ch = _MadZipChunk(w_u16[r0:r1], b_slice, target_dev)
                    orig_sum += ch.orig_bytes
                    vram_sum += ch.vram_bytes
                    chunks.append(ch)
                self._chunks: nn.ModuleList | None = nn.ModuleList(chunks)
                self.orig_bytes = orig_sum
                self.vram_bytes = vram_sum
                self.bias = None
            else:
                self._chunks = None
                packed: GPU24Packed = encode_gpu24_numpy(w_u16)
                self.orig_bytes = packed.orig_bytes
                self.vram_bytes = packed.vram_bytes

                self.register_buffer("sm", torch.from_numpy(packed.sm).to(target_dev))
                self.register_buffer("tier0_packed", torch.from_numpy(packed.tier0_packed).to(target_dev))
                self.register_buffer("tier1_packed", torch.from_numpy(packed.tier1_packed).to(target_dev))
                self.register_buffer("tier2_raw", torch.from_numpy(packed.tier2_raw).to(target_dev))
                self.register_buffer("tile_t1_offsets", torch.from_numpy(packed.tile_t1_offsets).to(target_dev))
                self.register_buffer("tile_t2_offsets", torch.from_numpy(packed.tile_t2_offsets).to(target_dev))
                self.register_buffer("codebook", torch.from_numpy(packed.codebook).to(target_dev))

                if linear.bias is not None:
                    self.register_buffer("bias", linear.bias.detach().to(target_dev))
                else:
                    self.bias = None

        def decompress_weight(self) -> torch.Tensor:
            if self._chunks is not None:
                return torch.cat([ch.decompress_weight().clone() for ch in self._chunks], dim=0)
            scratch = _get_scratch(self.sm.device, int(self.sm.numel()))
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

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # v0.2 Fast Path: Fused register-only decompression + GEMV for batch=1 token decoding
            if self.use_fused_gemv and x.numel() == self.in_features:
                x_1d = x.reshape(self.in_features).contiguous()
                if self._chunks is not None:
                    y_1d = torch.cat([ch.gemv(x_1d) for ch in self._chunks], dim=0)
                else:
                    y_1d = gemv_gpu24_triton(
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
            w = self.decompress_weight()
            if w.dtype != x.dtype:
                w = w.to(x.dtype)
            b = self.bias.to(x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
            return F.linear(x, w, b)

    def compress_model_vram(
        model: nn.Module,
        device: str | torch.device = "cuda",
        min_params: int = 65536,
        skip_names: tuple[str, ...] = ("lm_head",),
        use_fused_gemv: bool = True,
        only_bf16: bool = True,
    ) -> dict:
        """
        Replace qualifying BF16 nn.Linear layers in-place with MadZipLinear (0-loss GPU24 VRAM storage).
        Works transparently on any PyTorch nn.Module: LLMs (Qwen3, Llama, Gemma, DeepSeek, Phi-4),
        MoE models, Vision-Language Models (VLMs), and Diffusion Transformers (FLUX / DiT).
        Moves compressed buffers directly onto `device` one layer at a time so models larger than
        VRAM can be loaded directly from CPU onto a single smaller GPU.
        """
        if not HAS_TRITON:
            raise ImportError("Triton is required for GPU inference.")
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
                    mz = MadZipLinear(child, device=device, use_fused_gemv=use_fused_gemv)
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
            "layers_compressed": replaced,
            "skipped_non_bf16": skipped_non_bf16,
            "orig_linear_gb": total_orig / (1024**3),
            "vram_linear_gb": total_comp / (1024**3),
            "savings_pct": (1.0 - total_comp / total_orig) * 100.0 if total_orig else 0.0,
        }
