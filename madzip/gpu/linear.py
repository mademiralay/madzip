"""
Drop-in PyTorch nn.Module for Zero-Quantization Lossless VRAM Inference: MadZipLinear.

Keeps BF16 linear weights compressed in GPU VRAM (~29-31% smaller, 0 bit loss),
decompresses one weight matrix at a time into a shared reusable scratch buffer
immediately before F.linear, and preserves bit-exact BF16 weight values.
"""

from __future__ import annotations

import numpy as np

from .format import GPU24Packed, encode_gpu24_numpy
from .triton_kernels import HAS_TRITON, decompress_gpu24_triton

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# Global per-device reusable scratch buffer so layer-by-layer inference never fragments VRAM
_SCRATCH_POOL: dict[str, "torch.Tensor"] = {}


def _get_scratch(device: "torch.device", min_numel: int) -> "torch.Tensor":
    key = str(device)
    buf = _SCRATCH_POOL.get(key)
    if buf is None or buf.numel() < min_numel:
        buf = torch.empty(min_numel, dtype=torch.int16, device=device)
        _SCRATCH_POOL[key] = buf
    return buf


if HAS_TORCH:

    class MadZipLinear(nn.Module):
        """Drop-in replacement for nn.Linear storing BF16 weights losslessly in MadZip-GPU24."""

        def __init__(self, linear: nn.Linear, device: torch.device | str | None = None):
            super().__init__()
            self.in_features = linear.in_features
            self.out_features = linear.out_features
            self.weight_shape = tuple(linear.weight.shape)
            target_dev = device if device is not None else linear.weight.device

            w_cpu = linear.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            w_u16 = w_cpu.view(torch.int16).numpy().view(np.uint16)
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
    ) -> dict:
        """
        Replace qualifying nn.Linear layers in-place with MadZipLinear (0-loss GPU24 VRAM storage).
        Moves compressed buffers directly onto `device` one layer at a time so models larger than
        VRAM can be loaded directly from CPU onto a single smaller GPU!
        """
        if not HAS_TRITON:
            raise ImportError("Triton is required for GPU inference.")
        total_orig = 0
        total_comp = 0
        replaced = 0

        def _walk(module: nn.Module, prefix: str = ""):
            nonlocal total_orig, total_comp, replaced
            for name, child in list(module.named_children()):
                full = f"{prefix}.{name}" if prefix else name
                if isinstance(child, nn.Linear) and child.weight.numel() >= min_params:
                    if any(sk in full for sk in skip_names):
                        continue
                    mz = MadZipLinear(child, device=device)
                    setattr(module, name, mz)
                    total_orig += mz.orig_bytes
                    total_comp += mz.vram_bytes
                    replaced += 1
                    del child
                else:
                    _walk(child, full)

        _walk(model)
        # Move remaining small non-Linear modules (embeddings, norms, lm_head) to device
        for name, param in model.named_parameters():
            if param.device.type == "cpu":
                param.data = param.data.to(device)
        for name, buf in model.named_buffers():
            if buf.device.type == "cpu":
                buf.data = buf.data.to(device)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "layers_compressed": replaced,
            "orig_linear_gb": total_orig / (1024**3),
            "vram_linear_gb": total_comp / (1024**3),
            "savings_pct": (1.0 - total_comp / total_orig) * 100.0 if total_orig else 0.0,
        }
