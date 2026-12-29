"""MadZip GPU VRAM lossless compression subsystem (MadZip-GPU24 + Triton + PyTorch)."""

from .format import GPU24Packed, TILE_SIZE, decode_gpu24_numpy, encode_gpu24_numpy
from .linear import HAS_TORCH
from .triton_kernels import HAS_TRITON, decompress_gpu24_triton, gemv_gpu24_triton

__all__ = [
    "GPU24Packed",
    "TILE_SIZE",
    "encode_gpu24_numpy",
    "decode_gpu24_numpy",
    "HAS_TORCH",
    "HAS_TRITON",
    "decompress_gpu24_triton",
    "gemv_gpu24_triton",
]

if HAS_TORCH:
    from .linear import MadZipLinear, compress_model_vram

    __all__.extend(["MadZipLinear", "compress_model_vram"])
