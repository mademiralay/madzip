"""MadZip GPU VRAM lossless compression subsystem (GPU224 / GPU24 + CUDA C++ / Triton + PyTorch)."""

from .cuda_ext import (
    cuda_ext_error,
    decompress_gpu224_cuda,
    gemv_gpu224_cuda,
    gemv_gpu24_cuda,
    has_cuda_ext,
)
from .format import GPU24Packed, TILE_SIZE, decode_gpu24_numpy, encode_gpu24_numpy
from .format224 import (
    GPU224Packed,
    TILE_SIZE_224,
    decode_gpu224_numpy,
    encode_gpu224_numpy,
)
from .linear import HAS_TORCH
from .triton_kernels import (
    HAS_TRITON,
    decompress_gpu224_triton,
    decompress_gpu24_triton,
    gemv_gpu224_triton,
    gemv_gpu24_triton,
)

__all__ = [
    "GPU24Packed",
    "TILE_SIZE",
    "encode_gpu24_numpy",
    "decode_gpu24_numpy",
    "GPU224Packed",
    "TILE_SIZE_224",
    "encode_gpu224_numpy",
    "decode_gpu224_numpy",
    "HAS_TORCH",
    "HAS_TRITON",
    "has_cuda_ext",
    "cuda_ext_error",
    "decompress_gpu24_triton",
    "gemv_gpu24_triton",
    "decompress_gpu224_triton",
    "gemv_gpu224_triton",
    "decompress_gpu224_cuda",
    "gemv_gpu224_cuda",
    "gemv_gpu24_cuda",
]

if HAS_TORCH:
    from .linear import MadZipLinear, compress_model_vram

    __all__.extend(["MadZipLinear", "compress_model_vram"])
