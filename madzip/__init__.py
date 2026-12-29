"""MadZip: Zero-Quantization, Bit-Exact Lossless Compression for BF16 LLMs."""

from ._native import compress_bf16, decompress_bf16, decompress_bf16_into
from .safetensors_io import inspect_mzip, pack_safetensors, unpack_safetensors

__version__ = "0.1.0"
__all__ = [
    "compress_bf16",
    "decompress_bf16",
    "decompress_bf16_into",
    "pack_safetensors",
    "unpack_safetensors",
    "inspect_mzip",
    "__version__",
]
