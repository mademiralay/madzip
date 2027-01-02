"""
JIT loader and Python wrappers for MadZip v0.4 Native CUDA C++ Warp-__popc Kernels.

Automatically compiles `madzip_cuda.cu` on first CUDA call via `torch.utils.cpp_extension.load`
(cached in `~/.cache/torch_extensions/`), registers `torch.library.custom_op` (`torch.ops.madzip.*`)
for 0-graph-break `torch.compile(mode="reduce-overhead")` / CUDA Graph capture, and degrades
cleanly to `None` if `nvcc` is unavailable so Triton kernels act as an automatic fallback.

Set `MADZIP_CUDA_ALL_DTYPES=1` to also compile native FP16/FP32 GEMV templates; by default
only BF16 templates are instantiated for ~3x faster cold-start JIT builds (FP16/FP32 activations
still work automatically via BF16 cast fallback).
"""

from __future__ import annotations

import os
from pathlib import Path
import warnings

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .ops import HAS_CUSTOM_OP, register_madzip_ops

_CUDA_EXT = None
_CUDA_EXT_TRIED = False
_CUDA_EXT_ERROR: str | None = None


def _is_compiling() -> bool:
    if not HAS_TORCH:
        return False
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        return bool(compiler.is_compiling())
    return False


def _get_cuda_ext(verbose: bool = False):
    """Load (and JIT-compile once) the native MadZip CUDA extension if CUDA + nvcc exist."""
    global _CUDA_EXT, _CUDA_EXT_TRIED, _CUDA_EXT_ERROR
    if _CUDA_EXT_TRIED:
        return _CUDA_EXT
    _CUDA_EXT_TRIED = True

    if not HAS_TORCH or not torch.cuda.is_available():
        _CUDA_EXT_ERROR = "CUDA not available"
        return None
    if os.environ.get("MADZIP_DISABLE_CUDA_EXT", "").strip() in ("1", "true", "yes"):
        _CUDA_EXT_ERROR = "Disabled via MADZIP_DISABLE_CUDA_EXT"
        return None

    cu_path = Path(__file__).resolve().parent / "madzip_cuda.cu"
    if not cu_path.exists():
        _CUDA_EXT_ERROR = f"Missing CUDA source: {cu_path}"
        return None

    try:
        from torch.utils.cpp_extension import load

        # Let PyTorch target only the active GPU arch for fast JIT builds
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability(0)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

        all_dtypes = os.environ.get("MADZIP_CUDA_ALL_DTYPES", "").strip() in ("1", "true", "yes")
        cuda_cflags = ["-O3", "-lineinfo"]
        if all_dtypes:
            cuda_cflags.append("-DMADZIP_CUDA_ALL_DTYPES")
        ext_name = "madzip_cuda_v041_all" if all_dtypes else "madzip_cuda_v041_bf16"

        host_cflags = ["/O2"] if os.name == "nt" else ["-O3"]
        _CUDA_EXT = load(
            name=ext_name,
            sources=[str(cu_path)],
            extra_cuda_cflags=cuda_cflags,
            extra_cflags=host_cflags,
            with_cuda=True,
            verbose=verbose,
        )
        register_madzip_ops()
        return _CUDA_EXT
    except Exception as exc:
        _CUDA_EXT_ERROR = str(exc)
        warnings.warn(
            f"MadZip native CUDA C++ extension build skipped ({exc}); falling back to Triton.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def has_cuda_ext(verbose: bool = False) -> bool:
    """Return True if the native MadZip CUDA C++ warp-__popc extension is ready."""
    return _get_cuda_ext(verbose=verbose) is not None


def cuda_ext_error() -> str | None:
    """Return the last CUDA extension initialization error string, if any."""
    return _CUDA_EXT_ERROR


def decompress_gpu224_cuda(
    sm: "torch.Tensor",
    tier0_packed: "torch.Tensor",
    tier1_packed: "torch.Tensor",
    tier2_packed: "torch.Tensor",
    tier3_raw: "torch.Tensor",
    tile_t1_offsets: "torch.Tensor",
    tile_t2_offsets: "torch.Tensor",
    tile_t3_offsets: "torch.Tensor",
    codebook: "torch.Tensor",
    shape: tuple[int, ...],
    rows: int,
    cols: int,
    cols_pad: int,
    tiles_per_row: int,
    out_buf: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Bit-exact MadZip-GPU224 -> BF16 tensor decompression using native CUDA C++."""
    if HAS_CUSTOM_OP and (out_buf is None or _is_compiling()):
        register_madzip_ops()
        out_2d = torch.ops.madzip.decompress_gpu224(
            sm,
            tier0_packed,
            tier1_packed,
            tier2_packed,
            tier3_raw,
            tile_t1_offsets,
            tile_t2_offsets,
            tile_t3_offsets,
            codebook,
            int(rows),
            int(cols),
            int(cols_pad),
            int(tiles_per_row),
        )
        return out_2d.view(shape)

    ext = _CUDA_EXT if _CUDA_EXT is not None else _get_cuda_ext()
    if ext is None:
        raise RuntimeError(f"MadZip CUDA extension unavailable: {_CUDA_EXT_ERROR}")

    numel = rows * cols
    if out_buf is None or out_buf.numel() < numel:
        out_i16 = torch.empty(numel, dtype=torch.int16, device=sm.device)
    else:
        out_i16 = out_buf[:numel]

    ext.decompress_gpu224_into(
        sm,
        tier0_packed,
        tier1_packed,
        tier2_packed,
        tier3_raw,
        tile_t1_offsets,
        tile_t2_offsets,
        tile_t3_offsets,
        codebook,
        out_i16,
        int(rows),
        int(cols),
        int(cols_pad),
        int(tiles_per_row),
    )
    return out_i16.view(torch.bfloat16).view(shape)


def gemv_gpu224_cuda(
    x_1d: "torch.Tensor",
    sm: "torch.Tensor",
    tier0_packed: "torch.Tensor",
    tier1_packed: "torch.Tensor",
    tier2_packed: "torch.Tensor",
    tier3_raw: "torch.Tensor",
    tile_t1_offsets: "torch.Tensor",
    tile_t2_offsets: "torch.Tensor",
    tile_t3_offsets: "torch.Tensor",
    codebook: "torch.Tensor",
    rows: int,
    cols: int,
    cols_pad: int,
    tiles_per_row: int,
    bias: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Fused MadZip-GPU224 warp-__popc CUDA GEMV: y = W @ x_1d (+ bias) for arbitrary (M, K)."""
    if HAS_CUSTOM_OP:
        register_madzip_ops()
        return torch.ops.madzip.gemv_gpu224(
            x_1d,
            sm,
            tier0_packed,
            tier1_packed,
            tier2_packed,
            tier3_raw,
            tile_t1_offsets,
            tile_t2_offsets,
            tile_t3_offsets,
            codebook,
            bias,
            int(rows),
            int(cols),
            int(cols_pad),
            int(tiles_per_row),
        )

    ext = _CUDA_EXT if _CUDA_EXT is not None else _get_cuda_ext()
    if ext is None:
        raise RuntimeError(f"MadZip CUDA extension unavailable: {_CUDA_EXT_ERROR}")

    xc = x_1d.contiguous()
    has_bias = bias is not None
    bias_arg = bias if has_bias else xc
    return ext.gemv_gpu224(
        xc,
        sm,
        tier0_packed,
        tier1_packed,
        tier2_packed,
        tier3_raw,
        tile_t1_offsets,
        tile_t2_offsets,
        tile_t3_offsets,
        codebook,
        bias_arg,
        has_bias,
        int(rows),
        int(cols),
        int(cols_pad),
        int(tiles_per_row),
    )


def decompress_gpu24_cuda(
    sm: "torch.Tensor",
    tier0_packed: "torch.Tensor",
    tier1_packed: "torch.Tensor",
    tier2_raw: "torch.Tensor",
    tile_t1_offsets: "torch.Tensor",
    tile_t2_offsets: "torch.Tensor",
    codebook: "torch.Tensor",
    shape: tuple[int, ...],
    out_buf: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Bit-exact MadZip-GPU24 -> BF16 tensor decompression using native CUDA C++ (numel % 1024 == 0)."""
    numel = 1
    for dim in shape:
        numel *= int(dim)
    rows = int(shape[0]) if len(shape) >= 2 else 1
    cols = int(numel // rows) if rows > 0 else 0

    if HAS_CUSTOM_OP and (out_buf is None or _is_compiling()):
        register_madzip_ops()
        out_2d = torch.ops.madzip.decompress_gpu24(
            sm,
            tier0_packed,
            tier1_packed,
            tier2_raw,
            tile_t1_offsets,
            tile_t2_offsets,
            codebook,
            rows,
            cols,
        )
        return out_2d.view(shape)

    ext = _CUDA_EXT if _CUDA_EXT is not None else _get_cuda_ext()
    if ext is None:
        raise RuntimeError(f"MadZip CUDA extension unavailable: {_CUDA_EXT_ERROR}")

    if out_buf is None or out_buf.numel() < numel:
        out_i16 = torch.empty(numel, dtype=torch.int16, device=sm.device)
    else:
        out_i16 = out_buf[:numel]

    ext.decompress_gpu24_into(
        sm,
        tier0_packed,
        tier1_packed,
        tier2_raw,
        tile_t1_offsets,
        tile_t2_offsets,
        codebook,
        out_i16,
        numel,
    )
    return out_i16.view(torch.bfloat16).view(shape)


def gemv_gpu24_cuda(
    x_1d: "torch.Tensor",
    sm: "torch.Tensor",
    tier0_packed: "torch.Tensor",
    tier1_packed: "torch.Tensor",
    tier2_raw: "torch.Tensor",
    tile_t1_offsets: "torch.Tensor",
    tile_t2_offsets: "torch.Tensor",
    codebook: "torch.Tensor",
    shape: tuple[int, int],
    bias: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Fused MadZip-GPU24 warp-__popc CUDA GEMV: y = W @ x_1d (+ bias), requires K % 1024 == 0."""
    M, K = int(shape[0]), int(shape[1])
    if HAS_CUSTOM_OP:
        register_madzip_ops()
        return torch.ops.madzip.gemv_gpu24(
            x_1d,
            sm,
            tier0_packed,
            tier1_packed,
            tier2_raw,
            tile_t1_offsets,
            tile_t2_offsets,
            codebook,
            bias,
            M,
            K,
        )

    ext = _CUDA_EXT if _CUDA_EXT is not None else _get_cuda_ext()
    if ext is None:
        raise RuntimeError(f"MadZip CUDA extension unavailable: {_CUDA_EXT_ERROR}")

    xc = x_1d.contiguous()
    has_bias = bias is not None
    bias_arg = bias if has_bias else xc
    return ext.gemv_gpu24(
        xc,
        sm,
        tier0_packed,
        tier1_packed,
        tier2_raw,
        tile_t1_offsets,
        tile_t2_offsets,
        codebook,
        bias_arg,
        has_bias,
        M,
        K,
    )


def decompress_gpu12_cuda(
    sm: "torch.Tensor",
    nibbles: "torch.Tensor",
    esc_raw: "torch.Tensor",
    tile_esc_offsets: "torch.Tensor",
    codebook: "torch.Tensor",
    shape: tuple[int, ...],
    rows: int,
    cols: int,
    cols_pad: int,
    tiles_per_row: int,
    out_buf: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Bit-exact MadZip-GPU12 -> BF16 tensor decompression using native CUDA C++."""
    if HAS_CUSTOM_OP and (out_buf is None or _is_compiling()):
        register_madzip_ops()
        out_2d = torch.ops.madzip.decompress_gpu12(
            sm,
            nibbles,
            esc_raw,
            tile_esc_offsets,
            codebook,
            int(rows),
            int(cols),
            int(cols_pad),
            int(tiles_per_row),
        )
        return out_2d.view(shape)

    ext = _CUDA_EXT if _CUDA_EXT is not None else _get_cuda_ext()
    if ext is None:
        raise RuntimeError(f"MadZip CUDA extension unavailable: {_CUDA_EXT_ERROR}")

    numel = rows * cols
    if out_buf is None or out_buf.numel() < numel:
        out_i16 = torch.empty(numel, dtype=torch.int16, device=sm.device)
    else:
        out_i16 = out_buf[:numel]

    ext.decompress_gpu12_into(
        sm,
        nibbles,
        esc_raw,
        tile_esc_offsets,
        codebook,
        out_i16,
        int(rows),
        int(cols),
        int(cols_pad),
        int(tiles_per_row),
    )
    return out_i16.view(torch.bfloat16).view(shape)


def gemv_gpu12_cuda(
    x_1d: "torch.Tensor",
    sm: "torch.Tensor",
    nibbles: "torch.Tensor",
    esc_raw: "torch.Tensor",
    tile_esc_offsets: "torch.Tensor",
    codebook: "torch.Tensor",
    rows: int,
    cols: int,
    cols_pad: int,
    tiles_per_row: int,
    bias: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Fused branchless MadZip-GPU12 (Speed Mode) CUDA GEMV: y = W @ x_1d (+ bias) for arbitrary (M, K)."""
    if HAS_CUSTOM_OP:
        register_madzip_ops()
        return torch.ops.madzip.gemv_gpu12(
            x_1d,
            sm,
            nibbles,
            esc_raw,
            tile_esc_offsets,
            codebook,
            bias,
            int(rows),
            int(cols),
            int(cols_pad),
            int(tiles_per_row),
        )

    ext = _CUDA_EXT if _CUDA_EXT is not None else _get_cuda_ext()
    if ext is None:
        raise RuntimeError(f"MadZip CUDA extension unavailable: {_CUDA_EXT_ERROR}")

    xc = x_1d.contiguous()
    has_bias = bias is not None
    bias_arg = bias if has_bias else xc
    return ext.gemv_gpu12(
        xc,
        sm,
        nibbles,
        esc_raw,
        tile_esc_offsets,
        codebook,
        bias_arg,
        has_bias,
        int(rows),
        int(cols),
        int(cols_pad),
        int(tiles_per_row),
    )
