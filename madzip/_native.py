"""Native C++17 ctypes loader for libmadzip.so with automatic build fallback."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_LIB_PATH = _PKG_DIR / "libmadzip.so"
_LIB: ctypes.CDLL | None = None

PRESET_MAP = {
    "ultra": 0,
    "fast": 1,
    "max": 2,
}


def _ensure_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    if not _LIB_PATH.exists():
        root = _PKG_DIR.parent
        csrc = root / "csrc" / "madzip_capi.cpp"
        if csrc.exists():
            cmd = [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-march=native",
                "-fopenmp",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(csrc),
                "-o",
                str(_LIB_PATH),
            ]
            subprocess.run(cmd, check=True)
        else:
            raise FileNotFoundError(f"libmadzip.so not found at {_LIB_PATH}")

    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.madzip_compress_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.madzip_compress_bf16.restype = ctypes.c_int

    lib.madzip_peek_orig_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.madzip_peek_orig_size.restype = ctypes.c_uint64

    lib.madzip_decompress_bf16_into.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.madzip_decompress_bf16_into.restype = ctypes.c_int

    lib.madzip_free.argtypes = [ctypes.c_void_p]
    lib.madzip_free.restype = None

    if hasattr(lib, "madzip_encode_gpu24"):
        lib.madzip_encode_gpu24.argtypes = [
            ctypes.c_void_p,                    # const uint16_t* w
            ctypes.c_size_t,                    # size_t n
            ctypes.c_int,                       # int threads
            ctypes.c_void_p,                    # uint8_t* out_codebook_18
            ctypes.c_void_p,                    # uint8_t* out_sm
            ctypes.c_void_p,                    # uint8_t* out_tier0
            ctypes.c_void_p,                    # int32_t* out_tile_t1_off
            ctypes.c_void_p,                    # int32_t* out_tile_t2_off
            ctypes.POINTER(ctypes.c_void_p),    # uint8_t** out_tier1_ptr
            ctypes.POINTER(ctypes.c_size_t),    # size_t* out_tier1_len
            ctypes.POINTER(ctypes.c_void_p),    # uint8_t** out_tier2_ptr
            ctypes.POINTER(ctypes.c_size_t),    # size_t* out_tier2_len
        ]
        lib.madzip_encode_gpu24.restype = ctypes.c_int

    if hasattr(lib, "madzip_encode_gpu224"):
        lib.madzip_encode_gpu224.argtypes = [
            ctypes.c_void_p,                    # const uint16_t* w
            ctypes.c_size_t,                    # size_t rows
            ctypes.c_size_t,                    # size_t cols
            ctypes.c_int,                       # int threads
            ctypes.c_void_p,                    # uint8_t* out_codebook_21
            ctypes.c_void_p,                    # uint8_t* out_sm
            ctypes.c_void_p,                    # uint8_t* out_tier0
            ctypes.c_void_p,                    # int32_t* out_tile_t1_off
            ctypes.c_void_p,                    # int32_t* out_tile_t2_off
            ctypes.c_void_p,                    # int32_t* out_tile_t3_off
            ctypes.POINTER(ctypes.c_void_p),    # uint8_t** out_tier1_ptr
            ctypes.POINTER(ctypes.c_size_t),    # size_t* out_tier1_len
            ctypes.POINTER(ctypes.c_void_p),    # uint8_t** out_tier2_ptr
            ctypes.POINTER(ctypes.c_size_t),    # size_t* out_tier2_len
            ctypes.POINTER(ctypes.c_void_p),    # uint8_t** out_tier3_ptr
            ctypes.POINTER(ctypes.c_size_t),    # size_t* out_tier3_len
        ]
        lib.madzip_encode_gpu224.restype = ctypes.c_int

    if hasattr(lib, "madzip_encode_gpu12"):
        lib.madzip_encode_gpu12.argtypes = [
            ctypes.c_void_p,                    # const uint16_t* w
            ctypes.c_size_t,                    # size_t rows
            ctypes.c_size_t,                    # size_t cols
            ctypes.c_int,                       # int threads
            ctypes.c_void_p,                    # uint8_t* out_codebook_15
            ctypes.c_void_p,                    # uint8_t* out_sm
            ctypes.c_void_p,                    # uint8_t* out_nibbles
            ctypes.c_void_p,                    # int32_t* out_tile_esc_off
            ctypes.POINTER(ctypes.c_void_p),    # uint8_t** out_esc_ptr
            ctypes.POINTER(ctypes.c_size_t),    # size_t* out_esc_len
        ]
        lib.madzip_encode_gpu12.restype = ctypes.c_int

    _LIB = lib
    return lib


def _buf_ptr_len(data: bytes | bytearray | memoryview) -> tuple[ctypes.c_void_p, int, object]:
    """Return (void_ptr, nbytes, keepalive) without copying bytes or bytearray."""
    if isinstance(data, bytes):
        n = len(data)
        return ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p), n, data
    if isinstance(data, bytearray):
        n = len(data)
        if n == 0:
            return ctypes.c_void_p(0), 0, data
        arr = (ctypes.c_char * n).from_buffer(data)
        return ctypes.cast(arr, ctypes.c_void_p), n, arr
    mv = memoryview(data)
    if not mv.c_contiguous:
        b = mv.tobytes()
        return ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p), len(b), b
    if mv.readonly:
        b = mv.tobytes()
        return ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p), len(b), b
    n = mv.nbytes
    if n == 0:
        return ctypes.c_void_p(0), 0, mv
    arr = (ctypes.c_char * n).from_buffer(mv)
    return ctypes.cast(arr, ctypes.c_void_p), n, arr


def compress_bf16(
    data: bytes | bytearray | memoryview,
    preset: str = "fast",
    threads: int = 0,
) -> bytes:
    """Losslessly compress raw BF16 bytes using the native C++17 12-bit fusion rANS engine."""
    if preset not in PRESET_MAP:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESET_MAP)}")
    lib = _ensure_library()
    ptr, n, _keep = _buf_ptr_len(data)
    out_ptr = ctypes.c_void_p()
    out_size = ctypes.c_size_t()
    rc = lib.madzip_compress_bf16(
        ptr,
        n,
        int(threads),
        PRESET_MAP[preset],
        ctypes.byref(out_ptr),
        ctypes.byref(out_size),
    )
    if rc != 0:
        raise RuntimeError(f"madzip_compress_bf16 failed with code {rc}")
    try:
        return ctypes.string_at(out_ptr.value, out_size.value)
    finally:
        lib.madzip_free(out_ptr)


def decompress_bf16_into(
    compressed: bytes | bytearray | memoryview,
    out_buf: bytearray,
    threads: int = 0,
) -> int:
    """Zero-copy decompress MadZip BF16 payload directly into a pre-allocated bytearray."""
    lib = _ensure_library()
    in_ptr, in_len, _keep_in = _buf_ptr_len(compressed)
    orig_size = int(lib.madzip_peek_orig_size(in_ptr, in_len))
    if orig_size == 0 and in_len > 14:
        raise ValueError("Invalid or corrupted MadZip BF16 payload")
    if orig_size == 0:
        return 0
    if len(out_buf) < orig_size:
        raise ValueError(f"Output buffer too small: {len(out_buf)} < {orig_size}")
    out_arr = (ctypes.c_char * orig_size).from_buffer(out_buf)
    actual = ctypes.c_uint64()
    rc = lib.madzip_decompress_bf16_into(
        in_ptr,
        in_len,
        ctypes.cast(out_arr, ctypes.c_void_p),
        orig_size,
        int(threads),
        ctypes.byref(actual),
    )
    if rc != 0 or int(actual.value) != orig_size:
        raise RuntimeError(f"madzip_decompress_bf16_into failed with code {rc}")
    return orig_size


def decompress_bf16(
    compressed: bytes | bytearray | memoryview,
    threads: int = 0,
) -> bytes:
    """Losslessly decompress MadZip BF16 bytes bit-for-bit."""
    lib = _ensure_library()
    in_ptr, in_len, _keep_in = _buf_ptr_len(compressed)
    orig_size = int(lib.madzip_peek_orig_size(in_ptr, in_len))
    if orig_size == 0 and in_len > 14:
        raise ValueError("Invalid or corrupted MadZip BF16 payload")
    if orig_size == 0:
        return b""
    out = bytearray(orig_size)
    out_arr = (ctypes.c_char * orig_size).from_buffer(out)
    actual = ctypes.c_uint64()
    rc = lib.madzip_decompress_bf16_into(
        in_ptr,
        in_len,
        ctypes.cast(out_arr, ctypes.c_void_p),
        orig_size,
        int(threads),
        ctypes.byref(actual),
    )
    if rc != 0 or int(actual.value) != orig_size:
        raise RuntimeError(f"madzip_decompress_bf16_into failed with code {rc}")
    return bytes(out)
