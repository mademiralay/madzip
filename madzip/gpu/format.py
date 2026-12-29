"""
MadZip-GPU24: Warp-Parallel, Power-of-2 Aligned, 100% Bit-Exact Lossless BF16 VRAM Format.

Design for GPU Tensor/SIMT execution (zero Huffman bit-chasing, zero warp divergence):
  - Fixed tile size: TILE = 1024 weights (maps 1:1 to a single Triton program block)
  - Per-tensor codebook of top-18 exponents (uint8[18]):
      * Tier 0 (2 bits/weight, 4 weights/byte): codes 0,1,2 -> top-3 exponents (~70-80% of weights)
                                                code  3     -> escape to Tier 1
      * Tier 1 (4 bits/escape, 2 escapes/byte): codes 0..14 -> next 15 exponents (total top-18 = ~99.96%)
                                                code  15    -> rare escape to Tier 2
      * Tier 2 (8 bits/rare):                   raw 8-bit exponent (<0.04% of weights)
  - Sign + Mantissa (8 bits/weight, 100% coalesced uint8[N])
  - Per-tile int32 offsets into Tier 1 (element index) and Tier 2 (byte index)

Typical lossless VRAM size: ~11.1 - 11.3 bits/weight (~29-31% VRAM reduction, 0 bit loss).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

TILE_SIZE = 1024


@dataclass
class GPU24Packed:
    shape: tuple[int, ...]
    numel: int
    codebook: np.ndarray        # uint8[18]
    sm: np.ndarray              # uint8[numel]
    tier0_packed: np.ndarray    # uint8[ceil(numel / 4)]
    tier1_packed: np.ndarray    # uint8[ceil(total_t1 / 2)]
    tier2_raw: np.ndarray       # uint8[total_t2]
    tile_t1_offsets: np.ndarray # int32[num_tiles]
    tile_t2_offsets: np.ndarray # int32[num_tiles]

    @property
    def orig_bytes(self) -> int:
        return self.numel * 2

    @property
    def vram_bytes(self) -> int:
        return (
            self.codebook.nbytes
            + self.sm.nbytes
            + self.tier0_packed.nbytes
            + self.tier1_packed.nbytes
            + self.tier2_raw.nbytes
            + self.tile_t1_offsets.nbytes
            + self.tile_t2_offsets.nbytes
        )

    @property
    def savings_pct(self) -> float:
        return (1.0 - self.vram_bytes / self.orig_bytes) * 100.0 if self.orig_bytes else 0.0

    @property
    def bits_per_weight(self) -> float:
        return (self.vram_bytes * 8.0) / self.numel if self.numel else 0.0


def encode_gpu24_numpy(bf16_u16: np.ndarray, threads: int = 0) -> GPU24Packed:
    """
    Fast encoder for MadZip-GPU24.
    Uses the native C++17 + OpenMP encoder in libmadzip.so when available (~50-100x faster than
    pure NumPy on 7B/14B models) and falls back seamlessly to pure NumPy otherwise.
    bf16_u16: numpy uint16 array representing raw BF16 weights of any shape.
    """
    if bf16_u16.dtype != np.uint16:
        raise TypeError(f"Expected uint16 view of BF16 weights, got {bf16_u16.dtype}")
    shape = tuple(bf16_u16.shape)
    flat = np.ascontiguousarray(bf16_u16).ravel()
    n = int(flat.size)

    try:
        import ctypes
        from .._native import _ensure_library

        lib = _ensure_library()
        if hasattr(lib, "madzip_encode_gpu24"):
            num_tiles = max(1, (n + TILE_SIZE - 1) // TILE_SIZE) if n > 0 else 0
            codebook = np.empty(18, dtype=np.uint8)
            sm = np.empty(n, dtype=np.uint8)
            tier0_packed = np.empty((n + 3) // 4, dtype=np.uint8)
            tile_t1_offsets = np.empty(num_tiles, dtype=np.int32)
            tile_t2_offsets = np.empty(num_tiles, dtype=np.int32)
            t1_ptr = ctypes.c_void_p()
            t1_len = ctypes.c_size_t()
            t2_ptr = ctypes.c_void_p()
            t2_len = ctypes.c_size_t()

            rc = lib.madzip_encode_gpu24(
                flat.ctypes.data,
                n,
                int(threads),
                codebook.ctypes.data,
                sm.ctypes.data,
                tier0_packed.ctypes.data,
                tile_t1_offsets.ctypes.data,
                tile_t2_offsets.ctypes.data,
                ctypes.byref(t1_ptr),
                ctypes.byref(t1_len),
                ctypes.byref(t2_ptr),
                ctypes.byref(t2_len),
            )
            if rc == 0:
                try:
                    tier1_packed = np.frombuffer(
                        ctypes.string_at(t1_ptr.value, t1_len.value), dtype=np.uint8
                    ).copy()
                    tier2_raw = np.frombuffer(
                        ctypes.string_at(t2_ptr.value, t2_len.value), dtype=np.uint8
                    ).copy()
                finally:
                    lib.madzip_free(t1_ptr)
                    lib.madzip_free(t2_ptr)
                return GPU24Packed(
                    shape=shape,
                    numel=n,
                    codebook=codebook,
                    sm=sm,
                    tier0_packed=tier0_packed,
                    tier1_packed=tier1_packed,
                    tier2_raw=tier2_raw,
                    tile_t1_offsets=tile_t1_offsets,
                    tile_t2_offsets=tile_t2_offsets,
                )
    except Exception:
        pass

    return _encode_gpu24_pure_numpy(flat, shape)


def _encode_gpu24_pure_numpy(flat: np.ndarray, shape: tuple[int, ...]) -> GPU24Packed:
    """Pure-NumPy reference encoder for MadZip-GPU24 (fallback & differential test oracle)."""
    n = int(flat.size)

    exp = ((flat >> 7) & 0xFF).astype(np.uint8)
    sm = (((flat >> 8) & 0x80) | (flat & 0x7F)).astype(np.uint8)

    # Top-18 exponents by exact frequency
    counts = np.bincount(exp, minlength=256)
    top_order = np.argsort(-counts, kind="stable")[:18].astype(np.uint8)
    codebook = np.zeros(18, dtype=np.uint8)
    codebook[: len(top_order)] = top_order

    # Lookup tables: exp -> t0 (0..3) and exp -> t1 (0..15)
    exp_to_t0 = np.full(256, 3, dtype=np.uint8)
    exp_to_t1 = np.full(256, 15, dtype=np.uint8)
    for r in range(min(3, len(top_order))):
        exp_to_t0[codebook[r]] = r
    for r in range(3, min(18, len(top_order))):
        exp_to_t1[codebook[r]] = r - 3

    t0 = exp_to_t0[exp]  # uint8[n] in {0,1,2,3}
    is_t1 = t0 == 3
    t1_exps = exp[is_t1]
    t1_codes = exp_to_t1[t1_exps]  # uint8[total_t1] in 0..15
    is_t2_flat = is_t1.copy()
    is_t2_flat[is_t1] = t1_codes == 15
    tier2_raw = exp[is_t2_flat].astype(np.uint8)

    # Tile offsets (1024 weights per tile)
    num_tiles = (n + TILE_SIZE - 1) // TILE_SIZE
    pad_n = num_tiles * TILE_SIZE
    if pad_n > n:
        is_t1_pad = np.zeros(pad_n, dtype=np.int32)
        is_t1_pad[:n] = is_t1
        is_t2_pad = np.zeros(pad_n, dtype=np.int32)
        is_t2_pad[:n] = is_t2_flat
    else:
        is_t1_pad = is_t1.astype(np.int32)
        is_t2_pad = is_t2_flat.astype(np.int32)

    t1_per_tile = is_t1_pad.reshape(num_tiles, TILE_SIZE).sum(axis=1, dtype=np.int32)
    t2_per_tile = is_t2_pad.reshape(num_tiles, TILE_SIZE).sum(axis=1, dtype=np.int32)

    tile_t1_offsets = np.zeros(num_tiles, dtype=np.int32)
    tile_t2_offsets = np.zeros(num_tiles, dtype=np.int32)
    if num_tiles > 1:
        tile_t1_offsets[1:] = np.cumsum(t1_per_tile[:-1], dtype=np.int32)
        tile_t2_offsets[1:] = np.cumsum(t2_per_tile[:-1], dtype=np.int32)

    # Pack Tier 0 (4 x 2-bit per byte)
    n_t0_pad = ((n + 3) // 4) * 4
    if n_t0_pad > n:
        t0_p = np.zeros(n_t0_pad, dtype=np.uint8)
        t0_p[:n] = t0
    else:
        t0_p = t0
    t0_mat = t0_p.reshape(-1, 4)
    tier0_packed = (
        t0_mat[:, 0] | (t0_mat[:, 1] << 2) | (t0_mat[:, 2] << 4) | (t0_mat[:, 3] << 6)
    ).astype(np.uint8)

    # Pack Tier 1 (2 x 4-bit per byte)
    nt1 = int(t1_codes.size)
    if nt1 == 0:
        tier1_packed = np.zeros(1, dtype=np.uint8)
    else:
        nt1_pad = ((nt1 + 1) // 2) * 2
        if nt1_pad > nt1:
            t1_p = np.zeros(nt1_pad, dtype=np.uint8)
            t1_p[:nt1] = t1_codes
        else:
            t1_p = t1_codes
        t1_mat = t1_p.reshape(-1, 2)
        tier1_packed = (t1_mat[:, 0] | (t1_mat[:, 1] << 4)).astype(np.uint8)

    if tier2_raw.size == 0:
        tier2_raw = np.zeros(1, dtype=np.uint8)

    return GPU24Packed(
        shape=shape,
        numel=n,
        codebook=codebook,
        sm=sm,
        tier0_packed=tier0_packed,
        tier1_packed=tier1_packed,
        tier2_raw=tier2_raw,
        tile_t1_offsets=tile_t1_offsets,
        tile_t2_offsets=tile_t2_offsets,
    )


def decode_gpu24_numpy(packed: GPU24Packed) -> np.ndarray:
    """
    Exact bit-for-bit CPU reference decoder mirroring the Triton GPU tile kernel.
    Used for unit verification on CPU-only machines and bit-exact testing against GPU output.
    """
    n = packed.numel
    out = np.empty(n, dtype=np.uint16)
    cb = packed.codebook.astype(np.uint16)
    num_tiles = len(packed.tile_t1_offsets)

    for pid in range(num_tiles):
        start = pid * TILE_SIZE
        end = min(n, start + TILE_SIZE)
        cnt = end - start
        offs = np.arange(start, end, dtype=np.int64)

        sm_b = packed.sm[offs].astype(np.uint16)
        t0_bytes = packed.tier0_packed[offs >> 2]
        t0 = (t0_bytes >> ((offs & 3) * 2)) & 3

        exp_val = np.where(t0 == 0, cb[0], np.where(t0 == 1, cb[1], cb[2]))

        is_t1 = t0 == 3
        if np.any(is_t1):
            t1_local = np.cumsum(is_t1.astype(np.int32)) - 1
            t1_idx = int(packed.tile_t1_offsets[pid]) + t1_local[is_t1]
            t1_bytes = packed.tier1_packed[t1_idx >> 1]
            t1_codes = (t1_bytes >> ((t1_idx & 1) * 4)) & 15

            t1_full_code = np.zeros(cnt, dtype=np.uint8)
            t1_full_code[is_t1] = t1_codes

            is_t1_direct = is_t1 & (t1_full_code < 15)
            if np.any(is_t1_direct):
                exp_val[is_t1_direct] = cb[3 + t1_full_code[is_t1_direct]]

            is_t2 = is_t1 & (t1_full_code == 15)
            if np.any(is_t2):
                t2_local = np.cumsum(is_t2.astype(np.int32)) - 1
                t2_idx = int(packed.tile_t2_offsets[pid]) + t2_local[is_t2]
                exp_val[is_t2] = packed.tier2_raw[t2_idx].astype(np.uint16)

        out[start:end] = ((sm_b & 0x80) << 8) | (exp_val << 7) | (sm_b & 0x7F)

    return out.reshape(packed.shape)
