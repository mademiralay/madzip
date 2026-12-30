"""
MadZip-GPU224 (v0.3): Row-Aligned, Warp-Parallel 2+2+4+8 Lossless BF16 VRAM Format.

Higher lossless compression than GPU24 (~32.0–32.7% VRAM reduction vs ~30%, beating DFloat11's ~30%)
while remaining 100% power-of-2 bit-packed with ZERO Huffman bit-chasing and ZERO cross-row tile overlap:

  - Row-aligned padding: cols_pad = ceil(cols / 16) * 16
      * Every row starts on an exact 16-byte (uint4) `sm` and 4-byte (uint32) `tier0` boundary
      * Eliminates cross-row tile misalignment for arbitrary K (e.g. Qwen 13824, 3584, Llama 14336)
  - Row-local tile size: TILE = 1024 weights (`tiles_per_row = ceil(cols_pad / 1024)`)
  - Per-tensor codebook of top-21 exponents (`uint8[21]`):
      * Tier 0 (2 bits/weight, 4/byte): codes 0,1,2 -> top-3 exponents (~70–82%), code 3 -> Tier 1
      * Tier 1 (2 bits/escape, 4/byte): codes 0,1,2 -> next-3 exponents (~15–24%), code 3 -> Tier 2
      * Tier 2 (4 bits/escape, 2/byte): codes 0..14 -> next-15 exponents (~3–5%), code 15 -> Tier 3
      * Tier 3 (8 bits/rare):           raw 8-bit exponent (<0.02% of weights)
  - Prefix offset arrays of length `num_tiles + 1` enabling 1-cycle per-tile tier skip checks
  - Trailing zero padding (+8B T1, +4B T2/T3) for safe aligned 32-bit funnel-shift GPU loads
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

TILE_SIZE_224 = 1024


@dataclass
class GPU224Packed:
    shape: tuple[int, ...]
    rows: int
    cols: int
    cols_pad: int
    tiles_per_row: int
    numel: int
    codebook: np.ndarray        # uint8[21]
    sm: np.ndarray              # uint8[rows * cols_pad]
    tier0_packed: np.ndarray    # uint8[rows * (cols_pad // 4)]
    tier1_packed: np.ndarray    # uint8[padded] (2-bit packed)
    tier2_packed: np.ndarray    # uint8[padded] (4-bit packed)
    tier3_raw: np.ndarray       # uint8[padded] (8-bit raw)
    tile_t1_offsets: np.ndarray # int32[num_tiles + 1]
    tile_t2_offsets: np.ndarray # int32[num_tiles + 1]
    tile_t3_offsets: np.ndarray # int32[num_tiles + 1]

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
            + self.tier2_packed.nbytes
            + self.tier3_raw.nbytes
            + self.tile_t1_offsets.nbytes
            + self.tile_t2_offsets.nbytes
            + self.tile_t3_offsets.nbytes
        )

    @property
    def savings_pct(self) -> float:
        return (1.0 - self.vram_bytes / self.orig_bytes) * 100.0 if self.orig_bytes else 0.0

    @property
    def bits_per_weight(self) -> float:
        return (self.vram_bytes * 8.0) / self.numel if self.numel else 0.0


def _as_2d_rows_cols(bf16_u16: np.ndarray) -> tuple[np.ndarray, tuple[int, ...], int, int]:
    if bf16_u16.dtype != np.uint16:
        raise TypeError(f"Expected uint16 view of BF16 weights, got {bf16_u16.dtype}")
    shape = tuple(int(s) for s in bf16_u16.shape)
    arr = np.ascontiguousarray(bf16_u16)
    if arr.ndim == 0:
        rows, cols = 1, 1
        arr2d = arr.reshape(1, 1)
    elif arr.ndim == 1:
        rows, cols = 1, int(arr.shape[0])
        arr2d = arr.reshape(1, cols)
    else:
        cols = int(arr.shape[-1])
        rows = int(arr.size // cols) if cols > 0 else 0
        arr2d = arr.reshape(rows, cols)
    return arr2d, shape, rows, cols


def encode_gpu224_numpy(bf16_u16: np.ndarray, threads: int = 0) -> GPU224Packed:
    """
    Fast encoder for MadZip-GPU224 (row-aligned 2+2+4+8 lossless BF16 VRAM format).
    Uses the native C++17 + OpenMP encoder in libmadzip.so when available, with a
    byte-identical pure-NumPy fallback.
    """
    arr2d, shape, rows, cols = _as_2d_rows_cols(bf16_u16)
    n = rows * cols
    cols_pad = ((cols + 15) // 16) * 16 if cols > 0 else 0
    tiles_per_row = (cols_pad + TILE_SIZE_224 - 1) // TILE_SIZE_224 if cols_pad > 0 else 0
    num_tiles = rows * tiles_per_row

    try:
        import ctypes
        from .._native import _ensure_library

        lib = _ensure_library()
        if hasattr(lib, "madzip_encode_gpu224"):
            codebook = np.empty(21, dtype=np.uint8)
            sm = np.empty(rows * cols_pad, dtype=np.uint8)
            tier0_packed = np.empty(rows * (cols_pad // 4), dtype=np.uint8)
            tile_t1_offsets = np.empty(num_tiles + 1, dtype=np.int32)
            tile_t2_offsets = np.empty(num_tiles + 1, dtype=np.int32)
            tile_t3_offsets = np.empty(num_tiles + 1, dtype=np.int32)

            t1_ptr, t1_len = ctypes.c_void_p(), ctypes.c_size_t()
            t2_ptr, t2_len = ctypes.c_void_p(), ctypes.c_size_t()
            t3_ptr, t3_len = ctypes.c_void_p(), ctypes.c_size_t()

            rc = lib.madzip_encode_gpu224(
                arr2d.ctypes.data,
                rows,
                cols,
                int(threads),
                codebook.ctypes.data,
                sm.ctypes.data,
                tier0_packed.ctypes.data,
                tile_t1_offsets.ctypes.data,
                tile_t2_offsets.ctypes.data,
                tile_t3_offsets.ctypes.data,
                ctypes.byref(t1_ptr),
                ctypes.byref(t1_len),
                ctypes.byref(t2_ptr),
                ctypes.byref(t2_len),
                ctypes.byref(t3_ptr),
                ctypes.byref(t3_len),
            )
            if rc == 0:
                try:
                    tier1_packed = np.frombuffer(
                        ctypes.string_at(t1_ptr.value, t1_len.value), dtype=np.uint8
                    ).copy()
                    tier2_packed = np.frombuffer(
                        ctypes.string_at(t2_ptr.value, t2_len.value), dtype=np.uint8
                    ).copy()
                    tier3_raw = np.frombuffer(
                        ctypes.string_at(t3_ptr.value, t3_len.value), dtype=np.uint8
                    ).copy()
                finally:
                    lib.madzip_free(t1_ptr)
                    lib.madzip_free(t2_ptr)
                    lib.madzip_free(t3_ptr)
                return GPU224Packed(
                    shape=shape,
                    rows=rows,
                    cols=cols,
                    cols_pad=cols_pad,
                    tiles_per_row=tiles_per_row,
                    numel=n,
                    codebook=codebook,
                    sm=sm,
                    tier0_packed=tier0_packed,
                    tier1_packed=tier1_packed,
                    tier2_packed=tier2_packed,
                    tier3_raw=tier3_raw,
                    tile_t1_offsets=tile_t1_offsets,
                    tile_t2_offsets=tile_t2_offsets,
                    tile_t3_offsets=tile_t3_offsets,
                )
    except Exception:
        pass

    return _encode_gpu224_pure_numpy(arr2d, shape)


def _encode_gpu224_pure_numpy(arr2d: np.ndarray, shape: tuple[int, ...]) -> GPU224Packed:
    """Pure-NumPy reference encoder for MadZip-GPU224 (fallback & differential test oracle)."""
    rows, cols = int(arr2d.shape[0]), int(arr2d.shape[1])
    n = rows * cols
    if n == 0:
        return GPU224Packed(
            shape=shape,
            rows=rows,
            cols=cols,
            cols_pad=0,
            tiles_per_row=0,
            numel=0,
            codebook=np.zeros(21, dtype=np.uint8),
            sm=np.zeros(0, dtype=np.uint8),
            tier0_packed=np.zeros(0, dtype=np.uint8),
            tier1_packed=np.zeros(8, dtype=np.uint8),
            tier2_packed=np.zeros(4, dtype=np.uint8),
            tier3_raw=np.zeros(4, dtype=np.uint8),
            tile_t1_offsets=np.zeros(1, dtype=np.int32),
            tile_t2_offsets=np.zeros(1, dtype=np.int32),
            tile_t3_offsets=np.zeros(1, dtype=np.int32),
        )

    cols_pad = ((cols + 15) // 16) * 16
    tiles_per_row = (cols_pad + TILE_SIZE_224 - 1) // TILE_SIZE_224
    num_tiles = rows * tiles_per_row

    exp_real = ((arr2d >> 7) & 0xFF).astype(np.uint8)
    sm_real = (((arr2d >> 8) & 0x80) | (arr2d & 0x7F)).astype(np.uint8)

    if cols_pad > cols:
        sm_2d = np.zeros((rows, cols_pad), dtype=np.uint8)
        sm_2d[:, :cols] = sm_real
    else:
        sm_2d = sm_real
    sm = sm_2d.ravel()

    counts = np.bincount(exp_real.ravel(), minlength=256)
    codebook = np.argsort(-counts, kind="stable")[:21].astype(np.uint8)

    exp_to_t0 = np.full(256, 3, dtype=np.uint8)
    exp_to_t1 = np.full(256, 3, dtype=np.uint8)
    exp_to_t2 = np.full(256, 15, dtype=np.uint8)
    for r in range(3):
        exp_to_t0[codebook[r]] = r
    for r in range(3, 6):
        exp_to_t1[codebook[r]] = r - 3
    for r in range(6, 21):
        exp_to_t2[codebook[r]] = r - 6

    t0_real = exp_to_t0[exp_real]
    if cols_pad > cols:
        t0_2d = np.zeros((rows, cols_pad), dtype=np.uint8)
        t0_2d[:, :cols] = t0_real
    else:
        t0_2d = t0_real

    t0_mat = t0_2d.reshape(-1, 4)
    tier0_packed = (
        t0_mat[:, 0] | (t0_mat[:, 1] << 2) | (t0_mat[:, 2] << 4) | (t0_mat[:, 3] << 6)
    ).astype(np.uint8)

    is_t1_real = t0_real == 3
    t1_exps = exp_real[is_t1_real]
    t1_codes = exp_to_t1[t1_exps]

    is_t2_real = np.zeros_like(is_t1_real)
    is_t2_real[is_t1_real] = t1_codes == 3
    t2_exps = exp_real[is_t2_real]
    t2_codes = exp_to_t2[t2_exps]

    is_t3_real = np.zeros_like(is_t1_real)
    is_t3_real[is_t2_real] = t2_codes == 15
    t3_exps = exp_real[is_t3_real].astype(np.uint8)

    # Row-local tile counts (pad each row to tiles_per_row * 1024 for vectorized sums)
    row_tile_w = tiles_per_row * TILE_SIZE_224
    m1 = np.zeros((rows, row_tile_w), dtype=np.int32)
    m2 = np.zeros((rows, row_tile_w), dtype=np.int32)
    m3 = np.zeros((rows, row_tile_w), dtype=np.int32)
    m1[:, :cols] = is_t1_real
    m2[:, :cols] = is_t2_real
    m3[:, :cols] = is_t3_real

    c1_tile = m1.reshape(num_tiles, TILE_SIZE_224).sum(axis=1, dtype=np.int32)
    c2_tile = m2.reshape(num_tiles, TILE_SIZE_224).sum(axis=1, dtype=np.int32)
    c3_tile = m3.reshape(num_tiles, TILE_SIZE_224).sum(axis=1, dtype=np.int32)

    tile_t1_offsets = np.zeros(num_tiles + 1, dtype=np.int32)
    tile_t2_offsets = np.zeros(num_tiles + 1, dtype=np.int32)
    tile_t3_offsets = np.zeros(num_tiles + 1, dtype=np.int32)
    tile_t1_offsets[1:] = np.cumsum(c1_tile, dtype=np.int32)
    tile_t2_offsets[1:] = np.cumsum(c2_tile, dtype=np.int32)
    tile_t3_offsets[1:] = np.cumsum(c3_tile, dtype=np.int32)

    nt1 = int(t1_codes.size)
    t1_bytes = (((nt1 + 15) // 16) * 4 + 8) if nt1 > 0 else 8
    tier1_packed = np.zeros(t1_bytes, dtype=np.uint8)
    if nt1 > 0:
        nt1_pad = ((nt1 + 3) // 4) * 4
        t1_p = np.zeros(nt1_pad, dtype=np.uint8)
        t1_p[:nt1] = t1_codes
        t1_m = t1_p.reshape(-1, 4)
        packed1 = (t1_m[:, 0] | (t1_m[:, 1] << 2) | (t1_m[:, 2] << 4) | (t1_m[:, 3] << 6)).astype(np.uint8)
        tier1_packed[: packed1.size] = packed1

    nt2 = int(t2_codes.size)
    t2_bytes = (((nt2 + 1) // 2) + 4) if nt2 > 0 else 4
    tier2_packed = np.zeros(t2_bytes, dtype=np.uint8)
    if nt2 > 0:
        nt2_pad = ((nt2 + 1) // 2) * 2
        t2_p = np.zeros(nt2_pad, dtype=np.uint8)
        t2_p[:nt2] = t2_codes
        t2_m = t2_p.reshape(-1, 2)
        packed2 = (t2_m[:, 0] | (t2_m[:, 1] << 4)).astype(np.uint8)
        tier2_packed[: packed2.size] = packed2

    nt3 = int(t3_exps.size)
    t3_bytes = (nt3 + 4) if nt3 > 0 else 4
    tier3_raw = np.zeros(t3_bytes, dtype=np.uint8)
    if nt3 > 0:
        tier3_raw[:nt3] = t3_exps

    return GPU224Packed(
        shape=shape,
        rows=rows,
        cols=cols,
        cols_pad=cols_pad,
        tiles_per_row=tiles_per_row,
        numel=n,
        codebook=codebook,
        sm=sm,
        tier0_packed=tier0_packed,
        tier1_packed=tier1_packed,
        tier2_packed=tier2_packed,
        tier3_raw=tier3_raw,
        tile_t1_offsets=tile_t1_offsets,
        tile_t2_offsets=tile_t2_offsets,
        tile_t3_offsets=tile_t3_offsets,
    )


def decode_gpu224_numpy(packed: GPU224Packed) -> np.ndarray:
    """
    Exact bit-for-bit CPU reference decoder mirroring the MadZip-GPU224 tile layout.
    """
    if packed.numel == 0:
        return np.empty(packed.shape, dtype=np.uint16)

    out = np.empty((packed.rows, packed.cols), dtype=np.uint16)
    cb = packed.codebook.astype(np.uint16)
    t0_row_bytes = packed.cols_pad >> 2

    for r in range(packed.rows):
        sm_row = packed.sm[r * packed.cols_pad : (r + 1) * packed.cols_pad]
        t0_row = packed.tier0_packed[r * t0_row_bytes : (r + 1) * t0_row_bytes]

        for t in range(packed.tiles_per_row):
            tid = r * packed.tiles_per_row + t
            k0 = t * TILE_SIZE_224
            k1 = min(packed.cols, k0 + TILE_SIZE_224)
            if k0 >= k1:
                continue
            local_k = np.arange(k0, k1, dtype=np.int64)
            cnt = k1 - k0

            sm_b = sm_row[local_k].astype(np.uint16)
            t0_bytes = t0_row[local_k >> 2]
            t0 = (t0_bytes >> ((local_k & 3) * 2)) & 3

            exp_val = np.where(t0 == 0, cb[0], np.where(t0 == 1, cb[1], cb[2]))

            t1_base = int(packed.tile_t1_offsets[tid])
            t1_end = int(packed.tile_t1_offsets[tid + 1])
            if t1_end > t1_base:
                is_t1 = t0 == 3
                t1_idx = t1_base + np.cumsum(is_t1.astype(np.int32)) - 1
                idx1 = t1_idx[is_t1]
                t1_bytes = packed.tier1_packed[idx1 >> 2]
                t1_codes = (t1_bytes >> ((idx1 & 3) * 2)) & 3

                t1_full = np.zeros(cnt, dtype=np.uint8)
                t1_full[is_t1] = t1_codes

                is_t1_direct = is_t1 & (t1_full < 3)
                if np.any(is_t1_direct):
                    exp_val[is_t1_direct] = cb[3 + t1_full[is_t1_direct]]

                t2_base = int(packed.tile_t2_offsets[tid])
                t2_end = int(packed.tile_t2_offsets[tid + 1])
                if t2_end > t2_base:
                    is_t2 = is_t1 & (t1_full == 3)
                    t2_idx = t2_base + np.cumsum(is_t2.astype(np.int32)) - 1
                    idx2 = t2_idx[is_t2]
                    t2_bytes = packed.tier2_packed[idx2 >> 1]
                    t2_codes = (t2_bytes >> ((idx2 & 1) * 4)) & 15

                    t2_full = np.zeros(cnt, dtype=np.uint8)
                    t2_full[is_t2] = t2_codes

                    is_t2_direct = is_t2 & (t2_full < 15)
                    if np.any(is_t2_direct):
                        exp_val[is_t2_direct] = cb[6 + t2_full[is_t2_direct]]

                    t3_base = int(packed.tile_t3_offsets[tid])
                    t3_end = int(packed.tile_t3_offsets[tid + 1])
                    if t3_end > t3_base:
                        is_t3 = is_t2 & (t2_full == 15)
                        t3_idx = t3_base + np.cumsum(is_t3.astype(np.int32)) - 1
                        exp_val[is_t3] = packed.tier3_raw[t3_idx[is_t3]].astype(np.uint16)

            out[r, k0:k1] = ((sm_b & 0x80) << 8) | (exp_val << 7) | (sm_b & 0x7F)

    return out.reshape(packed.shape)
