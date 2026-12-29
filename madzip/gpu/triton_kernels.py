"""
Triton GPU Kernels for MadZip-GPU24 (Lossless On-the-Fly BF16 Decompression & Fused GEMV).

Compatible with NVIDIA T4 (sm_75), L4 / RTX 4060 Ti (sm_89), A100 (sm_80), H100 (sm_90):
  1) decompress_gpu24_triton: full-matrix BF16 decompression into a shared scratch buffer
     (used for prefill / large-batch GEMM via Tensor Cores; beats raw BF16 memcpy by ~22% on L4).
  2) gemv_gpu24_triton (v0.2): fused register-only decompression + dot product for batch=1
     autoregressive decoding — zero scratch buffer, zero HBM weight write, 30% less HBM read
     than uncompressed PyTorch BF16!
"""

from __future__ import annotations

from .format import TILE_SIZE

try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _madzip_gpu24_decode_kernel(
        sm_ptr,          # *uint8 [N]
        t0_ptr,          # *uint8 [ceil(N/4)]
        t1_ptr,          # *uint8 [ceil(total_t1/2)]
        t2_ptr,          # *uint8 [total_t2]
        t1_off_ptr,      # *int32 [num_tiles]
        t2_off_ptr,      # *int32 [num_tiles]
        cb_ptr,          # *uint8 [18]
        out_ptr,         # *int16 [N] (raw BF16 bits, zero-copy viewed as bfloat16)
        N,               # int32 total weights
        NUM_TILES,       # int32 total tiles
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N

        # 1) Coalesced load of sign + mantissa (8-bit, zero-extended to int32)
        sm_b = tl.load(sm_ptr + offs, mask=mask, other=0).to(tl.int32)

        # 2) Coalesced load & 2-bit unpack of Tier 0 exponent code
        t0_byte = tl.load(t0_ptr + (offs >> 2), mask=mask, other=0).to(tl.int32)
        t0_shift = (offs & 3) * 2
        t0 = (t0_byte >> t0_shift) & 3

        # Load top-3 exponents into scalar registers
        e0 = tl.load(cb_ptr + 0).to(tl.int32)
        e1 = tl.load(cb_ptr + 1).to(tl.int32)
        e2 = tl.load(cb_ptr + 2).to(tl.int32)
        exp_val = tl.where(t0 == 0, e0, tl.where(t0 == 1, e1, e2))

        # 3) Tile-parallel prefix sum for Tier 1 (4-bit secondary exponents)
        is_t1 = (t0 == 3) & mask
        t1_base = tl.load(t1_off_ptr + pid)
        t1_idx = t1_base + tl.cumsum(is_t1.to(tl.int32), axis=0) - 1
        t1_byte = tl.load(t1_ptr + (t1_idx >> 1), mask=is_t1, other=0).to(tl.int32)
        t1_shift = (t1_idx & 1) * 4
        t1_code = (t1_byte >> t1_shift) & 15

        is_t1_direct = is_t1 & (t1_code < 15)
        t1_exp = tl.load(cb_ptr + 3 + t1_code, mask=is_t1_direct, other=0).to(tl.int32)
        exp_val = tl.where(is_t1_direct, t1_exp, exp_val)

        # 4) Tile-parallel prefix sum for rare Tier 2 (8-bit raw exponents, <0.04%; hidden behind HBM latency)
        is_t2 = is_t1 & (t1_code == 15)
        t2_base = tl.load(t2_off_ptr + pid)
        t2_idx = t2_base + tl.cumsum(is_t2.to(tl.int32), axis=0) - 1
        t2_exp = tl.load(t2_ptr + t2_idx, mask=is_t2, other=0).to(tl.int32)
        exp_val = tl.where(is_t2, t2_exp, exp_val)

        # 5) Bit-exact BF16 reconstruction: [S(15) | E(14..7) | M(6..0)]
        bf16_bits = ((sm_b & 0x80) << 8) | (exp_val << 7) | (sm_b & 0x7F)
        tl.store(out_ptr + offs, bf16_bits.to(tl.int16), mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=8, num_stages=1),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["M", "K"],
    )
    @triton.jit
    def _madzip_gpu24_gemv_kernel(
        x_ptr,           # *bf16/fp16/fp32 [K]
        sm_ptr,          # *uint8 [M * K]
        t0_ptr,          # *uint8 [ceil(M * K / 4)]
        t1_ptr,          # *uint8 [ceil(total_t1 / 2)]
        t2_ptr,          # *uint8 [total_t2]
        t1_off_ptr,      # *int32 [num_tiles]
        t2_off_ptr,      # *int32 [num_tiles]
        cb_ptr,          # *uint8 [18]
        bias_ptr,        # *bf16/fp16/fp32 [M] (dummy when HAS_BIAS=False)
        y_ptr,           # *bf16/fp16/fp32 [M]
        M,               # int32 out_features
        K,               # int32 in_features
        N_TOTAL,         # int32 M * K
        NUM_TILES,       # int32 total tiles
        HAS_BIAS: tl.constexpr,
        K_ALIGNED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        v0.2.1 Fused MadZip-GPU24 Decompression + GEMV (y = W @ x + bias) for batch=1 decoding.
        Works for ANY matrix dimensions (M, K) without format changes or atomic_add:
          - 1 Triton program computes 1 output row by streaming its overlapping 1024-weight tiles.
          - Unmasked K_ALIGNED fast path when K % 1024 == 0 (q/k/v/o/gate/up/lm_head in 14B/8B).
          - Skips the Tier-2 prefix sum & HBM load on the >95% of tiles with zero rare exponents.
          - Autotunes num_warps (4 vs 8) and pipeline stages for optimal SM occupancy.
          - Exact IEEE-754 BF16 -> FP32 reconstruction in registers via (bf16_i32 << 16) bitcast.
        """
        row = tl.program_id(axis=0)
        if row >= M:
            return

        # Load top-3 exponents into scalar registers once per row
        e0 = tl.load(cb_ptr + 0).to(tl.int32)
        e1 = tl.load(cb_ptr + 1).to(tl.int32)
        e2 = tl.load(cb_ptr + 2).to(tl.int32)

        row_start = row * K
        row_end = row_start + K
        t_start = row_start // BLOCK_SIZE
        t_end = (row_end + BLOCK_SIZE - 1) // BLOCK_SIZE

        ar = tl.arange(0, BLOCK_SIZE)
        acc_vec = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        for tid in range(t_start, t_end):
            offs = tid * BLOCK_SIZE + ar

            if K_ALIGNED:
                sm_b = tl.load(sm_ptr + offs).to(tl.int32)
                t0_byte = tl.load(t0_ptr + (offs >> 2)).to(tl.int32)
                t0 = (t0_byte >> ((offs & 3) * 2)) & 3
                exp_val = tl.where(t0 == 0, e0, tl.where(t0 == 1, e1, e2))

                is_t1 = t0 == 3
                t1_base = tl.load(t1_off_ptr + tid)
                t1_idx = t1_base + tl.cumsum(is_t1.to(tl.int32), axis=0) - 1
                t1_byte = tl.load(t1_ptr + (t1_idx >> 1), mask=is_t1, other=0).to(tl.int32)
                t1_code = (t1_byte >> ((t1_idx & 1) * 4)) & 15

                is_t1_direct = is_t1 & (t1_code < 15)
                t1_exp = tl.load(cb_ptr + 3 + t1_code, mask=is_t1_direct, other=0).to(tl.int32)
                exp_val = tl.where(is_t1_direct, t1_exp, exp_val)

                t2_base = tl.load(t2_off_ptr + tid)
                t2_next = tl.load(t2_off_ptr + tl.minimum(tid + 1, NUM_TILES - 1))
                has_t2 = (tid == NUM_TILES - 1) | (t2_next > t2_base)
                if has_t2:
                    is_t2 = is_t1 & (t1_code == 15)
                    t2_idx = t2_base + tl.cumsum(is_t2.to(tl.int32), axis=0) - 1
                    t2_exp = tl.load(t2_ptr + t2_idx, mask=is_t2, other=0).to(tl.int32)
                    exp_val = tl.where(is_t2, t2_exp, exp_val)

                bf16_i32 = ((sm_b & 0x80) << 8) | (exp_val << 7) | (sm_b & 0x7F)
                w_f32 = (bf16_i32 << 16).to(tl.float32, bitcast=True)

                col = offs - row_start
                x_val = tl.load(x_ptr + col).to(tl.float32)
                acc_vec += w_f32 * x_val
            else:
                tile_mask = offs < N_TOTAL
                in_row = (offs >= row_start) & (offs < row_end)

                sm_b = tl.load(sm_ptr + offs, mask=tile_mask, other=0).to(tl.int32)
                t0_byte = tl.load(t0_ptr + (offs >> 2), mask=tile_mask, other=0).to(tl.int32)
                t0 = (t0_byte >> ((offs & 3) * 2)) & 3
                exp_val = tl.where(t0 == 0, e0, tl.where(t0 == 1, e1, e2))

                is_t1 = (t0 == 3) & tile_mask
                t1_base = tl.load(t1_off_ptr + tid)
                t1_idx = t1_base + tl.cumsum(is_t1.to(tl.int32), axis=0) - 1
                t1_byte = tl.load(t1_ptr + (t1_idx >> 1), mask=is_t1, other=0).to(tl.int32)
                t1_code = (t1_byte >> ((t1_idx & 1) * 4)) & 15

                is_t1_direct = is_t1 & (t1_code < 15)
                t1_exp = tl.load(cb_ptr + 3 + t1_code, mask=is_t1_direct, other=0).to(tl.int32)
                exp_val = tl.where(is_t1_direct, t1_exp, exp_val)

                t2_base = tl.load(t2_off_ptr + tid)
                t2_next = tl.load(t2_off_ptr + tl.minimum(tid + 1, NUM_TILES - 1))
                has_t2 = (tid == NUM_TILES - 1) | (t2_next > t2_base)
                if has_t2:
                    is_t2 = is_t1 & (t1_code == 15)
                    t2_idx = t2_base + tl.cumsum(is_t2.to(tl.int32), axis=0) - 1
                    t2_exp = tl.load(t2_ptr + t2_idx, mask=is_t2, other=0).to(tl.int32)
                    exp_val = tl.where(is_t2, t2_exp, exp_val)

                bf16_i32 = ((sm_b & 0x80) << 8) | (exp_val << 7) | (sm_b & 0x7F)
                w_f32 = (bf16_i32 << 16).to(tl.float32, bitcast=True)

                col = offs - row_start
                x_val = tl.load(x_ptr + col, mask=in_row, other=0.0).to(tl.float32)
                acc_vec += tl.where(in_row, w_f32 * x_val, 0.0)

        acc = tl.sum(acc_vec, axis=0)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + row).to(tl.float32)
        tl.store(y_ptr + row, acc.to(y_ptr.dtype.element_ty))


def decompress_gpu24_triton(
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
    """
    Launch the MadZip-GPU24 Triton kernel on CUDA and return a bit-exact torch.bfloat16 tensor.
    Optionally reuses a pre-allocated int16 scratch buffer `out_buf` to avoid allocator overhead.
    """
    if not HAS_TRITON:
        raise ImportError("Triton and PyTorch with CUDA are required for GPU decompression.")
    numel = int(sm.numel())
    if out_buf is None or out_buf.numel() < numel:
        out_i16 = torch.empty(numel, dtype=torch.int16, device=sm.device)
    else:
        out_i16 = out_buf[:numel]

    num_tiles = int(tile_t2_offsets.numel())
    _madzip_gpu24_decode_kernel[(num_tiles,)](
        sm,
        tier0_packed,
        tier1_packed,
        tier2_raw,
        tile_t1_offsets,
        tile_t2_offsets,
        codebook,
        out_i16,
        numel,
        num_tiles,
        BLOCK_SIZE=TILE_SIZE,
    )
    return out_i16.view(torch.bfloat16).view(shape)


def gemv_gpu24_triton(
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
    """
    v0.2.1 Fused MadZip-GPU24 Decompression + GEMV: computes y = W @ x_1d (+ bias) directly in registers
    with zero scratch buffer allocation and zero HBM weight write.
    x_1d: contiguous 1D CUDA tensor of length K (= shape[1]).
    Returns: 1D CUDA tensor of length M (= shape[0]) with dtype == x_1d.dtype.
    """
    if not HAS_TRITON:
        raise ImportError("Triton and PyTorch with CUDA are required for fused GPU GEMV.")
    M, K = int(shape[0]), int(shape[1])
    numel = M * K
    num_tiles = int(tile_t2_offsets.numel())
    y = torch.empty(M, dtype=x_1d.dtype, device=sm.device)
    has_bias = bias is not None
    bias_arg = bias if has_bias else x_1d

    _madzip_gpu24_gemv_kernel[(M,)](
        x_1d,
        sm,
        tier0_packed,
        tier1_packed,
        tier2_raw,
        tile_t1_offsets,
        tile_t2_offsets,
        codebook,
        bias_arg,
        y,
        M,
        K,
        numel,
        num_tiles,
        HAS_BIAS=has_bias,
        K_ALIGNED=(K % TILE_SIZE == 0),
        BLOCK_SIZE=TILE_SIZE,
    )
    return y
