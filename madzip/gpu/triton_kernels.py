"""
Triton GPU Kernel for MadZip-GPU24 (Lossless On-the-Fly BF16 Decompression in VRAM).

Compatible with NVIDIA T4 (sm_75), L4 (sm_89), A100 (sm_80), H100 (sm_90).
Uses raw uint16 reconstruction + .view(torch.bfloat16) so it runs natively even on
Turing GPUs without hardware BF16 ALU instructions.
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

        # 4) Tile-parallel prefix sum for rare Tier 2 (8-bit raw exponents, <0.04%)
        is_t2 = is_t1 & (t1_code == 15)
        t2_base = tl.load(t2_off_ptr + pid)
        t2_idx = t2_base + tl.cumsum(is_t2.to(tl.int32), axis=0) - 1
        t2_exp = tl.load(t2_ptr + t2_idx, mask=is_t2, other=0).to(tl.int32)
        exp_val = tl.where(is_t2, t2_exp, exp_val)

        # 5) Bit-exact BF16 reconstruction: [S(15) | E(14..7) | M(6..0)]
        bf16_bits = ((sm_b & 0x80) << 8) | (exp_val << 7) | (sm_b & 0x7F)
        tl.store(out_ptr + offs, bf16_bits.to(tl.int16), mask=mask)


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

    num_tiles = (numel + TILE_SIZE - 1) // TILE_SIZE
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
        BLOCK_SIZE=TILE_SIZE,
    )
    return out_i16.view(torch.bfloat16).view(shape)
