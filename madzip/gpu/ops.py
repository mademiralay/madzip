"""
PyTorch 2.4+ `@torch.library.custom_op` & Meta/FakeTensor registrations for MadZip v0.4.

Enables 0-graph-break `torch.compile(..., mode="reduce-overhead")` and CUDA Graph capture
for all native CUDA C++ MadZip kernels (`GPU12`, `GPU24`, `GPU224`), eliminating per-layer
eager Python dispatch overhead during autoregressive decoding.

Note: Deliberately omits `from __future__ import annotations` so PyTorch's `custom_op`
schema parser sees concrete `torch.Tensor` and `Optional[torch.Tensor]` runtime types.
"""

from typing import Optional

try:
    import torch

    HAS_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_CUSTOM_OP = False


_REGISTERED = False


def register_madzip_ops() -> bool:
    """Idempotently register `torch.ops.madzip.*` custom ops and fake kernels."""
    global _REGISTERED
    if _REGISTERED:
        return True
    if not HAS_CUSTOM_OP:
        return False

    from . import cuda_ext

    def _require_ext():
        ext = cuda_ext._CUDA_EXT
        if ext is None:
            ext = cuda_ext._get_cuda_ext()
        if ext is None:
            raise RuntimeError(f"MadZip CUDA extension unavailable: {cuda_ext._CUDA_EXT_ERROR}")
        return ext

    @torch.library.custom_op("madzip::gemv_gpu12", mutates_args=())
    def _gemv_gpu12_op(
        x_1d: torch.Tensor,
        sm: torch.Tensor,
        nibbles: torch.Tensor,
        esc_raw: torch.Tensor,
        tile_esc_offsets: torch.Tensor,
        codebook: torch.Tensor,
        bias: Optional[torch.Tensor],
        rows: int,
        cols: int,
        cols_pad: int,
        tiles_per_row: int,
    ) -> torch.Tensor:
        ext = _require_ext()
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

    @_gemv_gpu12_op.register_fake
    def _gemv_gpu12_fake(
        x_1d: torch.Tensor,
        sm: torch.Tensor,
        nibbles: torch.Tensor,
        esc_raw: torch.Tensor,
        tile_esc_offsets: torch.Tensor,
        codebook: torch.Tensor,
        bias: Optional[torch.Tensor],
        rows: int,
        cols: int,
        cols_pad: int,
        tiles_per_row: int,
    ) -> torch.Tensor:
        return x_1d.new_empty((rows,))

    @torch.library.custom_op("madzip::gemv_gpu24", mutates_args=())
    def _gemv_gpu24_op(
        x_1d: torch.Tensor,
        sm: torch.Tensor,
        tier0_packed: torch.Tensor,
        tier1_packed: torch.Tensor,
        tier2_raw: torch.Tensor,
        tile_t1_offsets: torch.Tensor,
        tile_t2_offsets: torch.Tensor,
        codebook: torch.Tensor,
        bias: Optional[torch.Tensor],
        rows: int,
        cols: int,
    ) -> torch.Tensor:
        ext = _require_ext()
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
            int(rows),
            int(cols),
        )

    @_gemv_gpu24_op.register_fake
    def _gemv_gpu24_fake(
        x_1d: torch.Tensor,
        sm: torch.Tensor,
        tier0_packed: torch.Tensor,
        tier1_packed: torch.Tensor,
        tier2_raw: torch.Tensor,
        tile_t1_offsets: torch.Tensor,
        tile_t2_offsets: torch.Tensor,
        codebook: torch.Tensor,
        bias: Optional[torch.Tensor],
        rows: int,
        cols: int,
    ) -> torch.Tensor:
        return x_1d.new_empty((rows,))

    @torch.library.custom_op("madzip::gemv_gpu224", mutates_args=())
    def _gemv_gpu224_op(
        x_1d: torch.Tensor,
        sm: torch.Tensor,
        tier0_packed: torch.Tensor,
        tier1_packed: torch.Tensor,
        tier2_packed: torch.Tensor,
        tier3_raw: torch.Tensor,
        tile_t1_offsets: torch.Tensor,
        tile_t2_offsets: torch.Tensor,
        tile_t3_offsets: torch.Tensor,
        codebook: torch.Tensor,
        bias: Optional[torch.Tensor],
        rows: int,
        cols: int,
        cols_pad: int,
        tiles_per_row: int,
    ) -> torch.Tensor:
        ext = _require_ext()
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

    @_gemv_gpu224_op.register_fake
    def _gemv_gpu224_fake(
        x_1d: torch.Tensor,
        sm: torch.Tensor,
        tier0_packed: torch.Tensor,
        tier1_packed: torch.Tensor,
        tier2_packed: torch.Tensor,
        tier3_raw: torch.Tensor,
        tile_t1_offsets: torch.Tensor,
        tile_t2_offsets: torch.Tensor,
        tile_t3_offsets: torch.Tensor,
        codebook: torch.Tensor,
        bias: Optional[torch.Tensor],
        rows: int,
        cols: int,
        cols_pad: int,
        tiles_per_row: int,
    ) -> torch.Tensor:
        return x_1d.new_empty((rows,))

    @torch.library.custom_op("madzip::decompress_gpu12", mutates_args=())
    def _decompress_gpu12_op(
        sm: torch.Tensor,
        nibbles: torch.Tensor,
        esc_raw: torch.Tensor,
        tile_esc_offsets: torch.Tensor,
        codebook: torch.Tensor,
        rows: int,
        cols: int,
        cols_pad: int,
        tiles_per_row: int,
    ) -> torch.Tensor:
        ext = _require_ext()
        out_i16 = torch.empty(rows * cols, dtype=torch.int16, device=sm.device)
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
        return out_i16.view(torch.bfloat16).view(rows, cols)

    @_decompress_gpu12_op.register_fake
    def _decompress_gpu12_fake(
        sm: torch.Tensor,
        nibbles: torch.Tensor,
        esc_raw: torch.Tensor,
        tile_esc_offsets: torch.Tensor,
        codebook: torch.Tensor,
        rows: int,
        cols: int,
        cols_pad: int,
        tiles_per_row: int,
    ) -> torch.Tensor:
        return sm.new_empty((rows, cols), dtype=torch.bfloat16)

    @torch.library.custom_op("madzip::decompress_gpu24", mutates_args=())
    def _decompress_gpu24_op(
        sm: torch.Tensor,
        tier0_packed: torch.Tensor,
        tier1_packed: torch.Tensor,
        tier2_raw: torch.Tensor,
        tile_t1_offsets: torch.Tensor,
        tile_t2_offsets: torch.Tensor,
        codebook: torch.Tensor,
        rows: int,
        cols: int,
    ) -> torch.Tensor:
        ext = _require_ext()
        numel = int(rows) * int(cols)
        out_i16 = torch.empty(numel, dtype=torch.int16, device=sm.device)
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
        return out_i16.view(torch.bfloat16).view(rows, cols)

    @_decompress_gpu24_op.register_fake
    def _decompress_gpu24_fake(
        sm: torch.Tensor,
        tier0_packed: torch.Tensor,
        tier1_packed: torch.Tensor,
        tier2_raw: torch.Tensor,
        tile_t1_offsets: torch.Tensor,
        tile_t2_offsets: torch.Tensor,
        codebook: torch.Tensor,
        rows: int,
        cols: int,
    ) -> torch.Tensor:
        return sm.new_empty((rows, cols), dtype=torch.bfloat16)

    @torch.library.custom_op("madzip::decompress_gpu224", mutates_args=())
    def _decompress_gpu224_op(
        sm: torch.Tensor,
        tier0_packed: torch.Tensor,
        tier1_packed: torch.Tensor,
        tier2_packed: torch.Tensor,
        tier3_raw: torch.Tensor,
        tile_t1_offsets: torch.Tensor,
        tile_t2_offsets: torch.Tensor,
        tile_t3_offsets: torch.Tensor,
        codebook: torch.Tensor,
        rows: int,
        cols: int,
        cols_pad: int,
        tiles_per_row: int,
    ) -> torch.Tensor:
        ext = _require_ext()
        out_i16 = torch.empty(rows * cols, dtype=torch.int16, device=sm.device)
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
        return out_i16.view(torch.bfloat16).view(rows, cols)

    @_decompress_gpu224_op.register_fake
    def _decompress_gpu224_fake(
        sm: torch.Tensor,
        tier0_packed: torch.Tensor,
        tier1_packed: torch.Tensor,
        tier2_packed: torch.Tensor,
        tier3_raw: torch.Tensor,
        tile_t1_offsets: torch.Tensor,
        tile_t2_offsets: torch.Tensor,
        tile_t3_offsets: torch.Tensor,
        codebook: torch.Tensor,
        rows: int,
        cols: int,
        cols_pad: int,
        tiles_per_row: int,
    ) -> torch.Tensor:
        return sm.new_empty((rows, cols), dtype=torch.bfloat16)

    _REGISTERED = True
    return True
