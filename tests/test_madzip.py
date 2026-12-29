"""Comprehensive bit-exact unit test suite for MadZip (CPU rANS + .safetensors + GPU24)."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from madzip import (
    compress_bf16,
    decompress_bf16,
    inspect_mzip,
    pack_safetensors,
    unpack_safetensors,
)
from madzip.gpu import decode_gpu24_numpy, encode_gpu24_numpy


def _make_fake_bf16_weights(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vals = rng.normal(0.0, 0.03, size=n).astype(np.float32)
    u32 = vals.view(np.uint32)
    # Round-to-nearest-even FP32 -> BF16
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


class TestMadZipCPU(unittest.TestCase):
    def test_presets_and_threads_roundtrip(self):
        w = _make_fake_bf16_weights(150_000, seed=1)
        raw = w.tobytes()
        for preset in ("ultra", "fast", "max"):
            for th in (1, 4):
                comp = compress_bf16(raw, preset=preset, threads=th)
                self.assertLess(len(comp), int(len(raw) * 0.72))
                rest = decompress_bf16(comp, threads=th)
                self.assertEqual(rest, raw)

    def test_edge_cases(self):
        rng = np.random.default_rng(7)
        cases = [
            b"",
            b"\x12",
            b"\x12\x34\x56",
            np.full(5000, 0x3C00, dtype=np.uint16).tobytes(),  # single constant value
            rng.integers(0, 256, size=8193, dtype=np.uint8).tobytes(),  # incompressible + odd length
            _make_fake_bf16_weights(511, seed=2).tobytes(),  # < 1 group
            _make_fake_bf16_weights(513, seed=3).tobytes(),  # > 1 group, non-multiple of 8
        ]
        for raw in cases:
            for preset in ("fast", "max"):
                comp = compress_bf16(raw, preset=preset, threads=2)
                rest = decompress_bf16(comp, threads=2)
                self.assertEqual(rest, raw, f"Mismatch on len={len(raw)}, preset={preset}")

    def test_safetensors_container_roundtrip(self):
        w1 = _make_fake_bf16_weights(128 * 256, seed=10).tobytes()  # 64 KB BF16
        w2 = np.linspace(-1, 1, 1024, dtype=np.float32).tobytes()   # 4 KB F32
        w3 = _make_fake_bf16_weights(500, seed=11).tobytes()        # 1 KB tiny BF16
        pad = b"\x00\x00\x00\x00"

        hdr_obj = {
            "__metadata__": {"format": "pt", "author": "mademiralay"},
            "layer.weight": {"dtype": "BF16", "shape": [128, 256], "data_offsets": [0, len(w1)]},
            "layer.scale": {"dtype": "F32", "shape": [1024], "data_offsets": [len(w1) + len(pad), len(w1) + len(pad) + len(w2)]},
            "layer.norm": {"dtype": "BF16", "shape": [500], "data_offsets": [len(w1) + len(pad) + len(w2), len(w1) + len(pad) + len(w2) + len(w3)]},
        }
        hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
        st_bytes = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + w1 + pad + w2 + w3

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "model.safetensors"
            mzip = Path(td) / "model.safetensors.mzip"
            dst = Path(td) / "restored.safetensors"
            src.write_bytes(st_bytes)

            p_res = pack_safetensors(src, mzip, preset="max", threads=2)
            self.assertLess(p_res["comp_bytes"], p_res["orig_bytes"])
            info = inspect_mzip(mzip)
            self.assertEqual(info["orig_bytes"], len(st_bytes))

            u_res = unpack_safetensors(mzip, dst, threads=2, verify_hash=True)
            self.assertTrue(u_res["sha256_verified"])
            self.assertEqual(dst.read_bytes(), st_bytes)
            self.assertEqual(hashlib.sha256(dst.read_bytes()).hexdigest(), p_res["sha256"])


class TestMadZipGPU24(unittest.TestCase):
    def test_gpu24_edge_sizes_and_rare_exponents(self):
        rng = np.random.default_rng(99)
        for n in (1, 3, 4, 7, 1023, 1024, 1025, 4099, 65536):
            w = _make_fake_bf16_weights(n, seed=n)
            # Inject 30 distinct rare exponents to exercise Tier-2 escapes thoroughly
            if n >= 64:
                for k in range(30):
                    w[k] = np.uint16(((k * 7) & 0xFF) << 7 | (k & 0x7F) | ((k & 1) << 15))
            packed = encode_gpu24_numpy(w)
            rest = decode_gpu24_numpy(packed)
            self.assertTrue(np.array_equal(rest, w), f"GPU24 mismatch at n={n}")

        # Single-exponent edge case
        w_const = np.full((64, 64), 0x3F80, dtype=np.uint16)
        p_const = encode_gpu24_numpy(w_const)
        self.assertTrue(np.array_equal(decode_gpu24_numpy(p_const), w_const))

        # Verify >28% VRAM savings on realistic neural distribution
        w_big = _make_fake_bf16_weights(200_000, seed=42).reshape(400, 500)
        p_big = encode_gpu24_numpy(w_big)
        self.assertTrue(np.array_equal(decode_gpu24_numpy(p_big), w_big))
        self.assertGreater(p_big.savings_pct, 28.0)

    def test_gpu24_cpp_matches_numpy_byte_for_byte(self):
        from madzip.gpu.format import _encode_gpu24_pure_numpy

        for n in (1, 3, 4, 1023, 1024, 1025, 70_000):
            w = _make_fake_bf16_weights(n, seed=n + 7)
            if n >= 64:
                for k in range(30):
                    w[k] = np.uint16(((k * 7) & 0xFF) << 7 | (k & 0x7F) | ((k & 1) << 15))
            c_pack = encode_gpu24_numpy(w)
            p_pack = _encode_gpu24_pure_numpy(w.ravel(), w.shape)
            for field in (
                "codebook",
                "sm",
                "tier0_packed",
                "tier1_packed",
                "tier2_raw",
                "tile_t1_offsets",
                "tile_t2_offsets",
            ):
                self.assertTrue(
                    np.array_equal(getattr(c_pack, field), getattr(p_pack, field)),
                    f"C++ vs NumPy mismatch in {field} at n={n}",
                )

    def test_gpu24_fused_gemv_tile_math_exact(self):
        """Mirror exact _madzip_gpu24_gemv_kernel tile loop on CPU for non-1024-aligned K shapes."""
        from madzip.gpu.format import TILE_SIZE

        rng = np.random.default_rng(2026)
        for M, K in ((7, 17), (9, 576), (5, 1024), (6, 1536), (4, 2500)):
            w_u16 = _make_fake_bf16_weights(M * K, seed=M * 100 + K).reshape(M, K)
            # Inject rare exponents across boundaries to stress Tier-2 skip logic
            if M * K >= 1050:
                for idx in range(30):
                    r = (1010 + idx) // K
                    c = (1010 + idx) % K
                    w_u16[r, c] = np.uint16((((idx * 7) & 0xFF) << 7) | (idx & 0x7F))
            packed = encode_gpu24_numpy(w_u16)
            x_f32 = rng.normal(0.0, 1.0, size=K).astype(np.float32)
            bias_f32 = rng.normal(0.0, 0.1, size=M).astype(np.float32)

            # Reference exact BF16 -> FP32 matvec
            w_f32_ref = (w_u16.astype(np.uint32) << 16).view(np.float32)
            y_ref = w_f32_ref @ x_f32 + bias_f32

            # Mirror _madzip_gpu24_gemv_kernel line-for-line
            cb = packed.codebook.astype(np.int32)
            num_tiles = len(packed.tile_t2_offsets)
            n_total = M * K
            ar = np.arange(TILE_SIZE, dtype=np.int32)
            y_out = np.empty(M, dtype=np.float32)

            for row in range(M):
                row_start = row * K
                row_end = row_start + K
                t_start = row_start // TILE_SIZE
                t_end = (row_end + TILE_SIZE - 1) // TILE_SIZE
                acc_vec = np.zeros(TILE_SIZE, dtype=np.float32)

                for tid in range(t_start, t_end):
                    offs = tid * TILE_SIZE + ar
                    tile_mask = offs < n_total
                    in_row = (offs >= row_start) & (offs < row_end)
                    safe_offs = np.where(tile_mask, offs, 0)

                    sm_b = np.where(tile_mask, packed.sm[safe_offs].astype(np.int32), 0)
                    t0_byte = np.where(tile_mask, packed.tier0_packed[safe_offs >> 2].astype(np.int32), 0)
                    t0 = (t0_byte >> ((offs & 3) * 2)) & 3
                    exp_val = np.where(t0 == 0, cb[0], np.where(t0 == 1, cb[1], cb[2]))

                    is_t1 = (t0 == 3) & tile_mask
                    t1_base = int(packed.tile_t1_offsets[tid])
                    t1_idx = t1_base + np.cumsum(is_t1.astype(np.int32)) - 1
                    safe_t1 = np.where(is_t1, t1_idx, 0)
                    t1_byte = np.where(is_t1, packed.tier1_packed[safe_t1 >> 1].astype(np.int32), 0)
                    t1_code = (t1_byte >> ((safe_t1 & 1) * 4)) & 15

                    is_t1_direct = is_t1 & (t1_code < 15)
                    t1_exp = np.where(is_t1_direct, cb[3 + np.where(is_t1_direct, t1_code, 0)], 0)
                    exp_val = np.where(is_t1_direct, t1_exp, exp_val)

                    t2_base = int(packed.tile_t2_offsets[tid])
                    t2_next = int(packed.tile_t2_offsets[min(tid + 1, num_tiles - 1)])
                    if (tid == num_tiles - 1) or (t2_next > t2_base):
                        is_t2 = is_t1 & (t1_code == 15)
                        t2_idx = t2_base + np.cumsum(is_t2.astype(np.int32)) - 1
                        safe_t2 = np.where(is_t2, t2_idx, 0)
                        t2_exp = np.where(is_t2, packed.tier2_raw[safe_t2].astype(np.int32), 0)
                        exp_val = np.where(is_t2, t2_exp, exp_val)

                    bf16_u32 = (((sm_b & 0x80) << 8) | (exp_val << 7) | (sm_b & 0x7F)).astype(np.uint32)
                    w_f32 = (bf16_u32 << 16).view(np.float32)

                    col = np.where(in_row, offs - row_start, 0)
                    x_val = np.where(in_row, x_f32[col], 0.0)
                    acc_vec += np.where(in_row, w_f32 * x_val, 0.0)

                y_out[row] = float(np.sum(acc_vec)) + bias_f32[row]

            np.testing.assert_allclose(y_out, y_ref, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
