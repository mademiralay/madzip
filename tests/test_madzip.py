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


class TestMadZipGPU224(unittest.TestCase):
    def test_gpu224_edge_shapes_and_rare_exponents(self):
        from madzip.gpu import decode_gpu224_numpy, encode_gpu224_numpy

        shapes = [
            (1, 1),
            (1, 3),
            (1, 15),
            (1, 16),
            (1, 17),
            (7, 17),
            (3, 511),
            (3, 512),
            (3, 513),
            (4, 1023),
            (4, 1024),
            (4, 1025),
            (5, 1536),
            (9, 576),
            (6, 2500),
            (128, 512),
        ]
        for rows, cols in shapes:
            w = _make_fake_bf16_weights(rows * cols, seed=rows * 97 + cols).reshape(rows, cols)
            # Inject 35 distinct exponents to force Tier-1, Tier-2, AND Tier-3 escapes
            flat = w.ravel()
            for k in range(min(35, flat.size)):
                flat[k] = np.uint16((((k * 7) & 0xFF) << 7) | (k & 0x7F) | ((k & 1) << 15))
            packed = encode_gpu224_numpy(w)
            rest = decode_gpu224_numpy(packed)
            self.assertTrue(np.array_equal(rest, w), f"GPU224 mismatch at shape={(rows, cols)}")

        # Single-exponent constant matrix (zero escapes anywhere)
        w_const = np.full((64, 64), 0x3F80, dtype=np.uint16)
        p_const = encode_gpu224_numpy(w_const)
        self.assertEqual(int(p_const.tile_t1_offsets[-1]), 0)
        self.assertTrue(np.array_equal(decode_gpu224_numpy(p_const), w_const))

        # Verify >31.5% VRAM savings on realistic neural weight matrix (beats GPU24 ~30.5%)
        w_big = _make_fake_bf16_weights(256 * 1024, seed=42).reshape(256, 1024)
        p_big = encode_gpu224_numpy(w_big)
        self.assertTrue(np.array_equal(decode_gpu224_numpy(p_big), w_big))
        self.assertGreater(p_big.savings_pct, 31.5)

    def test_gpu224_cpp_matches_numpy_byte_for_byte(self):
        from madzip.gpu.format224 import _encode_gpu224_pure_numpy, encode_gpu224_numpy

        for rows, cols in ((1, 1), (1, 17), (7, 17), (5, 1024), (6, 1536), (128, 768)):
            w = _make_fake_bf16_weights(rows * cols, seed=rows * 31 + cols).reshape(rows, cols)
            flat = w.ravel()
            for k in range(min(35, flat.size)):
                flat[k] = np.uint16((((k * 7) & 0xFF) << 7) | (k & 0x7F) | ((k & 1) << 15))
            c_pack = encode_gpu224_numpy(w)
            p_pack = _encode_gpu224_pure_numpy(w, w.shape)
            for field in (
                "codebook",
                "sm",
                "tier0_packed",
                "tier1_packed",
                "tier2_packed",
                "tier3_raw",
                "tile_t1_offsets",
                "tile_t2_offsets",
                "tile_t3_offsets",
            ):
                self.assertTrue(
                    np.array_equal(getattr(c_pack, field), getattr(p_pack, field)),
                    f"GPU224 C++ vs NumPy mismatch in {field} at {(rows, cols)}",
                )

    def test_gpu224_cuda_warp_swar_funnelshift_mirror_exact(self):
        """
        Mirror the EXACT CUDA C++ madzip_gpu224_gemv_kernel bit arithmetic on CPU:
          - 16-weight uint4 sm / uint32 t0 lane chunks
          - SWAR (t0 & (t0 >> 1)) & 0x55555555 popcount + warp prefix sum
          - 32-bit aligned __funnelshift_r(w0, w1, bit_off) for Tier-1 extraction
          - SWAR popcount + warp prefix sum for Tier-2 and rare Tier-3 escapes
          - Direct BF16 -> FP32 bit assembly + dual accumulator FMA
        """
        from madzip.gpu import encode_gpu224_numpy

        rng = np.random.default_rng(2026)
        for M, K in ((7, 17), (9, 576), (5, 1024), (6, 1536), (4, 2500), (5, 3584)):
            w_u16 = _make_fake_bf16_weights(M * K, seed=M * 101 + K).reshape(M, K)
            # Inject rare Tier-3 exponents in both sub=0 and sub=1 tiles + tail tiles
            for idx in range(min(35, K)):
                w_u16[0, idx] = np.uint16((((idx * 7) & 0xFF) << 7) | (idx & 0x7F))
            if K > 1030:
                for idx in range(30):
                    w_u16[M - 1, 1010 + idx] = np.uint16((((idx * 9) & 0xFF) << 7) | (idx & 0x7F))

            packed = encode_gpu224_numpy(w_u16)
            x_f32 = rng.normal(0.0, 1.0, size=K).astype(np.float32)
            bias_f32 = rng.normal(0.0, 0.1, size=M).astype(np.float32)

            w_f32_ref = (w_u16.astype(np.uint32) << 16).view(np.float32)
            y_ref = w_f32_ref @ x_f32 + bias_f32

            cb23 = [int(c) << 23 for c in packed.codebook]
            t1_u32 = np.frombuffer(packed.tier1_packed.tobytes(), dtype="<u4")
            sm_u32 = np.frombuffer(packed.sm.tobytes(), dtype="<u4")
            t0_u32 = np.frombuffer(packed.tier0_packed.tobytes(), dtype="<u4")
            t2_bytes = packed.tier2_packed
            t3_bytes = packed.tier3_raw

            y_out = np.empty(M, dtype=np.float32)
            for row in range(M):
                acc0, acc1 = np.float32(0.0), np.float32(0.0)
                sm_row_u32 = row * (packed.cols_pad >> 2)
                t0_row_u32 = row * (packed.cols_pad >> 4)

                for t in range(packed.tiles_per_row):
                    tile_k0 = t * 1024
                    tid = row * packed.tiles_per_row + t
                    tile_pad_len = min(1024, packed.cols_pad - tile_k0)
                    tile_real_len = max(0, min(1024, K - tile_k0))

                    sub_t1_base = int(packed.tile_t1_offsets[tid])
                    has_t1 = int(packed.tile_t1_offsets[tid + 1]) > sub_t1_base
                    sub_t2_base = int(packed.tile_t2_offsets[tid])
                    has_t2 = int(packed.tile_t2_offsets[tid + 1]) > sub_t2_base
                    sub_t3_base = int(packed.tile_t3_offsets[tid])
                    has_t3 = int(packed.tile_t3_offsets[tid + 1]) > sub_t3_base

                    for sub in range(2):
                        sub_k = sub * 512
                        if sub_k >= tile_pad_len:
                            break
                        # Emulate all 32 lanes in warp simultaneously
                        lane_t0 = [0] * 32
                        lane_t1_cnt = [0] * 32
                        lane_active = [False] * 32
                        for lane in range(32):
                            local_k = sub_k + (lane << 4)
                            if local_k < tile_pad_len:
                                lane_active[lane] = True
                                t0w = int(t0_u32[t0_row_u32 + ((tile_k0 + local_k) >> 4)])
                                lane_t0[lane] = t0w
                                t1_mask = (t0w & (t0w >> 1)) & 0x55555555
                                lane_t1_cnt[lane] = t1_mask.bit_count()

                        lane_t1_stream = [0] * 32
                        if has_t1:
                            running = 0
                            for lane in range(32):
                                pos = sub_t1_base + running
                                cnt = lane_t1_cnt[lane]
                                running += cnt
                                if cnt > 0:
                                    idx_w = pos >> 4
                                    bit_off = (pos & 15) << 1
                                    w0 = int(t1_u32[idx_w])
                                    w1 = int(t1_u32[idx_w + 1])
                                    combined = ((w1 << 32) | w0) >> bit_off
                                    mask = 0xFFFFFFFF >> (32 - (cnt << 1))
                                    lane_t1_stream[lane] = combined & mask
                            sub_t1_base += running

                        lane_p2 = [0] * 32
                        lane_p3 = [0] * 32
                        if has_t2:
                            lane_t2_cnt = [
                                ((lane_t1_stream[l] & (lane_t1_stream[l] >> 1)) & 0x55555555).bit_count()
                                for l in range(32)
                            ]
                            running2 = 0
                            for lane in range(32):
                                lane_p2[lane] = sub_t2_base + running2
                                running2 += lane_t2_cnt[lane]
                            sub_t2_base += running2

                            if has_t3:
                                running3 = 0
                                for lane in range(32):
                                    c3 = 0
                                    for q in range(lane_t2_cnt[lane]):
                                        idx2 = lane_p2[lane] + q
                                        c2 = (int(t2_bytes[idx2 >> 1]) >> ((idx2 & 1) << 2)) & 15
                                        if c2 == 15:
                                            c3 += 1
                                    lane_p3[lane] = sub_t3_base + running3
                                    running3 += c3
                                sub_t3_base += running3

                        for lane in range(32):
                            if not lane_active[lane]:
                                continue
                            local_k = sub_k + (lane << 4)
                            t0w = lane_t0[lane]
                            t1s = lane_t1_stream[lane]
                            p2 = lane_p2[lane]
                            p3 = lane_p3[lane]
                            sm_base = sm_row_u32 + ((tile_k0 + local_k) >> 2)
                            for widx in range(4):
                                sw = int(sm_u32[sm_base + widx])
                                for b in range(4):
                                    j = (widx << 2) + b
                                    if local_k + j >= tile_real_len:
                                        continue
                                    sm_b = (sw >> (b << 3)) & 0xFF
                                    c0 = (t0w >> (j << 1)) & 3
                                    if c0 < 3:
                                        exp23 = cb23[c0]
                                    else:
                                        c1 = t1s & 3
                                        t1s >>= 2
                                        if c1 < 3:
                                            exp23 = cb23[3 + c1]
                                        else:
                                            c2 = (int(t2_bytes[p2 >> 1]) >> ((p2 & 1) << 2)) & 15
                                            p2 += 1
                                            if has_t3 and c2 == 15:
                                                exp23 = int(t3_bytes[p3]) << 23
                                                p3 += 1
                                            else:
                                                exp23 = cb23[6 + c2]
                                    f32_bits = np.uint32(((sm_b & 0x80) << 24) | exp23 | ((sm_b & 0x7F) << 16))
                                    wf = f32_bits.view(np.float32)
                                    xv = x_f32[tile_k0 + local_k + j]
                                    if b & 1:
                                        acc1 = np.float32(acc1 + wf * xv)
                                    else:
                                        acc0 = np.float32(acc0 + wf * xv)

                y_out[row] = np.float32(acc0 + acc1 + bias_f32[row])

            np.testing.assert_allclose(y_out, y_ref, rtol=1e-5, atol=1e-5)


class TestMadZipGPU12(unittest.TestCase):
    def test_gpu12_edge_shapes_and_cpp_parity(self):
        from madzip.gpu.format12 import (
            _encode_gpu12_pure_numpy,
            decode_gpu12_numpy,
            encode_gpu12_numpy,
        )

        for rows, cols in ((1, 1), (1, 15), (1, 16), (1, 17), (7, 17), (5, 1023), (5, 1024), (5, 1025), (6, 1536), (128, 768)):
            w = _make_fake_bf16_weights(rows * cols, seed=rows * 43 + cols).reshape(rows, cols)
            flat = w.ravel()
            for k in range(min(30, flat.size)):
                flat[k] = np.uint16((((k * 7) & 0xFF) << 7) | (k & 0x7F) | ((k & 1) << 15))
            c_pack = encode_gpu12_numpy(w)
            p_pack = _encode_gpu12_pure_numpy(w, w.shape)
            for field in ("codebook", "sm", "nibbles", "esc_raw", "tile_esc_offsets"):
                self.assertTrue(
                    np.array_equal(getattr(c_pack, field), getattr(p_pack, field)),
                    f"GPU12 C++ vs NumPy mismatch in {field} at {(rows, cols)}",
                )
            self.assertTrue(np.array_equal(decode_gpu12_numpy(c_pack), w), f"GPU12 decode mismatch at {(rows, cols)}")

        w_big = _make_fake_bf16_weights(256 * 1024, seed=42).reshape(256, 1024)
        p_big = encode_gpu12_numpy(w_big)
        self.assertTrue(np.array_equal(decode_gpu12_numpy(p_big), w_big))
        self.assertGreater(p_big.savings_pct, 24.5)


class TestMadZipV04Ops(unittest.TestCase):
    def test_custom_op_registration_and_fake_tensor_shapes(self):
        try:
            import torch
            from torch._subclasses.fake_tensor import FakeTensorMode
        except ImportError:
            self.skipTest("PyTorch not installed")

        from madzip.gpu.ops import HAS_CUSTOM_OP, register_madzip_ops

        if not HAS_CUSTOM_OP:
            self.skipTest("torch.library.custom_op requires PyTorch >= 2.4")

        self.assertTrue(register_madzip_ops())
        expected_ops = (
            "gemv_gpu12",
            "gemv_gpu24",
            "gemv_gpu224",
            "decompress_gpu12",
            "decompress_gpu24",
            "decompress_gpu224",
        )
        for op_name in expected_ops:
            self.assertTrue(hasattr(torch.ops.madzip, op_name), f"Missing torch.ops.madzip.{op_name}")

        with FakeTensorMode():
            M, K = 128, 1024
            x = torch.empty((K,), dtype=torch.bfloat16)
            bias = torch.empty((M,), dtype=torch.bfloat16)
            sm = torch.empty((M * K,), dtype=torch.uint8)
            nib = torch.empty((M * K // 2,), dtype=torch.uint8)
            t0 = torch.empty((M * K // 4,), dtype=torch.uint8)
            t1 = torch.empty((64,), dtype=torch.uint8)
            t2 = torch.empty((32,), dtype=torch.uint8)
            t3 = torch.empty((16,), dtype=torch.uint8)
            off = torch.empty((M + 1,), dtype=torch.int32)
            cb15 = torch.empty((15,), dtype=torch.uint8)
            cb18 = torch.empty((18,), dtype=torch.uint8)
            cb21 = torch.empty((21,), dtype=torch.uint8)

            y12 = torch.ops.madzip.gemv_gpu12(x, sm, nib, t3, off, cb15, bias, M, K, K, 1)
            y12_nb = torch.ops.madzip.gemv_gpu12(x, sm, nib, t3, off, cb15, None, M, K, K, 1)
            y24 = torch.ops.madzip.gemv_gpu24(x, sm, t0, t1, t2, off[:M], off[:M], cb18, bias, M, K)
            y224 = torch.ops.madzip.gemv_gpu224(x, sm, t0, t1, t2, t3, off, off, off, cb21, None, M, K, K, 1)
            for y in (y12, y12_nb, y24, y224):
                self.assertEqual(tuple(y.shape), (M,))
                self.assertEqual(y.dtype, torch.bfloat16)

            d12 = torch.ops.madzip.decompress_gpu12(sm, nib, t3, off, cb15, M, K, K, 1)
            d24 = torch.ops.madzip.decompress_gpu24(sm, t0, t1, t2, off[:M], off[:M], cb18, M, K)
            d224 = torch.ops.madzip.decompress_gpu224(sm, t0, t1, t2, t3, off, off, off, cb21, M, K, K, 1)
            for d in (d12, d24, d224):
                self.assertEqual(tuple(d.shape), (M, K))
                self.assertEqual(d.dtype, torch.bfloat16)

    def test_gpu24_cuda_decompress_warp_mirror_exact(self):
        """Mirror exact madzip_gpu24_decompress_kernel SWAR + warp scan logic on CPU."""
        from madzip.gpu.format import _encode_gpu24_pure_numpy

        for rows, cols in ((1, 1024), (5, 1024), (3, 2048)):
            w_u16 = _make_fake_bf16_weights(rows * cols, seed=rows * 73 + cols).reshape(rows, cols)
            # Inject rare Tier-2 exponents in first and last tile
            for k in range(30):
                w_u16[0, k] = np.uint16((((k * 7) & 0xFF) << 7) | (k & 0x7F) | ((k & 1) << 15))
                w_u16[rows - 1, cols - 1 - k] = np.uint16((((k * 11) & 0xFF) << 7) | (k & 0x7F))

            packed = _encode_gpu24_pure_numpy(w_u16.ravel(), w_u16.shape)
            num_tiles = (rows * cols) >> 10
            sm_u32 = np.frombuffer(packed.sm.tobytes(), dtype="<u4")
            t0_u32 = np.frombuffer(packed.tier0_packed.tobytes(), dtype="<u4")
            cb7 = [int(c) << 7 for c in packed.codebook]
            out = np.empty(rows * cols, dtype=np.uint16)

            for tid in range(num_tiles):
                tile_base = tid << 10
                sub_t1_base = int(packed.tile_t1_offsets[tid])
                has_t1 = (tid + 1 == num_tiles) or (int(packed.tile_t1_offsets[tid + 1]) > sub_t1_base)
                sub_t2_base = int(packed.tile_t2_offsets[tid])
                has_t2 = (tid + 1 == num_tiles) or (int(packed.tile_t2_offsets[tid + 1]) > sub_t2_base)

                for sub in range(2):
                    lane_t0 = [int(t0_u32[(tile_base + (sub << 9) + (l << 4)) >> 4]) for l in range(32)]
                    lane_p1 = [0] * 32
                    lane_p2 = [0] * 32
                    if has_t1:
                        lane_t1_cnt = [((lane_t0[l] & (lane_t0[l] >> 1)) & 0x55555555).bit_count() for l in range(32)]
                        run1 = 0
                        for l in range(32):
                            lane_p1[l] = sub_t1_base + run1
                            run1 += lane_t1_cnt[l]
                        sub_t1_base += run1
                        if has_t2:
                            run2 = 0
                            for l in range(32):
                                c2 = 0
                                for q in range(lane_t1_cnt[l]):
                                    idx1 = lane_p1[l] + q
                                    c1 = (int(packed.tier1_packed[idx1 >> 1]) >> ((idx1 & 1) << 2)) & 15
                                    if c1 == 15:
                                        c2 += 1
                                lane_p2[l] = sub_t2_base + run2
                                run2 += c2
                            sub_t2_base += run2

                    for l in range(32):
                        local_k = (sub << 9) + (l << 4)
                        t0w = lane_t0[l]
                        p1 = lane_p1[l]
                        p2 = lane_p2[l]
                        sm_base = (tile_base + local_k) >> 2
                        for widx in range(4):
                            sw = int(sm_u32[sm_base + widx])
                            for b in range(4):
                                j = (widx << 2) + b
                                sm_b = (sw >> (b << 3)) & 0xFF
                                c0 = (t0w >> (j << 1)) & 3
                                if c0 < 3:
                                    exp7 = cb7[c0]
                                else:
                                    c1 = (int(packed.tier1_packed[p1 >> 1]) >> ((p1 & 1) << 2)) & 15
                                    p1 += 1
                                    if has_t2 and c1 == 15:
                                        exp7 = int(packed.tier2_raw[p2]) << 7
                                        p2 += 1
                                    else:
                                        exp7 = cb7[3 + c1]
                                out[tile_base + local_k + j] = np.uint16(((sm_b & 0x80) << 8) | exp7 | (sm_b & 0x7F))

            self.assertTrue(np.array_equal(out.reshape(rows, cols), w_u16), f"GPU24 CUDA decompress mirror failed {(rows, cols)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
