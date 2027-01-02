// madzip_cuda.cu — MadZip v0.4 Native CUDA C++ Warp-__popc Kernels
//
// Zero-quantization, bit-exact lossless BF16 VRAM decompression & fused GEMV kernels:
//   1. madzip_gpu224_decompress_kernel : bit-exact GPU224 (2+2+4+8) -> BF16 tensor
//   2. madzip_gpu224_gemv_kernel       : fused GPU224 warp-__popc + uint4 + shared-x GEMV (any M, K)
//   3. madzip_gpu24_decompress_kernel  : bit-exact GPU24  (2+4+8) -> BF16 tensor (numel % 1024 == 0)
//   4. madzip_gpu24_gemv_kernel        : fused GPU24  warp-__popc + uint4 + shared-x GEMV (K % 1024 == 0)
//   5. madzip_gpu12_decompress_kernel  : bit-exact GPU12  (12-bit Nibble speed mode) -> BF16 tensor
//   6. madzip_gpu12_gemv_kernel        : branchless GPU12 speed GEMV (zero prefix sum on >85% tiles)
//
// Design principles (beats Triton v0.2 tl.cumsum bottleneck):
//   - Zero shared-memory Blelloch scan: SWAR (t0 & (t0 >> 1)) & 0x55555555u + hardware __popc()
//     + 5-step warp __shfl_up_sync() prefix sum (~10 cycles, zero __syncthreads() in decode).
//   - 100% coalesced 128-bit uint4 loads for sm (512 B/warp) and 32-bit uint32 loads for t0 (128 B/warp).
//   - Hardware __funnelshift_r() extracts up to 16 variable-offset 2-bit Tier-1 codes in 1 instruction.
//   - 4 warps/block share conflict-free padded x_s[64][17] (4x input vector reuse, 0 bank conflicts).
//   - Dual FP32 FMA accumulators hide pipeline latency; top-6 exponents live in scalar registers.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

__device__ __forceinline__ int warp_inclusive_scan(int val, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += n;
    }
    return val;
}

__device__ __forceinline__ float warp_sum_reduce(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

// ============================================================================
// 1. MadZip-GPU224 Bit-Exact Decompression Kernel (4 warps/block, 1 warp/tile)
// ============================================================================
__global__ __launch_bounds__(128, 6)
void madzip_gpu224_decompress_kernel(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ tier0,
    const uint8_t* __restrict__ tier1,
    const uint8_t* __restrict__ tier2,
    const uint8_t* __restrict__ tier3,
    const int32_t* __restrict__ tile_t1_offsets,
    const int32_t* __restrict__ tile_t2_offsets,
    const int32_t* __restrict__ tile_t3_offsets,
    const uint8_t* __restrict__ codebook,
    uint16_t* __restrict__ out_u16,
    int rows,
    int cols,
    int cols_pad,
    int tiles_per_row
) {
    __shared__ uint32_t s_cb7[21];
    const int tid_blk = threadIdx.x;
    if (tid_blk < 21) {
        s_cb7[tid_blk] = static_cast<uint32_t>(codebook[tid_blk]) << 7;
    }
    __syncthreads();

    const int warp_id = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int num_tiles = rows * tiles_per_row;
    const int tid = blockIdx.x * 4 + warp_id;
    if (tid >= num_tiles) return;

    const uint32_t e0 = s_cb7[0];
    const uint32_t e1 = s_cb7[1];
    const uint32_t e2 = s_cb7[2];
    const uint32_t e3 = s_cb7[3];
    const uint32_t e4 = s_cb7[4];
    const uint32_t e5 = s_cb7[5];

    const int row = tid / tiles_per_row;
    const int t = tid - row * tiles_per_row;
    const int tile_k0 = t * 1024;
    const int tile_pad_len = min(1024, cols_pad - tile_k0);
    const int tile_real_len = max(0, min(1024, cols - tile_k0));

    const uint8_t* sm_tile = sm + static_cast<int64_t>(row) * cols_pad + tile_k0;
    const uint8_t* t0_tile = tier0 + static_cast<int64_t>(row) * (cols_pad >> 2) + (tile_k0 >> 2);
    uint16_t* out_tile = out_u16 + static_cast<int64_t>(row) * cols + tile_k0;
    const uint32_t* t1_u32 = reinterpret_cast<const uint32_t*>(tier1);

    int sub_t1_base = tile_t1_offsets[tid];
    const bool has_t1 = (tile_t1_offsets[tid + 1] > sub_t1_base);
    int sub_t2_base = tile_t2_offsets[tid];
    const bool has_t2 = (tile_t2_offsets[tid + 1] > sub_t2_base);
    int sub_t3_base = tile_t3_offsets[tid];
    const bool has_t3 = (tile_t3_offsets[tid + 1] > sub_t3_base);

    #pragma unroll 2
    for (int sub = 0; sub < 2; ++sub) {
        const int sub_k = sub * 512;
        if (sub_k >= tile_pad_len) break;
        const int local_k = sub_k + (lane << 4);
        const bool active = (local_k < tile_pad_len);

        uint4 sm4 = {0u, 0u, 0u, 0u};
        uint32_t t0_word = 0u;
        if (active) {
            sm4 = *reinterpret_cast<const uint4*>(sm_tile + local_k);
            t0_word = *reinterpret_cast<const uint32_t*>(t0_tile + (local_k >> 2));
        }

        uint32_t t1_stream = 0u;
        if (has_t1) {
            const uint32_t t1_mask = (t0_word & (t0_word >> 1)) & 0x55555555u;
            const int lane_t1_cnt = active ? __popc(t1_mask) : 0;
            const int inc1 = warp_inclusive_scan(lane_t1_cnt, lane);
            const int lane_t1_pos = sub_t1_base + (inc1 - lane_t1_cnt);
            sub_t1_base += __shfl_sync(0xFFFFFFFFu, inc1, 31);
            if (lane_t1_cnt > 0) {
                const int idx_w = lane_t1_pos >> 4;
                const int bit_off = (lane_t1_pos & 15) << 1;
                const uint32_t w0 = t1_u32[idx_w];
                const uint32_t w1 = t1_u32[idx_w + 1];
                t1_stream = __funnelshift_r(w0, w1, bit_off) & (0xFFFFFFFFu >> (32 - (lane_t1_cnt << 1)));
            }
        }

        int p2 = 0;
        int p3 = 0;
        if (has_t2) {
            const uint32_t t2_mask = (t1_stream & (t1_stream >> 1)) & 0x55555555u;
            const int lane_t2_cnt = __popc(t2_mask);
            const int inc2 = warp_inclusive_scan(lane_t2_cnt, lane);
            p2 = sub_t2_base + (inc2 - lane_t2_cnt);
            sub_t2_base += __shfl_sync(0xFFFFFFFFu, inc2, 31);

            if (has_t3) {
                int lane_t3_cnt = 0;
                for (int q = 0; q < lane_t2_cnt; ++q) {
                    const int idx2 = p2 + q;
                    const uint32_t c2 = (tier2[idx2 >> 1] >> ((idx2 & 1) << 2)) & 15u;
                    lane_t3_cnt += (c2 == 15u);
                }
                const int inc3 = warp_inclusive_scan(lane_t3_cnt, lane);
                p3 = sub_t3_base + (inc3 - lane_t3_cnt);
                sub_t3_base += __shfl_sync(0xFFFFFFFFu, inc3, 31);
            }
        }

        if (active && local_k < tile_real_len) {
            alignas(16) uint16_t out16[16];
            const uint32_t sm_words[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
            #pragma unroll
            for (int widx = 0; widx < 4; ++widx) {
                const uint32_t sw = sm_words[widx];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int j = (widx << 2) + b;
                    if (local_k + j < tile_real_len) {
                        const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                        const uint32_t c0 = (t0_word >> (j << 1)) & 3u;
                        uint32_t exp7;
                        if (c0 < 3u) {
                            exp7 = (c0 == 0u) ? e0 : ((c0 == 1u) ? e1 : e2);
                        } else {
                            const uint32_t c1 = t1_stream & 3u;
                            t1_stream >>= 2;
                            if (c1 < 3u) {
                                exp7 = (c1 == 0u) ? e3 : ((c1 == 1u) ? e4 : e5);
                            } else {
                                const uint32_t c2 = (tier2[p2 >> 1] >> ((p2 & 1) << 2)) & 15u;
                                ++p2;
                                if (has_t3 && c2 == 15u) {
                                    exp7 = static_cast<uint32_t>(tier3[p3++]) << 7;
                                } else {
                                    exp7 = s_cb7[6 + c2];
                                }
                            }
                        }
                        out16[j] = static_cast<uint16_t>(((sm_b & 0x80u) << 8) | exp7 | (sm_b & 0x7Fu));
                    }
                }
            }

            uint16_t* dst = out_tile + local_k;
            if (local_k + 16 <= tile_real_len && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                uint4* dst4 = reinterpret_cast<uint4*>(dst);
                const uint4* src4 = reinterpret_cast<const uint4*>(out16);
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                const int lim = min(16, tile_real_len - local_k);
                for (int j = 0; j < lim; ++j) {
                    dst[j] = out16[j];
                }
            }
        }
    }
}

// ============================================================================
// 2. MadZip-GPU224 Fused Warp-__popc GEMV Kernel (y = W @ x + bias, ANY M, K)
// ============================================================================
template <typename scalar_t>
__global__ __launch_bounds__(128, 6)
void madzip_gpu224_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ tier0,
    const uint8_t* __restrict__ tier1,
    const uint8_t* __restrict__ tier2,
    const uint8_t* __restrict__ tier3,
    const int32_t* __restrict__ tile_t1_offsets,
    const int32_t* __restrict__ tile_t2_offsets,
    const int32_t* __restrict__ tile_t3_offsets,
    const uint8_t* __restrict__ codebook,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y,
    int M,
    int K,
    int cols_pad,
    int tiles_per_row
) {
    // 64 groups of 16 weights padded to stride 17 => 0 shared-memory bank conflicts across 32 lanes
    __shared__ float x_s[64][17];
    __shared__ uint32_t s_cb23[21];

    const int tid_blk = threadIdx.x;
    const int warp_id = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const bool row_valid = (row < M);

    if (tid_blk < 21) {
        s_cb23[tid_blk] = static_cast<uint32_t>(codebook[tid_blk]) << 23;
    }
    __syncthreads();

    const uint32_t e0 = s_cb23[0];
    const uint32_t e1 = s_cb23[1];
    const uint32_t e2 = s_cb23[2];
    const uint32_t e3 = s_cb23[3];
    const uint32_t e4 = s_cb23[4];
    const uint32_t e5 = s_cb23[5];

    const uint8_t* sm_row = row_valid ? (sm + static_cast<int64_t>(row) * cols_pad) : nullptr;
    const uint8_t* t0_row = row_valid ? (tier0 + static_cast<int64_t>(row) * (cols_pad >> 2)) : nullptr;
    const uint32_t* t1_u32 = reinterpret_cast<const uint32_t*>(tier1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const int tile_k0 = t * 1024;

        // Cooperative load of x tile into conflict-free shared memory (all 128 threads participate)
        #pragma unroll
        for (int i = tid_blk; i < 1024; i += 128) {
            const int k_idx = tile_k0 + i;
            x_s[i >> 4][i & 15] = (k_idx < K) ? to_f32<scalar_t>(x[k_idx]) : 0.0f;
        }
        __syncthreads();

        if (row_valid) {
            const int tid = row * tiles_per_row + t;
            const int tile_pad_len = min(1024, cols_pad - tile_k0);
            const int tile_real_len = max(0, min(1024, K - tile_k0));
            const bool is_full_tile = (tile_real_len == 1024);

            int sub_t1_base = tile_t1_offsets[tid];
            const bool has_t1 = (tile_t1_offsets[tid + 1] > sub_t1_base);
            int sub_t2_base = tile_t2_offsets[tid];
            const bool has_t2 = (tile_t2_offsets[tid + 1] > sub_t2_base);
            int sub_t3_base = tile_t3_offsets[tid];
            const bool has_t3 = (tile_t3_offsets[tid + 1] > sub_t3_base);

            #pragma unroll 2
            for (int sub = 0; sub < 2; ++sub) {
                const int sub_k = sub * 512;
                if (sub_k >= tile_pad_len) break;
                const int local_k = sub_k + (lane << 4);
                const bool active = (local_k < tile_pad_len);

                uint4 sm4 = {0u, 0u, 0u, 0u};
                uint32_t t0_word = 0u;
                if (active) {
                    sm4 = *reinterpret_cast<const uint4*>(sm_row + tile_k0 + local_k);
                    t0_word = *reinterpret_cast<const uint32_t*>(t0_row + ((tile_k0 + local_k) >> 2));
                }

                uint32_t t1_stream = 0u;
                if (has_t1) {
                    const uint32_t t1_mask = (t0_word & (t0_word >> 1)) & 0x55555555u;
                    const int lane_t1_cnt = active ? __popc(t1_mask) : 0;
                    const int inc1 = warp_inclusive_scan(lane_t1_cnt, lane);
                    const int lane_t1_pos = sub_t1_base + (inc1 - lane_t1_cnt);
                    sub_t1_base += __shfl_sync(0xFFFFFFFFu, inc1, 31);
                    if (lane_t1_cnt > 0) {
                        const int idx_w = lane_t1_pos >> 4;
                        const int bit_off = (lane_t1_pos & 15) << 1;
                        const uint32_t w0 = t1_u32[idx_w];
                        const uint32_t w1 = t1_u32[idx_w + 1];
                        t1_stream = __funnelshift_r(w0, w1, bit_off) & (0xFFFFFFFFu >> (32 - (lane_t1_cnt << 1)));
                    }
                }

                int p2 = 0;
                int p3 = 0;
                if (has_t2) {
                    const uint32_t t2_mask = (t1_stream & (t1_stream >> 1)) & 0x55555555u;
                    const int lane_t2_cnt = __popc(t2_mask);
                    const int inc2 = warp_inclusive_scan(lane_t2_cnt, lane);
                    p2 = sub_t2_base + (inc2 - lane_t2_cnt);
                    sub_t2_base += __shfl_sync(0xFFFFFFFFu, inc2, 31);

                    if (has_t3) {
                        int lane_t3_cnt = 0;
                        for (int q = 0; q < lane_t2_cnt; ++q) {
                            const int idx2 = p2 + q;
                            const uint32_t c2 = (tier2[idx2 >> 1] >> ((idx2 & 1) << 2)) & 15u;
                            lane_t3_cnt += (c2 == 15u);
                        }
                        const int inc3 = warp_inclusive_scan(lane_t3_cnt, lane);
                        p3 = sub_t3_base + (inc3 - lane_t3_cnt);
                        sub_t3_base += __shfl_sync(0xFFFFFFFFu, inc3, 31);
                    }
                }

                if (active) {
                    const float* xp = x_s[(sub << 5) + lane];
                    const uint32_t sm_words[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
                    if (is_full_tile && !has_t3) {
                        // Ultra-fast hot path: >92% of tiles on standard LLM linear layers
                        #pragma unroll
                        for (int widx = 0; widx < 4; ++widx) {
                            const uint32_t sw = sm_words[widx];
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const int j = (widx << 2) + b;
                                const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                                const uint32_t c0 = (t0_word >> (j << 1)) & 3u;
                                uint32_t exp23;
                                if (c0 < 3u) {
                                    exp23 = (c0 == 0u) ? e0 : ((c0 == 1u) ? e1 : e2);
                                } else {
                                    const uint32_t c1 = t1_stream & 3u;
                                    t1_stream >>= 2;
                                    if (c1 < 3u) {
                                        exp23 = (c1 == 0u) ? e3 : ((c1 == 1u) ? e4 : e5);
                                    } else {
                                        const uint32_t c2 = (tier2[p2 >> 1] >> ((p2 & 1) << 2)) & 15u;
                                        ++p2;
                                        exp23 = s_cb23[6 + c2];
                                    }
                                }
                                const uint32_t f32_bits = ((sm_b & 0x80u) << 24) | exp23 | ((sm_b & 0x7Fu) << 16);
                                const float wf = __uint_as_float(f32_bits);
                                if (b & 1) acc1 = fmaf(wf, xp[j], acc1);
                                else       acc0 = fmaf(wf, xp[j], acc0);
                            }
                        }
                    } else {
                        // General path: handles rare Tier-3 escapes and tail K % 1024 != 0
                        #pragma unroll
                        for (int widx = 0; widx < 4; ++widx) {
                            const uint32_t sw = sm_words[widx];
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const int j = (widx << 2) + b;
                                if (local_k + j < tile_real_len) {
                                    const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                                    const uint32_t c0 = (t0_word >> (j << 1)) & 3u;
                                    uint32_t exp23;
                                    if (c0 < 3u) {
                                        exp23 = (c0 == 0u) ? e0 : ((c0 == 1u) ? e1 : e2);
                                    } else {
                                        const uint32_t c1 = t1_stream & 3u;
                                        t1_stream >>= 2;
                                        if (c1 < 3u) {
                                            exp23 = (c1 == 0u) ? e3 : ((c1 == 1u) ? e4 : e5);
                                        } else {
                                            const uint32_t c2 = (tier2[p2 >> 1] >> ((p2 & 1) << 2)) & 15u;
                                            ++p2;
                                            if (has_t3 && c2 == 15u) {
                                                exp23 = static_cast<uint32_t>(tier3[p3++]) << 23;
                                            } else {
                                                exp23 = s_cb23[6 + c2];
                                            }
                                        }
                                    }
                                    const uint32_t f32_bits = ((sm_b & 0x80u) << 24) | exp23 | ((sm_b & 0x7Fu) << 16);
                                    const float wf = __uint_as_float(f32_bits);
                                    if (b & 1) acc1 = fmaf(wf, xp[j], acc1);
                                    else       acc0 = fmaf(wf, xp[j], acc0);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (t + 1 < tiles_per_row) {
            __syncthreads();
        }
    }

    if (row_valid) {
        float acc = warp_sum_reduce(acc0 + acc1);
        if (lane == 0) {
            if (bias != nullptr) {
                acc += to_f32<scalar_t>(bias[row]);
            }
            y[row] = from_f32<scalar_t>(acc);
        }
    }
}

// ============================================================================
// 3. MadZip-GPU24 Bit-Exact Decompression Kernel (2+4+8, numel % 1024 == 0)
// ============================================================================
__global__ __launch_bounds__(128, 6)
void madzip_gpu24_decompress_kernel(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ tier0,
    const uint8_t* __restrict__ tier1,
    const uint8_t* __restrict__ tier2,
    const int32_t* __restrict__ tile_t1_offsets,
    const int32_t* __restrict__ tile_t2_offsets,
    const uint8_t* __restrict__ codebook,
    uint16_t* __restrict__ out_u16,
    int num_tiles
) {
    __shared__ uint32_t s_cb7[18];
    const int tid_blk = threadIdx.x;
    if (tid_blk < 18) {
        s_cb7[tid_blk] = static_cast<uint32_t>(codebook[tid_blk]) << 7;
    }
    __syncthreads();

    const int warp_id = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int tid = blockIdx.x * 4 + warp_id;
    if (tid >= num_tiles) return;

    const uint32_t e0 = s_cb7[0];
    const uint32_t e1 = s_cb7[1];
    const uint32_t e2 = s_cb7[2];

    const int64_t tile_base = static_cast<int64_t>(tid) << 10;
    const uint8_t* sm_tile = sm + tile_base;
    const uint8_t* t0_tile = tier0 + (tile_base >> 2);
    uint16_t* out_tile = out_u16 + tile_base;

    int sub_t1_base = tile_t1_offsets[tid];
    const bool has_t1 = (tid + 1 == num_tiles) || (tile_t1_offsets[tid + 1] > sub_t1_base);
    int sub_t2_base = tile_t2_offsets[tid];
    const bool has_t2 = (tid + 1 == num_tiles) || (tile_t2_offsets[tid + 1] > sub_t2_base);

    #pragma unroll 2
    for (int sub = 0; sub < 2; ++sub) {
        const int local_k = (sub << 9) + (lane << 4);
        const uint4 sm4 = *reinterpret_cast<const uint4*>(sm_tile + local_k);
        const uint32_t t0_word = *reinterpret_cast<const uint32_t*>(t0_tile + (local_k >> 2));

        int p1 = 0;
        int p2 = 0;
        if (has_t1) {
            const uint32_t t1_mask = (t0_word & (t0_word >> 1)) & 0x55555555u;
            const int lane_t1_cnt = __popc(t1_mask);
            const int inc1 = warp_inclusive_scan(lane_t1_cnt, lane);
            p1 = sub_t1_base + (inc1 - lane_t1_cnt);
            sub_t1_base += __shfl_sync(0xFFFFFFFFu, inc1, 31);

            if (has_t2) {
                int lane_t2_cnt = 0;
                for (int q = 0; q < lane_t1_cnt; ++q) {
                    const int idx1 = p1 + q;
                    const uint32_t c1 = (tier1[idx1 >> 1] >> ((idx1 & 1) << 2)) & 15u;
                    lane_t2_cnt += (c1 == 15u);
                }
                const int inc2 = warp_inclusive_scan(lane_t2_cnt, lane);
                p2 = sub_t2_base + (inc2 - lane_t2_cnt);
                sub_t2_base += __shfl_sync(0xFFFFFFFFu, inc2, 31);
            }
        }

        alignas(16) uint16_t out16[16];
        const uint32_t sm_words[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t sw = sm_words[widx];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int j = (widx << 2) + b;
                const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                const uint32_t c0 = (t0_word >> (j << 1)) & 3u;
                uint32_t exp7;
                if (c0 < 3u) {
                    exp7 = (c0 == 0u) ? e0 : ((c0 == 1u) ? e1 : e2);
                } else {
                    const uint32_t c1 = (tier1[p1 >> 1] >> ((p1 & 1) << 2)) & 15u;
                    ++p1;
                    if (has_t2 && c1 == 15u) {
                        exp7 = static_cast<uint32_t>(tier2[p2++]) << 7;
                    } else {
                        exp7 = s_cb7[3 + c1];
                    }
                }
                out16[j] = static_cast<uint16_t>(((sm_b & 0x80u) << 8) | exp7 | (sm_b & 0x7Fu));
            }
        }

        uint16_t* dst = out_tile + local_k;
        if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            const uint4* src4 = reinterpret_cast<const uint4*>(out16);
            dst4[0] = src4[0];
            dst4[1] = src4[1];
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                dst[j] = out16[j];
            }
        }
    }
}

// ============================================================================
// 4. MadZip-GPU24 Fused Warp-__popc GEMV Kernel (2+4+8 format, K % 1024 == 0)
// ============================================================================
template <typename scalar_t>
__global__ __launch_bounds__(128, 6)
void madzip_gpu24_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ tier0,
    const uint8_t* __restrict__ tier1,
    const uint8_t* __restrict__ tier2,
    const int32_t* __restrict__ tile_t1_offsets,
    const int32_t* __restrict__ tile_t2_offsets,
    const uint8_t* __restrict__ codebook,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y,
    int M,
    int K,
    int num_tiles
) {
    __shared__ float x_s[64][17];
    __shared__ uint32_t s_cb23[18];

    const int tid_blk = threadIdx.x;
    const int warp_id = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const bool row_valid = (row < M);
    const int tiles_per_row = K >> 10;

    if (tid_blk < 18) {
        s_cb23[tid_blk] = static_cast<uint32_t>(codebook[tid_blk]) << 23;
    }
    __syncthreads();

    const uint32_t e0 = s_cb23[0];
    const uint32_t e1 = s_cb23[1];
    const uint32_t e2 = s_cb23[2];

    const uint8_t* sm_row = row_valid ? (sm + static_cast<int64_t>(row) * K) : nullptr;
    const uint8_t* t0_row = row_valid ? (tier0 + static_cast<int64_t>(row) * (K >> 2)) : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const int tile_k0 = t << 10;

        #pragma unroll
        for (int i = tid_blk; i < 1024; i += 128) {
            x_s[i >> 4][i & 15] = to_f32<scalar_t>(x[tile_k0 + i]);
        }
        __syncthreads();

        if (row_valid) {
            const int tid = row * tiles_per_row + t;
            int sub_t1_base = tile_t1_offsets[tid];
            const bool has_t1 = (tid + 1 == num_tiles) || (tile_t1_offsets[tid + 1] > sub_t1_base);
            int sub_t2_base = tile_t2_offsets[tid];
            const bool has_t2 = (tid + 1 == num_tiles) || (tile_t2_offsets[tid + 1] > sub_t2_base);

            #pragma unroll 2
            for (int sub = 0; sub < 2; ++sub) {
                const int local_k = (sub << 9) + (lane << 4);
                const uint4 sm4 = *reinterpret_cast<const uint4*>(sm_row + tile_k0 + local_k);
                const uint32_t t0_word = *reinterpret_cast<const uint32_t*>(t0_row + ((tile_k0 + local_k) >> 2));

                int p1 = 0;
                int p2 = 0;
                if (has_t1) {
                    const uint32_t t1_mask = (t0_word & (t0_word >> 1)) & 0x55555555u;
                    const int lane_t1_cnt = __popc(t1_mask);
                    const int inc1 = warp_inclusive_scan(lane_t1_cnt, lane);
                    p1 = sub_t1_base + (inc1 - lane_t1_cnt);
                    sub_t1_base += __shfl_sync(0xFFFFFFFFu, inc1, 31);

                    if (has_t2) {
                        int lane_t2_cnt = 0;
                        for (int q = 0; q < lane_t1_cnt; ++q) {
                            const int idx1 = p1 + q;
                            const uint32_t c1 = (tier1[idx1 >> 1] >> ((idx1 & 1) << 2)) & 15u;
                            lane_t2_cnt += (c1 == 15u);
                        }
                        const int inc2 = warp_inclusive_scan(lane_t2_cnt, lane);
                        p2 = sub_t2_base + (inc2 - lane_t2_cnt);
                        sub_t2_base += __shfl_sync(0xFFFFFFFFu, inc2, 31);
                    }
                }

                const float* xp = x_s[(sub << 5) + lane];
                const uint32_t sm_words[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
                if (!has_t2) {
                    #pragma unroll
                    for (int widx = 0; widx < 4; ++widx) {
                        const uint32_t sw = sm_words[widx];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int j = (widx << 2) + b;
                            const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                            const uint32_t c0 = (t0_word >> (j << 1)) & 3u;
                            uint32_t exp23;
                            if (c0 < 3u) {
                                exp23 = (c0 == 0u) ? e0 : ((c0 == 1u) ? e1 : e2);
                            } else {
                                const uint32_t c1 = (tier1[p1 >> 1] >> ((p1 & 1) << 2)) & 15u;
                                ++p1;
                                exp23 = s_cb23[3 + c1];
                            }
                            const uint32_t f32_bits = ((sm_b & 0x80u) << 24) | exp23 | ((sm_b & 0x7Fu) << 16);
                            const float wf = __uint_as_float(f32_bits);
                            if (b & 1) acc1 = fmaf(wf, xp[j], acc1);
                            else       acc0 = fmaf(wf, xp[j], acc0);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int widx = 0; widx < 4; ++widx) {
                        const uint32_t sw = sm_words[widx];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int j = (widx << 2) + b;
                            const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                            const uint32_t c0 = (t0_word >> (j << 1)) & 3u;
                            uint32_t exp23;
                            if (c0 < 3u) {
                                exp23 = (c0 == 0u) ? e0 : ((c0 == 1u) ? e1 : e2);
                            } else {
                                const uint32_t c1 = (tier1[p1 >> 1] >> ((p1 & 1) << 2)) & 15u;
                                ++p1;
                                if (c1 == 15u) {
                                    exp23 = static_cast<uint32_t>(tier2[p2++]) << 23;
                                } else {
                                    exp23 = s_cb23[3 + c1];
                                }
                            }
                            const uint32_t f32_bits = ((sm_b & 0x80u) << 24) | exp23 | ((sm_b & 0x7Fu) << 16);
                            const float wf = __uint_as_float(f32_bits);
                            if (b & 1) acc1 = fmaf(wf, xp[j], acc1);
                            else       acc0 = fmaf(wf, xp[j], acc0);
                        }
                    }
                }
            }
        }

        if (t + 1 < tiles_per_row) {
            __syncthreads();
        }
    }

    if (row_valid) {
        float acc = warp_sum_reduce(acc0 + acc1);
        if (lane == 0) {
            if (bias != nullptr) {
                acc += to_f32<scalar_t>(bias[row]);
            }
            y[row] = from_f32<scalar_t>(acc);
        }
    }
}

// ============================================================================
// 4. MadZip-GPU12 Bit-Exact Decompression Kernel (Speed Mode, 12-bit Nibble)
// ============================================================================
__global__ __launch_bounds__(128, 6)
void madzip_gpu12_decompress_kernel(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ esc_raw,
    const int32_t* __restrict__ tile_esc_offsets,
    const uint8_t* __restrict__ codebook,
    uint16_t* __restrict__ out_u16,
    int rows,
    int cols,
    int cols_pad,
    int tiles_per_row
) {
    __shared__ uint32_t s_cb7[16];
    const int tid_blk = threadIdx.x;
    if (tid_blk < 15) {
        s_cb7[tid_blk] = static_cast<uint32_t>(codebook[tid_blk]) << 7;
    } else if (tid_blk == 15) {
        s_cb7[15] = 0u;
    }
    __syncthreads();

    const int warp_id = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int num_tiles = rows * tiles_per_row;
    const int tid = blockIdx.x * 4 + warp_id;
    if (tid >= num_tiles) return;

    const int row = tid / tiles_per_row;
    const int t = tid - row * tiles_per_row;
    const int tile_k0 = t * 1024;
    const int tile_pad_len = min(1024, cols_pad - tile_k0);
    const int tile_real_len = max(0, min(1024, cols - tile_k0));

    const uint8_t* sm_tile = sm + static_cast<int64_t>(row) * cols_pad + tile_k0;
    const uint8_t* nib_tile = nibbles + static_cast<int64_t>(row) * (cols_pad >> 1) + (tile_k0 >> 1);
    uint16_t* out_tile = out_u16 + static_cast<int64_t>(row) * cols + tile_k0;

    int sub_esc_base = tile_esc_offsets[tid];
    const bool has_esc = (tile_esc_offsets[tid + 1] > sub_esc_base);

    #pragma unroll 2
    for (int sub = 0; sub < 2; ++sub) {
        const int sub_k = sub * 512;
        if (sub_k >= tile_pad_len) break;
        const int local_k = sub_k + (lane << 4);
        const bool active = (local_k < tile_pad_len);

        uint4 sm4 = {0u, 0u, 0u, 0u};
        uint2 nib2 = {0u, 0u};
        if (active) {
            sm4 = *reinterpret_cast<const uint4*>(sm_tile + local_k);
            nib2 = *reinterpret_cast<const uint2*>(nib_tile + (local_k >> 1));
        }

        int p_esc = 0;
        if (has_esc) {
            int lane_esc_cnt = 0;
            if (active) {
                uint32_t m0 = nib2.x & (nib2.x >> 1);
                m0 = (m0 & (m0 >> 2)) & 0x11111111u;
                uint32_t m1 = nib2.y & (nib2.y >> 1);
                m1 = (m1 & (m1 >> 2)) & 0x11111111u;
                lane_esc_cnt = __popc(m0) + __popc(m1);
            }
            const int inc = warp_inclusive_scan(lane_esc_cnt, lane);
            p_esc = sub_esc_base + (inc - lane_esc_cnt);
            sub_esc_base += __shfl_sync(0xFFFFFFFFu, inc, 31);
        }

        if (active && local_k < tile_real_len) {
            alignas(16) uint16_t out16[16];
            const uint32_t sm_words[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
            #pragma unroll
            for (int widx = 0; widx < 4; ++widx) {
                const uint32_t sw = sm_words[widx];
                const uint32_t nw = (widx < 2) ? nib2.x : nib2.y;
                const int nbase = (widx & 1) << 4;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int j = (widx << 2) + b;
                    if (local_k + j < tile_real_len) {
                        const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                        const uint32_t c = (nw >> (nbase + (b << 2))) & 15u;
                        const uint32_t exp7 = (has_esc && c == 15u)
                            ? (static_cast<uint32_t>(esc_raw[p_esc++]) << 7)
                            : s_cb7[c];
                        out16[j] = static_cast<uint16_t>(((sm_b & 0x80u) << 8) | exp7 | (sm_b & 0x7Fu));
                    }
                }
            }

            uint16_t* dst = out_tile + local_k;
            if (local_k + 16 <= tile_real_len && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                uint4* dst4 = reinterpret_cast<uint4*>(dst);
                const uint4* src4 = reinterpret_cast<const uint4*>(out16);
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                const int lim = min(16, tile_real_len - local_k);
                for (int j = 0; j < lim; ++j) {
                    dst[j] = out16[j];
                }
            }
        }
    }
}

// ============================================================================
// 5. MadZip-GPU12 Fused Branchless GEMV Kernel (Speed Mode, ZERO prefix sum on >95% tiles!)
// ============================================================================
template <typename scalar_t>
__global__ __launch_bounds__(128, 6)
void madzip_gpu12_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ esc_raw,
    const int32_t* __restrict__ tile_esc_offsets,
    const uint8_t* __restrict__ codebook,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y,
    int M,
    int K,
    int cols_pad,
    int tiles_per_row
) {
    __shared__ float x_s[64][17];
    // 15 entries (<32 banks) => mathematically 0 bank conflicts on random warp LUT reads!
    __shared__ uint32_t s_cb23[16];

    const int tid_blk = threadIdx.x;
    const int warp_id = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const bool row_valid = (row < M);

    if (tid_blk < 15) {
        s_cb23[tid_blk] = static_cast<uint32_t>(codebook[tid_blk]) << 23;
    } else if (tid_blk == 15) {
        s_cb23[15] = 0u;
    }
    __syncthreads();

    const uint8_t* sm_row = row_valid ? (sm + static_cast<int64_t>(row) * cols_pad) : nullptr;
    const uint8_t* nib_row = row_valid ? (nibbles + static_cast<int64_t>(row) * (cols_pad >> 1)) : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const int tile_k0 = t * 1024;

        #pragma unroll
        for (int i = tid_blk; i < 1024; i += 128) {
            const int k_idx = tile_k0 + i;
            x_s[i >> 4][i & 15] = (k_idx < K) ? to_f32<scalar_t>(x[k_idx]) : 0.0f;
        }
        __syncthreads();

        if (row_valid) {
            const int tid = row * tiles_per_row + t;
            const int tile_pad_len = min(1024, cols_pad - tile_k0);
            const int tile_real_len = max(0, min(1024, K - tile_k0));
            const bool is_full_tile = (tile_real_len == 1024);

            int sub_esc_base = tile_esc_offsets[tid];
            const bool has_esc = (tile_esc_offsets[tid + 1] > sub_esc_base);

            #pragma unroll 2
            for (int sub = 0; sub < 2; ++sub) {
                const int sub_k = sub * 512;
                if (sub_k >= tile_pad_len) break;
                const int local_k = sub_k + (lane << 4);
                const bool active = (local_k < tile_pad_len);

                uint4 sm4 = {0u, 0u, 0u, 0u};
                uint2 nib2 = {0u, 0u};
                if (active) {
                    sm4 = *reinterpret_cast<const uint4*>(sm_row + tile_k0 + local_k);
                    nib2 = *reinterpret_cast<const uint2*>(nib_row + ((tile_k0 + local_k) >> 1));
                }

                if (is_full_tile && !has_esc) {
                    // Ultra-fast branchless hot path (>95% of tiles): ZERO prefix sum, ZERO shuffles!
                    const float* xp = x_s[(sub << 5) + lane];
                    const uint32_t sm_words[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
                    #pragma unroll
                    for (int widx = 0; widx < 4; ++widx) {
                        const uint32_t sw = sm_words[widx];
                        const uint32_t nw = (widx < 2) ? nib2.x : nib2.y;
                        const int nbase = (widx & 1) << 4;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int j = (widx << 2) + b;
                            const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                            const uint32_t c = (nw >> (nbase + (b << 2))) & 15u;
                            const uint32_t exp23 = s_cb23[c];
                            const uint32_t f32_bits = ((sm_b & 0x80u) << 24) | exp23 | ((sm_b & 0x7Fu) << 16);
                            const float wf = __uint_as_float(f32_bits);
                            if (b & 1) acc1 = fmaf(wf, xp[j], acc1);
                            else       acc0 = fmaf(wf, xp[j], acc0);
                        }
                    }
                } else {
                    int p_esc = 0;
                    if (has_esc) {
                        int lane_esc_cnt = 0;
                        if (active) {
                            uint32_t m0 = nib2.x & (nib2.x >> 1);
                            m0 = (m0 & (m0 >> 2)) & 0x11111111u;
                            uint32_t m1 = nib2.y & (nib2.y >> 1);
                            m1 = (m1 & (m1 >> 2)) & 0x11111111u;
                            lane_esc_cnt = __popc(m0) + __popc(m1);
                        }
                        const int inc = warp_inclusive_scan(lane_esc_cnt, lane);
                        p_esc = sub_esc_base + (inc - lane_esc_cnt);
                        sub_esc_base += __shfl_sync(0xFFFFFFFFu, inc, 31);
                    }
                    if (active) {
                        const float* xp = x_s[(sub << 5) + lane];
                        const uint32_t sm_words[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
                        #pragma unroll
                        for (int widx = 0; widx < 4; ++widx) {
                            const uint32_t sw = sm_words[widx];
                            const uint32_t nw = (widx < 2) ? nib2.x : nib2.y;
                            const int nbase = (widx & 1) << 4;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const int j = (widx << 2) + b;
                                if (local_k + j < tile_real_len) {
                                    const uint32_t sm_b = (sw >> (b << 3)) & 0xFFu;
                                    const uint32_t c = (nw >> (nbase + (b << 2))) & 15u;
                                    const uint32_t exp23 = (has_esc && c == 15u)
                                        ? (static_cast<uint32_t>(esc_raw[p_esc++]) << 23)
                                        : s_cb23[c];
                                    const uint32_t f32_bits = ((sm_b & 0x80u) << 24) | exp23 | ((sm_b & 0x7Fu) << 16);
                                    const float wf = __uint_as_float(f32_bits);
                                    if (b & 1) acc1 = fmaf(wf, xp[j], acc1);
                                    else       acc0 = fmaf(wf, xp[j], acc0);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (t + 1 < tiles_per_row) {
            __syncthreads();
        }
    }

    if (row_valid) {
        float acc = warp_sum_reduce(acc0 + acc1);
        if (lane == 0) {
            if (bias != nullptr) {
                acc += to_f32<scalar_t>(bias[row]);
            }
            y[row] = from_f32<scalar_t>(acc);
        }
    }
}

} // anonymous namespace

// ============================================================================
// PyTorch C++ Host Launchers
// ============================================================================

void decompress_gpu224_cuda_into(
    torch::Tensor sm,
    torch::Tensor tier0,
    torch::Tensor tier1,
    torch::Tensor tier2,
    torch::Tensor tier3,
    torch::Tensor tile_t1_offsets,
    torch::Tensor tile_t2_offsets,
    torch::Tensor tile_t3_offsets,
    torch::Tensor codebook,
    torch::Tensor out_i16,
    int64_t rows,
    int64_t cols,
    int64_t cols_pad,
    int64_t tiles_per_row
) {
    TORCH_CHECK(sm.is_cuda(), "sm must be a CUDA tensor");
    TORCH_CHECK(out_i16.is_cuda() && out_i16.scalar_type() == at::kShort, "out_i16 must be CUDA int16");
    if (rows == 0 || cols == 0) return;

    TORCH_CHECK((reinterpret_cast<uintptr_t>(sm.data_ptr()) & 15u) == 0u, "sm must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(tier0.data_ptr()) & 3u) == 0u, "tier0 must be 4-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(tier1.data_ptr()) & 3u) == 0u, "tier1 must be 4-byte aligned");

    c10::cuda::CUDAGuard device_guard(sm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int num_tiles = static_cast<int>(rows * tiles_per_row);
    const int blocks = (num_tiles + 3) / 4;

    madzip_gpu224_decompress_kernel<<<blocks, 128, 0, stream>>>(
        sm.data_ptr<uint8_t>(),
        tier0.data_ptr<uint8_t>(),
        tier1.data_ptr<uint8_t>(),
        tier2.data_ptr<uint8_t>(),
        tier3.data_ptr<uint8_t>(),
        tile_t1_offsets.data_ptr<int32_t>(),
        tile_t2_offsets.data_ptr<int32_t>(),
        tile_t3_offsets.data_ptr<int32_t>(),
        codebook.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(out_i16.data_ptr<int16_t>()),
        static_cast<int>(rows),
        static_cast<int>(cols),
        static_cast<int>(cols_pad),
        static_cast<int>(tiles_per_row)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor gemv_gpu224_cuda_launch(
    torch::Tensor x,
    torch::Tensor sm,
    torch::Tensor tier0,
    torch::Tensor tier1,
    torch::Tensor tier2,
    torch::Tensor tier3,
    torch::Tensor tile_t1_offsets,
    torch::Tensor tile_t2_offsets,
    torch::Tensor tile_t3_offsets,
    torch::Tensor codebook,
    torch::Tensor bias,
    bool has_bias,
    int64_t M,
    int64_t K,
    int64_t cols_pad,
    int64_t tiles_per_row
) {
    TORCH_CHECK(x.is_cuda() && sm.is_cuda(), "Inputs must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(sm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto y = torch::empty({M}, x.options());
    if (M == 0) return y;

    TORCH_CHECK((reinterpret_cast<uintptr_t>(sm.data_ptr()) & 15u) == 0u, "sm must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(tier0.data_ptr()) & 3u) == 0u, "tier0 must be 4-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(tier1.data_ptr()) & 3u) == 0u, "tier1 must be 4-byte aligned");

    torch::Tensor bias_t = bias;
    if (has_bias && (bias_t.scalar_type() != x.scalar_type() || !bias_t.is_contiguous())) {
        bias_t = bias_t.to(x.scalar_type()).contiguous();
    }

    const int blocks = static_cast<int>((M + 3) / 4);
    const auto dtype = x.scalar_type();

    if (dtype == at::kBFloat16) {
        madzip_gpu224_gemv_kernel<__nv_bfloat16><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            sm.data_ptr<uint8_t>(),
            tier0.data_ptr<uint8_t>(),
            tier1.data_ptr<uint8_t>(),
            tier2.data_ptr<uint8_t>(),
            tier3.data_ptr<uint8_t>(),
            tile_t1_offsets.data_ptr<int32_t>(),
            tile_t2_offsets.data_ptr<int32_t>(),
            tile_t3_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias_t.data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(cols_pad),
            static_cast<int>(tiles_per_row)
        );
#ifdef MADZIP_CUDA_ALL_DTYPES
    } else if (dtype == at::kHalf) {
        madzip_gpu224_gemv_kernel<__half><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            sm.data_ptr<uint8_t>(),
            tier0.data_ptr<uint8_t>(),
            tier1.data_ptr<uint8_t>(),
            tier2.data_ptr<uint8_t>(),
            tier3.data_ptr<uint8_t>(),
            tile_t1_offsets.data_ptr<int32_t>(),
            tile_t2_offsets.data_ptr<int32_t>(),
            tile_t3_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __half*>(bias_t.data_ptr()) : nullptr,
            reinterpret_cast<__half*>(y.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(cols_pad),
            static_cast<int>(tiles_per_row)
        );
    } else if (dtype == at::kFloat) {
        madzip_gpu224_gemv_kernel<float><<<blocks, 128, 0, stream>>>(
            x.data_ptr<float>(),
            sm.data_ptr<uint8_t>(),
            tier0.data_ptr<uint8_t>(),
            tier1.data_ptr<uint8_t>(),
            tier2.data_ptr<uint8_t>(),
            tier3.data_ptr<uint8_t>(),
            tile_t1_offsets.data_ptr<int32_t>(),
            tile_t2_offsets.data_ptr<int32_t>(),
            tile_t3_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? bias_t.data_ptr<float>() : nullptr,
            y.data_ptr<float>(),
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(cols_pad),
            static_cast<int>(tiles_per_row)
        );
#else
    } else if (dtype == at::kHalf || dtype == at::kFloat) {
        auto x_bf16 = x.to(at::kBFloat16).contiguous();
        auto b_bf16 = has_bias ? bias.to(at::kBFloat16).contiguous() : x_bf16;
        auto y_bf16 = torch::empty({M}, x_bf16.options());
        madzip_gpu224_gemv_kernel<__nv_bfloat16><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
            sm.data_ptr<uint8_t>(),
            tier0.data_ptr<uint8_t>(),
            tier1.data_ptr<uint8_t>(),
            tier2.data_ptr<uint8_t>(),
            tier3.data_ptr<uint8_t>(),
            tile_t1_offsets.data_ptr<int32_t>(),
            tile_t2_offsets.data_ptr<int32_t>(),
            tile_t3_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __nv_bfloat16*>(b_bf16.data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(cols_pad),
            static_cast<int>(tiles_per_row)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y_bf16.to(dtype);
#endif
    } else {
        TORCH_CHECK(false, "gemv_gpu224_cuda supports bfloat16, float16, or float32 activations");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

void decompress_gpu24_cuda_into(
    torch::Tensor sm,
    torch::Tensor tier0,
    torch::Tensor tier1,
    torch::Tensor tier2,
    torch::Tensor tile_t1_offsets,
    torch::Tensor tile_t2_offsets,
    torch::Tensor codebook,
    torch::Tensor out_i16,
    int64_t numel
) {
    TORCH_CHECK(sm.is_cuda(), "sm must be a CUDA tensor");
    TORCH_CHECK(out_i16.is_cuda() && out_i16.scalar_type() == at::kShort, "out_i16 must be CUDA int16");
    if (numel == 0) return;
    TORCH_CHECK((numel & 1023) == 0, "decompress_gpu24_cuda requires numel % 1024 == 0");

    TORCH_CHECK((reinterpret_cast<uintptr_t>(sm.data_ptr()) & 15u) == 0u, "sm must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(tier0.data_ptr()) & 3u) == 0u, "tier0 must be 4-byte aligned");

    c10::cuda::CUDAGuard device_guard(sm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int num_tiles = static_cast<int>(numel >> 10);
    const int blocks = (num_tiles + 3) / 4;

    madzip_gpu24_decompress_kernel<<<blocks, 128, 0, stream>>>(
        sm.data_ptr<uint8_t>(),
        tier0.data_ptr<uint8_t>(),
        tier1.data_ptr<uint8_t>(),
        tier2.data_ptr<uint8_t>(),
        tile_t1_offsets.data_ptr<int32_t>(),
        tile_t2_offsets.data_ptr<int32_t>(),
        codebook.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(out_i16.data_ptr<int16_t>()),
        num_tiles
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor gemv_gpu24_cuda_launch(
    torch::Tensor x,
    torch::Tensor sm,
    torch::Tensor tier0,
    torch::Tensor tier1,
    torch::Tensor tier2,
    torch::Tensor tile_t1_offsets,
    torch::Tensor tile_t2_offsets,
    torch::Tensor codebook,
    torch::Tensor bias,
    bool has_bias,
    int64_t M,
    int64_t K
) {
    TORCH_CHECK(x.is_cuda() && sm.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK((K & 1023) == 0, "gemv_gpu24_cuda requires K % 1024 == 0 (use GPU224 for arbitrary K)");
    c10::cuda::CUDAGuard device_guard(sm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto y = torch::empty({M}, x.options());
    if (M == 0) return y;

    TORCH_CHECK((reinterpret_cast<uintptr_t>(sm.data_ptr()) & 15u) == 0u, "sm must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(tier0.data_ptr()) & 3u) == 0u, "tier0 must be 4-byte aligned");

    torch::Tensor bias_t = bias;
    if (has_bias && (bias_t.scalar_type() != x.scalar_type() || !bias_t.is_contiguous())) {
        bias_t = bias_t.to(x.scalar_type()).contiguous();
    }

    const int blocks = static_cast<int>((M + 3) / 4);
    const int num_tiles = static_cast<int>(tile_t2_offsets.numel());
    const auto dtype = x.scalar_type();

    if (dtype == at::kBFloat16) {
        madzip_gpu24_gemv_kernel<__nv_bfloat16><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            sm.data_ptr<uint8_t>(),
            tier0.data_ptr<uint8_t>(),
            tier1.data_ptr<uint8_t>(),
            tier2.data_ptr<uint8_t>(),
            tile_t1_offsets.data_ptr<int32_t>(),
            tile_t2_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias_t.data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            num_tiles
        );
#ifdef MADZIP_CUDA_ALL_DTYPES
    } else if (dtype == at::kHalf) {
        madzip_gpu24_gemv_kernel<__half><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            sm.data_ptr<uint8_t>(),
            tier0.data_ptr<uint8_t>(),
            tier1.data_ptr<uint8_t>(),
            tier2.data_ptr<uint8_t>(),
            tile_t1_offsets.data_ptr<int32_t>(),
            tile_t2_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __half*>(bias_t.data_ptr()) : nullptr,
            reinterpret_cast<__half*>(y.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            num_tiles
        );
    } else if (dtype == at::kFloat) {
        madzip_gpu24_gemv_kernel<float><<<blocks, 128, 0, stream>>>(
            x.data_ptr<float>(),
            sm.data_ptr<uint8_t>(),
            tier0.data_ptr<uint8_t>(),
            tier1.data_ptr<uint8_t>(),
            tier2.data_ptr<uint8_t>(),
            tile_t1_offsets.data_ptr<int32_t>(),
            tile_t2_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? bias_t.data_ptr<float>() : nullptr,
            y.data_ptr<float>(),
            static_cast<int>(M),
            static_cast<int>(K),
            num_tiles
        );
#else
    } else if (dtype == at::kHalf || dtype == at::kFloat) {
        auto x_bf16 = x.to(at::kBFloat16).contiguous();
        auto b_bf16 = has_bias ? bias.to(at::kBFloat16).contiguous() : x_bf16;
        auto y_bf16 = torch::empty({M}, x_bf16.options());
        madzip_gpu24_gemv_kernel<__nv_bfloat16><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
            sm.data_ptr<uint8_t>(),
            tier0.data_ptr<uint8_t>(),
            tier1.data_ptr<uint8_t>(),
            tier2.data_ptr<uint8_t>(),
            tile_t1_offsets.data_ptr<int32_t>(),
            tile_t2_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __nv_bfloat16*>(b_bf16.data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            num_tiles
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y_bf16.to(dtype);
#endif
    } else {
        TORCH_CHECK(false, "gemv_gpu24_cuda supports bfloat16, float16, or float32 activations");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

void decompress_gpu12_cuda_into(
    torch::Tensor sm,
    torch::Tensor nibbles,
    torch::Tensor esc_raw,
    torch::Tensor tile_esc_offsets,
    torch::Tensor codebook,
    torch::Tensor out_i16,
    int64_t rows,
    int64_t cols,
    int64_t cols_pad,
    int64_t tiles_per_row
) {
    TORCH_CHECK(sm.is_cuda(), "sm must be a CUDA tensor");
    TORCH_CHECK(out_i16.is_cuda() && out_i16.scalar_type() == at::kShort, "out_i16 must be CUDA int16");
    if (rows == 0 || cols == 0) return;

    TORCH_CHECK((reinterpret_cast<uintptr_t>(sm.data_ptr()) & 15u) == 0u, "sm must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(nibbles.data_ptr()) & 7u) == 0u, "nibbles must be 8-byte aligned");

    c10::cuda::CUDAGuard device_guard(sm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int num_tiles = static_cast<int>(rows * tiles_per_row);
    const int blocks = (num_tiles + 3) / 4;

    madzip_gpu12_decompress_kernel<<<blocks, 128, 0, stream>>>(
        sm.data_ptr<uint8_t>(),
        nibbles.data_ptr<uint8_t>(),
        esc_raw.data_ptr<uint8_t>(),
        tile_esc_offsets.data_ptr<int32_t>(),
        codebook.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(out_i16.data_ptr<int16_t>()),
        static_cast<int>(rows),
        static_cast<int>(cols),
        static_cast<int>(cols_pad),
        static_cast<int>(tiles_per_row)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor gemv_gpu12_cuda_launch(
    torch::Tensor x,
    torch::Tensor sm,
    torch::Tensor nibbles,
    torch::Tensor esc_raw,
    torch::Tensor tile_esc_offsets,
    torch::Tensor codebook,
    torch::Tensor bias,
    bool has_bias,
    int64_t M,
    int64_t K,
    int64_t cols_pad,
    int64_t tiles_per_row
) {
    TORCH_CHECK(x.is_cuda() && sm.is_cuda(), "Inputs must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(sm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto y = torch::empty({M}, x.options());
    if (M == 0) return y;

    TORCH_CHECK((reinterpret_cast<uintptr_t>(sm.data_ptr()) & 15u) == 0u, "sm must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(nibbles.data_ptr()) & 7u) == 0u, "nibbles must be 8-byte aligned");

    torch::Tensor bias_t = bias;
    if (has_bias && (bias_t.scalar_type() != x.scalar_type() || !bias_t.is_contiguous())) {
        bias_t = bias_t.to(x.scalar_type()).contiguous();
    }

    const int blocks = static_cast<int>((M + 3) / 4);
    const auto dtype = x.scalar_type();

    if (dtype == at::kBFloat16) {
        madzip_gpu12_gemv_kernel<__nv_bfloat16><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            sm.data_ptr<uint8_t>(),
            nibbles.data_ptr<uint8_t>(),
            esc_raw.data_ptr<uint8_t>(),
            tile_esc_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias_t.data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(cols_pad),
            static_cast<int>(tiles_per_row)
        );
#ifdef MADZIP_CUDA_ALL_DTYPES
    } else if (dtype == at::kHalf) {
        madzip_gpu12_gemv_kernel<__half><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            sm.data_ptr<uint8_t>(),
            nibbles.data_ptr<uint8_t>(),
            esc_raw.data_ptr<uint8_t>(),
            tile_esc_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __half*>(bias_t.data_ptr()) : nullptr,
            reinterpret_cast<__half*>(y.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(cols_pad),
            static_cast<int>(tiles_per_row)
        );
    } else if (dtype == at::kFloat) {
        madzip_gpu12_gemv_kernel<float><<<blocks, 128, 0, stream>>>(
            x.data_ptr<float>(),
            sm.data_ptr<uint8_t>(),
            nibbles.data_ptr<uint8_t>(),
            esc_raw.data_ptr<uint8_t>(),
            tile_esc_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? bias_t.data_ptr<float>() : nullptr,
            y.data_ptr<float>(),
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(cols_pad),
            static_cast<int>(tiles_per_row)
        );
#else
    } else if (dtype == at::kHalf || dtype == at::kFloat) {
        auto x_bf16 = x.to(at::kBFloat16).contiguous();
        auto b_bf16 = has_bias ? bias.to(at::kBFloat16).contiguous() : x_bf16;
        auto y_bf16 = torch::empty({M}, x_bf16.options());
        madzip_gpu12_gemv_kernel<__nv_bfloat16><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
            sm.data_ptr<uint8_t>(),
            nibbles.data_ptr<uint8_t>(),
            esc_raw.data_ptr<uint8_t>(),
            tile_esc_offsets.data_ptr<int32_t>(),
            codebook.data_ptr<uint8_t>(),
            has_bias ? reinterpret_cast<const __nv_bfloat16*>(b_bf16.data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr()),
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(cols_pad),
            static_cast<int>(tiles_per_row)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y_bf16.to(dtype);
#endif
    } else {
        TORCH_CHECK(false, "gemv_gpu12_cuda supports bfloat16, float16, or float32 activations");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decompress_gpu12_into", &decompress_gpu12_cuda_into, "MadZip-GPU12 bit-exact CUDA decode");
    m.def("gemv_gpu12", &gemv_gpu12_cuda_launch, "MadZip-GPU12 branchless speed CUDA GEMV");
    m.def("decompress_gpu24_into", &decompress_gpu24_cuda_into, "MadZip-GPU24 bit-exact CUDA decode (numel % 1024 == 0)");
    m.def("gemv_gpu24", &gemv_gpu24_cuda_launch, "MadZip-GPU24 fused warp-popc CUDA GEMV (K % 1024 == 0)");
    m.def("decompress_gpu224_into", &decompress_gpu224_cuda_into, "MadZip-GPU224 bit-exact CUDA decode");
    m.def("gemv_gpu224", &gemv_gpu224_cuda_launch, "MadZip-GPU224 fused warp-popc CUDA GEMV");
}
