// madzip_capi.cpp — Clean C ABI for Python ctypes / Rust / C integration
#include "madzip_core.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

// Compresses BF16 raw bytes. Allocates output buffer via malloc; caller frees via madzip_free().
// preset: 0=ultra, 1=fast, 2=max
int madzip_compress_bf16(
    const uint8_t* in_ptr,
    size_t in_size,
    int threads,
    int preset,
    uint8_t** out_ptr,
    size_t* out_size
) {
    if (!in_ptr || !out_ptr || !out_size) return -1;
    madzip::Preset p = madzip::Preset::FAST;
    if (preset == 0) p = madzip::Preset::ULTRA;
    else if (preset == 2) p = madzip::Preset::MAX;

    auto comp = madzip::compress_bf16_buffer(in_ptr, in_size, threads, p);
    uint8_t* buf = static_cast<uint8_t*>(std::malloc(comp.size() > 0 ? comp.size() : 1));
    if (!buf) return -2;
    if (!comp.empty()) std::memcpy(buf, comp.data(), comp.size());
    *out_ptr = buf;
    *out_size = comp.size();
    return 0;
}

uint64_t madzip_peek_orig_size(const uint8_t* comp_ptr, size_t comp_size) {
    if (!comp_ptr) return 0;
    return madzip::peek_orig_size(comp_ptr, comp_size);
}

int madzip_decompress_bf16_into(
    const uint8_t* comp_ptr,
    size_t comp_size,
    uint8_t* out_ptr,
    size_t out_capacity,
    int threads,
    uint64_t* orig_size_out
) {
    if (!comp_ptr || !out_ptr) return -1;
    uint64_t orig = 0;
    bool ok = madzip::decompress_bf16_buffer(comp_ptr, comp_size, out_ptr, out_capacity, orig, threads);
    if (orig_size_out) *orig_size_out = orig;
    return ok ? 0 : -3;
}

// Fast OpenMP C++17 encoder for MadZip-GPU24 (byte-identical to encode_gpu24_numpy).
// Caller pre-allocates out_codebook_18[18], out_sm[n], out_tier0[(n+3)/4],
// out_tile_t1_off[num_tiles], out_tile_t2_off[num_tiles].
// Allocates out_tier1_ptr and out_tier2_ptr via malloc (caller frees via madzip_free).
int madzip_encode_gpu24(
    const uint16_t* w,
    size_t n,
    int threads,
    uint8_t* out_codebook_18,
    uint8_t* out_sm,
    uint8_t* out_tier0,
    int32_t* out_tile_t1_off,
    int32_t* out_tile_t2_off,
    uint8_t** out_tier1_ptr,
    size_t* out_tier1_len,
    uint8_t** out_tier2_ptr,
    size_t* out_tier2_len
) {
    if (!out_codebook_18 || !out_tier1_ptr || !out_tier1_len || !out_tier2_ptr || !out_tier2_len) {
        return -1;
    }
    if (n == 0) {
        std::memset(out_codebook_18, 0, 18);
        uint8_t* b1 = static_cast<uint8_t*>(std::calloc(1, 1));
        uint8_t* b2 = static_cast<uint8_t*>(std::calloc(1, 1));
        if (!b1 || !b2) { std::free(b1); std::free(b2); return -2; }
        *out_tier1_ptr = b1; *out_tier1_len = 1;
        *out_tier2_ptr = b2; *out_tier2_len = 1;
        return 0;
    }
    if (!w || !out_sm || !out_tier0 || !out_tile_t1_off || !out_tile_t2_off) return -1;

    int nt = threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
    if (n < 65536) nt = 1;
#else
    nt = 1;
#endif

    // Pass 1: Parallel histogram of exponents + write coalesced S+M bytes
    uint64_t hist[256] = {};
    #pragma omp parallel num_threads(nt)
    {
        uint64_t lhist[256] = {};
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            uint16_t v = w[i];
            uint8_t e = static_cast<uint8_t>((v >> 7) & 0xFFu);
            lhist[e]++;
            out_sm[i] = static_cast<uint8_t>(((v >> 8) & 0x80u) | (v & 0x7Fu));
        }
        #pragma omp critical
        {
            for (int e = 0; e < 256; ++e) hist[e] += lhist[e];
        }
    }

    std::array<uint8_t, 256> order;
    for (int i = 0; i < 256; ++i) order[i] = static_cast<uint8_t>(i);
    std::stable_sort(order.begin(), order.end(), [&](uint8_t a, uint8_t b) {
        return hist[a] > hist[b];
    });
    for (int r = 0; r < 18; ++r) out_codebook_18[r] = order[r];

    uint8_t exp_to_t0[256];
    uint8_t exp_to_t1[256];
    std::memset(exp_to_t0, 3, 256);
    std::memset(exp_to_t1, 15, 256);
    for (int r = 0; r < 3; ++r) exp_to_t0[out_codebook_18[r]] = static_cast<uint8_t>(r);
    for (int r = 3; r < 18; ++r) exp_to_t1[out_codebook_18[r]] = static_cast<uint8_t>(r - 3);

    // Pass 2: Parallel per-tile Tier-0 packing + Tier-1 / Tier-2 escape counts
    constexpr size_t TILE = 1024;
    const size_t num_tiles = (n + TILE - 1) / TILE;
    std::vector<int32_t> t1_cnt(num_tiles, 0);
    std::vector<int32_t> t2_cnt(num_tiles, 0);

    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int64_t pid = 0; pid < static_cast<int64_t>(num_tiles); ++pid) {
        const size_t start = static_cast<size_t>(pid) * TILE;
        const size_t end = std::min(n, start + TILE);
        const size_t full_end = start + ((end - start) & ~size_t(3));
        uint8_t* dst0 = out_tier0 + (start >> 2);
        int32_t c1 = 0, c2 = 0;
        size_t j = 0;
        for (size_t i = start; i < full_end; i += 4, ++j) {
            uint8_t e0 = static_cast<uint8_t>((w[i + 0] >> 7) & 0xFFu);
            uint8_t e1 = static_cast<uint8_t>((w[i + 1] >> 7) & 0xFFu);
            uint8_t e2 = static_cast<uint8_t>((w[i + 2] >> 7) & 0xFFu);
            uint8_t e3 = static_cast<uint8_t>((w[i + 3] >> 7) & 0xFFu);
            uint8_t k0 = exp_to_t0[e0];
            uint8_t k1 = exp_to_t0[e1];
            uint8_t k2 = exp_to_t0[e2];
            uint8_t k3 = exp_to_t0[e3];
            dst0[j] = static_cast<uint8_t>(k0 | (k1 << 2) | (k2 << 4) | (k3 << 6));
            if (k0 == 3) { c1++; if (exp_to_t1[e0] == 15) c2++; }
            if (k1 == 3) { c1++; if (exp_to_t1[e1] == 15) c2++; }
            if (k2 == 3) { c1++; if (exp_to_t1[e2] == 15) c2++; }
            if (k3 == 3) { c1++; if (exp_to_t1[e3] == 15) c2++; }
        }
        if (full_end < end) {
            uint8_t b = 0;
            for (size_t rem = 0; full_end + rem < end; ++rem) {
                uint8_t e = static_cast<uint8_t>((w[full_end + rem] >> 7) & 0xFFu);
                uint8_t k = exp_to_t0[e];
                b |= static_cast<uint8_t>(k << (rem * 2));
                if (k == 3) { c1++; if (exp_to_t1[e] == 15) c2++; }
            }
            dst0[j] = b;
        }
        t1_cnt[pid] = c1;
        t2_cnt[pid] = c2;
    }

    size_t total_t1 = 0, total_t2 = 0;
    for (size_t pid = 0; pid < num_tiles; ++pid) {
        out_tile_t1_off[pid] = static_cast<int32_t>(total_t1);
        out_tile_t2_off[pid] = static_cast<int32_t>(total_t2);
        total_t1 += static_cast<size_t>(t1_cnt[pid]);
        total_t2 += static_cast<size_t>(t2_cnt[pid]);
    }

    const size_t t1_bytes = (total_t1 > 0) ? ((total_t1 + 1) / 2) : 1;
    const size_t t2_bytes = (total_t2 > 0) ? total_t2 : 1;
    uint8_t* t1_buf = static_cast<uint8_t*>(std::calloc(t1_bytes, 1));
    uint8_t* t2_buf = static_cast<uint8_t*>(std::calloc(t2_bytes, 1));
    if (!t1_buf || !t2_buf) {
        std::free(t1_buf);
        std::free(t2_buf);
        return -2;
    }

    // Pass 3: Parallel scatter of Tier-1 codes and Tier-2 raw exponents, then parallel nibble pack
    if (total_t1 > 0) {
        std::vector<uint8_t> t1_codes(total_t1);
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int64_t pid = 0; pid < static_cast<int64_t>(num_tiles); ++pid) {
            if (t1_cnt[pid] == 0) continue;
            const size_t start = static_cast<size_t>(pid) * TILE;
            const size_t end = std::min(n, start + TILE);
            size_t p1 = static_cast<size_t>(out_tile_t1_off[pid]);
            size_t p2 = static_cast<size_t>(out_tile_t2_off[pid]);
            for (size_t i = start; i < end; ++i) {
                uint8_t e = static_cast<uint8_t>((w[i] >> 7) & 0xFFu);
                if (exp_to_t0[e] == 3) {
                    uint8_t c = exp_to_t1[e];
                    t1_codes[p1++] = c;
                    if (c == 15) t2_buf[p2++] = e;
                }
            }
        }
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int64_t j = 0; j < static_cast<int64_t>(t1_bytes); ++j) {
            const size_t idx = static_cast<size_t>(j) * 2;
            uint8_t lo = t1_codes[idx];
            uint8_t hi = (idx + 1 < total_t1) ? t1_codes[idx + 1] : 0;
            t1_buf[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    *out_tier1_ptr = t1_buf;
    *out_tier1_len = t1_bytes;
    *out_tier2_ptr = t2_buf;
    *out_tier2_len = t2_bytes;
    return 0;
}

// Fast OpenMP C++17 encoder for MadZip-GPU224 (row-aligned 2+2+4+8 format, byte-identical to NumPy).
// Each row is padded to cols_pad = ceil(cols / 16) * 16 for exact 128-bit uint4 sm & 32-bit uint32 t0 loads.
// tiles_per_row = ceil(cols_pad / 1024); num_tiles = rows * tiles_per_row.
// Prefix offset arrays have length num_tiles + 1 for O(1) per-tile tier skip checks.
int madzip_encode_gpu224(
    const uint16_t* w,
    size_t rows,
    size_t cols,
    int threads,
    uint8_t* out_codebook_21,
    uint8_t* out_sm,
    uint8_t* out_tier0,
    int32_t* out_tile_t1_off,
    int32_t* out_tile_t2_off,
    int32_t* out_tile_t3_off,
    uint8_t** out_tier1_ptr,
    size_t* out_tier1_len,
    uint8_t** out_tier2_ptr,
    size_t* out_tier2_len,
    uint8_t** out_tier3_ptr,
    size_t* out_tier3_len
) {
    if (!out_codebook_21 || !out_tier1_ptr || !out_tier1_len ||
        !out_tier2_ptr || !out_tier2_len || !out_tier3_ptr || !out_tier3_len) {
        return -1;
    }
    const size_t n = rows * cols;
    if (n == 0) {
        std::memset(out_codebook_21, 0, 21);
        if (out_tile_t1_off) out_tile_t1_off[0] = 0;
        if (out_tile_t2_off) out_tile_t2_off[0] = 0;
        if (out_tile_t3_off) out_tile_t3_off[0] = 0;
        uint8_t* b1 = static_cast<uint8_t*>(std::calloc(8, 1));
        uint8_t* b2 = static_cast<uint8_t*>(std::calloc(4, 1));
        uint8_t* b3 = static_cast<uint8_t*>(std::calloc(4, 1));
        if (!b1 || !b2 || !b3) {
            std::free(b1); std::free(b2); std::free(b3);
            return -2;
        }
        *out_tier1_ptr = b1; *out_tier1_len = 8;
        *out_tier2_ptr = b2; *out_tier2_len = 4;
        *out_tier3_ptr = b3; *out_tier3_len = 4;
        return 0;
    }
    if (!w || !out_sm || !out_tier0 || !out_tile_t1_off || !out_tile_t2_off || !out_tile_t3_off) {
        return -1;
    }

    constexpr size_t TILE = 1024;
    const size_t cols_pad = ((cols + 15) / 16) * 16;
    const size_t tiles_per_row = (cols_pad + TILE - 1) / TILE;
    const size_t num_tiles = rows * tiles_per_row;
    const size_t t0_row_bytes = cols_pad >> 2;

    int nt = threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
    if (n < 65536) nt = 1;
#else
    nt = 1;
#endif

    // Pass 1: Parallel histogram over real weights + write row-padded coalesced S+M bytes
    uint64_t hist[256] = {};
    #pragma omp parallel num_threads(nt)
    {
        uint64_t lhist[256] = {};
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
            const uint16_t* w_row = w + static_cast<size_t>(r) * cols;
            uint8_t* sm_row = out_sm + static_cast<size_t>(r) * cols_pad;
            for (size_t c = 0; c < cols; ++c) {
                uint16_t v = w_row[c];
                uint8_t e = static_cast<uint8_t>((v >> 7) & 0xFFu);
                lhist[e]++;
                sm_row[c] = static_cast<uint8_t>(((v >> 8) & 0x80u) | (v & 0x7Fu));
            }
            for (size_t c = cols; c < cols_pad; ++c) {
                sm_row[c] = 0;
            }
        }
        #pragma omp critical
        {
            for (int e = 0; e < 256; ++e) hist[e] += lhist[e];
        }
    }

    std::array<uint8_t, 256> order;
    for (int i = 0; i < 256; ++i) order[i] = static_cast<uint8_t>(i);
    std::stable_sort(order.begin(), order.end(), [&](uint8_t a, uint8_t b) {
        return hist[a] > hist[b];
    });
    for (int r = 0; r < 21; ++r) out_codebook_21[r] = order[r];

    uint8_t exp_to_t0[256];
    uint8_t exp_to_t1[256];
    uint8_t exp_to_t2[256];
    std::memset(exp_to_t0, 3, 256);
    std::memset(exp_to_t1, 3, 256);
    std::memset(exp_to_t2, 15, 256);
    for (int r = 0; r < 3; ++r) exp_to_t0[out_codebook_21[r]] = static_cast<uint8_t>(r);
    for (int r = 3; r < 6; ++r) exp_to_t1[out_codebook_21[r]] = static_cast<uint8_t>(r - 3);
    for (int r = 6; r < 21; ++r) exp_to_t2[out_codebook_21[r]] = static_cast<uint8_t>(r - 6);

    // Pass 2: Parallel per-tile Tier-0 packing + Tier-1 / Tier-2 / Tier-3 escape counts
    std::vector<int32_t> t1_cnt(num_tiles, 0);
    std::vector<int32_t> t2_cnt(num_tiles, 0);
    std::vector<int32_t> t3_cnt(num_tiles, 0);

    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int64_t tid = 0; tid < static_cast<int64_t>(num_tiles); ++tid) {
        const size_t r = static_cast<size_t>(tid) / tiles_per_row;
        const size_t t = static_cast<size_t>(tid) % tiles_per_row;
        const size_t k0 = t * TILE;
        const size_t k_pad_end = std::min(cols_pad, k0 + TILE);
        const size_t k_real_end = std::min(cols, k_pad_end);
        const uint16_t* w_row = w + r * cols;
        uint8_t* dst0 = out_tier0 + r * t0_row_bytes + (k0 >> 2);

        int32_t c1 = 0, c2 = 0, c3 = 0;
        const size_t full_real_end = k0 + ((k_real_end > k0 ? (k_real_end - k0) : 0) & ~size_t(3));
        size_t j = 0;
        for (size_t c = k0; c < full_real_end; c += 4, ++j) {
            uint8_t e0 = static_cast<uint8_t>((w_row[c + 0] >> 7) & 0xFFu);
            uint8_t e1 = static_cast<uint8_t>((w_row[c + 1] >> 7) & 0xFFu);
            uint8_t e2 = static_cast<uint8_t>((w_row[c + 2] >> 7) & 0xFFu);
            uint8_t e3 = static_cast<uint8_t>((w_row[c + 3] >> 7) & 0xFFu);
            uint8_t q0 = exp_to_t0[e0];
            uint8_t q1 = exp_to_t0[e1];
            uint8_t q2 = exp_to_t0[e2];
            uint8_t q3 = exp_to_t0[e3];
            dst0[j] = static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
            if (q0 == 3) { c1++; if (exp_to_t1[e0] == 3) { c2++; if (exp_to_t2[e0] == 15) c3++; } }
            if (q1 == 3) { c1++; if (exp_to_t1[e1] == 3) { c2++; if (exp_to_t2[e1] == 15) c3++; } }
            if (q2 == 3) { c1++; if (exp_to_t1[e2] == 3) { c2++; if (exp_to_t2[e2] == 15) c3++; } }
            if (q3 == 3) { c1++; if (exp_to_t1[e3] == 3) { c2++; if (exp_to_t2[e3] == 15) c3++; } }
        }
        for (size_t c = full_real_end; c < k_pad_end; c += 4, ++j) {
            uint8_t b = 0;
            for (size_t u = 0; u < 4; ++u) {
                if (c + u < k_real_end) {
                    uint8_t e = static_cast<uint8_t>((w_row[c + u] >> 7) & 0xFFu);
                    uint8_t q = exp_to_t0[e];
                    b |= static_cast<uint8_t>(q << (u * 2));
                    if (q == 3) { c1++; if (exp_to_t1[e] == 3) { c2++; if (exp_to_t2[e] == 15) c3++; } }
                }
            }
            dst0[j] = b;
        }
        t1_cnt[tid] = c1;
        t2_cnt[tid] = c2;
        t3_cnt[tid] = c3;
    }

    size_t total_t1 = 0, total_t2 = 0, total_t3 = 0;
    for (size_t tid = 0; tid < num_tiles; ++tid) {
        out_tile_t1_off[tid] = static_cast<int32_t>(total_t1);
        out_tile_t2_off[tid] = static_cast<int32_t>(total_t2);
        out_tile_t3_off[tid] = static_cast<int32_t>(total_t3);
        total_t1 += static_cast<size_t>(t1_cnt[tid]);
        total_t2 += static_cast<size_t>(t2_cnt[tid]);
        total_t3 += static_cast<size_t>(t3_cnt[tid]);
    }
    out_tile_t1_off[num_tiles] = static_cast<int32_t>(total_t1);
    out_tile_t2_off[num_tiles] = static_cast<int32_t>(total_t2);
    out_tile_t3_off[num_tiles] = static_cast<int32_t>(total_t3);

    // Trailing zero padding guarantees safe aligned 32-bit funnel-shift loads on GPU
    const size_t t1_bytes = (total_t1 > 0) ? (((total_t1 + 15) / 16) * 4 + 8) : 8;
    const size_t t2_bytes = (total_t2 > 0) ? (((total_t2 + 1) / 2) + 4) : 4;
    const size_t t3_bytes = (total_t3 > 0) ? (total_t3 + 4) : 4;

    uint8_t* t1_buf = static_cast<uint8_t*>(std::calloc(t1_bytes, 1));
    uint8_t* t2_buf = static_cast<uint8_t*>(std::calloc(t2_bytes, 1));
    uint8_t* t3_buf = static_cast<uint8_t*>(std::calloc(t3_bytes, 1));
    if (!t1_buf || !t2_buf || !t3_buf) {
        std::free(t1_buf);
        std::free(t2_buf);
        std::free(t3_buf);
        return -2;
    }

    // Pass 3: Parallel scatter of Tier-1/2/3 codes, then parallel bit-pack
    if (total_t1 > 0) {
        std::vector<uint8_t> t1_codes(total_t1);
        std::vector<uint8_t> t2_codes(total_t2);

        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int64_t tid = 0; tid < static_cast<int64_t>(num_tiles); ++tid) {
            if (t1_cnt[tid] == 0) continue;
            const size_t r = static_cast<size_t>(tid) / tiles_per_row;
            const size_t t = static_cast<size_t>(tid) % tiles_per_row;
            const size_t k0 = t * TILE;
            const size_t k_real_end = std::min(cols, k0 + TILE);
            const uint16_t* w_row = w + r * cols;
            size_t p1 = static_cast<size_t>(out_tile_t1_off[tid]);
            size_t p2 = static_cast<size_t>(out_tile_t2_off[tid]);
            size_t p3 = static_cast<size_t>(out_tile_t3_off[tid]);
            for (size_t c = k0; c < k_real_end; ++c) {
                uint8_t e = static_cast<uint8_t>((w_row[c] >> 7) & 0xFFu);
                if (exp_to_t0[e] == 3) {
                    uint8_t c1_code = exp_to_t1[e];
                    t1_codes[p1++] = c1_code;
                    if (c1_code == 3) {
                        uint8_t c2_code = exp_to_t2[e];
                        t2_codes[p2++] = c2_code;
                        if (c2_code == 15) {
                            t3_buf[p3++] = e;
                        }
                    }
                }
            }
        }

        const size_t t1_pack_bytes = (total_t1 + 3) / 4;
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int64_t j = 0; j < static_cast<int64_t>(t1_pack_bytes); ++j) {
            const size_t idx = static_cast<size_t>(j) * 4;
            uint8_t b = t1_codes[idx];
            if (idx + 1 < total_t1) b |= static_cast<uint8_t>(t1_codes[idx + 1] << 2);
            if (idx + 2 < total_t1) b |= static_cast<uint8_t>(t1_codes[idx + 2] << 4);
            if (idx + 3 < total_t1) b |= static_cast<uint8_t>(t1_codes[idx + 3] << 6);
            t1_buf[j] = b;
        }

        if (total_t2 > 0) {
            const size_t t2_pack_bytes = (total_t2 + 1) / 2;
            #pragma omp parallel for schedule(static) num_threads(nt)
            for (int64_t j = 0; j < static_cast<int64_t>(t2_pack_bytes); ++j) {
                const size_t idx = static_cast<size_t>(j) * 2;
                uint8_t lo = t2_codes[idx];
                uint8_t hi = (idx + 1 < total_t2) ? t2_codes[idx + 1] : 0;
                t2_buf[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    *out_tier1_ptr = t1_buf;
    *out_tier1_len = t1_bytes;
    *out_tier2_ptr = t2_buf;
    *out_tier2_len = t2_bytes;
    *out_tier3_ptr = t3_buf;
    *out_tier3_len = t3_bytes;
    return 0;
}

// Fast OpenMP C++17 encoder for MadZip-GPU12 (row-aligned 12-bit Nibble speed codec:
// 8-bit S+M + 4-bit top-15 exponent + <0.05% sparse 8-bit escape). Zero prefix sum on >95% of tiles.
int madzip_encode_gpu12(
    const uint16_t* w,
    size_t rows,
    size_t cols,
    int threads,
    uint8_t* out_codebook_15,
    uint8_t* out_sm,
    uint8_t* out_nibbles,
    int32_t* out_tile_esc_off,
    uint8_t** out_esc_ptr,
    size_t* out_esc_len
) {
    if (!out_codebook_15 || !out_esc_ptr || !out_esc_len) return -1;
    const size_t n = rows * cols;
    if (n == 0) {
        std::memset(out_codebook_15, 0, 15);
        if (out_tile_esc_off) out_tile_esc_off[0] = 0;
        uint8_t* eb = static_cast<uint8_t*>(std::calloc(4, 1));
        if (!eb) return -2;
        *out_esc_ptr = eb; *out_esc_len = 4;
        return 0;
    }
    if (!w || !out_sm || !out_nibbles || !out_tile_esc_off) return -1;

    constexpr size_t TILE = 1024;
    const size_t cols_pad = ((cols + 15) / 16) * 16;
    const size_t tiles_per_row = (cols_pad + TILE - 1) / TILE;
    const size_t num_tiles = rows * tiles_per_row;
    const size_t nib_row_bytes = cols_pad >> 1;

    int nt = threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
    if (n < 65536) nt = 1;
#else
    nt = 1;
#endif

    // Pass 1: Parallel histogram over real weights + coalesced S+M
    uint64_t hist[256] = {};
    #pragma omp parallel num_threads(nt)
    {
        uint64_t lhist[256] = {};
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
            const uint16_t* w_row = w + static_cast<size_t>(r) * cols;
            uint8_t* sm_row = out_sm + static_cast<size_t>(r) * cols_pad;
            for (size_t c = 0; c < cols; ++c) {
                uint16_t v = w_row[c];
                lhist[(v >> 7) & 0xFFu]++;
                sm_row[c] = static_cast<uint8_t>(((v >> 8) & 0x80u) | (v & 0x7Fu));
            }
            for (size_t c = cols; c < cols_pad; ++c) sm_row[c] = 0;
        }
        #pragma omp critical
        {
            for (int e = 0; e < 256; ++e) hist[e] += lhist[e];
        }
    }

    std::array<uint8_t, 256> order;
    for (int i = 0; i < 256; ++i) order[i] = static_cast<uint8_t>(i);
    std::stable_sort(order.begin(), order.end(), [&](uint8_t a, uint8_t b) {
        return hist[a] > hist[b];
    });
    for (int r = 0; r < 15; ++r) out_codebook_15[r] = order[r];

    uint8_t exp_to_nib[256];
    std::memset(exp_to_nib, 15, 256);
    for (int r = 0; r < 15; ++r) exp_to_nib[out_codebook_15[r]] = static_cast<uint8_t>(r);

    // Pass 2: Parallel nibble pack + per-tile escape counts
    std::vector<int32_t> esc_cnt(num_tiles, 0);
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int64_t tid = 0; tid < static_cast<int64_t>(num_tiles); ++tid) {
        const size_t r = static_cast<size_t>(tid) / tiles_per_row;
        const size_t t = static_cast<size_t>(tid) % tiles_per_row;
        const size_t k0 = t * TILE;
        const size_t k_pad_end = std::min(cols_pad, k0 + TILE);
        const size_t k_real_end = std::min(cols, k_pad_end);
        const uint16_t* w_row = w + r * cols;
        uint8_t* dst = out_nibbles + r * nib_row_bytes + (k0 >> 1);

        int32_t ce = 0;
        const size_t full_real_end = k0 + ((k_real_end > k0 ? (k_real_end - k0) : 0) & ~size_t(1));
        size_t j = 0;
        for (size_t c = k0; c < full_real_end; c += 2, ++j) {
            uint8_t q0 = exp_to_nib[(w_row[c + 0] >> 7) & 0xFFu];
            uint8_t q1 = exp_to_nib[(w_row[c + 1] >> 7) & 0xFFu];
            dst[j] = static_cast<uint8_t>(q0 | (q1 << 4));
            if (q0 == 15) ce++;
            if (q1 == 15) ce++;
        }
        for (size_t c = full_real_end; c < k_pad_end; c += 2, ++j) {
            uint8_t lo = 0, hi = 0;
            if (c < k_real_end) {
                lo = exp_to_nib[(w_row[c] >> 7) & 0xFFu];
                if (lo == 15) ce++;
            }
            if (c + 1 < k_real_end) {
                hi = exp_to_nib[(w_row[c + 1] >> 7) & 0xFFu];
                if (hi == 15) ce++;
            }
            dst[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
        esc_cnt[tid] = ce;
    }

    size_t total_esc = 0;
    for (size_t tid = 0; tid < num_tiles; ++tid) {
        out_tile_esc_off[tid] = static_cast<int32_t>(total_esc);
        total_esc += static_cast<size_t>(esc_cnt[tid]);
    }
    out_tile_esc_off[num_tiles] = static_cast<int32_t>(total_esc);

    const size_t esc_bytes = (total_esc > 0) ? (total_esc + 4) : 4;
    uint8_t* esc_buf = static_cast<uint8_t*>(std::calloc(esc_bytes, 1));
    if (!esc_buf) return -2;

    if (total_esc > 0) {
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int64_t tid = 0; tid < static_cast<int64_t>(num_tiles); ++tid) {
            if (esc_cnt[tid] == 0) continue;
            const size_t r = static_cast<size_t>(tid) / tiles_per_row;
            const size_t t = static_cast<size_t>(tid) % tiles_per_row;
            const size_t k0 = t * TILE;
            const size_t k_real_end = std::min(cols, k0 + TILE);
            const uint16_t* w_row = w + r * cols;
            size_t pe = static_cast<size_t>(out_tile_esc_off[tid]);
            for (size_t c = k0; c < k_real_end; ++c) {
                uint8_t e = static_cast<uint8_t>((w_row[c] >> 7) & 0xFFu);
                if (exp_to_nib[e] == 15) esc_buf[pe++] = e;
            }
        }
    }

    *out_esc_ptr = esc_buf;
    *out_esc_len = esc_bytes;
    return 0;
}

void madzip_free(void* ptr) {
    std::free(ptr);
}

} // extern "C"
