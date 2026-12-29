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

void madzip_free(void* ptr) {
    std::free(ptr);
}

} // extern "C"
