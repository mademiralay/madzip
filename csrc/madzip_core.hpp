// madzip_core.hpp — Zero-Quantization Lossless BF16 Compression Engine (C++17 + OpenMP)
// Author: Muhammet Ali Demiralay (@mademiralay) & Antigravity (Gemini)
// License: Apache-2.0
//
// Core algorithm:
//  1) 12-bit Bit-Fusion: (cluster top-15 exponent x (M6, M5, M4, M0)) -> 1 byte symbol
//     Remaining 4 white-noise bits (Sign, M3, M2, M1) -> exact 4-bit nibble (2 weights/byte)
//  2) Model-Agnostic KL/Cross-Entropy Clustering on 512-weight stripes (K=4/8/16 codebooks)
//  3) 1st-Order Markov Cluster-ID rANS Coding
//  4) 8-Lane Independent Branchless 16-bit Renorm rANS + 63-bit Reciprocal Fast Encoder

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <omp.h>
#include <vector>

namespace madzip {

static constexpr uint32_t MAGIC_BLOCK = 0x345A444Du; // "MDZ4"
static constexpr uint32_t GROUP_W = 512;             // 64 x 8 weights
static constexpr int K_MAX = 16;
static constexpr uint32_t RANS_L = 1u << 16;
static constexpr int LANES = 8;

enum class Preset : int {
    ULTRA = 0, // K=4,  12-bit L1 LUT (fastest RAM decode ~1.5-1.7 GB/s)
    FAST  = 1, // K=8,  12-bit L1 LUT (balanced Pareto sweet spot)
    MAX   = 2  // K=16, 13-bit fused 64-bit LUT (tightest ratio ~34.2-34.3%)
};

struct ClusterModel {
    uint8_t num_top = 0;
    uint8_t rank_to_exp[15] = {};
    uint8_t exp_to_rank[256];
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint64_t rcp63[256] = {};
    uint16_t num_active = 0;
};

static inline void put_u16(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}
static inline void put_u32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}
static inline uint16_t get_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static inline uint32_t get_u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

static inline void normalize_freqs(
    const uint64_t counts[256],
    uint64_t total,
    uint32_t prob_scale,
    uint16_t freq[256],
    uint16_t start[256],
    uint64_t rcp63[256],
    uint16_t& num_active
) {
    std::memset(freq, 0, 256 * sizeof(uint16_t));
    std::memset(start, 0, 256 * sizeof(uint16_t));
    std::memset(rcp63, 0, 256 * sizeof(uint64_t));

    std::vector<int> active;
    active.reserve(256);
    for (int s = 0; s < 256; ++s) if (counts[s] > 0) active.push_back(s);

    if (active.empty()) {
        freq[0] = static_cast<uint16_t>(prob_scale - 1);
        freq[1] = 1;
        active = {0, 1};
    } else if (active.size() == 1) {
        int s0 = active[0];
        int s1 = (s0 == 0) ? 1 : 0;
        freq[s0] = static_cast<uint16_t>(prob_scale - 1);
        freq[s1] = 1;
        active = {std::min(s0, s1), std::max(s0, s1)};
    } else {
        int sum = 0;
        for (int s : active) {
            int f = static_cast<int>((static_cast<double>(counts[s]) * prob_scale) / static_cast<double>(total) + 0.5);
            if (f < 1) f = 1;
            if (f >= static_cast<int>(prob_scale)) f = static_cast<int>(prob_scale) - 1;
            freq[s] = static_cast<uint16_t>(f);
            sum += f;
        }
        if (sum != static_cast<int>(prob_scale)) {
            std::sort(active.begin(), active.end(), [&](int a, int b) { return counts[a] > counts[b]; });
            while (sum > static_cast<int>(prob_scale)) {
                bool ch = false;
                for (int s : active) {
                    if (freq[s] > 1 && sum > static_cast<int>(prob_scale)) { freq[s]--; sum--; ch = true; }
                }
                if (!ch) break;
            }
            while (sum < static_cast<int>(prob_scale)) {
                for (int s : active) {
                    if (freq[s] < prob_scale - 1 && sum < static_cast<int>(prob_scale)) { freq[s]++; sum++; }
                }
            }
        }
    }

    num_active = static_cast<uint16_t>(active.size());
    uint16_t cum = 0;
    for (int s = 0; s < 256; ++s) {
        uint16_t f = freq[s];
        if (f > 0) {
            start[s] = cum;
            cum += f;
            rcp63[s] = static_cast<uint64_t>(((__uint128_t(1) << 63) + f - 1) / f);
        }
    }
}

static inline void cluster_groups(
    const uint16_t* weights,
    uint64_t num_weights,
    int K,
    int em_iters,
    std::vector<uint8_t>& group_cid,
    int threads
) {
    uint64_t num_groups = (num_weights + GROUP_W - 1) / GROUP_W;
    group_cid.assign(num_groups, 0);
    if (K <= 1 || num_groups <= static_cast<uint64_t>(K)) {
        for (uint64_t g = 0; g < num_groups; ++g) group_cid[g] = static_cast<uint8_t>(g % K);
        return;
    }

    uint64_t g_exp[256] = {};
    for (uint64_t i = 0; i < num_weights; ++i) g_exp[(weights[i] >> 7) & 0xFFu]++;
    std::vector<int> ord;
    for (int e = 0; e < 256; ++e) if (g_exp[e] > 0) ord.push_back(e);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return g_exp[a] > g_exp[b]; });
    uint8_t g_map[256];
    std::memset(g_map, 15, sizeof(g_map));
    for (size_t r = 0; r < std::min<size_t>(15, ord.size()); ++r) g_map[ord[r]] = static_cast<uint8_t>(r);

    constexpr int F = 32;
    std::vector<uint16_t> hist(num_groups * F, 0);
    std::vector<std::pair<double, uint64_t>> keys(num_groups);

    omp_set_num_threads(threads);
    #pragma omp parallel for schedule(static)
    for (uint64_t g = 0; g < num_groups; ++g) {
        uint64_t s = g * GROUP_W;
        uint64_t e = std::min<uint64_t>(num_weights, s + GROUP_W);
        uint16_t* h = hist.data() + g * F;
        double sum_e = 0.0, sum_e2 = 0.0;
        for (uint64_t i = s; i < e; ++i) {
            uint16_t w = weights[i];
            uint8_t ev = static_cast<uint8_t>((w >> 7) & 0xFFu);
            uint8_t m6 = static_cast<uint8_t>((w >> 6) & 1u);
            h[(g_map[ev] << 1) | m6]++;
            double v = static_cast<double>(ev) + 0.35 * static_cast<double>(m6);
            sum_e += v;
            sum_e2 += v * v;
        }
        double inv = 1.0 / static_cast<double>(e - s);
        double mu = sum_e * inv;
        double var = std::max(0.0, sum_e2 * inv - mu * mu);
        keys[g] = {mu + 0.15 * std::sqrt(var), g};
    }

    std::sort(keys.begin(), keys.end());
    for (uint64_t rank = 0; rank < num_groups; ++rank) {
        int k = static_cast<int>((rank * K) / num_groups);
        if (k >= K) k = K - 1;
        group_cid[keys[rank].second] = static_cast<uint8_t>(k);
    }

    std::array<std::array<float, F>, K_MAX> neg_log_p;
    for (int iter = 0; iter < em_iters; ++iter) {
        uint64_t kc[K_MAX][F] = {};
        uint64_t ktot[K_MAX] = {};
        uint64_t kg_cnt[K_MAX] = {};
        for (uint64_t g = 0; g < num_groups; ++g) {
            int k = group_cid[g];
            kg_cnt[k]++;
            const uint16_t* h = hist.data() + g * F;
            for (int f = 0; f < F; ++f) { kc[k][f] += h[f]; ktot[k] += h[f]; }
        }
        for (int k = 0; k < K; ++k) {
            double denom = static_cast<double>(ktot[k]) + F * 0.5;
            for (int f = 0; f < F; ++f) {
                neg_log_p[k][f] = static_cast<float>(-std::log2((static_cast<double>(kc[k][f]) + 0.5) / denom));
            }
        }
        std::vector<float> g_cost(num_groups, 0.0f);
        #pragma omp parallel for schedule(static)
        for (uint64_t g = 0; g < num_groups; ++g) {
            const uint16_t* h = hist.data() + g * F;
            int best_k = 0;
            float best_cost = 1e30f;
            for (int k = 0; k < K; ++k) {
                if (ktot[k] == 0) continue;
                float cost = 0.0f;
                const float* nlp = neg_log_p[k].data();
                for (int f = 0; f < F; ++f) cost += static_cast<float>(h[f]) * nlp[f];
                if (cost < best_cost) { best_cost = cost; best_k = k; }
            }
            group_cid[g] = static_cast<uint8_t>(best_k);
            g_cost[g] = best_cost;
        }
        if (iter + 1 < em_iters) {
            for (int k = 0; k < K; ++k) {
                if (kg_cnt[k] == 0) {
                    uint64_t worst_g = static_cast<uint64_t>(std::max_element(g_cost.begin(), g_cost.end()) - g_cost.begin());
                    group_cid[worst_g] = static_cast<uint8_t>(k);
                    g_cost[worst_g] = 0.0f;
                }
            }
        }
    }
}

static inline std::vector<uint8_t> compress_cid_markov(const std::vector<uint8_t>& cids, int K) {
    static constexpr uint32_t CBITS = 12;
    static constexpr uint32_t CSCALE = 1u << CBITS;
    uint64_t cnt[K_MAX][256] = {};
    uint64_t tot[K_MAX] = {};
    for (size_t i = 0; i < cids.size(); ++i) {
        int prev = (i == 0) ? 0 : cids[i - 1];
        cnt[prev][cids[i]]++;
        tot[prev]++;
    }
    uint16_t freq[K_MAX][256], start[K_MAX][256];
    uint64_t rcp[K_MAX][256];
    for (int p = 0; p < K; ++p) {
        uint16_t na = 0;
        normalize_freqs(cnt[p], tot[p], CSCALE, freq[p], start[p], rcp[p], na);
    }

    std::vector<uint8_t> out;
    out.push_back(static_cast<uint8_t>(K));
    for (int p = 0; p < K; ++p) {
        for (int s = 0; s < K; ++s) put_u16(out, freq[p][s]);
    }
    uint32_t x = RANS_L;
    std::vector<uint16_t> rev;
    rev.reserve(cids.size() / 2 + 16);
    for (int64_t i = static_cast<int64_t>(cids.size()) - 1; i >= 0; --i) {
        int prev = (i == 0) ? 0 : cids[i - 1];
        uint8_t s = cids[i];
        uint32_t f = freq[prev][s], c = start[prev][s];
        if ((x >> 16) >= 16u * f) {
            rev.push_back(static_cast<uint16_t>(x & 0xFFFFu));
            x >>= 16;
        }
        uint32_t q = static_cast<uint32_t>((__uint128_t(x) * rcp[prev][s]) >> 63);
        x = (q << CBITS) + (x - q * f) + c;
    }
    put_u32(out, x);
    put_u32(out, static_cast<uint32_t>(rev.size()));
    size_t pos = out.size();
    out.resize(pos + rev.size() * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(out.data() + pos);
    for (size_t i = 0; i < rev.size(); ++i) dst[i] = rev[rev.size() - 1 - i];
    return out;
}

static inline const uint8_t* decompress_cid_markov(const uint8_t* p, uint64_t num_groups, std::vector<uint8_t>& cids) {
    static constexpr uint32_t CBITS = 12;
    static constexpr uint32_t CSCALE = 1u << CBITS;
    int K = *p++;
    uint16_t freq[K_MAX][K_MAX] = {}, start[K_MAX][K_MAX] = {};
    std::vector<uint8_t> cum2sym(static_cast<size_t>(K) * CSCALE);
    for (int pr = 0; pr < K; ++pr) {
        uint32_t cum = 0;
        uint8_t* c2s = cum2sym.data() + static_cast<size_t>(pr) * CSCALE;
        for (int s = 0; s < K; ++s) {
            freq[pr][s] = get_u16(p); p += 2;
            if (freq[pr][s] > 0) {
                start[pr][s] = static_cast<uint16_t>(cum);
                std::memset(c2s + cum, s, freq[pr][s]);
                cum += freq[pr][s];
            }
        }
    }
    uint32_t x = get_u32(p); p += 4;
    uint32_t nw = get_u32(p); p += 4;
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(p);
    p += static_cast<size_t>(nw) * 2;

    cids.resize(num_groups);
    int prev = 0;
    for (uint64_t i = 0; i < num_groups; ++i) {
        uint32_t slot = x & (CSCALE - 1);
        uint8_t s = cum2sym[static_cast<size_t>(prev) * CSCALE + slot];
        cids[i] = s;
        x = freq[prev][s] * (x >> CBITS) + (slot - start[prev][s]);
        if (x < RANS_L) x = (x << 16) | (*wp++);
        prev = s;
    }
    return p;
}

template <uint32_t PBITS>
static inline std::vector<uint8_t> compress_chunk_tpl(
    const uint16_t* weights,
    uint32_t count,
    const uint8_t* cids,
    uint32_t num_g,
    const std::array<ClusterModel, K_MAX>& models
) {
    static constexpr uint32_t PSCALE = 1u << PBITS;
    static constexpr uint32_t RENORM_K = RANS_L / PSCALE;

    std::unique_ptr<uint8_t[]> syms(new uint8_t[count]);
    std::vector<uint8_t> escapes;
    escapes.reserve(64);
    uint32_t nib_bytes = (count + 1) / 2;
    std::unique_ptr<uint8_t[]> nibs(new uint8_t[nib_bytes]);

    for (uint32_t g = 0; g < num_g; ++g) {
        const auto& M = models[cids[g]];
        uint32_t gs = g * GROUP_W;
        uint32_t ge = std::min<uint32_t>(count, gs + GROUP_W);
        uint32_t i = gs;
        for (; i + 1 < ge; i += 2) {
            uint16_t w0 = weights[i], w1 = weights[i + 1];
            uint8_t e0 = static_cast<uint8_t>((w0 >> 7) & 0xFFu);
            uint8_t e1 = static_cast<uint8_t>((w1 >> 7) & 0xFFu);
            uint8_t rk0 = M.exp_to_rank[e0], rk1 = M.exp_to_rank[e1];
            syms[i]     = static_cast<uint8_t>((rk0 << 4) | ((w0 >> 3) & 14u) | (w0 & 1u));
            syms[i + 1] = static_cast<uint8_t>((rk1 << 4) | ((w1 >> 3) & 14u) | (w1 & 1u));
            if (__builtin_expect(rk0 == 15, 0)) escapes.push_back(e0);
            if (__builtin_expect(rk1 == 15, 0)) escapes.push_back(e1);
            uint8_t n0 = static_cast<uint8_t>(((w0 >> 12) & 8u) | ((w0 >> 1) & 7u));
            uint8_t n1 = static_cast<uint8_t>(((w1 >> 12) & 8u) | ((w1 >> 1) & 7u));
            nibs[i >> 1] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
        if (i < ge) {
            uint16_t w0 = weights[i];
            uint8_t e0 = static_cast<uint8_t>((w0 >> 7) & 0xFFu);
            uint8_t rk0 = M.exp_to_rank[e0];
            syms[i] = static_cast<uint8_t>((rk0 << 4) | ((w0 >> 3) & 14u) | (w0 & 1u));
            if (rk0 == 15) escapes.push_back(e0);
            nibs[i >> 1] = static_cast<uint8_t>(((w0 >> 12) & 8u) | ((w0 >> 1) & 7u));
        }
    }

    uint32_t st[LANES];
    std::vector<uint16_t> rev16[LANES];
    for (int l = 0; l < LANES; ++l) {
        st[l] = RANS_L;
        rev16[l].reserve(count / 16 + 64);
    }

    for (int64_t g = static_cast<int64_t>(num_g) - 1; g >= 0; --g) {
        const auto& M = models[cids[g]];
        uint32_t gs = static_cast<uint32_t>(g) * GROUP_W;
        uint32_t ge = std::min<uint32_t>(count, gs + GROUP_W);
        for (int64_t i = static_cast<int64_t>(ge) - 1; i >= static_cast<int64_t>(gs); --i) {
            int l = static_cast<int>(i & 7);
            uint8_t sym = syms[i];
            uint32_t f = M.freq[sym];
            uint32_t c = M.start[sym];
            uint64_t rcp = M.rcp63[sym];
            uint32_t x = st[l];
            if ((x >> 16) >= RENORM_K * f) {
                rev16[l].push_back(static_cast<uint16_t>(x & 0xFFFFu));
                x >>= 16;
            }
            uint32_t q = static_cast<uint32_t>((__uint128_t(x) * rcp) >> 63);
            st[l] = (q << PBITS) + (x - q * f) + c;
        }
    }

    std::vector<uint8_t> out;
    out.reserve(nib_bytes + count / 2 + 256);
    put_u32(out, static_cast<uint32_t>(escapes.size()));
    if (!escapes.empty()) {
        size_t pos = out.size(); out.resize(pos + escapes.size());
        std::memcpy(out.data() + pos, escapes.data(), escapes.size());
    }
    for (int l = 0; l < LANES; ++l) put_u32(out, st[l]);
    for (int l = 0; l < LANES; ++l) put_u32(out, static_cast<uint32_t>(rev16[l].size()));
    for (int l = 0; l < LANES; ++l) {
        size_t nw = rev16[l].size();
        size_t pos = out.size(); out.resize(pos + nw * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(out.data() + pos);
        for (size_t k = 0; k < nw; ++k) dst[k] = rev16[l][nw - 1 - k];
    }
    size_t pos = out.size(); out.resize(pos + nib_bytes);
    std::memcpy(out.data() + pos, nibs.get(), nib_bytes);
    return out;
}

static inline bool decompress_chunk_12(
    const uint8_t* in,
    uint32_t count,
    const uint8_t* cids,
    uint32_t num_g,
    const uint32_t* luts,
    const uint16_t* sym2hi,
    uint16_t* out_weights
) {
    alignas(64) static constexpr uint16_t nib_to_bf16[16] = {
        0x0000, 0x0002, 0x0004, 0x0006, 0x0008, 0x000A, 0x000C, 0x000E,
        0x8000, 0x8002, 0x8004, 0x8006, 0x8008, 0x800A, 0x800C, 0x800E
    };

    const uint8_t* p = in;
    uint32_t num_escapes = get_u32(p); p += 4;
    const uint8_t* escapes = p; p += num_escapes;

    uint32_t x0 = get_u32(p); p += 4; uint32_t x1 = get_u32(p); p += 4;
    uint32_t x2 = get_u32(p); p += 4; uint32_t x3 = get_u32(p); p += 4;
    uint32_t x4 = get_u32(p); p += 4; uint32_t x5 = get_u32(p); p += 4;
    uint32_t x6 = get_u32(p); p += 4; uint32_t x7 = get_u32(p); p += 4;

    uint32_t nw[LANES];
    for (int l = 0; l < LANES; ++l) { nw[l] = get_u32(p); p += 4; }
    const uint16_t* lp[LANES];
    for (int l = 0; l < LANES; ++l) { lp[l] = reinterpret_cast<const uint16_t*>(p); p += static_cast<size_t>(nw[l]) * 2; }
    const uint8_t* nibs = p;

    const uint16_t *p0 = lp[0], *p1 = lp[1], *p2 = lp[2], *p3 = lp[3];
    const uint16_t *p4 = lp[4], *p5 = lp[5], *p6 = lp[6], *p7 = lp[7];
    uint32_t esc_pos = 0;

    #define DEC32(X, PTR, SYM, LUT)                                            \
        do {                                                                   \
            uint32_t e_ = (LUT)[(X) & 4095u];                                  \
            (SYM) = static_cast<uint8_t>(e_);                                  \
            (X) = ((e_ >> 8) & 4095u) * ((X) >> 12) + (e_ >> 20);              \
            uint32_t need_ = ((X) < RANS_L);                                   \
            uint16_t w_; std::memcpy(&w_, (PTR), 2);                           \
            (X) = need_ ? (((X) << 16) | static_cast<uint32_t>(w_)) : (X);     \
            (PTR) += need_;                                                    \
        } while (0)

    for (uint32_t g = 0; g < num_g; ++g) {
        int cid = cids[g];
        const uint32_t* lut = luts + static_cast<size_t>(cid) * 4096;
        const uint16_t* s2h = sym2hi + static_cast<size_t>(cid) * 256;
        uint32_t gs = g * GROUP_W;
        uint32_t ge = std::min<uint32_t>(count, gs + GROUP_W);
        uint32_t ge8 = gs + ((ge - gs) & ~7u);

        if (num_escapes == 0) {
            for (uint32_t i = gs; i < ge8; i += 8) {
                uint8_t s0, s1, s2, s3, s4, s5, s6, s7;
                DEC32(x0, p0, s0, lut); DEC32(x1, p1, s1, lut);
                DEC32(x2, p2, s2, lut); DEC32(x3, p3, s3, lut);
                DEC32(x4, p4, s4, lut); DEC32(x5, p5, s5, lut);
                DEC32(x6, p6, s6, lut); DEC32(x7, p7, s7, lut);
                uint32_t nb4; std::memcpy(&nb4, nibs + (i >> 1), 4);
                out_weights[i + 0] = s2h[s0] | nib_to_bf16[(nb4 >>  0) & 15u];
                out_weights[i + 1] = s2h[s1] | nib_to_bf16[(nb4 >>  4) & 15u];
                out_weights[i + 2] = s2h[s2] | nib_to_bf16[(nb4 >>  8) & 15u];
                out_weights[i + 3] = s2h[s3] | nib_to_bf16[(nb4 >> 12) & 15u];
                out_weights[i + 4] = s2h[s4] | nib_to_bf16[(nb4 >> 16) & 15u];
                out_weights[i + 5] = s2h[s5] | nib_to_bf16[(nb4 >> 20) & 15u];
                out_weights[i + 6] = s2h[s6] | nib_to_bf16[(nb4 >> 24) & 15u];
                out_weights[i + 7] = s2h[s7] | nib_to_bf16[(nb4 >> 28) & 15u];
            }
        } else {
            for (uint32_t i = gs; i < ge8; i += 8) {
                uint8_t ss[8];
                DEC32(x0, p0, ss[0], lut); DEC32(x1, p1, ss[1], lut);
                DEC32(x2, p2, ss[2], lut); DEC32(x3, p3, ss[3], lut);
                DEC32(x4, p4, ss[4], lut); DEC32(x5, p5, ss[5], lut);
                DEC32(x6, p6, ss[6], lut); DEC32(x7, p7, ss[7], lut);
                uint32_t nb4; std::memcpy(&nb4, nibs + (i >> 1), 4);
                for (int k = 0; k < 8; ++k) {
                    uint16_t h = s2h[ss[k]];
                    if (__builtin_expect(h >= 0x8000u, 0)) {
                        h = static_cast<uint16_t>((h & 0x7FFFu) | (static_cast<uint16_t>(escapes[esc_pos++]) << 7));
                    }
                    out_weights[i + k] = h | nib_to_bf16[(nb4 >> (4 * k)) & 15u];
                }
            }
        }
        if (ge8 < ge) {
            uint32_t st[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
            const uint16_t* ptrs[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
            for (uint32_t i = ge8; i < ge; ++i) {
                uint32_t l = i & 7; uint8_t s;
                DEC32(st[l], ptrs[l], s, lut);
                uint16_t h = s2h[s];
                if (h >= 0x8000u) h = static_cast<uint16_t>((h & 0x7FFFu) | (static_cast<uint16_t>(escapes[esc_pos++]) << 7));
                uint8_t nb = (i & 1u) ? (nibs[i >> 1] >> 4) : (nibs[i >> 1] & 15u);
                out_weights[i] = h | nib_to_bf16[nb];
            }
            x0 = st[0]; x1 = st[1]; x2 = st[2]; x3 = st[3];
            x4 = st[4]; x5 = st[5]; x6 = st[6]; x7 = st[7];
            p0 = ptrs[0]; p1 = ptrs[1]; p2 = ptrs[2]; p3 = ptrs[3];
            p4 = ptrs[4]; p5 = ptrs[5]; p6 = ptrs[6]; p7 = ptrs[7];
        }
    }
    #undef DEC32
    return true;
}

static inline bool decompress_chunk_13(
    const uint8_t* in,
    uint32_t count,
    const uint8_t* cids,
    uint32_t num_g,
    const uint64_t* luts,
    uint16_t* out_weights
) {
    alignas(64) static constexpr uint16_t nib_to_bf16[16] = {
        0x0000, 0x0002, 0x0004, 0x0006, 0x0008, 0x000A, 0x000C, 0x000E,
        0x8000, 0x8002, 0x8004, 0x8006, 0x8008, 0x800A, 0x800C, 0x800E
    };

    const uint8_t* p = in;
    uint32_t num_escapes = get_u32(p); p += 4;
    const uint8_t* escapes = p; p += num_escapes;

    uint32_t x0 = get_u32(p); p += 4; uint32_t x1 = get_u32(p); p += 4;
    uint32_t x2 = get_u32(p); p += 4; uint32_t x3 = get_u32(p); p += 4;
    uint32_t x4 = get_u32(p); p += 4; uint32_t x5 = get_u32(p); p += 4;
    uint32_t x6 = get_u32(p); p += 4; uint32_t x7 = get_u32(p); p += 4;

    uint32_t nw[LANES];
    for (int l = 0; l < LANES; ++l) { nw[l] = get_u32(p); p += 4; }
    const uint16_t* lp[LANES];
    for (int l = 0; l < LANES; ++l) { lp[l] = reinterpret_cast<const uint16_t*>(p); p += static_cast<size_t>(nw[l]) * 2; }
    const uint8_t* nibs = p;

    const uint16_t *p0 = lp[0], *p1 = lp[1], *p2 = lp[2], *p3 = lp[3];
    const uint16_t *p4 = lp[4], *p5 = lp[5], *p6 = lp[6], *p7 = lp[7];
    uint32_t esc_pos = 0;

    #define DEC64(X, PTR, HI, LUT)                                             \
        do {                                                                   \
            uint64_t e_ = (LUT)[(X) & 8191u];                                  \
            (HI) = static_cast<uint16_t>(e_);                                  \
            uint32_t f_ = static_cast<uint32_t>((e_ >> 16) & 0xFFFFu);         \
            uint32_t b_ = static_cast<uint32_t>(e_ >> 32);                     \
            (X) = f_ * ((X) >> 13) + b_;                                       \
            uint32_t need_ = ((X) < RANS_L);                                   \
            uint16_t w_; std::memcpy(&w_, (PTR), 2);                           \
            (X) = need_ ? (((X) << 16) | static_cast<uint32_t>(w_)) : (X);     \
            (PTR) += need_;                                                    \
        } while (0)

    for (uint32_t g = 0; g < num_g; ++g) {
        const uint64_t* lut = luts + static_cast<size_t>(cids[g]) * 8192;
        uint32_t gs = g * GROUP_W;
        uint32_t ge = std::min<uint32_t>(count, gs + GROUP_W);
        uint32_t ge8 = gs + ((ge - gs) & ~7u);

        if (num_escapes == 0) {
            for (uint32_t i = gs; i < ge8; i += 8) {
                uint16_t h0, h1, h2, h3, h4, h5, h6, h7;
                DEC64(x0, p0, h0, lut); DEC64(x1, p1, h1, lut);
                DEC64(x2, p2, h2, lut); DEC64(x3, p3, h3, lut);
                DEC64(x4, p4, h4, lut); DEC64(x5, p5, h5, lut);
                DEC64(x6, p6, h6, lut); DEC64(x7, p7, h7, lut);
                uint32_t nb4; std::memcpy(&nb4, nibs + (i >> 1), 4);
                out_weights[i + 0] = h0 | nib_to_bf16[(nb4 >>  0) & 15u];
                out_weights[i + 1] = h1 | nib_to_bf16[(nb4 >>  4) & 15u];
                out_weights[i + 2] = h2 | nib_to_bf16[(nb4 >>  8) & 15u];
                out_weights[i + 3] = h3 | nib_to_bf16[(nb4 >> 12) & 15u];
                out_weights[i + 4] = h4 | nib_to_bf16[(nb4 >> 16) & 15u];
                out_weights[i + 5] = h5 | nib_to_bf16[(nb4 >> 20) & 15u];
                out_weights[i + 6] = h6 | nib_to_bf16[(nb4 >> 24) & 15u];
                out_weights[i + 7] = h7 | nib_to_bf16[(nb4 >> 28) & 15u];
            }
        } else {
            for (uint32_t i = gs; i < ge8; i += 8) {
                uint16_t hs[8];
                DEC64(x0, p0, hs[0], lut); DEC64(x1, p1, hs[1], lut);
                DEC64(x2, p2, hs[2], lut); DEC64(x3, p3, hs[3], lut);
                DEC64(x4, p4, hs[4], lut); DEC64(x5, p5, hs[5], lut);
                DEC64(x6, p6, hs[6], lut); DEC64(x7, p7, hs[7], lut);
                uint32_t nb4; std::memcpy(&nb4, nibs + (i >> 1), 4);
                for (int k = 0; k < 8; ++k) {
                    uint16_t h = hs[k];
                    if (__builtin_expect(h >= 0x8000u, 0)) {
                        h = static_cast<uint16_t>((h & 0x7FFFu) | (static_cast<uint16_t>(escapes[esc_pos++]) << 7));
                    }
                    out_weights[i + k] = h | nib_to_bf16[(nb4 >> (4 * k)) & 15u];
                }
            }
        }
        if (ge8 < ge) {
            uint32_t st[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
            const uint16_t* ptrs[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
            for (uint32_t i = ge8; i < ge; ++i) {
                uint32_t l = i & 7; uint16_t h;
                DEC64(st[l], ptrs[l], h, lut);
                if (h >= 0x8000u) h = static_cast<uint16_t>((h & 0x7FFFu) | (static_cast<uint16_t>(escapes[esc_pos++]) << 7));
                uint8_t nb = (i & 1u) ? (nibs[i >> 1] >> 4) : (nibs[i >> 1] & 15u);
                out_weights[i] = h | nib_to_bf16[nb];
            }
            x0 = st[0]; x1 = st[1]; x2 = st[2]; x3 = st[3];
            x4 = st[4]; x5 = st[5]; x6 = st[6]; x7 = st[7];
            p0 = ptrs[0]; p1 = ptrs[1]; p2 = ptrs[2]; p3 = ptrs[3];
            p4 = ptrs[4]; p5 = ptrs[5]; p6 = ptrs[6]; p7 = ptrs[7];
        }
    }
    #undef DEC64
    return true;
}

static inline std::vector<uint8_t> compress_bf16_buffer(
    const uint8_t* raw,
    size_t nbytes,
    int threads,
    Preset preset
) {
    if (threads <= 0) threads = omp_get_max_threads();
    uint64_t num_weights = nbytes / 2;

    // Cok kucuk tamponlar icin ham saklama (flag = 0)
    if (num_weights < 256) {
        std::vector<uint8_t> out;
        out.reserve(14 + nbytes);
        put_u32(out, MAGIC_BLOCK);
        uint64_t nb64 = nbytes;
        size_t po = out.size(); out.resize(po + 8); std::memcpy(out.data() + po, &nb64, 8);
        out.push_back(0); // K=0 -> verbatim raw fallback
        out.push_back(0);
        size_t p = out.size(); out.resize(p + nbytes);
        if (nbytes > 0) std::memcpy(out.data() + p, raw, nbytes);
        return out;
    }

    int K = (preset == Preset::MAX) ? 16 : ((preset == Preset::ULTRA) ? 4 : 8);
    int pbits = (preset == Preset::MAX) ? 13 : 12;
    uint32_t prob_scale = 1u << pbits;

    const uint16_t* weights = reinterpret_cast<const uint16_t*>(raw);
    uint64_t num_groups = (num_weights + GROUP_W - 1) / GROUP_W;
    if (num_groups < static_cast<uint64_t>(K)) K = std::max(1, static_cast<int>(num_groups));

    std::vector<uint8_t> group_cid;
    cluster_groups(weights, num_weights, K, (preset == Preset::MAX ? 7 : 4), group_cid, threads);

    std::array<ClusterModel, K_MAX> models;
    uint64_t k_exp_cnt[K_MAX][256] = {};
    for (uint64_t g = 0; g < num_groups; ++g) {
        int k = group_cid[g];
        uint64_t s = g * GROUP_W, e = std::min<uint64_t>(num_weights, s + GROUP_W);
        for (uint64_t i = s; i < e; ++i) k_exp_cnt[k][(weights[i] >> 7) & 0xFFu]++;
    }
    for (int k = 0; k < K; ++k) {
        std::vector<int> ord;
        for (int e = 0; e < 256; ++e) if (k_exp_cnt[k][e] > 0) ord.push_back(e);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return k_exp_cnt[k][a] > k_exp_cnt[k][b]; });
        models[k].num_top = static_cast<uint8_t>(std::min<size_t>(15, ord.size()));
        std::memset(models[k].exp_to_rank, 15, 256);
        for (uint8_t r = 0; r < models[k].num_top; ++r) {
            models[k].rank_to_exp[r] = static_cast<uint8_t>(ord[r]);
            models[k].exp_to_rank[ord[r]] = r;
        }
    }

    uint64_t k_sym_cnt[K_MAX][256] = {};
    uint64_t k_tot[K_MAX] = {};
    for (uint64_t g = 0; g < num_groups; ++g) {
        int k = group_cid[g];
        const auto& M = models[k];
        uint64_t s = g * GROUP_W, e = std::min<uint64_t>(num_weights, s + GROUP_W);
        for (uint64_t i = s; i < e; ++i) {
            uint16_t w = weights[i];
            uint8_t rk = M.exp_to_rank[(w >> 7) & 0xFFu];
            uint8_t m4 = static_cast<uint8_t>(((w >> 3) & 14u) | (w & 1u));
            k_sym_cnt[k][(rk << 4) | m4]++;
        }
        k_tot[k] += (e - s);
    }
    for (int k = 0; k < K; ++k) {
        normalize_freqs(k_sym_cnt[k], k_tot[k], prob_scale, models[k].freq, models[k].start, models[k].rcp63, models[k].num_active);
    }

    auto cid_comp = compress_cid_markov(group_cid, K);

    uint32_t target_chunks = 32;
    uint32_t chunk_groups = static_cast<uint32_t>((num_groups + target_chunks - 1) / target_chunks);
    if (chunk_groups < 1) chunk_groups = 1;
    uint32_t num_chunks = static_cast<uint32_t>((num_groups + chunk_groups - 1) / chunk_groups);
    std::vector<std::vector<uint8_t>> chunks(num_chunks);

    omp_set_num_threads(threads);
    #pragma omp parallel for schedule(dynamic)
    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint64_t g_start = static_cast<uint64_t>(c) * chunk_groups;
        uint32_t g_cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_groups, num_groups - g_start));
        uint64_t w_start = g_start * GROUP_W;
        uint32_t w_cnt = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(g_cnt) * GROUP_W, num_weights - w_start));
        if (pbits == 12) chunks[c] = compress_chunk_tpl<12>(weights + w_start, w_cnt, group_cid.data() + g_start, g_cnt, models);
        else chunks[c] = compress_chunk_tpl<13>(weights + w_start, w_cnt, group_cid.data() + g_start, g_cnt, models);
    }

    std::vector<uint8_t> out;
    size_t total_est = 32768 + cid_comp.size();
    for (const auto& ch : chunks) total_est += ch.size();
    out.reserve(total_est);

    put_u32(out, MAGIC_BLOCK);
    uint64_t orig_u64 = nbytes;
    size_t po = out.size(); out.resize(po + 8); std::memcpy(out.data() + po, &orig_u64, 8);
    out.push_back(static_cast<uint8_t>(K));
    out.push_back(static_cast<uint8_t>(pbits));
    put_u32(out, chunk_groups);
    put_u32(out, num_chunks);

    for (int k = 0; k < K; ++k) {
        out.push_back(models[k].num_top);
        for (uint8_t r = 0; r < models[k].num_top; ++r) out.push_back(models[k].rank_to_exp[r]);
        out.push_back(static_cast<uint8_t>(models[k].num_active - 1));
        for (int s = 0; s < 256; ++s) {
            if (models[k].freq[s] > 0) {
                out.push_back(static_cast<uint8_t>(s));
                put_u16(out, models[k].freq[s]);
            }
        }
    }
    size_t pc = out.size(); out.resize(pc + cid_comp.size());
    std::memcpy(out.data() + pc, cid_comp.data(), cid_comp.size());
    for (uint32_t c = 0; c < num_chunks; ++c) put_u32(out, static_cast<uint32_t>(chunks[c].size()));
    for (uint32_t c = 0; c < num_chunks; ++c) {
        size_t pos = out.size(); out.resize(pos + chunks[c].size());
        std::memcpy(out.data() + pos, chunks[c].data(), chunks[c].size());
    }
    if (nbytes & 1) out.push_back(raw[nbytes - 1]);

    // Garanti kurali: eger sikistirilmis hali ham halinden buyukse (orn. saf rastgele veri) ham sakla!
    if (out.size() >= nbytes + 14) {
        std::vector<uint8_t> fb;
        fb.reserve(14 + nbytes);
        put_u32(fb, MAGIC_BLOCK);
        size_t p2 = fb.size(); fb.resize(p2 + 8); std::memcpy(fb.data() + p2, &orig_u64, 8);
        fb.push_back(0);
        fb.push_back(0);
        size_t p3 = fb.size(); fb.resize(p3 + nbytes);
        std::memcpy(fb.data() + p3, raw, nbytes);
        return fb;
    }
    return out;
}

static inline uint64_t peek_orig_size(const uint8_t* comp, size_t csize) {
    if (csize < 14 || get_u32(comp) != MAGIC_BLOCK) return 0;
    uint64_t orig = 0;
    std::memcpy(&orig, comp + 4, 8);
    return orig;
}

// Note: comp buffer MUST have at least 32 bytes readable padding (or we copy/pad safely).
static inline bool decompress_bf16_buffer(
    const uint8_t* comp_in,
    size_t csize,
    uint8_t* out_raw,
    size_t out_capacity,
    uint64_t& orig_bytes_out,
    int threads
) {
    if (threads <= 0) threads = omp_get_max_threads();
    if (csize < 14 || get_u32(comp_in) != MAGIC_BLOCK) return false;
    uint64_t orig_bytes = 0;
    std::memcpy(&orig_bytes, comp_in + 4, 8);
    orig_bytes_out = orig_bytes;
    if (orig_bytes > out_capacity) return false;

    int K = comp_in[12];
    int pbits = comp_in[13];
    if (K == 0) {
        if (csize < 14 + orig_bytes) return false;
        if (orig_bytes > 0) std::memcpy(out_raw, comp_in + 14, orig_bytes);
        return true;
    }

    // Guvenli 32-bayt kuyruk dolgulu tampon (speculative 2-bayt/4-bayt okumalari icin)
    std::unique_ptr<uint8_t[]> padded(new uint8_t[csize + 32]);
    std::memcpy(padded.get(), comp_in, csize);
    std::memset(padded.get() + csize, 0, 32);
    const uint8_t* comp = padded.get();
    const uint8_t* p = comp + 14;

    if (csize < 22) return false;
    uint32_t chunk_groups = get_u32(p); p += 4;
    uint32_t num_chunks = get_u32(p); p += 4;

    uint64_t num_weights = orig_bytes / 2;
    uint64_t num_groups = (num_weights + GROUP_W - 1) / GROUP_W;

    std::unique_ptr<uint32_t[]> luts12;
    std::unique_ptr<uint16_t[]> sym2hi12;
    std::unique_ptr<uint64_t[]> luts13;

    if (pbits == 12) {
        luts12.reset(new uint32_t[static_cast<size_t>(K) * 4096]);
        sym2hi12.reset(new uint16_t[static_cast<size_t>(K) * 256]);
    } else if (pbits == 13) {
        luts13.reset(new uint64_t[static_cast<size_t>(K) * 8192]);
    } else {
        return false;
    }

    for (int k = 0; k < K; ++k) {
        uint8_t num_top = *p++;
        uint8_t rank_to_exp[15] = {};
        std::memcpy(rank_to_exp, p, num_top); p += num_top;
        uint16_t s2h[256];
        for (int rk = 0; rk < 15; ++rk) {
            uint16_t ebits = static_cast<uint16_t>(rank_to_exp[rk]) << 7;
            for (int m4 = 0; m4 < 16; ++m4) s2h[(rk << 4) | m4] = static_cast<uint16_t>(ebits | ((m4 & 14) << 3) | (m4 & 1));
        }
        for (int m4 = 0; m4 < 16; ++m4) s2h[240 | m4] = static_cast<uint16_t>(0x8000u | ((m4 & 14) << 3) | (m4 & 1));

        int num_active = static_cast<int>(*p++) + 1;
        uint16_t freqs[256] = {};
        for (int t = 0; t < num_active; ++t) {
            uint8_t sym = *p++;
            freqs[sym] = get_u16(p); p += 2;
        }
        if (pbits == 12) {
            std::memcpy(sym2hi12.get() + static_cast<size_t>(k) * 256, s2h, sizeof(s2h));
            uint32_t* lut = luts12.get() + static_cast<size_t>(k) * 4096;
            uint32_t cum = 0;
            for (int s = 0; s < 256; ++s) {
                uint32_t f = freqs[s];
                if (f > 0) {
                    uint32_t base = static_cast<uint32_t>(s) | (f << 8);
                    for (uint32_t b = 0; b < f; ++b) lut[cum + b] = base | (b << 20);
                    cum += f;
                }
            }
        } else {
            uint64_t* lut = luts13.get() + static_cast<size_t>(k) * 8192;
            uint32_t cum = 0;
            for (int s = 0; s < 256; ++s) {
                uint32_t f = freqs[s];
                if (f > 0) {
                    uint64_t base = static_cast<uint64_t>(s2h[s]) | (static_cast<uint64_t>(f) << 16);
                    for (uint32_t b = 0; b < f; ++b) lut[cum + b] = base | (static_cast<uint64_t>(b) << 32);
                    cum += f;
                }
            }
        }
    }

    std::vector<uint8_t> group_cid;
    p = decompress_cid_markov(p, num_groups, group_cid);

    std::vector<uint32_t> sizes(num_chunks);
    std::vector<size_t> offsets(num_chunks);
    for (uint32_t c = 0; c < num_chunks; ++c) { sizes[c] = get_u32(p); p += 4; }
    size_t cur = static_cast<size_t>(p - comp);
    for (uint32_t c = 0; c < num_chunks; ++c) { offsets[c] = cur; cur += sizes[c]; }

    uint16_t* out_w = reinterpret_cast<uint16_t*>(out_raw);
    bool ok = true;
    omp_set_num_threads(threads);
    #pragma omp parallel for schedule(dynamic) reduction(&&:ok)
    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint64_t g_start = static_cast<uint64_t>(c) * chunk_groups;
        uint32_t g_cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_groups, num_groups - g_start));
        uint64_t w_start = g_start * GROUP_W;
        uint32_t w_cnt = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(g_cnt) * GROUP_W, num_weights - w_start));
        bool r = (pbits == 12)
            ? decompress_chunk_12(comp + offsets[c], w_cnt, group_cid.data() + g_start, g_cnt, luts12.get(), sym2hi12.get(), out_w + w_start)
            : decompress_chunk_13(comp + offsets[c], w_cnt, group_cid.data() + g_start, g_cnt, luts13.get(), out_w + w_start);
        if (!r) ok = false;
    }
    if (!ok) return false;
    if (orig_bytes & 1) out_raw[orig_bytes - 1] = comp[cur];
    return true;
}

} // namespace madzip
