// madzip_capi.cpp — Clean C ABI for Python ctypes / Rust / C integration
#include "madzip_core.hpp"
#include <cstdlib>
#include <cstring>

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

void madzip_free(void* ptr) {
    std::free(ptr);
}

} // extern "C"
