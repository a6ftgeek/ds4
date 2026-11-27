// Packed-KV kernels for the ROCm path.
//
// Included from the ROCm translation unit, so the kernels and the host callers
// use one codec: the same inline functions the parity test proves bit-exact.
//
// Row-parallel: one thread per row walks the row's blocks. Packing runs once per
// produced KV row (prefill writes rows in batches, decode writes one), so the
// serial walk inside a row costs far less than the launch and the ring gates it
// sits beside. gather_unpack is the decode reader: it copies `count` selected
// rows out of the packed ring into the FP32 staging buffer the attention kernel
// already consumes.

#ifndef DS4_ROCM_KV_PACK_CUH
#define DS4_ROCM_KV_PACK_CUH

#if defined(__HIPCC__)

#include <hip/hip_runtime.h>

#include "../ds4_kv_pack.h"

// dst rows are `ds41_kv_packed_row_bytes(1, width)` apart; src rows are `width`
// floats apart and already carry the engine's quantized values.
__global__ static void ds41_kv_pack_fp4_rows_kernel(const float *src, uint8_t *dst,
                                                   uint32_t width, uint32_t rows) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    ds41_kv_pack_fp4_row(src + (uint64_t)r * width,
                         dst + (uint64_t)r * ds41_kv_packed_row_bytes(1, width), width);
}

__global__ static void ds41_kv_unpack_fp4_rows_kernel(const uint8_t *src, float *dst,
                                                     uint32_t width, uint32_t rows) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    ds41_kv_unpack_fp4_row(src + (uint64_t)r * ds41_kv_packed_row_bytes(1, width),
                           dst + (uint64_t)r * width, width);
}

// Gather `count` rows named by `indices` from the packed ring into FP32 rows.
// This is the packed replacement for ds4_gpu_dsv41_gather_kv.
__global__ static void ds41_kv_gather_unpack_fp4_kernel(const uint8_t *packed,
                                                       const uint32_t *indices,
                                                       float *dst, uint32_t width,
                                                       uint32_t n_comp, uint32_t count) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= count) return;
    const uint32_t row = indices[r];
    if (row >= n_comp) {
        // Out-of-range indices stay zero rather than reading another row.
        for (uint32_t d = 0; d < width; d++) dst[(uint64_t)r * width + d] = 0.0f;
        return;
    }
    ds41_kv_unpack_fp4_row(packed + (uint64_t)row * ds41_kv_packed_row_bytes(1, width),
                           dst + (uint64_t)r * width, width);
}

#endif  // __HIPCC__

#endif  // DS4_ROCM_KV_PACK_CUH
