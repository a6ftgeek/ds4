// Packed-KV kernels and their host entry points for the ROCm path.
//
// ds4_deepseek41_cuda.cuh includes this file inside its HIP branch, after
// dsv41_has_floats/cuda_ok/cuda_decode_stream exist, and defines
// DS41_KV_PACK_HOST_OPS so the host wrappers are compiled there too. The device
// smoke test includes the same file to compile the kernels alone.
//
// One codec for GPU and host: the same inline functions the parity test proves
// bit-exact. Row-parallel packing (one thread per row) runs once per produced KV
// row, so the serial walk inside a row costs far less than the launch and the
// ring gates beside it. gather_unpack is the decode reader.

#ifndef DS4_ROCM_KV_PACK_CUH
#define DS4_ROCM_KV_PACK_CUH

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

#include <hip/hip_runtime.h>

#include "../ds4_kv_pack.h"

#define DS41_KV_PACK_WIDTH 512u

// dst rows are `ds41_kv_packed_row_bytes(1, 512)` apart; src rows are 512 floats
// apart and already carry the engine's quantized values.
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

#endif  // HIP kernels

#if defined(DS41_KV_PACK_HOST_OPS)

// Pack `rows` quantized FP32 rows from `src` into `dst` starting at `dst_row`.
// Returns 0 on any bounds or launch failure, like the rest of this TU.
extern "C" int ds4_gpu_dsv41_kv_pack_rows(ds4_gpu_tensor *dst, uint64_t dst_row,
                                          const ds4_gpu_tensor *src, uint32_t rows) {
    const uint32_t width = DS41_KV_PACK_WIDTH;
    const uint64_t per = ds41_kv_packed_row_bytes(1, width);
    if (!dst || !rows || !per || !dsv41_has_floats(src, (uint64_t)rows * width) ||
        dst->bytes < (dst_row + rows) * per) return 0;
    ds41_kv_pack_fp4_rows_kernel<<<rows, 1, 0, cuda_decode_stream()>>>(
        (const float *)src->ptr, (uint8_t *)dst->ptr + dst_row * per, width, rows);
    return cuda_ok(cudaGetLastError(), "V4.1 packed KV store");
}

// Gather `selected` rows (indices in `ids`, each < n_comp) out of the packed
// ring into FP32 rows in `out`. The packed counterpart of gather_kv.
extern "C" int ds4_gpu_dsv41_gather_kv_packed(ds4_gpu_tensor *out, const ds4_gpu_tensor *src,
                                              const ds4_gpu_tensor *ids, uint32_t n_comp,
                                              uint32_t selected) {
    const uint32_t width = DS41_KV_PACK_WIDTH;
    const uint64_t per = ds41_kv_packed_row_bytes(1, width);
    if (!out || !src || !ids || !n_comp || !selected || selected > 512u ||
        selected > n_comp || !per || src->bytes < (uint64_t)n_comp * per ||
        !dsv41_has_floats(out, (uint64_t)selected * width) ||
        !dsv41_has_floats(ids, selected)) return 0;
    ds41_kv_gather_unpack_fp4_kernel<<<(selected + 255u) / 256u, 256, 0, cuda_decode_stream()>>>(
        (const uint8_t *)src->ptr, (const uint32_t *)ids->ptr,
        (float *)out->ptr, width, n_comp, selected);
    return cuda_ok(cudaGetLastError(), "V4.1 packed KV gather");
}

// Unpack `rows` packed rows into a plain FP32 buffer (scratch, not a tensor).
// The batch attention wrappers use this to stage the compressed ring once, so
// every existing kernel branch keeps reading FP32 rows unchanged.
extern "C" int ds4_gpu_dsv41_kv_unpack_rows_into(float *dst, const ds4_gpu_tensor *src,
                                                 uint32_t rows, uint32_t width) {
    const uint64_t per = ds41_kv_packed_row_bytes(1, width);
    if (!dst || !src || !rows || !per || src->bytes < (uint64_t)rows * per) return 0;
    ds41_kv_unpack_fp4_rows_kernel<<<rows, 1, 0, cuda_decode_stream()>>>(
        (const uint8_t *)src->ptr, dst, width, rows);
    return cuda_ok(cudaGetLastError(), "V4.1 packed KV unpack");
}
#endif  // DS41_KV_PACK_HOST_OPS

#endif  // DS4_ROCM_KV_PACK_CUH
