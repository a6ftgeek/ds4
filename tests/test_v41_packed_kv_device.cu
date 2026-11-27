/*
 * Device-side smoke test for the packed KV codec.
 *
 * The kernels that will read and write packed rows include ds4_kv_pack.h and
 * call the same inline functions the host parity test exercises. This file
 * proves the header compiles for the GPU and that a device call produces the
 * identical bytes a host call produces.
 *
 * Build (no link against the engine, no GPU required for the compile):
 *   hipcc -x hip -O2 -std=c++17 -c tests/test_v41_packed_kv_device.cu -o /tmp/kvdev.o
 * Run (needs a HIP device):
 *   hipcc ... -o /tmp/kvdev && /tmp/kvdev
 */
#include <cstdio>
#include <cstdint>
#include <cstring>

#include "../ds4_kv_pack.h"
#if defined(__HIPCC__)
#include "../rocm/ds4_rocm_kv_pack.cuh"
/* Reference the production kernels so this TU compiles them. */
static void *kg_kernel_refs[] = {
    (void *)ds41_kv_pack_fp4_rows_kernel,
    (void *)ds41_kv_unpack_fp4_rows_kernel,
    (void *)ds41_kv_gather_unpack_fp4_kernel,
};
#endif

#define WIDTH 512u

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>

__global__ void pack_rows_kernel(const float *rows, uint8_t *packed, int count) {
    const int r = blockIdx.x;
    if (r >= count) return;
    ds41_kv_pack_fp4_row(rows + (size_t)r * WIDTH, packed + (size_t)r * ds41_kv_packed_row_bytes(1, WIDTH), WIDTH);
}

__global__ void unpack_rows_kernel(const uint8_t *packed, float *rows, int count) {
    const int r = blockIdx.x;
    if (r >= count) return;
    ds41_kv_unpack_fp4_row(packed + (size_t)r * ds41_kv_packed_row_bytes(1, WIDTH), rows + (size_t)r * WIDTH, WIDTH);
}
#endif

static uint64_t rng = 0x243F6A8885A308D3ull;

static float rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return ((float)(int32_t)(uint32_t)(rng >> 32)) / 2147483648.0f;
}

int main(void) {
#if defined(__HIPCC__)
    (void)kg_kernel_refs;
#endif
    const int rows = 8;
    const uint64_t row_bytes = ds41_kv_packed_row_bytes(1, WIDTH);
    static float host[rows * WIDTH];
    static float host_rt[rows * WIDTH];
    static uint8_t host_packed[rows * WIDTH];

    for (int i = 0; i < rows * (int)WIDTH; i++) host[i] = rnd() * 512.0f;

    printf("device codec smoke\n");
#if defined(__HIPCC__)
    float *dev_in = nullptr;
    float *dev_out = nullptr;
    uint8_t *dev_packed = nullptr;
    const size_t row_floats = (size_t)rows * WIDTH;
    if (hipMalloc((void **)&dev_in, row_floats * sizeof(float)) != hipSuccess ||
        hipMalloc((void **)&dev_out, row_floats * sizeof(float)) != hipSuccess ||
        hipMalloc((void **)&dev_packed, (size_t)rows * row_bytes) != hipSuccess) {
        printf("FAIL: hipMalloc\n");
        return 1;
    }
    (void)hipMemcpy(dev_in, host, row_floats * sizeof(float), hipMemcpyHostToDevice);
    pack_rows_kernel<<<rows, 1>>>(dev_in, dev_packed, rows);
    if (hipDeviceSynchronize() != hipSuccess) { printf("FAIL: pack kernel\n"); return 1; }
    unpack_rows_kernel<<<rows, 1>>>(dev_packed, dev_out, rows);
    if (hipDeviceSynchronize() != hipSuccess) { printf("FAIL: unpack kernel\n"); return 1; }
    (void)hipMemcpy(host_rt, dev_out, row_floats * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(host_packed, dev_packed, (size_t)rows * row_bytes, hipMemcpyDeviceToHost);
    (void)hipFree(dev_in); (void)hipFree(dev_out); (void)hipFree(dev_packed);

    /* the device path must equal the host path byte for byte */
    static uint8_t cpu_packed[rows * WIDTH];
    static float cpu_rt[rows * WIDTH];
    for (int r = 0; r < rows; r++) {
        ds41_kv_pack_fp4_row(host + (size_t)r * WIDTH, cpu_packed + (size_t)r * row_bytes, WIDTH);
        ds41_kv_unpack_fp4_row(cpu_packed + (size_t)r * row_bytes, cpu_rt + (size_t)r * WIDTH, WIDTH);
    }
    int diffs = 0;
    for (size_t i = 0; i < (size_t)rows * row_bytes; i++) {
        if (host_packed[i] != cpu_packed[i]) diffs++;
    }
    for (size_t i = 0; i < row_floats; i++) {
        uint32_t a, b;
        memcpy(&a, &host_rt[i], 4);
        memcpy(&b, &cpu_rt[i], 4);
        if (a != b) diffs++;
    }
    printf("  device vs host packed bytes+floats: %s (%d diffs)\n", diffs ? "FAIL" : "PASS", diffs);
    return diffs ? 1 : 0;
#else
    printf("  compiled without HIP: header is host-only here\n");
    return 0;
#endif
}
