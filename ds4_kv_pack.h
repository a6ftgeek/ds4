/*
 * Packed DeepSeek-V4.1 KV rows (Phase 1 groundwork).
 *
 * Today the engine rounds KV rows to FP4/FP8 precision and then stores every
 * value in a 32-bit float slot:
 *
 *   dsv41_quantize_kernel (ds4.c)  ->  x[i] = bf16(round(v/scale) * scale)
 *   compressed ring                ->  cap * 512 * 4 bytes
 *   index ring                     ->  cap * 128 * 4 bytes
 *
 * The stored float carries only 4 or 8 significant bits, so a row can hold the
 * (scale, code) pair instead and reconstruct the identical float on read:
 *
 *   unpack(scale, code) = bf16(table[code] * scale)
 *
 * which is exactly the expression the current kernel evaluates. The packing is
 * therefore lossless with respect to today's semantics - not merely "within
 * tolerance".
 *
 * Written bits per block:
 *
 *   FP4 block (16 values): 1 x E4M3 scale + 16 x 4-bit E2M1 codes = 9 bytes
 *   FP8 block (32 values): 1 x E8M0 scale + 32 x 8-bit E4M3 codes = 33 bytes
 *
 * The scale itself is stored in the same narrow format the kernel derives it
 * from, so no precision is lost there either.
 *
 * This header is self-contained C99: the engine includes it, and
 * tests/test_v41_packed_kv.c compiles it alone to prove the round trip.
 */
#ifndef DS4_KV_PACK_H
#define DS4_KV_PACK_H

#include <math.h>
#include <stdint.h>
#include <string.h>   /* host-only builds; device bodies avoid mem* */

/* The engine compiles this header for both the host and the GPU: the kernels
 * write and read packed rows with the very same functions the parity test
 * exercises, so there is one implementation of the layout, not two. */
#if defined(__HIPCC__) || defined(__CUDACC__)
#define DS41_KV_HD __host__ __device__ inline
#else
#define DS41_KV_HD static inline
#endif

/* ---- shared rounding primitives (mirror ds4.c) ---------------------------- */

DS41_KV_HD float ds41_kv_bf16(float x) {
    /* union punning: memcpy is a host function and HIP rejects it in a
     * __host__ __device__ body. */
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t bits = v.u;
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    }
    v.u = bits & 0xffff0000u;
    return v.f;
}

/* E4M3 value table: exp 0 is subnormal, exp 15 is the 448 clamp. */
DS41_KV_HD float ds41_kv_e4m3_value(int i) {
    static const float exp_scale[16] = {
        0.0f, 0.015625f, 0.03125f, 0.0625f,
        0.125f, 0.25f, 0.5f, 1.0f,
        2.0f, 4.0f, 8.0f, 16.0f,
        32.0f, 64.0f, 128.0f, 256.0f,
    };
    const int ex = (i >> 3) & 0x0f;
    const int mant = i & 0x07;
    return ex == 0
        ? (float)mant * 0.001953125f
        : (1.0f + (float)mant * 0.125f) * exp_scale[ex];
}

/* Nearest E4M3 magnitude index for |x| (the encode half of ds4's CPU helper). */
DS41_KV_HD int ds41_kv_e4m3_index(float x) {
    const float ax = fminf(fabsf(x), 448.0f);
    int lo = 0;
    int hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (ds41_kv_e4m3_value(mid) <= ax) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    int best = lo;
    if (best < 126) {
        const float best_diff = fabsf(ax - ds41_kv_e4m3_value(best));
        const float next_diff = fabsf(ax - ds41_kv_e4m3_value(best + 1));
        if (next_diff < best_diff ||
            (next_diff == best_diff && ((best + 1) & 1) == 0 && (best & 1) != 0)) {
            best++;
        }
    }
    return best;
}

/* Nearest representable E4M3 value, sign preserved. */
DS41_KV_HD float ds41_kv_e4m3_round(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    return sign * ds41_kv_e4m3_value(ds41_kv_e4m3_index(x));
}

/* E2M1 magnitudes: 0, .5, 1, 1.5, 2, 3, 4, 6. */
DS41_KV_HD float ds41_kv_e2m1_value(int i) {
    static const float values[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return values[i & 7];
}

/* Nearest E2M1 index for |x| (the encode half of ds4's CPU helper). */
DS41_KV_HD int ds41_kv_e2m1_index(float x) {
    const float ax = fminf(fabsf(x), 6.0f);
    int best = 0;
    float best_diff = fabsf(ax - ds41_kv_e2m1_value(0));
    for (int i = 1; i < 8; i++) {
        const float diff = fabsf(ax - ds41_kv_e2m1_value(i));
        if (diff < best_diff || (diff == best_diff && (i & 1) == 0 && (best & 1) != 0)) {
            best = i;
            best_diff = diff;
        }
    }
    return best;
}

DS41_KV_HD float ds41_kv_e2m1_round(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    return sign * ds41_kv_e2m1_value(ds41_kv_e2m1_index(x));
}

/* pow2 ceiling used by the E8M0-scaled paths. */
DS41_KV_HD float ds41_kv_pow2_ceil(float x) {
    return ldexpf(1.0f, (int)ceilf(log2f(x)));
}

/* IEEE sign bit.  signbit() is not usable here: the engine builds with
 * -ffast-math, which implies -fno-signed-zeros and lets the compiler fold
 * signbit(-0.0f) to false.  The packed code must reproduce -0.0 exactly. */
DS41_KV_HD int ds41_kv_sign_bit(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return (int)(v.u >> 31u) & 1;
}

/* ---- layout -------------------------------------------------------------- */

#define DS41_KV_FP4_BLOCK 16
#define DS41_KV_FP8_BLOCK 32

/* Bytes one row occupies when packed. */
DS41_KV_HD uint64_t ds41_kv_packed_row_bytes(int fp4, uint32_t width) {
    const uint32_t block = fp4 ? DS41_KV_FP4_BLOCK : DS41_KV_FP8_BLOCK;
    if (width == 0 || (width % block) != 0) return 0;
    const uint32_t blocks = width / block;
    /* 1 scale byte + block * (4-bit or 8-bit) codes */
    return (uint64_t)blocks * (1u + (fp4 ? block / 2u : block));
}

/* ---- FP4 compressed rows: E4M3 scale, E2M1 nibbles ------------------------ */

/*
 * Pack one row that is already in the engine's quantized float form OR the raw
 * float form; the scale is derived from the block peak the same way the kernel
 * derives it, so packing raw and packing already-rounded input agree.
 */
DS41_KV_HD void ds41_kv_pack_fp4_row(const float *src, uint8_t *dst, uint32_t width) {
    const uint32_t blocks = width / DS41_KV_FP4_BLOCK;
    for (uint32_t b = 0; b < blocks; b++) {
        const float *row = src + (uint64_t)b * DS41_KV_FP4_BLOCK;
        float peak = 0.0f;
        for (uint32_t i = 0; i < DS41_KV_FP4_BLOCK; i++) {
            const float v = fabsf(ds41_kv_bf16(row[i]));
            if (v > peak) peak = v;
        }
        /* Same expression as dsv41_quantize_kernel: the scale is itself an
         * E4M3 value of max(peak, 6/512) / 6. */
        const float scale = ds41_kv_e4m3_round(fmaxf(peak, 0.01171875f) / 6.0f);
        uint8_t *codes = dst + (uint64_t)b * 9u + 1u;
        for (int k = 0; k < 8; k++) codes[k] = 0;
        for (uint32_t i = 0; i < DS41_KV_FP4_BLOCK; i++) {
            const float v = ds41_kv_bf16(row[i]);
            const int q = ds41_kv_e2m1_index(fabsf(v) / scale);
            const int sign = ds41_kv_sign_bit(v);
            const uint8_t nibble = (uint8_t)((sign << 3) | (q & 0x07));
            codes[i >> 1] |= (uint8_t)((i & 1) ? (nibble << 4) : nibble);
        }
        /* Store the scale as an E4M3 code; index() inverts the table exactly. */
        dst[(uint64_t)b * 9u] = (uint8_t)ds41_kv_e4m3_index(scale);
    }
}

DS41_KV_HD float ds41_kv_e4m3_from_index(int index) {
    return ds41_kv_e4m3_value(index & 0x7f);
}

DS41_KV_HD void ds41_kv_unpack_fp4_row(const uint8_t *src, float *dst, uint32_t width) {
    const uint32_t blocks = width / DS41_KV_FP4_BLOCK;
    for (uint32_t b = 0; b < blocks; b++) {
        const float scale = ds41_kv_e4m3_from_index(src[(uint64_t)b * 9u]);
        const uint8_t *codes = src + (uint64_t)b * 9u + 1u;
        for (uint32_t i = 0; i < DS41_KV_FP4_BLOCK; i++) {
            const uint8_t byte = codes[i >> 1];
            const uint8_t nibble = (uint8_t)((i & 1) ? (byte >> 4) : (byte & 0x0f));
            const float mag = ds41_kv_e2m1_value(nibble & 0x07);
            const float sign = (nibble & 0x08) ? -1.0f : 1.0f;
            dst[(uint64_t)b * DS41_KV_FP4_BLOCK + i] = ds41_kv_bf16(sign * mag * scale);
        }
    }
}

/* ---- FP8 raw-K rows: E8M0 scale, E4M3 codes ------------------------------- */

DS41_KV_HD void ds41_kv_pack_fp8_row(const float *src, uint8_t *dst, uint32_t width) {
    const uint32_t blocks = width / DS41_KV_FP8_BLOCK;
    for (uint32_t b = 0; b < blocks; b++) {
        const float *row = src + (uint64_t)b * DS41_KV_FP8_BLOCK;
        float peak = 0.0f;
        for (uint32_t i = 0; i < DS41_KV_FP8_BLOCK; i++) {
            const float v = fabsf(ds41_kv_bf16(row[i]));
            if (v > peak) peak = v;
        }
        const float scale = ds41_kv_pow2_ceil(fmaxf(peak, 1.0e-4f) / 448.0f);
        uint8_t *codes = dst + (uint64_t)b * 33u + 1u;
        for (uint32_t i = 0; i < DS41_KV_FP8_BLOCK; i++) {
            const float v = ds41_kv_bf16(row[i]) / scale;
            const float clamped = fminf(448.0f, fmaxf(-448.0f, v));
            const int idx = ds41_kv_e4m3_index(clamped);
            const int sign = ds41_kv_sign_bit(clamped);
            codes[i] = (uint8_t)((sign << 7) | (idx & 0x7f));
        }
        /* E8M0: the exponent byte, with a bias of 127. */
        const int exponent = (int)ceilf(log2f(fmaxf(peak, 1.0e-4f) / 448.0f));
        dst[(uint64_t)b * 33u] = (uint8_t)(exponent + 127);
    }
}

/* Decode one element of a packed FP4 row. Same expression as the row unpack,
 * so a scalar reader and a bulk reader agree bit for bit. */
DS41_KV_HD float ds41_kv_read_element_fp4(const uint8_t *row, uint32_t index) {
    const uint32_t block = index / DS41_KV_FP4_BLOCK;
    const uint8_t *base = row + (uint64_t)block * 9u;
    const float scale = ds41_kv_e4m3_from_index(base[0]);
    const uint8_t byte = base[1u + (index % DS41_KV_FP4_BLOCK) / 2u];
    const uint8_t nibble = (uint8_t)((index & 1u) ? (byte >> 4) : (byte & 0x0f));
    const float mag = ds41_kv_e2m1_value(nibble & 0x07);
    const float sign = (nibble & 0x08) ? -1.0f : 1.0f;
    return ds41_kv_bf16(sign * mag * scale);
}

DS41_KV_HD void ds41_kv_unpack_fp8_row(const uint8_t *src, float *dst, uint32_t width) {
    const uint32_t blocks = width / DS41_KV_FP8_BLOCK;
    for (uint32_t b = 0; b < blocks; b++) {
        const int exponent = (int)src[(uint64_t)b * 33u] - 127;
        const float scale = ldexpf(1.0f, exponent);
        const uint8_t *codes = src + (uint64_t)b * 33u + 1u;
        for (uint32_t i = 0; i < DS41_KV_FP8_BLOCK; i++) {
            const uint8_t code = codes[i];
            const float mag = ds41_kv_e4m3_from_index(code & 0x7f);
            const float sign = (code & 0x80) ? -1.0f : 1.0f;
            dst[(uint64_t)b * DS41_KV_FP8_BLOCK + i] = ds41_kv_bf16(sign * mag * scale);
        }
    }
}

#endif /* DS4_KV_PACK_H */
