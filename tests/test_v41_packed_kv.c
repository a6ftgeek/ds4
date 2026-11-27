/*
 * Parity test for packed DeepSeek-V4.1 KV rows.
 *
 * The engine today rounds a KV row to FP4/FP8 precision in place and keeps the
 * result in 32-bit float slots. Packing stores the (scale, code) pair instead.
 * This test proves the packed form is lossless with respect to that in-place
 * rounding: for every block, unpack(pack(row)) must be bitwise identical to the
 * value the current rounding produces - not merely close.
 *
 * No GPU, no ds4.c link: it compiles the codec header alone.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../ds4_kv_pack.h"

#define WIDTH 512u
#define ROW_MAX (WIDTH * 2u)

static int failures;

static void fail(const char *what, const char *case_name, uint32_t index,
                 float got, float want) {
    uint32_t gb, wb;
    memcpy(&gb, &got, 4);
    memcpy(&wb, &want, 4);
    if (failures < 5) {
        fprintf(stderr, "FAIL [%s] %s at %u: got %a (0x%08x) want %a (0x%08x)\n",
                case_name, what, index, got, gb, want, wb);
    }
    failures++;
}

/* ---- the current engine semantics, reproduced exactly ---------------------- */

static float ref_e4m3(float x) {
    const float sign = signbit(x) ? -1.0f : 1.0f;
    return sign * ds41_kv_e4m3_value(ds41_kv_e4m3_index(x));
}

static float ref_e2m1(float x) {
    const float sign = signbit(x) ? -1.0f : 1.0f;
    return sign * ds41_kv_e2m1_value(ds41_kv_e2m1_index(x));
}

/* dsv41_quantize_kernel, DS4_V41_FP4_E4M3 arm (block 16, E4M3 scale). */
static void ref_fp4_inplace(float *x, uint32_t width) {
    for (uint32_t b = 0; b < width; b += DS41_KV_FP4_BLOCK) {
        float peak = 0.0f;
        for (uint32_t i = 0; i < DS41_KV_FP4_BLOCK; i++) {
            const float v = fabsf(ds41_kv_bf16(x[b + i]));
            if (v > peak) peak = v;
        }
        const float scale = ref_e4m3(fmaxf(peak, 0.01171875f) / 6.0f);
        for (uint32_t i = 0; i < DS41_KV_FP4_BLOCK; i++) {
            const float v = ds41_kv_bf16(x[b + i]);
            const float q = ref_e2m1(fabsf(v) / scale);
            x[b + i] = ds41_kv_bf16(copysignf(q, v) * scale);
        }
    }
}

/* dsv41_quantize_kernel, DS4_V41_FP8_E8M0 arm (block 32, pow2 scale). */
static void ref_fp8_inplace(float *x, uint32_t width) {
    for (uint32_t b = 0; b < width; b += DS41_KV_FP8_BLOCK) {
        float peak = 0.0f;
        for (uint32_t i = 0; i < DS41_KV_FP8_BLOCK; i++) {
            const float v = fabsf(ds41_kv_bf16(x[b + i]));
            if (v > peak) peak = v;
        }
        const float scale = ds41_kv_pow2_ceil(fmaxf(peak, 1.0e-4f) / 448.0f);
        for (uint32_t i = 0; i < DS41_KV_FP8_BLOCK; i++) {
            const float v = ds41_kv_bf16(x[b + i]);
            float q = fminf(448.0f, fmaxf(-448.0f, v / scale));
            q = ref_e4m3(q);
            x[b + i] = ds41_kv_bf16(q * scale);
        }
    }
}

/* ---- row generators ------------------------------------------------------- */

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;

static float rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    /* [-1, 1) */
    return ((float)(int32_t)(uint32_t)(rng_state >> 32)) / 2147483648.0f;
}

static void gen_case(float *x, int which) {
    for (uint32_t i = 0; i < WIDTH; i++) {
        switch (which) {
        case 0: x[i] = rnd(); break;                                 /* uniform */
        case 1: x[i] = rnd() * 1024.0f; break;                       /* wide range */
        case 2: x[i] = rnd() * 1.0e-5f; break;                       /* subnormal-ish */
        case 3: x[i] = (i % 2) ? 6.0f : -6.0f; break;                /* clamp edges */
        case 4: x[i] = 0.0f; break;                                  /* zeros */
        case 5: x[i] = (i == 7) ? 1000.0f : 0.001f * rnd(); break;   /* one spike */
        case 6: x[i] = -0.0f; break;                                 /* negative zero */
        case 7: x[i] = ldexpf(1.0f, (int)(i % 40) - 20) * rnd(); break; /* power sweep */
        case 8: x[i] = (i % 16) ? 0.0f : 448.0f; break;              /* block spikes */
        default: x[i] = rnd() * 6.0f; break;
        }
    }
}

/* ---- checks --------------------------------------------------------------- */

static void check_row(const char *name, const float *src) {
    float inplace[ROW_MAX];
    float roundtrip[ROW_MAX];
    uint8_t packed[ROW_MAX * 2u];

    /* FP4 */
    memcpy(inplace, src, WIDTH * sizeof(float));
    ref_fp4_inplace(inplace, WIDTH);
    ds41_kv_pack_fp4_row(src, packed, WIDTH);
    ds41_kv_unpack_fp4_row(packed, roundtrip, WIDTH);
    for (uint32_t i = 0; i < WIDTH; i++) {
        uint32_t a, b;
        memcpy(&a, &inplace[i], 4);
        memcpy(&b, &roundtrip[i], 4);
        if (a != b) fail("fp4 roundtrip", name, i, roundtrip[i], inplace[i]);
    }


    /* the scalar reader must agree with the bulk unpack, element for element */
    for (uint32_t i = 0; i < WIDTH; i++) {
        const float got = ds41_kv_read_element_fp4(packed, i);
        uint32_t a, b;
        memcpy(&a, &got, 4);
        memcpy(&b, &roundtrip[i], 4);
        if (a != b) fail("fp4 scalar read", name, i, got, roundtrip[i]);
    }

    /* FP8 */
    memcpy(inplace, src, WIDTH * sizeof(float));
    ref_fp8_inplace(inplace, WIDTH);
    ds41_kv_pack_fp8_row(src, packed, WIDTH);
    ds41_kv_unpack_fp8_row(packed, roundtrip, WIDTH);
    for (uint32_t i = 0; i < WIDTH; i++) {
        uint32_t a, b;
        memcpy(&a, &inplace[i], 4);
        memcpy(&b, &roundtrip[i], 4);
        if (a != b) fail("fp8 roundtrip", name, i, roundtrip[i], inplace[i]);
    }
}

int main(void) {
    static const char *names[] = {
        "uniform", "wide", "tiny", "clamp", "zeros",
        "spike", "negzero", "powers", "block-spikes", "six",
    };
    float row[ROW_MAX];

    printf("packed KV parity\n");
    printf("  fp4 row bytes (512): %llu (%.2fx smaller than 2048)\n",
           (unsigned long long)ds41_kv_packed_row_bytes(1, WIDTH),
           2048.0 / (double)ds41_kv_packed_row_bytes(1, WIDTH));
    printf("  fp8 row bytes (512): %llu (%.2fx smaller than 2048)\n",
           (unsigned long long)ds41_kv_packed_row_bytes(0, WIDTH),
           2048.0 / (double)ds41_kv_packed_row_bytes(0, WIDTH));

    for (int c = 0; c < (int)(sizeof(names) / sizeof(names[0])); c++) {
        gen_case(row, c);
        check_row(names[c], row);
    }

    if (failures) {
        printf("FAILED: %d mismatches (first 5 shown)\n", failures);
        return 1;
    }
    printf("PASS: every block round-trips bit-exactly (fp4 + fp8, 10 cases)\n");
    return 0;
}
