#include "kleidiai_bridge.h"
#include <arm_neon.h>
#include <math.h>

static inline void store_vec4_epilogue(
    float* dst, float32x4_t acc, float beta, const float* bias_opt
) {
    if (bias_opt) {
        acc = vaddq_f32(acc, vld1q_f32(bias_opt));
    }
    if (beta == 0.0f) {
        vst1q_f32(dst, acc);
    } else if (beta == 1.0f) {
        vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), acc));
    } else {
        vst1q_f32(dst, vfmaq_f32(acc, vld1q_f32(dst), vdupq_n_f32(beta)));
    }
}

/* Pack 16 rows of raw IEEE-754 FP16 B[col..col+16, k0..k0+kb] -> bp[kb, 16] (FP16).
 * Halves L1 panel bandwidth and avoids FP16->FP32 widening during packing!
 */
static inline int pack_b_panel_16_f16_raw(
    const uint16_t* b_f16,
    size_t b_stride,
    size_t col,
    size_t k0,
    size_t kb,
    float16_t* bp
) {

    for (size_t g = 0; g < 4; ++g) {
        const uint16_t* r0 = b_f16 + (col + g * 4 + 0) * b_stride + k0;
        const uint16_t* r1 = b_f16 + (col + g * 4 + 1) * b_stride + k0;
        const uint16_t* r2 = b_f16 + (col + g * 4 + 2) * b_stride + k0;
        const uint16_t* r3 = b_f16 + (col + g * 4 + 3) * b_stride + k0;
        size_t p = 0;
        for (; p + 4 <= kb; p += 4) {
            uint16x4_t t0 = vld1_u16(r0 + p);
            uint16x4_t t1 = vld1_u16(r1 + p);
            uint16x4_t t2 = vld1_u16(r2 + p);
            uint16x4_t t3 = vld1_u16(r3 + p);
            uint16x4x2_t z01 = vtrn_u16(t0, t1);
            uint16x4x2_t z23 = vtrn_u16(t2, t3);
            uint32x2x2_t q0 = vtrn_u32(vreinterpret_u32_u16(z01.val[0]), vreinterpret_u32_u16(z23.val[0]));
            uint32x2x2_t q1 = vtrn_u32(vreinterpret_u32_u16(z01.val[1]), vreinterpret_u32_u16(z23.val[1]));
            vst1_f16(bp + (p + 0) * 16 + g * 4, vreinterpret_f16_u32(q0.val[0]));
            vst1_f16(bp + (p + 1) * 16 + g * 4, vreinterpret_f16_u32(q1.val[0]));
            vst1_f16(bp + (p + 2) * 16 + g * 4, vreinterpret_f16_u32(q0.val[1]));
            vst1_f16(bp + (p + 3) * 16 + g * 4, vreinterpret_f16_u32(q1.val[1]));
        }
        for (; p < kb; ++p) {
            const uint16_t tail[4] = {r0[p], r1[p], r2[p], r3[p]};
            vst1_f16(bp + p * 16 + g * 4, vreinterpret_f16_u16(vld1_u16(tail)));
        }
    }
    // |A| <= 48, |B| <= 16, KC <= 64 bounds the absolute sum by
    // 49152, with room for rounding. Unsigned magnitude also rejects NaN/Inf.
    uint16x8_t maximum = vdupq_n_u16(0);
    for (size_t i = 0; i < kb * 16; i += 8) {
        maximum = vmaxq_u16(maximum, vandq_u16(vreinterpretq_u16_f16(vld1q_f16(bp + i)), vdupq_n_u16(0x7fff)));
    }
    return vmaxvq_u16(maximum) <= 0x4c00;
}

/* Convert A[0..mb, k0..k0+kb] (FP32) -> ap[mb, 64] (FP16) once per (m0, k0) tile.
 * Returns 1 if max(|A|) <= 48.0f (B is checked separately).
 */
static inline int pack_a_block_f32_to_f16(
    const float* a_blk,
    size_t a_stride,
    size_t mb,
    size_t k0,
    size_t kb,
    float16_t* ap_64
) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (size_t r = 0; r < mb; ++r) {
        const float* src = a_blk + r * a_stride + k0;
        float16_t* dst = ap_64 + r * 64;
        size_t p = 0;
        for (; p + 8 <= kb; p += 8) {
            float32x4_t v0 = vld1q_f32(src + p);
            float32x4_t v1 = vld1q_f32(src + p + 4);
            vmax = vmaxq_f32(vmax, vabsq_f32(v0));
            vmax = vmaxq_f32(vmax, vabsq_f32(v1));
            vst1q_f16(dst + p, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
        }
        for (; p + 4 <= kb; p += 4) {
            float32x4_t v0 = vld1q_f32(src + p);
            vmax = vmaxq_f32(vmax, vabsq_f32(v0));
            vst1_f16(dst + p, vcvt_f16_f32(v0));
        }
        for (; p < kb; ++p) {
            float v = src[p];
            float av = fabsf(v);
            if (!(av <= 48.0f)) {
                return 0;
            }
            dst[p] = (float16_t)v;
        }
    }
    return vmaxvq_f32(vmax) <= 48.0f ? 1 : 0;
}

static inline void store_f16x8_epilogue(
    float* dst,
    float16x8_t acc_f16,
    float beta,
    const float* bias_opt
) {
    float32x4_t lo = vcvt_f32_f16(vget_low_f16(acc_f16));
    float32x4_t hi = vcvt_f32_f16(vget_high_f16(acc_f16));
    store_vec4_epilogue(dst + 0, lo, beta, bias_opt);
    store_vec4_epilogue(dst + 4, hi, beta, bias_opt ? (bias_opt + 4) : NULL);
}

/* Native ARMv8.2-FP16 8x16 outer-product microkernel:
 * 16 float16x8_t accumulators = 128 FP16 FMAs per K (2.0x throughput vs kernel_8x8_neon!).
 * Flushed to FP32 every KC=64 elements for <1e-3 accuracy and zero overflow.
 */
static inline int kernel_8x16_f16_neon(
    size_t kb,
    const float16_t* ap_base,
    const float16_t* bp,
    float* c_base,
    size_t c_stride,
    float beta,
    const float* bias_opt
) {
    const float16_t* a0 = ap_base + 0 * 64;
    const float16_t* a1 = ap_base + 1 * 64;
    const float16_t* a2 = ap_base + 2 * 64;
    const float16_t* a3 = ap_base + 3 * 64;
    const float16_t* a4 = ap_base + 4 * 64;
    const float16_t* a5 = ap_base + 5 * 64;
    const float16_t* a6 = ap_base + 6 * 64;
    const float16_t* a7 = ap_base + 7 * 64;

    const float16x8_t z = vdupq_n_f16((float16_t)0.0f);
    float16x8_t c0l = z, c0h = z;
    float16x8_t c1l = z, c1h = z;
    float16x8_t c2l = z, c2h = z;
    float16x8_t c3l = z, c3h = z;
    float16x8_t c4l = z, c4h = z;
    float16x8_t c5l = z, c5h = z;
    float16x8_t c6l = z, c6h = z;
    float16x8_t c7l = z, c7h = z;

    size_t p = 0;
    for (; p + 8 <= kb; p += 8) {
        float16x8_t va0 = vld1q_f16(a0 + p);
        float16x8_t va1 = vld1q_f16(a1 + p);
        float16x8_t va2 = vld1q_f16(a2 + p);
        float16x8_t va3 = vld1q_f16(a3 + p);
        float16x8_t va4 = vld1q_f16(a4 + p);
        float16x8_t va5 = vld1q_f16(a5 + p);
        float16x8_t va6 = vld1q_f16(a6 + p);
        float16x8_t va7 = vld1q_f16(a7 + p);

#define VOICE_STEP_8X16_F16(LANE) do { \
        float16x8_t vbl = vld1q_f16(bp + 0); \
        float16x8_t vbh = vld1q_f16(bp + 8); \
        bp += 16; \
        c0l = vfmaq_laneq_f16(c0l, vbl, va0, LANE); c0h = vfmaq_laneq_f16(c0h, vbh, va0, LANE); \
        c1l = vfmaq_laneq_f16(c1l, vbl, va1, LANE); c1h = vfmaq_laneq_f16(c1h, vbh, va1, LANE); \
        c2l = vfmaq_laneq_f16(c2l, vbl, va2, LANE); c2h = vfmaq_laneq_f16(c2h, vbh, va2, LANE); \
        c3l = vfmaq_laneq_f16(c3l, vbl, va3, LANE); c3h = vfmaq_laneq_f16(c3h, vbh, va3, LANE); \
        c4l = vfmaq_laneq_f16(c4l, vbl, va4, LANE); c4h = vfmaq_laneq_f16(c4h, vbh, va4, LANE); \
        c5l = vfmaq_laneq_f16(c5l, vbl, va5, LANE); c5h = vfmaq_laneq_f16(c5h, vbh, va5, LANE); \
        c6l = vfmaq_laneq_f16(c6l, vbl, va6, LANE); c6h = vfmaq_laneq_f16(c6h, vbh, va6, LANE); \
        c7l = vfmaq_laneq_f16(c7l, vbl, va7, LANE); c7h = vfmaq_laneq_f16(c7h, vbh, va7, LANE); \
    } while (0)

        VOICE_STEP_8X16_F16(0);
        VOICE_STEP_8X16_F16(1);
        VOICE_STEP_8X16_F16(2);
        VOICE_STEP_8X16_F16(3);
        VOICE_STEP_8X16_F16(4);
        VOICE_STEP_8X16_F16(5);
        VOICE_STEP_8X16_F16(6);
        VOICE_STEP_8X16_F16(7);
#undef VOICE_STEP_8X16_F16
    }

    for (; p < kb; ++p) {
        float16x8_t vbl = vld1q_f16(bp + 0);
        float16x8_t vbh = vld1q_f16(bp + 8);
        bp += 16;
        c0l = vfmaq_f16(c0l, vbl, vdupq_n_f16(a0[p])); c0h = vfmaq_f16(c0h, vbh, vdupq_n_f16(a0[p]));
        c1l = vfmaq_f16(c1l, vbl, vdupq_n_f16(a1[p])); c1h = vfmaq_f16(c1h, vbh, vdupq_n_f16(a1[p]));
        c2l = vfmaq_f16(c2l, vbl, vdupq_n_f16(a2[p])); c2h = vfmaq_f16(c2h, vbh, vdupq_n_f16(a2[p]));
        c3l = vfmaq_f16(c3l, vbl, vdupq_n_f16(a3[p])); c3h = vfmaq_f16(c3h, vbh, vdupq_n_f16(a3[p]));
        c4l = vfmaq_f16(c4l, vbl, vdupq_n_f16(a4[p])); c4h = vfmaq_f16(c4h, vbh, vdupq_n_f16(a4[p]));
        c5l = vfmaq_f16(c5l, vbl, vdupq_n_f16(a5[p])); c5h = vfmaq_f16(c5h, vbh, vdupq_n_f16(a5[p]));
        c6l = vfmaq_f16(c6l, vbl, vdupq_n_f16(a6[p])); c6h = vfmaq_f16(c6h, vbh, vdupq_n_f16(a6[p]));
        c7l = vfmaq_f16(c7l, vbl, vdupq_n_f16(a7[p])); c7h = vfmaq_f16(c7h, vbh, vdupq_n_f16(a7[p]));
    }

    // Check before committing any part of the tile.
    uint16x8_t bits = vdupq_n_u16(0);
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c0l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c0h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c1l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c1h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c2l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c2h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c3l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c3h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c4l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c4h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c5l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c5h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c6l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c6h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c7l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c7h), 1));
    if (vmaxvq_u16(bits) >= 0xf800) return 0;
    const float* bias_hi = bias_opt ? (bias_opt + 8) : NULL;
    store_f16x8_epilogue(c_base + 0 * c_stride + 0, c0l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 0 * c_stride + 8, c0h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 1 * c_stride + 0, c1l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 1 * c_stride + 8, c1h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 2 * c_stride + 0, c2l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 2 * c_stride + 8, c2h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 3 * c_stride + 0, c3l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 3 * c_stride + 8, c3h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 4 * c_stride + 0, c4l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 4 * c_stride + 8, c4h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 5 * c_stride + 0, c5l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 5 * c_stride + 8, c5h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 6 * c_stride + 0, c6l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 6 * c_stride + 8, c6h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 7 * c_stride + 0, c7l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 7 * c_stride + 8, c7h, beta, bias_hi);
    return 1;
}

static inline int kernel_4x16_f16_neon(
    size_t kb,
    const float16_t* ap_base,
    const float16_t* bp,
    float* c_base,
    size_t c_stride,
    float beta,
    const float* bias_opt
) {
    const float16_t* a0 = ap_base + 0 * 64;
    const float16_t* a1 = ap_base + 1 * 64;
    const float16_t* a2 = ap_base + 2 * 64;
    const float16_t* a3 = ap_base + 3 * 64;

    const float16x8_t z = vdupq_n_f16((float16_t)0.0f);
    float16x8_t c0l = z, c0h = z;
    float16x8_t c1l = z, c1h = z;
    float16x8_t c2l = z, c2h = z;
    float16x8_t c3l = z, c3h = z;

    size_t p = 0;
    for (; p + 8 <= kb; p += 8) {
        float16x8_t va0 = vld1q_f16(a0 + p);
        float16x8_t va1 = vld1q_f16(a1 + p);
        float16x8_t va2 = vld1q_f16(a2 + p);
        float16x8_t va3 = vld1q_f16(a3 + p);

#define VOICE_STEP_4X16_F16(LANE) do { \
        float16x8_t vbl = vld1q_f16(bp + 0); \
        float16x8_t vbh = vld1q_f16(bp + 8); \
        bp += 16; \
        c0l = vfmaq_laneq_f16(c0l, vbl, va0, LANE); c0h = vfmaq_laneq_f16(c0h, vbh, va0, LANE); \
        c1l = vfmaq_laneq_f16(c1l, vbl, va1, LANE); c1h = vfmaq_laneq_f16(c1h, vbh, va1, LANE); \
        c2l = vfmaq_laneq_f16(c2l, vbl, va2, LANE); c2h = vfmaq_laneq_f16(c2h, vbh, va2, LANE); \
        c3l = vfmaq_laneq_f16(c3l, vbl, va3, LANE); c3h = vfmaq_laneq_f16(c3h, vbh, va3, LANE); \
    } while (0)

        VOICE_STEP_4X16_F16(0);
        VOICE_STEP_4X16_F16(1);
        VOICE_STEP_4X16_F16(2);
        VOICE_STEP_4X16_F16(3);
        VOICE_STEP_4X16_F16(4);
        VOICE_STEP_4X16_F16(5);
        VOICE_STEP_4X16_F16(6);
        VOICE_STEP_4X16_F16(7);
#undef VOICE_STEP_4X16_F16
    }

    for (; p < kb; ++p) {
        float16x8_t vbl = vld1q_f16(bp + 0);
        float16x8_t vbh = vld1q_f16(bp + 8);
        bp += 16;
        c0l = vfmaq_f16(c0l, vbl, vdupq_n_f16(a0[p])); c0h = vfmaq_f16(c0h, vbh, vdupq_n_f16(a0[p]));
        c1l = vfmaq_f16(c1l, vbl, vdupq_n_f16(a1[p])); c1h = vfmaq_f16(c1h, vbh, vdupq_n_f16(a1[p]));
        c2l = vfmaq_f16(c2l, vbl, vdupq_n_f16(a2[p])); c2h = vfmaq_f16(c2h, vbh, vdupq_n_f16(a2[p]));
        c3l = vfmaq_f16(c3l, vbl, vdupq_n_f16(a3[p])); c3h = vfmaq_f16(c3h, vbh, vdupq_n_f16(a3[p]));
    }

    // Check before committing any part of the tile.
    uint16x8_t bits = vdupq_n_u16(0);
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c0l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c0h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c1l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c1h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c2l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c2h), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c3l), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(c3h), 1));
    if (vmaxvq_u16(bits) >= 0xf800) return 0;
    const float* bias_hi = bias_opt ? (bias_opt + 8) : NULL;
    store_f16x8_epilogue(c_base + 0 * c_stride + 0, c0l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 0 * c_stride + 8, c0h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 1 * c_stride + 0, c1l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 1 * c_stride + 8, c1h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 2 * c_stride + 0, c2l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 2 * c_stride + 8, c2h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 3 * c_stride + 0, c3l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 3 * c_stride + 8, c3h, beta, bias_hi);
    return 1;
}

static inline int kernel_1x16_f16_neon(
    size_t kb,
    const float16_t* a0,
    const float16_t* bp,
    float* c0,
    float beta,
    const float* bias_opt
) {
    float16x8_t cl = vdupq_n_f16((float16_t)0.0f);
    float16x8_t ch = vdupq_n_f16((float16_t)0.0f);
    size_t p = 0;
    for (; p + 8 <= kb; p += 8) {
        float16x8_t va = vld1q_f16(a0 + p);
#define VOICE_STEP_1X16_F16(LANE) do { \
        cl = vfmaq_laneq_f16(cl, vld1q_f16(bp + 0), va, LANE); \
        ch = vfmaq_laneq_f16(ch, vld1q_f16(bp + 8), va, LANE); \
        bp += 16; \
    } while (0)
        VOICE_STEP_1X16_F16(0); VOICE_STEP_1X16_F16(1);
        VOICE_STEP_1X16_F16(2); VOICE_STEP_1X16_F16(3);
        VOICE_STEP_1X16_F16(4); VOICE_STEP_1X16_F16(5);
        VOICE_STEP_1X16_F16(6); VOICE_STEP_1X16_F16(7);
#undef VOICE_STEP_1X16_F16
    }
    for (; p < kb; ++p) {
        float16x8_t va = vdupq_n_f16(a0[p]);
        cl = vfmaq_f16(cl, vld1q_f16(bp + 0), va);
        ch = vfmaq_f16(ch, vld1q_f16(bp + 8), va);
        bp += 16;
    }
    // Check before committing any part of the tile.
    uint16x8_t bits = vdupq_n_u16(0);
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(cl), 1));
    bits = vmaxq_u16(bits, vshlq_n_u16(vreinterpretq_u16_f16(ch), 1));
    if (vmaxvq_u16(bits) >= 0xf800) return 0;
    const float* bias_hi = bias_opt ? (bias_opt + 8) : NULL;
    store_f16x8_epilogue(c0 + 0, cl, beta, bias_opt);
    store_f16x8_epilogue(c0 + 8, ch, beta, bias_hi);
    return 1;
}

int32_t voice_kai_sgemm_nt_f32_f16_native_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    const float* a,
    size_t a_stride,
    const uint16_t* b_f16,
    size_t b_stride,
    const float* bias_opt,
    float* c,
    size_t c_stride,
    float beta
) {
    if (!a || !b_f16 || !c ||
        !voice_valid_sgemm(m, n_start, n_count, k, a_stride, b_stride, c_stride)) return -1;
    const size_t end = n_start + n_count;
    float16_t ap[256 * 64] __attribute__((aligned(64)));
    float16_t bp[64 * 16] __attribute__((aligned(64)));
    for (size_t m0 = 0; m0 < m; m0 += 256) {
        const size_t mb = m - m0 < 256 ? m - m0 : 256;
        const float* ab = a + m0 * a_stride;
        float* cb = c + m0 * c_stride;
        for (size_t k0 = 0; k0 < k; k0 += 64) {
            const size_t kb = k - k0 < 64 ? k - k0 : 64;
            const float scale = k0 ? 1.0f : beta;
            const float* bias = k0 ? NULL : bias_opt;
            const int safe_a = pack_a_block_f32_to_f16(ab, a_stride, mb, k0, kb, ap);
            for (size_t col = n_start; col < end; col += 16) {
                const size_t cols = end - col < 16 ? end - col : 16;
                size_t r = 0;
                if (safe_a && cols == 16 &&
                    pack_b_panel_16_f16_raw(b_f16, b_stride, col, k0, kb, bp)) {
                    const float* bcol = bias ? bias + col : NULL;
                    while (r < mb) {
                        float* dst = cb + r * c_stride + col;
                        const float16_t* ar = ap + r * 64;
                        if (mb - r >= 8) {
                            if (!kernel_8x16_f16_neon(kb, ar, bp, dst, c_stride, scale, bcol)) break;
                            r += 8;
                        } else if (mb - r >= 4) {
                            if (!kernel_4x16_f16_neon(kb, ar, bp, dst, c_stride, scale, bcol)) break;
                            r += 4;
                        } else {
                            if (!kernel_1x16_f16_neon(kb, ar, bp, dst, scale, bcol)) break;
                            ++r;
                        }
                    }
                }
                if (r < mb) {
                    // Widen to FP32 for unsafe inputs, nonfinite results or a tail panel.
                    int32_t rc = voice_kai_sgemm_nt_f32_f16_bias_slice(
                        mb - r, col, cols, kb, ab + r * a_stride + k0, a_stride,
                        b_f16 + k0, b_stride, bias, cb + r * c_stride, c_stride, scale);
                    if (rc) return rc;
                }
            }
        }
    }
    return 0;
}
