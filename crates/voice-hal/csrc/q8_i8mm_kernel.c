#include "kleidiai_bridge.h"

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_MATMUL_INT8)

#include <arm_neon.h>

static inline float32x4_t voice_i8mm_load_bf16x4_f32(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    uint32_t tmp[4] = {
        ((uint32_t)a) << 16,
        ((uint32_t)b) << 16,
        ((uint32_t)c) << 16,
        ((uint32_t)d) << 16,
    };
    return vreinterpretq_f32_u32(vld1q_u32(tmp));
}

static inline float voice_i8mm_bf16_to_f32(uint16_t h) {
    uint32_t bits = ((uint32_t)h) << 16;
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float voice_i8mm_q8_dot_1x1(
    size_t blocks_per_row,
    size_t bl,
    const int8_t* lx,
    const float* ls,
    const int8_t* w,
    const uint16_t* ws
) {
    float acc = 0.0f;
    const int32x4_t z = vdupq_n_s32(0);
    for (size_t b = 0; b < blocks_per_row; ++b) {
        const size_t base = b * bl;
        int32x4_t d = z;
        for (size_t i = 0; i < bl; i += 16) {
            d = vdotq_s32(d, vld1q_s8(lx + base + i), vld1q_s8(w + base + i));
        }
        acc += (float)vaddvq_s32(d) * (ls[b] * voice_i8mm_bf16_to_f32(ws[b]));
    }
    return acc;
}

/* ARMv8.6-A i8mm SMMLA (vmmlaq_s32) Q8_0_G32 microkernel for M >= 2:
 * Computes 4x8 and 2x4 tiles using 32 INT8 MACs per vmmlaq_s32 instruction with
 * ZERO horizontal int32 reductions!
 */
int32_t voice_kai_matmul_q8_g32_i8mm_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const int8_t* lhs_q8,
    const float* lhs_scales,
    const int8_t* rhs_q8_nxk,
    const uint16_t* rhs_scales_bf16,
    float* dst_f32,
    size_t dst_stride_elems
) {
    if (bl == 0 || (bl % 32) != 0 || (k % bl) != 0) {
        return -1;
    }
    if (m == 0 || n_count == 0) {
        return 0;
    }
    if (!voice_valid_q8(m, n_start, n_count, k, bl, dst_stride_elems) ||
        !lhs_q8 || !lhs_scales || !rhs_q8_nxk || !rhs_scales_bf16 || !dst_f32) {
        return -1;
    }

    const size_t blocks_per_row = k / bl;
    const size_t n_end = n_start + n_count;
    const int32x4_t z = vdupq_n_s32(0);

    size_t row = 0;

    /* 4x8 SMMLA tile (primary hot path for Batch=4 Talker/CP and VoxCPM LocDiT m=18) */
    for (; row + 4 <= m; row += 4) {
        const int8_t* lx0 = lhs_q8 + (row + 0) * k;
        const int8_t* lx1 = lhs_q8 + (row + 1) * k;
        const int8_t* lx2 = lhs_q8 + (row + 2) * k;
        const int8_t* lx3 = lhs_q8 + (row + 3) * k;
        const float* ls0 = lhs_scales + (row + 0) * blocks_per_row;
        const float* ls1 = lhs_scales + (row + 1) * blocks_per_row;
        const float* ls2 = lhs_scales + (row + 2) * blocks_per_row;
        const float* ls3 = lhs_scales + (row + 3) * blocks_per_row;
        float* dst0 = dst_f32 + (row + 0) * dst_stride_elems;
        float* dst1 = dst_f32 + (row + 1) * dst_stride_elems;
        float* dst2 = dst_f32 + (row + 2) * dst_stride_elems;
        float* dst3 = dst_f32 + (row + 3) * dst_stride_elems;

        size_t col = n_start;
        for (; col + 8 <= n_end; col += 8) {
            const int8_t* w0 = rhs_q8_nxk + (col + 0) * k;
            const int8_t* w1 = rhs_q8_nxk + (col + 1) * k;
            const int8_t* w2 = rhs_q8_nxk + (col + 2) * k;
            const int8_t* w3 = rhs_q8_nxk + (col + 3) * k;
            const int8_t* w4 = rhs_q8_nxk + (col + 4) * k;
            const int8_t* w5 = rhs_q8_nxk + (col + 5) * k;
            const int8_t* w6 = rhs_q8_nxk + (col + 6) * k;
            const int8_t* w7 = rhs_q8_nxk + (col + 7) * k;
            const uint16_t* s0 = rhs_scales_bf16 + (col + 0) * blocks_per_row;
            const uint16_t* s1 = rhs_scales_bf16 + (col + 1) * blocks_per_row;
            const uint16_t* s2 = rhs_scales_bf16 + (col + 2) * blocks_per_row;
            const uint16_t* s3 = rhs_scales_bf16 + (col + 3) * blocks_per_row;
            const uint16_t* s4 = rhs_scales_bf16 + (col + 4) * blocks_per_row;
            const uint16_t* s5 = rhs_scales_bf16 + (col + 5) * blocks_per_row;
            const uint16_t* s6 = rhs_scales_bf16 + (col + 6) * blocks_per_row;
            const uint16_t* s7 = rhs_scales_bf16 + (col + 7) * blocks_per_row;

            float32x4_t acc0l = vdupq_n_f32(0.0f), acc0h = vdupq_n_f32(0.0f);
            float32x4_t acc1l = vdupq_n_f32(0.0f), acc1h = vdupq_n_f32(0.0f);
            float32x4_t acc2l = vdupq_n_f32(0.0f), acc2h = vdupq_n_f32(0.0f);
            float32x4_t acc3l = vdupq_n_f32(0.0f), acc3h = vdupq_n_f32(0.0f);

            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t base = b * bl;
                int32x4_t m00 = z, m01 = z, m02 = z, m03 = z;
                int32x4_t m10 = z, m11 = z, m12 = z, m13 = z;
                for (size_t i = 0; i < bl; i += 8) {
                    const size_t off = base + i;
                    int8x16_t a01 = vcombine_s8(vld1_s8(lx0 + off), vld1_s8(lx1 + off));
                    int8x16_t a23 = vcombine_s8(vld1_s8(lx2 + off), vld1_s8(lx3 + off));
                    int8x16_t b01 = vcombine_s8(vld1_s8(w0 + off), vld1_s8(w1 + off));
                    int8x16_t b23 = vcombine_s8(vld1_s8(w2 + off), vld1_s8(w3 + off));
                    int8x16_t b45 = vcombine_s8(vld1_s8(w4 + off), vld1_s8(w5 + off));
                    int8x16_t b67 = vcombine_s8(vld1_s8(w6 + off), vld1_s8(w7 + off));

                    m00 = vmmlaq_s32(m00, a01, b01);
                    m01 = vmmlaq_s32(m01, a01, b23);
                    m02 = vmmlaq_s32(m02, a01, b45);
                    m03 = vmmlaq_s32(m03, a01, b67);

                    m10 = vmmlaq_s32(m10, a23, b01);
                    m11 = vmmlaq_s32(m11, a23, b23);
                    m12 = vmmlaq_s32(m12, a23, b45);
                    m13 = vmmlaq_s32(m13, a23, b67);
                }
                float32x4_t w_scl = voice_i8mm_load_bf16x4_f32(s0[b], s1[b], s2[b], s3[b]);
                float32x4_t w_sch = voice_i8mm_load_bf16x4_f32(s4[b], s5[b], s6[b], s7[b]);

                acc0l = vfmaq_f32(acc0l, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m00), vget_low_s32(m01))), vmulq_n_f32(w_scl, ls0[b]));
                acc0h = vfmaq_f32(acc0h, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m02), vget_low_s32(m03))), vmulq_n_f32(w_sch, ls0[b]));
                acc1l = vfmaq_f32(acc1l, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m00), vget_high_s32(m01))), vmulq_n_f32(w_scl, ls1[b]));
                acc1h = vfmaq_f32(acc1h, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m02), vget_high_s32(m03))), vmulq_n_f32(w_sch, ls1[b]));

                acc2l = vfmaq_f32(acc2l, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m10), vget_low_s32(m11))), vmulq_n_f32(w_scl, ls2[b]));
                acc2h = vfmaq_f32(acc2h, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m12), vget_low_s32(m13))), vmulq_n_f32(w_sch, ls2[b]));
                acc3l = vfmaq_f32(acc3l, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m10), vget_high_s32(m11))), vmulq_n_f32(w_scl, ls3[b]));
                acc3h = vfmaq_f32(acc3h, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m12), vget_high_s32(m13))), vmulq_n_f32(w_sch, ls3[b]));
            }

            vst1q_f32(dst0 + col + 0, acc0l); vst1q_f32(dst0 + col + 4, acc0h);
            vst1q_f32(dst1 + col + 0, acc1l); vst1q_f32(dst1 + col + 4, acc1h);
            vst1q_f32(dst2 + col + 0, acc2l); vst1q_f32(dst2 + col + 4, acc2h);
            vst1q_f32(dst3 + col + 0, acc3l); vst1q_f32(dst3 + col + 4, acc3h);
        }

        for (; col + 4 <= n_end; col += 4) {
            const int8_t* w0 = rhs_q8_nxk + (col + 0) * k;
            const int8_t* w1 = rhs_q8_nxk + (col + 1) * k;
            const int8_t* w2 = rhs_q8_nxk + (col + 2) * k;
            const int8_t* w3 = rhs_q8_nxk + (col + 3) * k;
            const uint16_t* s0 = rhs_scales_bf16 + (col + 0) * blocks_per_row;
            const uint16_t* s1 = rhs_scales_bf16 + (col + 1) * blocks_per_row;
            const uint16_t* s2 = rhs_scales_bf16 + (col + 2) * blocks_per_row;
            const uint16_t* s3 = rhs_scales_bf16 + (col + 3) * blocks_per_row;

            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f);
            float32x4_t acc3 = vdupq_n_f32(0.0f);

            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t base = b * bl;
                int32x4_t m00 = z, m01 = z, m10 = z, m11 = z;
                for (size_t i = 0; i < bl; i += 8) {
                    const size_t off = base + i;
                    int8x16_t a01 = vcombine_s8(vld1_s8(lx0 + off), vld1_s8(lx1 + off));
                    int8x16_t a23 = vcombine_s8(vld1_s8(lx2 + off), vld1_s8(lx3 + off));
                    int8x16_t b01 = vcombine_s8(vld1_s8(w0 + off), vld1_s8(w1 + off));
                    int8x16_t b23 = vcombine_s8(vld1_s8(w2 + off), vld1_s8(w3 + off));
                    m00 = vmmlaq_s32(m00, a01, b01);
                    m01 = vmmlaq_s32(m01, a01, b23);
                    m10 = vmmlaq_s32(m10, a23, b01);
                    m11 = vmmlaq_s32(m11, a23, b23);
                }
                float32x4_t w_sc = voice_i8mm_load_bf16x4_f32(s0[b], s1[b], s2[b], s3[b]);
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m00), vget_low_s32(m01))), vmulq_n_f32(w_sc, ls0[b]));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m00), vget_high_s32(m01))), vmulq_n_f32(w_sc, ls1[b]));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m10), vget_low_s32(m11))), vmulq_n_f32(w_sc, ls2[b]));
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m10), vget_high_s32(m11))), vmulq_n_f32(w_sc, ls3[b]));
            }
            vst1q_f32(dst0 + col, acc0);
            vst1q_f32(dst1 + col, acc1);
            vst1q_f32(dst2 + col, acc2);
            vst1q_f32(dst3 + col, acc3);
        }

        for (; col < n_end; ++col) {
            const int8_t* w = rhs_q8_nxk + col * k;
            const uint16_t* ws = rhs_scales_bf16 + col * blocks_per_row;
            dst0[col] = voice_i8mm_q8_dot_1x1(blocks_per_row, bl, lx0, ls0, w, ws);
            dst1[col] = voice_i8mm_q8_dot_1x1(blocks_per_row, bl, lx1, ls1, w, ws);
            dst2[col] = voice_i8mm_q8_dot_1x1(blocks_per_row, bl, lx2, ls2, w, ws);
            dst3[col] = voice_i8mm_q8_dot_1x1(blocks_per_row, bl, lx3, ls3, w, ws);
        }
    }

    /* 2x8 & 2x4 SMMLA tile for Batch=2 (or remainder rows of m=18!) */
    for (; row + 2 <= m; row += 2) {
        const int8_t* lx0 = lhs_q8 + (row + 0) * k;
        const int8_t* lx1 = lhs_q8 + (row + 1) * k;
        const float* ls0 = lhs_scales + (row + 0) * blocks_per_row;
        const float* ls1 = lhs_scales + (row + 1) * blocks_per_row;
        float* dst0 = dst_f32 + (row + 0) * dst_stride_elems;
        float* dst1 = dst_f32 + (row + 1) * dst_stride_elems;

        size_t col = n_start;
        for (; col + 8 <= n_end; col += 8) {
            const int8_t* w0 = rhs_q8_nxk + (col + 0) * k;
            const int8_t* w1 = rhs_q8_nxk + (col + 1) * k;
            const int8_t* w2 = rhs_q8_nxk + (col + 2) * k;
            const int8_t* w3 = rhs_q8_nxk + (col + 3) * k;
            const int8_t* w4 = rhs_q8_nxk + (col + 4) * k;
            const int8_t* w5 = rhs_q8_nxk + (col + 5) * k;
            const int8_t* w6 = rhs_q8_nxk + (col + 6) * k;
            const int8_t* w7 = rhs_q8_nxk + (col + 7) * k;
            const uint16_t* s0 = rhs_scales_bf16 + (col + 0) * blocks_per_row;
            const uint16_t* s1 = rhs_scales_bf16 + (col + 1) * blocks_per_row;
            const uint16_t* s2 = rhs_scales_bf16 + (col + 2) * blocks_per_row;
            const uint16_t* s3 = rhs_scales_bf16 + (col + 3) * blocks_per_row;
            const uint16_t* s4 = rhs_scales_bf16 + (col + 4) * blocks_per_row;
            const uint16_t* s5 = rhs_scales_bf16 + (col + 5) * blocks_per_row;
            const uint16_t* s6 = rhs_scales_bf16 + (col + 6) * blocks_per_row;
            const uint16_t* s7 = rhs_scales_bf16 + (col + 7) * blocks_per_row;

            float32x4_t acc0l = vdupq_n_f32(0.0f), acc0h = vdupq_n_f32(0.0f);
            float32x4_t acc1l = vdupq_n_f32(0.0f), acc1h = vdupq_n_f32(0.0f);

            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t base = b * bl;
                int32x4_t m00 = z, m01 = z, m02 = z, m03 = z;
                for (size_t i = 0; i < bl; i += 8) {
                    const size_t off = base + i;
                    int8x16_t a01 = vcombine_s8(vld1_s8(lx0 + off), vld1_s8(lx1 + off));
                    m00 = vmmlaq_s32(m00, a01, vcombine_s8(vld1_s8(w0 + off), vld1_s8(w1 + off)));
                    m01 = vmmlaq_s32(m01, a01, vcombine_s8(vld1_s8(w2 + off), vld1_s8(w3 + off)));
                    m02 = vmmlaq_s32(m02, a01, vcombine_s8(vld1_s8(w4 + off), vld1_s8(w5 + off)));
                    m03 = vmmlaq_s32(m03, a01, vcombine_s8(vld1_s8(w6 + off), vld1_s8(w7 + off)));
                }
                float32x4_t w_scl = voice_i8mm_load_bf16x4_f32(s0[b], s1[b], s2[b], s3[b]);
                float32x4_t w_sch = voice_i8mm_load_bf16x4_f32(s4[b], s5[b], s6[b], s7[b]);
                acc0l = vfmaq_f32(acc0l, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m00), vget_low_s32(m01))), vmulq_n_f32(w_scl, ls0[b]));
                acc0h = vfmaq_f32(acc0h, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m02), vget_low_s32(m03))), vmulq_n_f32(w_sch, ls0[b]));
                acc1l = vfmaq_f32(acc1l, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m00), vget_high_s32(m01))), vmulq_n_f32(w_scl, ls1[b]));
                acc1h = vfmaq_f32(acc1h, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m02), vget_high_s32(m03))), vmulq_n_f32(w_sch, ls1[b]));
            }
            vst1q_f32(dst0 + col + 0, acc0l); vst1q_f32(dst0 + col + 4, acc0h);
            vst1q_f32(dst1 + col + 0, acc1l); vst1q_f32(dst1 + col + 4, acc1h);
        }

        for (; col + 4 <= n_end; col += 4) {
            const int8_t* w0 = rhs_q8_nxk + (col + 0) * k;
            const int8_t* w1 = rhs_q8_nxk + (col + 1) * k;
            const int8_t* w2 = rhs_q8_nxk + (col + 2) * k;
            const int8_t* w3 = rhs_q8_nxk + (col + 3) * k;
            const uint16_t* s0 = rhs_scales_bf16 + (col + 0) * blocks_per_row;
            const uint16_t* s1 = rhs_scales_bf16 + (col + 1) * blocks_per_row;
            const uint16_t* s2 = rhs_scales_bf16 + (col + 2) * blocks_per_row;
            const uint16_t* s3 = rhs_scales_bf16 + (col + 3) * blocks_per_row;

            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t base = b * bl;
                int32x4_t m00 = z, m01 = z;
                for (size_t i = 0; i < bl; i += 8) {
                    const size_t off = base + i;
                    int8x16_t a01 = vcombine_s8(vld1_s8(lx0 + off), vld1_s8(lx1 + off));
                    m00 = vmmlaq_s32(m00, a01, vcombine_s8(vld1_s8(w0 + off), vld1_s8(w1 + off)));
                    m01 = vmmlaq_s32(m01, a01, vcombine_s8(vld1_s8(w2 + off), vld1_s8(w3 + off)));
                }
                float32x4_t w_sc = voice_i8mm_load_bf16x4_f32(s0[b], s1[b], s2[b], s3[b]);
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m00), vget_low_s32(m01))), vmulq_n_f32(w_sc, ls0[b]));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m00), vget_high_s32(m01))), vmulq_n_f32(w_sc, ls1[b]));
            }
            vst1q_f32(dst0 + col, acc0);
            vst1q_f32(dst1 + col, acc1);
        }

        for (; col < n_end; ++col) {
            const int8_t* w = rhs_q8_nxk + col * k;
            const uint16_t* ws = rhs_scales_bf16 + col * blocks_per_row;
            dst0[col] = voice_i8mm_q8_dot_1x1(blocks_per_row, bl, lx0, ls0, w, ws);
            dst1[col] = voice_i8mm_q8_dot_1x1(blocks_per_row, bl, lx1, ls1, w, ws);
        }
    }

    /* Odd tail row delegates cleanly to the DotProd 1x4 kernel */
    if (row < m) {
        return voice_kai_matmul_q8_g32_dotprod_slice(
            m - row,
            n_start,
            n_count,
            k,
            bl,
            lhs_q8 + row * k,
            lhs_scales + row * blocks_per_row,
            rhs_q8_nxk,
            rhs_scales_bf16,
            dst_f32 + row * dst_stride_elems,
            dst_stride_elems
        );
    }
    return 0;
}

static inline void voice_i8mm_store_w8a8_row8(
    float* dst,
    int32x4_t m0,
    int32x4_t m1,
    int32x4_t m2,
    int32x4_t m3,
    int is_high,
    float32x4_t scl_lo,
    float32x4_t scl_hi,
    const float* bias_opt,
    float beta
) {
    int32x4_t il = is_high
        ? vcombine_s32(vget_high_s32(m0), vget_high_s32(m1))
        : vcombine_s32(vget_low_s32(m0), vget_low_s32(m1));
    int32x4_t ih = is_high
        ? vcombine_s32(vget_high_s32(m2), vget_high_s32(m3))
        : vcombine_s32(vget_low_s32(m2), vget_low_s32(m3));
    float32x4_t fl = vmulq_f32(vcvtq_f32_s32(il), scl_lo);
    float32x4_t fh = vmulq_f32(vcvtq_f32_s32(ih), scl_hi);
    if (bias_opt) {
        fl = vaddq_f32(fl, vld1q_f32(bias_opt + 0));
        fh = vaddq_f32(fh, vld1q_f32(bias_opt + 4));
    }
    if (beta != 0.0f) {
        fl = vfmaq_n_f32(fl, vld1q_f32(dst + 0), beta);
        fh = vfmaq_n_f32(fh, vld1q_f32(dst + 4), beta);
    }
    vst1q_f32(dst + 0, fl);
    vst1q_f32(dst + 4, fh);
}

/* Pure-INT32-loop 6x8 ARMv8.6-A i8mm SMMLA (`vmmlaq_s32`) W8A8 NT GEMM:
 * - Zero dequant / zero float conversion inside the entire K loop!
 * - Sequential 64B cache-line loads on pre-packed `[N/8][K/8][64B]` weights.
 * - 6x8 register tile (24 vmmlaq_s32 = 768 INT8 MACs per k+=16 iteration, zero spills).
 */
int32_t voice_kai_sgemm_nt_w8a8_i8mm_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    const int8_t* a_q8,
    const float* a_scales,
    const int8_t* b_packed,
    const float* b_scales,
    const float* bias_opt,
    float* c,
    size_t c_stride,
    float beta
) {
    if (k == 0 || k > INT32_MAX / (128 * 128) || (k % 16) != 0 || (n_start % 8) != 0 || (n_count % 8) != 0) {
        return -1;
    }
    if (m == 0 || n_count == 0) {
        return 0;
    }
    if (!a_q8 || !a_scales || !b_packed || !b_scales || !c || c_stride < n_start + n_count) {
        return -1;
    }

    const size_t k_blocks = k / 8;
    const size_t n_end = n_start + n_count;
    const int32x4_t zero = vdupq_n_s32(0);
    const size_t MC = 96;

    for (size_t mc = 0; mc < m; mc += MC) {
        const size_t mc_end = (mc + MC < m) ? (mc + MC) : m;

        for (size_t col = n_start; col < n_end; col += 8) {
            const int8_t* b_col_base = b_packed + (col / 8) * k_blocks * 64;
            const float32x4_t bs_lo = vld1q_f32(b_scales + col + 0);
            const float32x4_t bs_hi = vld1q_f32(b_scales + col + 4);
            const float* bias_col = bias_opt ? (bias_opt + col) : NULL;

            size_t row = mc;
            for (; row + 6 <= mc_end; row += 6) {
                const int8_t* a0 = a_q8 + (row + 0) * k;
                const int8_t* a1 = a_q8 + (row + 1) * k;
                const int8_t* a2 = a_q8 + (row + 2) * k;
                const int8_t* a3 = a_q8 + (row + 3) * k;
                const int8_t* a4 = a_q8 + (row + 4) * k;
                const int8_t* a5 = a_q8 + (row + 5) * k;

                int32x4_t m00 = zero, m01 = zero, m02 = zero, m03 = zero;
                int32x4_t m10 = zero, m11 = zero, m12 = zero, m13 = zero;
                int32x4_t m20 = zero, m21 = zero, m22 = zero, m23 = zero;

                const int8_t* bp = b_col_base;
                for (size_t kk = 0; kk < k; kk += 16) {
                    uint64x2_t r0 = vreinterpretq_u64_s8(vld1q_s8(a0 + kk));
                    uint64x2_t r1 = vreinterpretq_u64_s8(vld1q_s8(a1 + kk));
                    uint64x2_t r2 = vreinterpretq_u64_s8(vld1q_s8(a2 + kk));
                    uint64x2_t r3 = vreinterpretq_u64_s8(vld1q_s8(a3 + kk));
                    uint64x2_t r4 = vreinterpretq_u64_s8(vld1q_s8(a4 + kk));
                    uint64x2_t r5 = vreinterpretq_u64_s8(vld1q_s8(a5 + kk));

                    /* First 8 K elements (kk .. kk+8) */
                    int8x16_t a01 = vreinterpretq_s8_u64(vzip1q_u64(r0, r1));
                    int8x16_t a23 = vreinterpretq_s8_u64(vzip1q_u64(r2, r3));
                    int8x16_t a45 = vreinterpretq_s8_u64(vzip1q_u64(r4, r5));

                    int8x16_t b01 = vld1q_s8(bp + 0);
                    int8x16_t b23 = vld1q_s8(bp + 16);
                    int8x16_t b45 = vld1q_s8(bp + 32);
                    int8x16_t b67 = vld1q_s8(bp + 48);

                    m00 = vmmlaq_s32(m00, a01, b01);
                    m01 = vmmlaq_s32(m01, a01, b23);
                    m02 = vmmlaq_s32(m02, a01, b45);
                    m03 = vmmlaq_s32(m03, a01, b67);

                    m10 = vmmlaq_s32(m10, a23, b01);
                    m11 = vmmlaq_s32(m11, a23, b23);
                    m12 = vmmlaq_s32(m12, a23, b45);
                    m13 = vmmlaq_s32(m13, a23, b67);

                    m20 = vmmlaq_s32(m20, a45, b01);
                    m21 = vmmlaq_s32(m21, a45, b23);
                    m22 = vmmlaq_s32(m22, a45, b45);
                    m23 = vmmlaq_s32(m23, a45, b67);

                    /* Second 8 K elements (kk+8 .. kk+16) */
                    a01 = vreinterpretq_s8_u64(vzip2q_u64(r0, r1));
                    a23 = vreinterpretq_s8_u64(vzip2q_u64(r2, r3));
                    a45 = vreinterpretq_s8_u64(vzip2q_u64(r4, r5));

                    b01 = vld1q_s8(bp + 64);
                    b23 = vld1q_s8(bp + 80);
                    b45 = vld1q_s8(bp + 96);
                    b67 = vld1q_s8(bp + 112);

                    m00 = vmmlaq_s32(m00, a01, b01);
                    m01 = vmmlaq_s32(m01, a01, b23);
                    m02 = vmmlaq_s32(m02, a01, b45);
                    m03 = vmmlaq_s32(m03, a01, b67);

                    m10 = vmmlaq_s32(m10, a23, b01);
                    m11 = vmmlaq_s32(m11, a23, b23);
                    m12 = vmmlaq_s32(m12, a23, b45);
                    m13 = vmmlaq_s32(m13, a23, b67);

                    m20 = vmmlaq_s32(m20, a45, b01);
                    m21 = vmmlaq_s32(m21, a45, b23);
                    m22 = vmmlaq_s32(m22, a45, b45);
                    m23 = vmmlaq_s32(m23, a45, b67);

                    bp += 128;
                }

                voice_i8mm_store_w8a8_row8(c + (row + 0) * c_stride + col, m00, m01, m02, m03, 0, vmulq_n_f32(bs_lo, a_scales[row + 0]), vmulq_n_f32(bs_hi, a_scales[row + 0]), bias_col, beta);
                voice_i8mm_store_w8a8_row8(c + (row + 1) * c_stride + col, m00, m01, m02, m03, 1, vmulq_n_f32(bs_lo, a_scales[row + 1]), vmulq_n_f32(bs_hi, a_scales[row + 1]), bias_col, beta);
                voice_i8mm_store_w8a8_row8(c + (row + 2) * c_stride + col, m10, m11, m12, m13, 0, vmulq_n_f32(bs_lo, a_scales[row + 2]), vmulq_n_f32(bs_hi, a_scales[row + 2]), bias_col, beta);
                voice_i8mm_store_w8a8_row8(c + (row + 3) * c_stride + col, m10, m11, m12, m13, 1, vmulq_n_f32(bs_lo, a_scales[row + 3]), vmulq_n_f32(bs_hi, a_scales[row + 3]), bias_col, beta);
                voice_i8mm_store_w8a8_row8(c + (row + 4) * c_stride + col, m20, m21, m22, m23, 0, vmulq_n_f32(bs_lo, a_scales[row + 4]), vmulq_n_f32(bs_hi, a_scales[row + 4]), bias_col, beta);
                voice_i8mm_store_w8a8_row8(c + (row + 5) * c_stride + col, m20, m21, m22, m23, 1, vmulq_n_f32(bs_lo, a_scales[row + 5]), vmulq_n_f32(bs_hi, a_scales[row + 5]), bias_col, beta);
            }

            for (; row + 2 <= mc_end; row += 2) {
                const int8_t* a0 = a_q8 + (row + 0) * k;
                const int8_t* a1 = a_q8 + (row + 1) * k;
                int32x4_t m00 = zero, m01 = zero, m02 = zero, m03 = zero;
                const int8_t* bp = b_col_base;
                for (size_t kk = 0; kk < k; kk += 16) {
                    uint64x2_t r0 = vreinterpretq_u64_s8(vld1q_s8(a0 + kk));
                    uint64x2_t r1 = vreinterpretq_u64_s8(vld1q_s8(a1 + kk));
                    int8x16_t a01 = vreinterpretq_s8_u64(vzip1q_u64(r0, r1));
                    m00 = vmmlaq_s32(m00, a01, vld1q_s8(bp + 0));
                    m01 = vmmlaq_s32(m01, a01, vld1q_s8(bp + 16));
                    m02 = vmmlaq_s32(m02, a01, vld1q_s8(bp + 32));
                    m03 = vmmlaq_s32(m03, a01, vld1q_s8(bp + 48));
                    a01 = vreinterpretq_s8_u64(vzip2q_u64(r0, r1));
                    m00 = vmmlaq_s32(m00, a01, vld1q_s8(bp + 64));
                    m01 = vmmlaq_s32(m01, a01, vld1q_s8(bp + 80));
                    m02 = vmmlaq_s32(m02, a01, vld1q_s8(bp + 96));
                    m03 = vmmlaq_s32(m03, a01, vld1q_s8(bp + 112));
                    bp += 128;
                }
                voice_i8mm_store_w8a8_row8(c + (row + 0) * c_stride + col, m00, m01, m02, m03, 0, vmulq_n_f32(bs_lo, a_scales[row + 0]), vmulq_n_f32(bs_hi, a_scales[row + 0]), bias_col, beta);
                voice_i8mm_store_w8a8_row8(c + (row + 1) * c_stride + col, m00, m01, m02, m03, 1, vmulq_n_f32(bs_lo, a_scales[row + 1]), vmulq_n_f32(bs_hi, a_scales[row + 1]), bias_col, beta);
            }

            if (row < mc_end) {
                const int8_t* a0 = a_q8 + row * k;
                int32x4_t m00 = zero, m01 = zero, m02 = zero, m03 = zero;
                const int8_t* bp = b_col_base;
                for (size_t kk = 0; kk < k; kk += 16) {
                    uint64x2_t r0 = vreinterpretq_u64_s8(vld1q_s8(a0 + kk));
                    int8x16_t a00 = vreinterpretq_s8_u64(vzip1q_u64(r0, r0));
                    m00 = vmmlaq_s32(m00, a00, vld1q_s8(bp + 0));
                    m01 = vmmlaq_s32(m01, a00, vld1q_s8(bp + 16));
                    m02 = vmmlaq_s32(m02, a00, vld1q_s8(bp + 32));
                    m03 = vmmlaq_s32(m03, a00, vld1q_s8(bp + 48));
                    a00 = vreinterpretq_s8_u64(vzip2q_u64(r0, r0));
                    m00 = vmmlaq_s32(m00, a00, vld1q_s8(bp + 64));
                    m01 = vmmlaq_s32(m01, a00, vld1q_s8(bp + 80));
                    m02 = vmmlaq_s32(m02, a00, vld1q_s8(bp + 96));
                    m03 = vmmlaq_s32(m03, a00, vld1q_s8(bp + 112));
                    bp += 128;
                }
                voice_i8mm_store_w8a8_row8(c + row * c_stride + col, m00, m01, m02, m03, 0, vmulq_n_f32(bs_lo, a_scales[row]), vmulq_n_f32(bs_hi, a_scales[row]), bias_col, beta);
            }
        }
    }
    return 0;
}

#else

int32_t voice_kai_matmul_q8_g32_i8mm_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const int8_t* lhs_q8,
    const float* lhs_scales,
    const int8_t* rhs_q8_nxk,
    const uint16_t* rhs_scales_bf16,
    float* dst_f32,
    size_t dst_stride_elems
) {
    return voice_kai_matmul_q8_g32_slice(
        m,
        n_start,
        n_count,
        k,
        bl,
        lhs_q8,
        lhs_scales,
        rhs_q8_nxk,
        rhs_scales_bf16,
        dst_f32,
        dst_stride_elems
    );
}

int32_t voice_kai_sgemm_nt_w8a8_i8mm_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    const int8_t* a_q8,
    const float* a_scales,
    const int8_t* b_packed,
    const float* b_scales,
    const float* bias_opt,
    float* c,
    size_t c_stride,
    float beta
) {
    return voice_kai_sgemm_nt_w8a8_portable_slice(
        m, n_start, n_count, k, a_q8, a_scales, b_packed, b_scales, bias_opt, c, c_stride, beta
    );
}

#endif
