#include "kleidiai_bridge.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float voice_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

#include <arm_neon.h>

static inline float32x4_t voice_load_bf16x4_f32(
    uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3
) {
    uint32_t u[4] = {
        ((uint32_t)b0) << 16,
        ((uint32_t)b1) << 16,
        ((uint32_t)b2) << 16,
        ((uint32_t)b3) << 16,
    };
    return vreinterpretq_f32_u32(vld1q_u32(u));
}

static inline float32x4_t voice_hsum4_s32_to_f32(
    int32x4_t d0, int32x4_t d1, int32x4_t d2, int32x4_t d3
) {
    int32x4_t p01 = vpaddq_s32(d0, d1);
    int32x4_t p23 = vpaddq_s32(d2, d3);
    return vcvtq_f32_s32(vpaddq_s32(p01, p23));
}

static inline float neon_q8_dot_1x1(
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
        for (size_t i = 0; i < bl; i += 32) {
            d = vdotq_s32(d, vld1q_s8(lx + base + i), vld1q_s8(w + base + i));
            d = vdotq_s32(d, vld1q_s8(lx + base + i + 16), vld1q_s8(w + base + i + 16));
        }
        acc += (float)vaddvq_s32(d) * (ls[b] * voice_bf16_to_f32(ws[b]));
    }
    return acc;
}

int32_t voice_kai_matmul_q8_g32_dotprod_slice(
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

    /* 4x4 register-blocked tile: loads each 4-column weight block ONCE for 4 batch rows (4x BW cut!) */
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

            if (bl == 32) {
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    const size_t off = b * 32;
                    int8x16_t w0_lo = vld1q_s8(w0 + off);
                    int8x16_t w0_hi = vld1q_s8(w0 + off + 16);
                    int8x16_t w1_lo = vld1q_s8(w1 + off);
                    int8x16_t w1_hi = vld1q_s8(w1 + off + 16);
                    int8x16_t w2_lo = vld1q_s8(w2 + off);
                    int8x16_t w2_hi = vld1q_s8(w2 + off + 16);
                    int8x16_t w3_lo = vld1q_s8(w3 + off);
                    int8x16_t w3_hi = vld1q_s8(w3 + off + 16);
                    float32x4_t w_sc = voice_load_bf16x4_f32(s0[b], s1[b], s2[b], s3[b]);

                    {
                        int8x16_t a_lo = vld1q_s8(lx0 + off);
                        int8x16_t a_hi = vld1q_s8(lx0 + off + 16);
                        int32x4_t d0 = vdotq_s32(vdotq_s32(z, a_lo, w0_lo), a_hi, w0_hi);
                        int32x4_t d1 = vdotq_s32(vdotq_s32(z, a_lo, w1_lo), a_hi, w1_hi);
                        int32x4_t d2 = vdotq_s32(vdotq_s32(z, a_lo, w2_lo), a_hi, w2_hi);
                        int32x4_t d3 = vdotq_s32(vdotq_s32(z, a_lo, w3_lo), a_hi, w3_hi);
                        acc0 = vfmaq_f32(acc0, voice_hsum4_s32_to_f32(d0, d1, d2, d3), vmulq_n_f32(w_sc, ls0[b]));
                    }
                    {
                        int8x16_t a_lo = vld1q_s8(lx1 + off);
                        int8x16_t a_hi = vld1q_s8(lx1 + off + 16);
                        int32x4_t d0 = vdotq_s32(vdotq_s32(z, a_lo, w0_lo), a_hi, w0_hi);
                        int32x4_t d1 = vdotq_s32(vdotq_s32(z, a_lo, w1_lo), a_hi, w1_hi);
                        int32x4_t d2 = vdotq_s32(vdotq_s32(z, a_lo, w2_lo), a_hi, w2_hi);
                        int32x4_t d3 = vdotq_s32(vdotq_s32(z, a_lo, w3_lo), a_hi, w3_hi);
                        acc1 = vfmaq_f32(acc1, voice_hsum4_s32_to_f32(d0, d1, d2, d3), vmulq_n_f32(w_sc, ls1[b]));
                    }
                    {
                        int8x16_t a_lo = vld1q_s8(lx2 + off);
                        int8x16_t a_hi = vld1q_s8(lx2 + off + 16);
                        int32x4_t d0 = vdotq_s32(vdotq_s32(z, a_lo, w0_lo), a_hi, w0_hi);
                        int32x4_t d1 = vdotq_s32(vdotq_s32(z, a_lo, w1_lo), a_hi, w1_hi);
                        int32x4_t d2 = vdotq_s32(vdotq_s32(z, a_lo, w2_lo), a_hi, w2_hi);
                        int32x4_t d3 = vdotq_s32(vdotq_s32(z, a_lo, w3_lo), a_hi, w3_hi);
                        acc2 = vfmaq_f32(acc2, voice_hsum4_s32_to_f32(d0, d1, d2, d3), vmulq_n_f32(w_sc, ls2[b]));
                    }
                    {
                        int8x16_t a_lo = vld1q_s8(lx3 + off);
                        int8x16_t a_hi = vld1q_s8(lx3 + off + 16);
                        int32x4_t d0 = vdotq_s32(vdotq_s32(z, a_lo, w0_lo), a_hi, w0_hi);
                        int32x4_t d1 = vdotq_s32(vdotq_s32(z, a_lo, w1_lo), a_hi, w1_hi);
                        int32x4_t d2 = vdotq_s32(vdotq_s32(z, a_lo, w2_lo), a_hi, w2_hi);
                        int32x4_t d3 = vdotq_s32(vdotq_s32(z, a_lo, w3_lo), a_hi, w3_hi);
                        acc3 = vfmaq_f32(acc3, voice_hsum4_s32_to_f32(d0, d1, d2, d3), vmulq_n_f32(w_sc, ls3[b]));
                    }
                }
            } else {
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    const size_t base = b * bl;
                    int32x4_t r0d0 = z, r0d1 = z, r0d2 = z, r0d3 = z;
                    int32x4_t r1d0 = z, r1d1 = z, r1d2 = z, r1d3 = z;
                    int32x4_t r2d0 = z, r2d1 = z, r2d2 = z, r2d3 = z;
                    int32x4_t r3d0 = z, r3d1 = z, r3d2 = z, r3d3 = z;
                    for (size_t i = 0; i < bl; i += 16) {
                        const size_t off = base + i;
                        int8x16_t w0v = vld1q_s8(w0 + off);
                        int8x16_t w1v = vld1q_s8(w1 + off);
                        int8x16_t w2v = vld1q_s8(w2 + off);
                        int8x16_t w3v = vld1q_s8(w3 + off);

                        int8x16_t a0 = vld1q_s8(lx0 + off);
                        r0d0 = vdotq_s32(r0d0, a0, w0v);
                        r0d1 = vdotq_s32(r0d1, a0, w1v);
                        r0d2 = vdotq_s32(r0d2, a0, w2v);
                        r0d3 = vdotq_s32(r0d3, a0, w3v);

                        int8x16_t a1 = vld1q_s8(lx1 + off);
                        r1d0 = vdotq_s32(r1d0, a1, w0v);
                        r1d1 = vdotq_s32(r1d1, a1, w1v);
                        r1d2 = vdotq_s32(r1d2, a1, w2v);
                        r1d3 = vdotq_s32(r1d3, a1, w3v);

                        int8x16_t a2 = vld1q_s8(lx2 + off);
                        r2d0 = vdotq_s32(r2d0, a2, w0v);
                        r2d1 = vdotq_s32(r2d1, a2, w1v);
                        r2d2 = vdotq_s32(r2d2, a2, w2v);
                        r2d3 = vdotq_s32(r2d3, a2, w3v);

                        int8x16_t a3 = vld1q_s8(lx3 + off);
                        r3d0 = vdotq_s32(r3d0, a3, w0v);
                        r3d1 = vdotq_s32(r3d1, a3, w1v);
                        r3d2 = vdotq_s32(r3d2, a3, w2v);
                        r3d3 = vdotq_s32(r3d3, a3, w3v);
                    }
                    float32x4_t w_sc = voice_load_bf16x4_f32(s0[b], s1[b], s2[b], s3[b]);
                    acc0 = vfmaq_f32(acc0, voice_hsum4_s32_to_f32(r0d0, r0d1, r0d2, r0d3), vmulq_n_f32(w_sc, ls0[b]));
                    acc1 = vfmaq_f32(acc1, voice_hsum4_s32_to_f32(r1d0, r1d1, r1d2, r1d3), vmulq_n_f32(w_sc, ls1[b]));
                    acc2 = vfmaq_f32(acc2, voice_hsum4_s32_to_f32(r2d0, r2d1, r2d2, r2d3), vmulq_n_f32(w_sc, ls2[b]));
                    acc3 = vfmaq_f32(acc3, voice_hsum4_s32_to_f32(r3d0, r3d1, r3d2, r3d3), vmulq_n_f32(w_sc, ls3[b]));
                }
            }

            vst1q_f32(dst0 + col, acc0);
            vst1q_f32(dst1 + col, acc1);
            vst1q_f32(dst2 + col, acc2);
            vst1q_f32(dst3 + col, acc3);
        }

        for (; col < n_end; ++col) {
            const int8_t* w = rhs_q8_nxk + col * k;
            const uint16_t* ws = rhs_scales_bf16 + col * blocks_per_row;
            dst0[col] = neon_q8_dot_1x1(blocks_per_row, bl, lx0, ls0, w, ws);
            dst1[col] = neon_q8_dot_1x1(blocks_per_row, bl, lx1, ls1, w, ws);
            dst2[col] = neon_q8_dot_1x1(blocks_per_row, bl, lx2, ls2, w, ws);
            dst3[col] = neon_q8_dot_1x1(blocks_per_row, bl, lx3, ls3, w, ws);
        }
    }

    /* 2x4 tile for Batch=2 (thermal Moderate) or remainder rows */
    for (; row + 2 <= m; row += 2) {
        const int8_t* lx0 = lhs_q8 + (row + 0) * k;
        const int8_t* lx1 = lhs_q8 + (row + 1) * k;
        const float* ls0 = lhs_scales + (row + 0) * blocks_per_row;
        const float* ls1 = lhs_scales + (row + 1) * blocks_per_row;
        float* dst0 = dst_f32 + (row + 0) * dst_stride_elems;
        float* dst1 = dst_f32 + (row + 1) * dst_stride_elems;

        size_t col = n_start;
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
                int32x4_t r0d0 = z, r0d1 = z, r0d2 = z, r0d3 = z;
                int32x4_t r1d0 = z, r1d1 = z, r1d2 = z, r1d3 = z;
                for (size_t i = 0; i < bl; i += 16) {
                    const size_t off = base + i;
                    int8x16_t w0v = vld1q_s8(w0 + off);
                    int8x16_t w1v = vld1q_s8(w1 + off);
                    int8x16_t w2v = vld1q_s8(w2 + off);
                    int8x16_t w3v = vld1q_s8(w3 + off);

                    int8x16_t a0 = vld1q_s8(lx0 + off);
                    r0d0 = vdotq_s32(r0d0, a0, w0v);
                    r0d1 = vdotq_s32(r0d1, a0, w1v);
                    r0d2 = vdotq_s32(r0d2, a0, w2v);
                    r0d3 = vdotq_s32(r0d3, a0, w3v);

                    int8x16_t a1 = vld1q_s8(lx1 + off);
                    r1d0 = vdotq_s32(r1d0, a1, w0v);
                    r1d1 = vdotq_s32(r1d1, a1, w1v);
                    r1d2 = vdotq_s32(r1d2, a1, w2v);
                    r1d3 = vdotq_s32(r1d3, a1, w3v);
                }
                float32x4_t w_sc = voice_load_bf16x4_f32(s0[b], s1[b], s2[b], s3[b]);
                acc0 = vfmaq_f32(acc0, voice_hsum4_s32_to_f32(r0d0, r0d1, r0d2, r0d3), vmulq_n_f32(w_sc, ls0[b]));
                acc1 = vfmaq_f32(acc1, voice_hsum4_s32_to_f32(r1d0, r1d1, r1d2, r1d3), vmulq_n_f32(w_sc, ls1[b]));
            }
            vst1q_f32(dst0 + col, acc0);
            vst1q_f32(dst1 + col, acc1);
        }

        for (; col < n_end; ++col) {
            const int8_t* w = rhs_q8_nxk + col * k;
            const uint16_t* ws = rhs_scales_bf16 + col * blocks_per_row;
            dst0[col] = neon_q8_dot_1x1(blocks_per_row, bl, lx0, ls0, w, ws);
            dst1[col] = neon_q8_dot_1x1(blocks_per_row, bl, lx1, ls1, w, ws);
        }
    }

    /* 1x4 tile for Batch=1 (streaming S1) or odd tail row */
    for (; row < m; ++row) {
        const int8_t* lx = lhs_q8 + row * k;
        const float* ls = lhs_scales + row * blocks_per_row;
        float* dst_row = dst_f32 + row * dst_stride_elems;

        size_t col = n_start;
        for (; col + 4 <= n_end; col += 4) {
            const int8_t* w0 = rhs_q8_nxk + (col + 0) * k;
            const int8_t* w1 = rhs_q8_nxk + (col + 1) * k;
            const int8_t* w2 = rhs_q8_nxk + (col + 2) * k;
            const int8_t* w3 = rhs_q8_nxk + (col + 3) * k;
            const uint16_t* s0 = rhs_scales_bf16 + (col + 0) * blocks_per_row;
            const uint16_t* s1 = rhs_scales_bf16 + (col + 1) * blocks_per_row;
            const uint16_t* s2 = rhs_scales_bf16 + (col + 2) * blocks_per_row;
            const uint16_t* s3 = rhs_scales_bf16 + (col + 3) * blocks_per_row;

            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t base = b * bl;
                int32x4_t d0 = z, d1 = z, d2 = z, d3 = z;
                for (size_t i = 0; i < bl; i += 32) {
                    const size_t off = base + i;
                    int8x16_t a_lo = vld1q_s8(lx + off);
                    int8x16_t a_hi = vld1q_s8(lx + off + 16);
                    d0 = vdotq_s32(vdotq_s32(d0, a_lo, vld1q_s8(w0 + off)), a_hi, vld1q_s8(w0 + off + 16));
                    d1 = vdotq_s32(vdotq_s32(d1, a_lo, vld1q_s8(w1 + off)), a_hi, vld1q_s8(w1 + off + 16));
                    d2 = vdotq_s32(vdotq_s32(d2, a_lo, vld1q_s8(w2 + off)), a_hi, vld1q_s8(w2 + off + 16));
                    d3 = vdotq_s32(vdotq_s32(d3, a_lo, vld1q_s8(w3 + off)), a_hi, vld1q_s8(w3 + off + 16));
                }
                float32x4_t w_sc = voice_load_bf16x4_f32(s0[b], s1[b], s2[b], s3[b]);
                acc = vfmaq_f32(acc, voice_hsum4_s32_to_f32(d0, d1, d2, d3), vmulq_n_f32(w_sc, ls[b]));
            }
            vst1q_f32(dst_row + col, acc);
        }

        for (; col < n_end; ++col) {
            const int8_t* w = rhs_q8_nxk + col * k;
            const uint16_t* ws = rhs_scales_bf16 + col * blocks_per_row;
            dst_row[col] = neon_q8_dot_1x1(blocks_per_row, bl, lx, ls, w, ws);
        }
    }

    return 0;
}
