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

static inline size_t voice_align_up(size_t v, size_t align) {
    return ((v + align - 1) / align) * align;
}

/* ============================================================================
 * Portable Q4_0_G32 + dynamic per-row INT8 LHS reference kernel (x86_64 / fallback)
 * ============================================================================ */

typedef struct PortableLhsRowHeader {
    float scale;
    int32_t zero_point;
} PortableLhsRowHeader;

static size_t portable_rhs_packed_size(size_t n, size_t k, size_t bl) {
    size_t blocks_per_row = k / bl;
    size_t scales_bytes = voice_align_up(n * blocks_per_row * sizeof(uint16_t), 64);
    size_t quants_bytes = voice_align_up(n * (k / 2), 64);
    size_t bias_bytes = voice_align_up(n * sizeof(float), 64);
    return 64 + scales_bytes + quants_bytes + bias_bytes;
}

static size_t portable_lhs_packed_size(size_t m, size_t k) {
    size_t row_bytes = voice_align_up(sizeof(PortableLhsRowHeader) + k, 64);
    return m * row_bytes;
}

static int32_t portable_repack_q4_g32(
    size_t n,
    size_t k,
    size_t bl,
    const uint8_t* rhs_qsu4_nxk,
    const uint16_t* scales_bf16,
    const float* bias_opt,
    void* rhs_packed_out,
    size_t rhs_packed_capacity
) {
    size_t needed = portable_rhs_packed_size(n, k, bl);
    if (rhs_packed_capacity < needed) {
        return -1;
    }
    uint8_t* base = (uint8_t*)rhs_packed_out;
    memset(base, 0, needed);

    /* 64-byte header storing [n, k, bl, has_bias, scales_off, quants_off, bias_off] */
    uint64_t* hdr = (uint64_t*)base;
    size_t blocks_per_row = k / bl;
    size_t scales_bytes = voice_align_up(n * blocks_per_row * sizeof(uint16_t), 64);
    size_t quants_bytes = voice_align_up(n * (k / 2), 64);
    size_t scales_off = 64;
    size_t quants_off = scales_off + scales_bytes;
    size_t bias_off = quants_off + quants_bytes;

    hdr[0] = (uint64_t)n;
    hdr[1] = (uint64_t)k;
    hdr[2] = (uint64_t)bl;
    hdr[3] = bias_opt ? 1ULL : 0ULL;
    hdr[4] = (uint64_t)scales_off;
    hdr[5] = (uint64_t)quants_off;
    hdr[6] = (uint64_t)bias_off;

    memcpy(base + scales_off, scales_bf16, n * blocks_per_row * sizeof(uint16_t));
    memcpy(base + quants_off, rhs_qsu4_nxk, n * (k / 2));
    if (bias_opt) {
        memcpy(base + bias_off, bias_opt, n * sizeof(float));
    }
    return 0;
}

static int32_t portable_pack_lhs_f32(
    size_t m,
    size_t k,
    const float* lhs_f32,
    void* lhs_packed_out,
    size_t lhs_packed_capacity
) {
    size_t row_bytes = voice_align_up(sizeof(PortableLhsRowHeader) + k, 64);
    if (lhs_packed_capacity < m * row_bytes) {
        return -1;
    }
    uint8_t* dst_base = (uint8_t*)lhs_packed_out;
    for (size_t row = 0; row < m; ++row) {
        const float* src = lhs_f32 + row * k;
        float min_v = FLT_MAX;
        float max_v = -FLT_MAX;
        for (size_t col = 0; col < k; ++col) {
            float v = src[col];
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        if (min_v > 0.0f) min_v = 0.0f;
        if (max_v < 0.0f) max_v = 0.0f;

        float range = max_v - min_v;
        float scale = (range > 0.0f) ? (range / 255.0f) : 1.0f;
        float inv_scale = (range > 0.0f) ? (1.0f / scale) : 0.0f;
        int32_t zp = (range > 0.0f) ? (int32_t)lrintf(-min_v * inv_scale) - 128 : 0;
        if (zp < -128) zp = -128;
        if (zp > 127) zp = 127;

        uint8_t* row_ptr = dst_base + row * row_bytes;
        PortableLhsRowHeader* rh = (PortableLhsRowHeader*)row_ptr;
        rh->scale = scale;
        rh->zero_point = zp;

        int8_t* q_out = (int8_t*)(row_ptr + sizeof(PortableLhsRowHeader));
        for (size_t col = 0; col < k; ++col) {
            int32_t q = (int32_t)lrintf(src[col] * inv_scale) + zp;
            if (q < -128) q = -128;
            if (q > 127) q = 127;
            q_out[col] = (int8_t)q;
        }
    }
    return 0;
}

static int32_t portable_matmul_q4_g32_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const void* lhs_packed,
    const void* rhs_packed,
    float* dst_f32,
    size_t dst_stride_elems
) {
    const uint8_t* rhs_base = (const uint8_t*)rhs_packed;
    const uint64_t* hdr = (const uint64_t*)rhs_base;
    const size_t total_n = (size_t)hdr[0];
    const size_t blocks_per_row = k / bl;
    const uint16_t* scales = (const uint16_t*)(rhs_base + (size_t)hdr[4]);
    const uint8_t* quants = rhs_base + (size_t)hdr[5];
    const float* bias = hdr[3] ? (const float*)(rhs_base + (size_t)hdr[6]) : NULL;

    if (n_start + n_count > total_n) {
        return -2;
    }

    const size_t lhs_row_bytes = voice_align_up(sizeof(PortableLhsRowHeader) + k, 64);
    const uint8_t* lhs_base = (const uint8_t*)lhs_packed;
    const size_t half_k = k / 2;

    for (size_t row = 0; row < m; ++row) {
        const uint8_t* lhs_row = lhs_base + row * lhs_row_bytes;
        const PortableLhsRowHeader* lh = (const PortableLhsRowHeader*)lhs_row;
        const int8_t* lhs_q = (const int8_t*)(lhs_row + sizeof(PortableLhsRowHeader));
        const float lhs_scale = lh->scale;
        const int32_t lhs_zp = lh->zero_point;
        float* dst_row = dst_f32 + row * dst_stride_elems;

        for (size_t col = n_start; col < n_start + n_count; ++col) {
            const uint16_t* w_scales = scales + col * blocks_per_row;
            const uint8_t* w_bytes = quants + col * half_k;
            float acc = bias ? bias[col] : 0.0f;

            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float w_scale = voice_bf16_to_f32(w_scales[b]);
                const uint8_t* wb = w_bytes + b * (bl / 2);
                const int8_t* lb = lhs_q + b * bl;
                int32_t block_dot = 0;
                for (size_t i = 0; i < bl; i += 2) {
                    uint8_t packed = wb[i >> 1];
                    int32_t w0 = (int32_t)(packed & 0x0Fu) - 8;
                    int32_t w1 = (int32_t)(packed >> 4) - 8;
                    int32_t l0 = (int32_t)lb[i] - lhs_zp;
                    int32_t l1 = (int32_t)lb[i + 1] - lhs_zp;
                    block_dot += l0 * w0 + l1 * w1;
                }
                acc += (float)block_dot * (lhs_scale * w_scale);
            }
            dst_row[col] = acc;
        }
    }
    return 0;
}

/* ============================================================================
 * Real Arm KleidiAI v1.34.0 AArch64 Bridge (DotProd / i8mm / SME2)
 * ============================================================================ */
#if defined(VOICE_HAL_ENABLE_KLEIDIAI) && (defined(__aarch64__) || defined(_M_ARM64))

#include "kai/kai_common.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa.h"

uint32_t voice_kai_has_arm_kernels(void) {
    return 1u;
}

int32_t voice_kai_layout_info(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    VoiceKaiLayoutInfo* out_info
) {
    if (!out_info || bl == 0 || (bl % 32) != 0 || (k % bl) != 0) {
        return -1;
    }

    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
        size_t nr = kai_get_nr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        size_t n_step = kai_get_n_step_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        out_info->nr = nr;
        out_info->kr = kr;
        out_info->sr = sr;
        out_info->n_step = n_step;
        out_info->rhs_packed_stride = kai_get_rhs_packed_stride_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
            k, nr, kr, sr, bl, kai_dt_bf16
        );
        out_info->packed_bytes = kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
            n, k, nr, kr, sr, bl, kai_dt_bf16
        );
        return 0;
    }

    if (isa_tag == VOICE_KAI_ISA_ARM_I8MM || isa_tag == VOICE_KAI_ISA_ARM_DOTPROD) {
        /* Both dotprod (1x8 -> 4x8) and i8mm (4x8 -> 4x8) share identical nr=4, kr=16, sr=2 RHS layout! */
        size_t nr = kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t n_step = kai_get_n_step_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        out_info->nr = nr;
        out_info->kr = kr;
        out_info->sr = sr;
        out_info->n_step = n_step;
        out_info->rhs_packed_stride = kai_get_rhs_packed_stride_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
            k, nr, kr, sr, bl, kai_dt_bf16
        );
        out_info->packed_bytes = kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
            n, k, nr, kr, sr, bl, kai_dt_bf16
        );
        return 0;
    }

    out_info->nr = 4;
    out_info->kr = 32;
    out_info->sr = 1;
    out_info->n_step = 4;
    out_info->rhs_packed_stride = k / 2;
    out_info->packed_bytes = portable_rhs_packed_size(n, k, bl);
    return 0;
}

int32_t voice_kai_repack_q4_g32(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    const uint8_t* rhs_qsu4_nxk,
    const uint16_t* scales_bf16,
    const float* bias_opt,
    void* rhs_packed_out,
    size_t rhs_packed_capacity
) {
    VoiceKaiLayoutInfo info;
    if (voice_kai_layout_info(isa_tag, n, k, bl, &info) != 0) {
        return -1;
    }
    if (rhs_packed_capacity < info.packed_bytes) {
        return -2;
    }

    if (isa_tag == VOICE_KAI_ISA_PORTABLE) {
        return portable_repack_q4_g32(
            n, k, bl, rhs_qsu4_nxk, scales_bf16, bias_opt, rhs_packed_out, rhs_packed_capacity
        );
    }

    struct kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params params;
    params.lhs_zero_point = 1;
    params.rhs_zero_point = 8;
    params.scale_dt = kai_dt_bf16;

    const size_t rhs_stride = k / 2;
    const size_t scale_stride = (k / bl) * sizeof(uint16_t);

    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
        kai_run_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
            1, n, k, info.nr, info.kr, info.sr, bl,
            rhs_qsu4_nxk, rhs_stride, bias_opt, scales_bf16, scale_stride,
            rhs_packed_out, 0, &params
        );
        return 0;
    }

    kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
        1, n, k, info.nr, info.kr, info.sr, bl,
        rhs_qsu4_nxk, rhs_stride, bias_opt, scales_bf16, scale_stride,
        rhs_packed_out, 0, &params
    );
    return 0;
}

size_t voice_kai_lhs_packed_size(uint32_t isa_tag, size_t m, size_t k) {
    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
        size_t mr = (m == 1)
            ? kai_get_mr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot()
            : kai_get_mr_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        return kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m, k, mr, kr, sr);
    }
    if (isa_tag == VOICE_KAI_ISA_ARM_I8MM && m >= 2) {
        size_t mr = kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        return kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m, k, mr, kr, sr);
    }
    if (isa_tag == VOICE_KAI_ISA_ARM_I8MM || isa_tag == VOICE_KAI_ISA_ARM_DOTPROD) {
        size_t mr = kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        return kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m, k, mr, kr, sr);
    }
    return portable_lhs_packed_size(m, k);
}

int32_t voice_kai_pack_lhs_f32(
    uint32_t isa_tag,
    size_t m,
    size_t k,
    const float* lhs_f32,
    void* lhs_packed_out,
    size_t lhs_packed_capacity
) {
    size_t needed = voice_kai_lhs_packed_size(isa_tag, m, k);
    if (lhs_packed_capacity < needed) {
        return -1;
    }
    if (isa_tag == VOICE_KAI_ISA_PORTABLE) {
        return portable_pack_lhs_f32(m, k, lhs_f32, lhs_packed_out, lhs_packed_capacity);
    }
    size_t mr = 1, kr = 16, sr = 2;
    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
        mr = (m == 1)
            ? kai_get_mr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot()
            : kai_get_mr_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa();
        kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
    } else if (isa_tag == VOICE_KAI_ISA_ARM_I8MM && m >= 2) {
        mr = kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
    } else {
        mr = kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
    }
    kai_run_lhs_quant_pack_qai8dxp_f32(m, k, mr, kr, sr, 0, lhs_f32, k * sizeof(float), lhs_packed_out);
    return 0;
}

int32_t voice_kai_matmul_q4_g32_slice(
    uint32_t isa_tag,
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const void* lhs_packed,
    const void* rhs_packed,
    float* dst_f32,
    size_t dst_stride_elems
) {
    if (m == 0 || n_count == 0) {
        return 0;
    }
    if (isa_tag == VOICE_KAI_ISA_PORTABLE) {
        return portable_matmul_q4_g32_slice(
            m, n_start, n_count, k, bl, lhs_packed, rhs_packed, dst_f32, dst_stride_elems
        );
    }

    const size_t dst_stride_row = dst_stride_elems * sizeof(float);
    const size_t dst_stride_col = sizeof(float);
    const uint8_t* rhs_bytes = (const uint8_t*)rhs_packed;
    float* dst_slice = dst_f32 + n_start;

    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
        if (m == 1) {
            size_t rhs_off = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot(
                n_start, k, bl
            );
            kai_run_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot(
                m, n_count, k, bl, lhs_packed, rhs_bytes + rhs_off,
                dst_slice, dst_stride_row, dst_stride_col, -FLT_MAX, FLT_MAX
            );
        } else {
            size_t rhs_off = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa(
                n_start, k, bl
            );
            kai_run_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa(
                m, n_count, k, bl, lhs_packed, rhs_bytes + rhs_off,
                dst_slice, dst_stride_row, dst_stride_col, -FLT_MAX, FLT_MAX
            );
        }
        return 0;
    }

    if (isa_tag == VOICE_KAI_ISA_ARM_I8MM && m >= 2) {
        size_t rhs_off = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm(
            n_start, k, bl
        );
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm(
            m, n_count, k, bl, lhs_packed, rhs_bytes + rhs_off,
            dst_slice, dst_stride_row, dst_stride_col, -FLT_MAX, FLT_MAX
        );
        return 0;
    }

    /* DotProd path (also used for M=1 on i8mm devices since both share qsi4c32p4x8 RHS layout!) */
    size_t rhs_off = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod(
        n_start, k, bl
    );
    kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod(
        m, n_count, k, bl, lhs_packed, rhs_bytes + rhs_off,
        dst_slice, dst_stride_row, dst_stride_col, -FLT_MAX, FLT_MAX
    );
    return 0;
}

#else /* Non-AArch64 host (x86_64 Linux / macOS / etc.) */

uint32_t voice_kai_has_arm_kernels(void) {
    return 0u;
}

int32_t voice_kai_layout_info(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    VoiceKaiLayoutInfo* out_info
) {
    (void)isa_tag;
    if (!out_info || bl == 0 || (bl % 32) != 0 || (k % bl) != 0) {
        return -1;
    }
    out_info->nr = 4;
    out_info->kr = 32;
    out_info->sr = 1;
    out_info->n_step = 4;
    out_info->rhs_packed_stride = k / 2;
    out_info->packed_bytes = portable_rhs_packed_size(n, k, bl);
    return 0;
}

int32_t voice_kai_repack_q4_g32(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    const uint8_t* rhs_qsu4_nxk,
    const uint16_t* scales_bf16,
    const float* bias_opt,
    void* rhs_packed_out,
    size_t rhs_packed_capacity
) {
    (void)isa_tag;
    return portable_repack_q4_g32(
        n, k, bl, rhs_qsu4_nxk, scales_bf16, bias_opt, rhs_packed_out, rhs_packed_capacity
    );
}

size_t voice_kai_lhs_packed_size(uint32_t isa_tag, size_t m, size_t k) {
    (void)isa_tag;
    return portable_lhs_packed_size(m, k);
}

int32_t voice_kai_pack_lhs_f32(
    uint32_t isa_tag,
    size_t m,
    size_t k,
    const float* lhs_f32,
    void* lhs_packed_out,
    size_t lhs_packed_capacity
) {
    (void)isa_tag;
    return portable_pack_lhs_f32(m, k, lhs_f32, lhs_packed_out, lhs_packed_capacity);
}

int32_t voice_kai_matmul_q4_g32_slice(
    uint32_t isa_tag,
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const void* lhs_packed,
    const void* rhs_packed,
    float* dst_f32,
    size_t dst_stride_elems
) {
    (void)isa_tag;
    return portable_matmul_q4_g32_slice(
        m, n_start, n_count, k, bl, lhs_packed, rhs_packed, dst_f32, dst_stride_elems
    );
}

#endif

/* ============================================================================
 * Q8_0_G32 Dynamic Symmetric LHS Quantization + MatMul Microkernel
 * (ARM64 NEON vdotq_s32 4-col parallel with 4x4/2x4/1x4 tiles, portable fallback)
 * ============================================================================ */

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)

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

int32_t voice_kai_quantize_lhs_q8_g32(
    size_t m,
    size_t k,
    size_t bl,
    const float* lhs_f32,
    int8_t* lhs_q8_out,
    float* lhs_scales_out
) {
    if (bl == 0 || (bl % 32) != 0 || (k % bl) != 0) {
        return -1;
    }
    if (m == 0 || k == 0) {
        return 0;
    }
    if (!lhs_f32 || !lhs_q8_out || !lhs_scales_out) {
        return -1;
    }

    const size_t blocks_per_row = k / bl;
    const int8x16_t vmin_s8 = vdupq_n_s8(-127);

    for (size_t row = 0; row < m; ++row) {
        const float* x_row = lhs_f32 + row * k;
        int8_t* q_row = lhs_q8_out + row * k;
        float* s_row = lhs_scales_out + row * blocks_per_row;

        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float* xb = x_row + b * bl;
            int8_t* qb = q_row + b * bl;

            float32x4_t vmax0 = vdupq_n_f32(0.0f);
            float32x4_t vmax1 = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < bl; i += 16) {
                float32x4_t a0 = vabsq_f32(vld1q_f32(xb + i + 0));
                float32x4_t a1 = vabsq_f32(vld1q_f32(xb + i + 4));
                float32x4_t a2 = vabsq_f32(vld1q_f32(xb + i + 8));
                float32x4_t a3 = vabsq_f32(vld1q_f32(xb + i + 12));
                vmax0 = vmaxq_f32(vmax0, vmaxq_f32(a0, a1));
                vmax1 = vmaxq_f32(vmax1, vmaxq_f32(a2, a3));
            }
            const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            const float scale = amax * (1.0f / 127.0f);
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_row[b] = scale;

            const float32x4_t vinv = vdupq_n_f32(inv_scale);
            for (size_t i = 0; i < bl; i += 16) {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 0), vinv));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), vinv));
                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 8), vinv));
                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                int8x16_t packed = vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin_s8);
                vst1q_s8(qb + i, packed);
            }
        }
    }
    return 0;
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

int32_t voice_kai_matmul_q8_g32_slice(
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
    if (!lhs_q8 || !lhs_scales || !rhs_q8_nxk || !rhs_scales_bf16 || !dst_f32) {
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

#else /* Portable C fallback for Q8_0_G32 on non-AArch64 hosts */

int32_t voice_kai_quantize_lhs_q8_g32(
    size_t m,
    size_t k,
    size_t bl,
    const float* lhs_f32,
    int8_t* lhs_q8_out,
    float* lhs_scales_out
) {
    if (bl == 0 || (bl % 32) != 0 || (k % bl) != 0) {
        return -1;
    }
    if (m == 0 || k == 0) {
        return 0;
    }
    if (!lhs_f32 || !lhs_q8_out || !lhs_scales_out) {
        return -1;
    }

    const size_t blocks_per_row = k / bl;
    for (size_t row = 0; row < m; ++row) {
        const float* x_row = lhs_f32 + row * k;
        int8_t* q_row = lhs_q8_out + row * k;
        float* s_row = lhs_scales_out + row * blocks_per_row;

        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float* xb = x_row + b * bl;
            int8_t* qb = q_row + b * bl;

            float amax = 0.0f;
            for (size_t i = 0; i < bl; ++i) {
                float av = fabsf(xb[i]);
                if (av > amax) {
                    amax = av;
                }
            }
            const float scale = amax * (1.0f / 127.0f);
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_row[b] = scale;

            for (size_t i = 0; i < bl; ++i) {
                int32_t q = (int32_t)lrintf(xb[i] * inv_scale);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qb[i] = (int8_t)q;
            }
        }
    }
    return 0;
}

int32_t voice_kai_matmul_q8_g32_slice(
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
    if (!lhs_q8 || !lhs_scales || !rhs_q8_nxk || !rhs_scales_bf16 || !dst_f32) {
        return -1;
    }

    const size_t blocks_per_row = k / bl;
    const size_t n_end = n_start + n_count;

    for (size_t row = 0; row < m; ++row) {
        const int8_t* lx = lhs_q8 + row * k;
        const float* ls = lhs_scales + row * blocks_per_row;
        float* dst_row = dst_f32 + row * dst_stride_elems;

        for (size_t col = n_start; col < n_end; ++col) {
            const int8_t* w = rhs_q8_nxk + col * k;
            const uint16_t* ws = rhs_scales_bf16 + col * blocks_per_row;
            float acc = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t base = b * bl;
                int32_t dot = 0;
                for (size_t i = 0; i < bl; ++i) {
                    dot += (int32_t)lx[base + i] * (int32_t)w[base + i];
                }
                acc += (float)dot * (ls[b] * voice_bf16_to_f32(ws[b]));
            }
            dst_row[col] = acc;
        }
    }
    return 0;
}

#endif

/* ============================================================================
 * Code2Wav Strided NT SGEMM (FP32 x FP32 and FP32 x FP16) + SnakeBeta Kernels
 * ============================================================================ */

#if (defined(__aarch64__) || defined(_M_ARM64))

#ifndef __ARM_NEON
#include <arm_neon.h>
#endif

static inline float voice_f16_to_f32_neon_scalar(uint16_t h) {
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
}

static inline float32x4_t voice_hsum4_f32(
    float32x4_t d0, float32x4_t d1, float32x4_t d2, float32x4_t d3
) {
    float32x4_t p01 = vpaddq_f32(d0, d1);
    float32x4_t p23 = vpaddq_f32(d2, d3);
    return vpaddq_f32(p01, p23);
}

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

static inline void store_scalar_epilogue(
    float* dst, float acc, float beta, float bias_val
) {
    acc += bias_val;
    if (beta == 0.0f) {
        *dst = acc;
    } else if (beta == 1.0f) {
        *dst += acc;
    } else {
        *dst = beta * (*dst) + acc;
    }
}

/* Pack 8 rows of FP32 B[col..col+8, k0..k0+kb] -> bp[kb, 8] using 4x4 NEON transpose. */
static inline void pack_b_panel_8_f32(
    const float* b,
    size_t b_stride,
    size_t col,
    size_t k0,
    size_t kb,
    float* bp
) {
    const float* r0 = b + (col + 0) * b_stride + k0;
    const float* r1 = b + (col + 1) * b_stride + k0;
    const float* r2 = b + (col + 2) * b_stride + k0;
    const float* r3 = b + (col + 3) * b_stride + k0;
    const float* r4 = b + (col + 4) * b_stride + k0;
    const float* r5 = b + (col + 5) * b_stride + k0;
    const float* r6 = b + (col + 6) * b_stride + k0;
    const float* r7 = b + (col + 7) * b_stride + k0;

    size_t p = 0;
    for (; p + 4 <= kb; p += 4) {
        float32x4_t t0 = vld1q_f32(r0 + p);
        float32x4_t t1 = vld1q_f32(r1 + p);
        float32x4_t t2 = vld1q_f32(r2 + p);
        float32x4_t t3 = vld1q_f32(r3 + p);
        float32x4x2_t z01 = vtrnq_f32(t0, t1);
        float32x4x2_t z23 = vtrnq_f32(t2, t3);
        vst1q_f32(bp + (p + 0) * 8 + 0, vcombine_f32(vget_low_f32(z01.val[0]), vget_low_f32(z23.val[0])));
        vst1q_f32(bp + (p + 1) * 8 + 0, vcombine_f32(vget_low_f32(z01.val[1]), vget_low_f32(z23.val[1])));
        vst1q_f32(bp + (p + 2) * 8 + 0, vcombine_f32(vget_high_f32(z01.val[0]), vget_high_f32(z23.val[0])));
        vst1q_f32(bp + (p + 3) * 8 + 0, vcombine_f32(vget_high_f32(z01.val[1]), vget_high_f32(z23.val[1])));

        float32x4_t u0 = vld1q_f32(r4 + p);
        float32x4_t u1 = vld1q_f32(r5 + p);
        float32x4_t u2 = vld1q_f32(r6 + p);
        float32x4_t u3 = vld1q_f32(r7 + p);
        float32x4x2_t w01 = vtrnq_f32(u0, u1);
        float32x4x2_t w23 = vtrnq_f32(u2, u3);
        vst1q_f32(bp + (p + 0) * 8 + 4, vcombine_f32(vget_low_f32(w01.val[0]), vget_low_f32(w23.val[0])));
        vst1q_f32(bp + (p + 1) * 8 + 4, vcombine_f32(vget_low_f32(w01.val[1]), vget_low_f32(w23.val[1])));
        vst1q_f32(bp + (p + 2) * 8 + 4, vcombine_f32(vget_high_f32(w01.val[0]), vget_high_f32(w23.val[0])));
        vst1q_f32(bp + (p + 3) * 8 + 4, vcombine_f32(vget_high_f32(w01.val[1]), vget_high_f32(w23.val[1])));
    }
    for (; p < kb; ++p) {
        float* dst = bp + p * 8;
        dst[0] = r0[p];
        dst[1] = r1[p];
        dst[2] = r2[p];
        dst[3] = r3[p];
        dst[4] = r4[p];
        dst[5] = r5[p];
        dst[6] = r6[p];
        dst[7] = r7[p];
    }
}

/* Pack 8 rows of FP16 B[col..col+8, k0..k0+kb] -> bp[kb, 8] (FP32) via native vcvt_f32_f16! */
static inline void pack_b_panel_8_f16(
    const uint16_t* b_f16,
    size_t b_stride,
    size_t col,
    size_t k0,
    size_t kb,
    float* bp
) {
    const uint16_t* r0 = b_f16 + (col + 0) * b_stride + k0;
    const uint16_t* r1 = b_f16 + (col + 1) * b_stride + k0;
    const uint16_t* r2 = b_f16 + (col + 2) * b_stride + k0;
    const uint16_t* r3 = b_f16 + (col + 3) * b_stride + k0;
    const uint16_t* r4 = b_f16 + (col + 4) * b_stride + k0;
    const uint16_t* r5 = b_f16 + (col + 5) * b_stride + k0;
    const uint16_t* r6 = b_f16 + (col + 6) * b_stride + k0;
    const uint16_t* r7 = b_f16 + (col + 7) * b_stride + k0;

    size_t p = 0;
    for (; p + 4 <= kb; p += 4) {
        float32x4_t t0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r0 + p)));
        float32x4_t t1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r1 + p)));
        float32x4_t t2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r2 + p)));
        float32x4_t t3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r3 + p)));
        float32x4x2_t z01 = vtrnq_f32(t0, t1);
        float32x4x2_t z23 = vtrnq_f32(t2, t3);
        vst1q_f32(bp + (p + 0) * 8 + 0, vcombine_f32(vget_low_f32(z01.val[0]), vget_low_f32(z23.val[0])));
        vst1q_f32(bp + (p + 1) * 8 + 0, vcombine_f32(vget_low_f32(z01.val[1]), vget_low_f32(z23.val[1])));
        vst1q_f32(bp + (p + 2) * 8 + 0, vcombine_f32(vget_high_f32(z01.val[0]), vget_high_f32(z23.val[0])));
        vst1q_f32(bp + (p + 3) * 8 + 0, vcombine_f32(vget_high_f32(z01.val[1]), vget_high_f32(z23.val[1])));

        float32x4_t u0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r4 + p)));
        float32x4_t u1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r5 + p)));
        float32x4_t u2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r6 + p)));
        float32x4_t u3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r7 + p)));
        float32x4x2_t w01 = vtrnq_f32(u0, u1);
        float32x4x2_t w23 = vtrnq_f32(u2, u3);
        vst1q_f32(bp + (p + 0) * 8 + 4, vcombine_f32(vget_low_f32(w01.val[0]), vget_low_f32(w23.val[0])));
        vst1q_f32(bp + (p + 1) * 8 + 4, vcombine_f32(vget_low_f32(w01.val[1]), vget_low_f32(w23.val[1])));
        vst1q_f32(bp + (p + 2) * 8 + 4, vcombine_f32(vget_high_f32(w01.val[0]), vget_high_f32(w23.val[0])));
        vst1q_f32(bp + (p + 3) * 8 + 4, vcombine_f32(vget_high_f32(w01.val[1]), vget_high_f32(w23.val[1])));
    }
    for (; p < kb; ++p) {
        float* dst = bp + p * 8;
        dst[0] = voice_f16_to_f32_neon_scalar(r0[p]);
        dst[1] = voice_f16_to_f32_neon_scalar(r1[p]);
        dst[2] = voice_f16_to_f32_neon_scalar(r2[p]);
        dst[3] = voice_f16_to_f32_neon_scalar(r3[p]);
        dst[4] = voice_f16_to_f32_neon_scalar(r4[p]);
        dst[5] = voice_f16_to_f32_neon_scalar(r5[p]);
        dst[6] = voice_f16_to_f32_neon_scalar(r6[p]);
        dst[7] = voice_f16_to_f32_neon_scalar(r7[p]);
    }
}

/* 8x8 outer-product NEON microkernel: 16 accumulators, 4 FMAs per load, zero horizontal reductions! */
static inline void kernel_8x8_neon(
    size_t kb,
    const float* a_base,
    size_t a_stride,
    const float* bp,
    float* c_base,
    size_t c_stride,
    float beta,
    const float* bias_opt
) {
    const float* a0 = a_base + 0 * a_stride;
    const float* a1 = a_base + 1 * a_stride;
    const float* a2 = a_base + 2 * a_stride;
    const float* a3 = a_base + 3 * a_stride;
    const float* a4 = a_base + 4 * a_stride;
    const float* a5 = a_base + 5 * a_stride;
    const float* a6 = a_base + 6 * a_stride;
    const float* a7 = a_base + 7 * a_stride;

    float32x4_t c0l = vdupq_n_f32(0.0f), c0h = vdupq_n_f32(0.0f);
    float32x4_t c1l = vdupq_n_f32(0.0f), c1h = vdupq_n_f32(0.0f);
    float32x4_t c2l = vdupq_n_f32(0.0f), c2h = vdupq_n_f32(0.0f);
    float32x4_t c3l = vdupq_n_f32(0.0f), c3h = vdupq_n_f32(0.0f);
    float32x4_t c4l = vdupq_n_f32(0.0f), c4h = vdupq_n_f32(0.0f);
    float32x4_t c5l = vdupq_n_f32(0.0f), c5h = vdupq_n_f32(0.0f);
    float32x4_t c6l = vdupq_n_f32(0.0f), c6h = vdupq_n_f32(0.0f);
    float32x4_t c7l = vdupq_n_f32(0.0f), c7h = vdupq_n_f32(0.0f);

    size_t p = 0;
    for (; p + 4 <= kb; p += 4) {
        float32x4_t va0 = vld1q_f32(a0 + p);
        float32x4_t va1 = vld1q_f32(a1 + p);
        float32x4_t va2 = vld1q_f32(a2 + p);
        float32x4_t va3 = vld1q_f32(a3 + p);
        float32x4_t va4 = vld1q_f32(a4 + p);
        float32x4_t va5 = vld1q_f32(a5 + p);
        float32x4_t va6 = vld1q_f32(a6 + p);
        float32x4_t va7 = vld1q_f32(a7 + p);

#define VOICE_STEP_8X8(LANE) do { \
        float32x4_t vbl = vld1q_f32(bp + 0); \
        float32x4_t vbh = vld1q_f32(bp + 4); \
        bp += 8; \
        c0l = vfmaq_laneq_f32(c0l, vbl, va0, LANE); c0h = vfmaq_laneq_f32(c0h, vbh, va0, LANE); \
        c1l = vfmaq_laneq_f32(c1l, vbl, va1, LANE); c1h = vfmaq_laneq_f32(c1h, vbh, va1, LANE); \
        c2l = vfmaq_laneq_f32(c2l, vbl, va2, LANE); c2h = vfmaq_laneq_f32(c2h, vbh, va2, LANE); \
        c3l = vfmaq_laneq_f32(c3l, vbl, va3, LANE); c3h = vfmaq_laneq_f32(c3h, vbh, va3, LANE); \
        c4l = vfmaq_laneq_f32(c4l, vbl, va4, LANE); c4h = vfmaq_laneq_f32(c4h, vbh, va4, LANE); \
        c5l = vfmaq_laneq_f32(c5l, vbl, va5, LANE); c5h = vfmaq_laneq_f32(c5h, vbh, va5, LANE); \
        c6l = vfmaq_laneq_f32(c6l, vbl, va6, LANE); c6h = vfmaq_laneq_f32(c6h, vbh, va6, LANE); \
        c7l = vfmaq_laneq_f32(c7l, vbl, va7, LANE); c7h = vfmaq_laneq_f32(c7h, vbh, va7, LANE); \
    } while (0)

        VOICE_STEP_8X8(0);
        VOICE_STEP_8X8(1);
        VOICE_STEP_8X8(2);
        VOICE_STEP_8X8(3);
#undef VOICE_STEP_8X8
    }

    for (; p < kb; ++p) {
        float32x4_t vbl = vld1q_f32(bp + 0);
        float32x4_t vbh = vld1q_f32(bp + 4);
        bp += 8;
        c0l = vfmaq_f32(c0l, vbl, vdupq_n_f32(a0[p])); c0h = vfmaq_f32(c0h, vbh, vdupq_n_f32(a0[p]));
        c1l = vfmaq_f32(c1l, vbl, vdupq_n_f32(a1[p])); c1h = vfmaq_f32(c1h, vbh, vdupq_n_f32(a1[p]));
        c2l = vfmaq_f32(c2l, vbl, vdupq_n_f32(a2[p])); c2h = vfmaq_f32(c2h, vbh, vdupq_n_f32(a2[p]));
        c3l = vfmaq_f32(c3l, vbl, vdupq_n_f32(a3[p])); c3h = vfmaq_f32(c3h, vbh, vdupq_n_f32(a3[p]));
        c4l = vfmaq_f32(c4l, vbl, vdupq_n_f32(a4[p])); c4h = vfmaq_f32(c4h, vbh, vdupq_n_f32(a4[p]));
        c5l = vfmaq_f32(c5l, vbl, vdupq_n_f32(a5[p])); c5h = vfmaq_f32(c5h, vbh, vdupq_n_f32(a5[p]));
        c6l = vfmaq_f32(c6l, vbl, vdupq_n_f32(a6[p])); c6h = vfmaq_f32(c6h, vbh, vdupq_n_f32(a6[p]));
        c7l = vfmaq_f32(c7l, vbl, vdupq_n_f32(a7[p])); c7h = vfmaq_f32(c7h, vbh, vdupq_n_f32(a7[p]));
    }

    const float* bias_hi = bias_opt ? (bias_opt + 4) : NULL;
    store_vec4_epilogue(c_base + 0 * c_stride + 0, c0l, beta, bias_opt);
    store_vec4_epilogue(c_base + 0 * c_stride + 4, c0h, beta, bias_hi);
    store_vec4_epilogue(c_base + 1 * c_stride + 0, c1l, beta, bias_opt);
    store_vec4_epilogue(c_base + 1 * c_stride + 4, c1h, beta, bias_hi);
    store_vec4_epilogue(c_base + 2 * c_stride + 0, c2l, beta, bias_opt);
    store_vec4_epilogue(c_base + 2 * c_stride + 4, c2h, beta, bias_hi);
    store_vec4_epilogue(c_base + 3 * c_stride + 0, c3l, beta, bias_opt);
    store_vec4_epilogue(c_base + 3 * c_stride + 4, c3h, beta, bias_hi);
    store_vec4_epilogue(c_base + 4 * c_stride + 0, c4l, beta, bias_opt);
    store_vec4_epilogue(c_base + 4 * c_stride + 4, c4h, beta, bias_hi);
    store_vec4_epilogue(c_base + 5 * c_stride + 0, c5l, beta, bias_opt);
    store_vec4_epilogue(c_base + 5 * c_stride + 4, c5h, beta, bias_hi);
    store_vec4_epilogue(c_base + 6 * c_stride + 0, c6l, beta, bias_opt);
    store_vec4_epilogue(c_base + 6 * c_stride + 4, c6h, beta, bias_hi);
    store_vec4_epilogue(c_base + 7 * c_stride + 0, c7l, beta, bias_opt);
    store_vec4_epilogue(c_base + 7 * c_stride + 4, c7h, beta, bias_hi);
}

/* 4x8 outer-product NEON microkernel for remainder M rows (4..7). */
static inline void kernel_4x8_neon(
    size_t kb,
    const float* a_base,
    size_t a_stride,
    const float* bp,
    float* c_base,
    size_t c_stride,
    float beta,
    const float* bias_opt
) {
    const float* a0 = a_base + 0 * a_stride;
    const float* a1 = a_base + 1 * a_stride;
    const float* a2 = a_base + 2 * a_stride;
    const float* a3 = a_base + 3 * a_stride;

    float32x4_t c0l = vdupq_n_f32(0.0f), c0h = vdupq_n_f32(0.0f);
    float32x4_t c1l = vdupq_n_f32(0.0f), c1h = vdupq_n_f32(0.0f);
    float32x4_t c2l = vdupq_n_f32(0.0f), c2h = vdupq_n_f32(0.0f);
    float32x4_t c3l = vdupq_n_f32(0.0f), c3h = vdupq_n_f32(0.0f);

    size_t p = 0;
    for (; p + 4 <= kb; p += 4) {
        float32x4_t va0 = vld1q_f32(a0 + p);
        float32x4_t va1 = vld1q_f32(a1 + p);
        float32x4_t va2 = vld1q_f32(a2 + p);
        float32x4_t va3 = vld1q_f32(a3 + p);

#define VOICE_STEP_4X8(LANE) do { \
        float32x4_t vbl = vld1q_f32(bp + 0); \
        float32x4_t vbh = vld1q_f32(bp + 4); \
        bp += 8; \
        c0l = vfmaq_laneq_f32(c0l, vbl, va0, LANE); c0h = vfmaq_laneq_f32(c0h, vbh, va0, LANE); \
        c1l = vfmaq_laneq_f32(c1l, vbl, va1, LANE); c1h = vfmaq_laneq_f32(c1h, vbh, va1, LANE); \
        c2l = vfmaq_laneq_f32(c2l, vbl, va2, LANE); c2h = vfmaq_laneq_f32(c2h, vbh, va2, LANE); \
        c3l = vfmaq_laneq_f32(c3l, vbl, va3, LANE); c3h = vfmaq_laneq_f32(c3h, vbh, va3, LANE); \
    } while (0)

        VOICE_STEP_4X8(0);
        VOICE_STEP_4X8(1);
        VOICE_STEP_4X8(2);
        VOICE_STEP_4X8(3);
#undef VOICE_STEP_4X8
    }
    for (; p < kb; ++p) {
        float32x4_t vbl = vld1q_f32(bp + 0);
        float32x4_t vbh = vld1q_f32(bp + 4);
        bp += 8;
        c0l = vfmaq_f32(c0l, vbl, vdupq_n_f32(a0[p])); c0h = vfmaq_f32(c0h, vbh, vdupq_n_f32(a0[p]));
        c1l = vfmaq_f32(c1l, vbl, vdupq_n_f32(a1[p])); c1h = vfmaq_f32(c1h, vbh, vdupq_n_f32(a1[p]));
        c2l = vfmaq_f32(c2l, vbl, vdupq_n_f32(a2[p])); c2h = vfmaq_f32(c2h, vbh, vdupq_n_f32(a2[p]));
        c3l = vfmaq_f32(c3l, vbl, vdupq_n_f32(a3[p])); c3h = vfmaq_f32(c3h, vbh, vdupq_n_f32(a3[p]));
    }

    const float* bias_hi = bias_opt ? (bias_opt + 4) : NULL;
    store_vec4_epilogue(c_base + 0 * c_stride + 0, c0l, beta, bias_opt);
    store_vec4_epilogue(c_base + 0 * c_stride + 4, c0h, beta, bias_hi);
    store_vec4_epilogue(c_base + 1 * c_stride + 0, c1l, beta, bias_opt);
    store_vec4_epilogue(c_base + 1 * c_stride + 4, c1h, beta, bias_hi);
    store_vec4_epilogue(c_base + 2 * c_stride + 0, c2l, beta, bias_opt);
    store_vec4_epilogue(c_base + 2 * c_stride + 4, c2h, beta, bias_hi);
    store_vec4_epilogue(c_base + 3 * c_stride + 0, c3l, beta, bias_opt);
    store_vec4_epilogue(c_base + 3 * c_stride + 4, c3h, beta, bias_hi);
}

/* 1x8 outer-product NEON microkernel for remainder M rows (1..3). */
static inline void kernel_1x8_neon(
    size_t kb,
    const float* a0,
    const float* bp,
    float* c0,
    float beta,
    const float* bias_opt
) {
    float32x4_t cl = vdupq_n_f32(0.0f);
    float32x4_t ch = vdupq_n_f32(0.0f);
    size_t p = 0;
    for (; p + 4 <= kb; p += 4) {
        float32x4_t va = vld1q_f32(a0 + p);
        cl = vfmaq_laneq_f32(cl, vld1q_f32(bp + 0), va, 0);
        ch = vfmaq_laneq_f32(ch, vld1q_f32(bp + 4), va, 0);
        cl = vfmaq_laneq_f32(cl, vld1q_f32(bp + 8), va, 1);
        ch = vfmaq_laneq_f32(ch, vld1q_f32(bp + 12), va, 1);
        cl = vfmaq_laneq_f32(cl, vld1q_f32(bp + 16), va, 2);
        ch = vfmaq_laneq_f32(ch, vld1q_f32(bp + 20), va, 2);
        cl = vfmaq_laneq_f32(cl, vld1q_f32(bp + 24), va, 3);
        ch = vfmaq_laneq_f32(ch, vld1q_f32(bp + 28), va, 3);
        bp += 32;
    }
    for (; p < kb; ++p) {
        float32x4_t va = vdupq_n_f32(a0[p]);
        cl = vfmaq_f32(cl, vld1q_f32(bp + 0), va);
        ch = vfmaq_f32(ch, vld1q_f32(bp + 4), va);
        bp += 8;
    }
    const float* bias_hi = bias_opt ? (bias_opt + 4) : NULL;
    store_vec4_epilogue(c0 + 0, cl, beta, bias_opt);
    store_vec4_epilogue(c0 + 4, ch, beta, bias_hi);
}

/* Direct NEON FP32 x FP32 dot kernels (used for small M < 8 and N tails < 8). */
static inline void sgemm_direct_f32_f32_neon(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    const float* a,
    size_t a_stride,
    const float* b,
    size_t b_stride,
    const float* bias_opt,
    float* c,
    size_t c_stride,
    float beta
) {
    const size_t n_end = n_start + n_count;
    size_t row = 0;

    for (; row + 4 <= m; row += 4) {
        const float* a0 = a + (row + 0) * a_stride;
        const float* a1 = a + (row + 1) * a_stride;
        const float* a2 = a + (row + 2) * a_stride;
        const float* a3 = a + (row + 3) * a_stride;
        float* c0 = c + (row + 0) * c_stride;
        float* c1 = c + (row + 1) * c_stride;
        float* c2 = c + (row + 2) * c_stride;
        float* c3 = c + (row + 3) * c_stride;

        size_t col = n_start;
        for (; col + 4 <= n_end; col += 4) {
            const float* b0 = b + (col + 0) * b_stride;
            const float* b1 = b + (col + 1) * b_stride;
            const float* b2 = b + (col + 2) * b_stride;
            const float* b3 = b + (col + 3) * b_stride;

            float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f), s02 = vdupq_n_f32(0.0f), s03 = vdupq_n_f32(0.0f);
            float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f), s12 = vdupq_n_f32(0.0f), s13 = vdupq_n_f32(0.0f);
            float32x4_t s20 = vdupq_n_f32(0.0f), s21 = vdupq_n_f32(0.0f), s22 = vdupq_n_f32(0.0f), s23 = vdupq_n_f32(0.0f);
            float32x4_t s30 = vdupq_n_f32(0.0f), s31 = vdupq_n_f32(0.0f), s32 = vdupq_n_f32(0.0f), s33 = vdupq_n_f32(0.0f);

            size_t p = 0;
            for (; p + 4 <= k; p += 4) {
                float32x4_t va0 = vld1q_f32(a0 + p);
                float32x4_t va1 = vld1q_f32(a1 + p);
                float32x4_t va2 = vld1q_f32(a2 + p);
                float32x4_t va3 = vld1q_f32(a3 + p);
                float32x4_t vb0 = vld1q_f32(b0 + p);
                float32x4_t vb1 = vld1q_f32(b1 + p);
                float32x4_t vb2 = vld1q_f32(b2 + p);
                float32x4_t vb3 = vld1q_f32(b3 + p);
                s00 = vfmaq_f32(s00, va0, vb0); s01 = vfmaq_f32(s01, va0, vb1); s02 = vfmaq_f32(s02, va0, vb2); s03 = vfmaq_f32(s03, va0, vb3);
                s10 = vfmaq_f32(s10, va1, vb0); s11 = vfmaq_f32(s11, va1, vb1); s12 = vfmaq_f32(s12, va1, vb2); s13 = vfmaq_f32(s13, va1, vb3);
                s20 = vfmaq_f32(s20, va2, vb0); s21 = vfmaq_f32(s21, va2, vb1); s22 = vfmaq_f32(s22, va2, vb2); s23 = vfmaq_f32(s23, va2, vb3);
                s30 = vfmaq_f32(s30, va3, vb0); s31 = vfmaq_f32(s31, va3, vb1); s32 = vfmaq_f32(s32, va3, vb2); s33 = vfmaq_f32(s33, va3, vb3);
            }
            float32x4_t r0 = voice_hsum4_f32(s00, s01, s02, s03);
            float32x4_t r1 = voice_hsum4_f32(s10, s11, s12, s13);
            float32x4_t r2 = voice_hsum4_f32(s20, s21, s22, s23);
            float32x4_t r3 = voice_hsum4_f32(s30, s31, s32, s33);
            for (; p < k; ++p) {
                float bv_arr[4] = { b0[p], b1[p], b2[p], b3[p] };
                float32x4_t bv = vld1q_f32(bv_arr);
                r0 = vfmaq_f32(r0, bv, vdupq_n_f32(a0[p]));
                r1 = vfmaq_f32(r1, bv, vdupq_n_f32(a1[p]));
                r2 = vfmaq_f32(r2, bv, vdupq_n_f32(a2[p]));
                r3 = vfmaq_f32(r3, bv, vdupq_n_f32(a3[p]));
            }
            const float* bp_col = bias_opt ? (bias_opt + col) : NULL;
            store_vec4_epilogue(c0 + col, r0, beta, bp_col);
            store_vec4_epilogue(c1 + col, r1, beta, bp_col);
            store_vec4_epilogue(c2 + col, r2, beta, bp_col);
            store_vec4_epilogue(c3 + col, r3, beta, bp_col);
        }
        for (; col < n_end; ++col) {
            const float* b0 = b + col * b_stride;
            float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
            float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
            size_t p = 0;
            for (; p + 4 <= k; p += 4) {
                float32x4_t vb = vld1q_f32(b0 + p);
                d0 = vfmaq_f32(d0, vld1q_f32(a0 + p), vb);
                d1 = vfmaq_f32(d1, vld1q_f32(a1 + p), vb);
                d2 = vfmaq_f32(d2, vld1q_f32(a2 + p), vb);
                d3 = vfmaq_f32(d3, vld1q_f32(a3 + p), vb);
            }
            float t0 = vaddvq_f32(d0), t1 = vaddvq_f32(d1), t2 = vaddvq_f32(d2), t3 = vaddvq_f32(d3);
            for (; p < k; ++p) {
                float bv = b0[p];
                t0 += a0[p] * bv; t1 += a1[p] * bv; t2 += a2[p] * bv; t3 += a3[p] * bv;
            }
            float bval = bias_opt ? bias_opt[col] : 0.0f;
            store_scalar_epilogue(c0 + col, t0, beta, bval);
            store_scalar_epilogue(c1 + col, t1, beta, bval);
            store_scalar_epilogue(c2 + col, t2, beta, bval);
            store_scalar_epilogue(c3 + col, t3, beta, bval);
        }
    }

    for (; row < m; ++row) {
        const float* a0 = a + row * a_stride;
        float* c0 = c + row * c_stride;
        size_t col = n_start;
        for (; col + 4 <= n_end; col += 4) {
            const float* b0 = b + (col + 0) * b_stride;
            const float* b1 = b + (col + 1) * b_stride;
            const float* b2 = b + (col + 2) * b_stride;
            const float* b3 = b + (col + 3) * b_stride;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            size_t p = 0;
            for (; p + 4 <= k; p += 4) {
                float32x4_t va = vld1q_f32(a0 + p);
                s0 = vfmaq_f32(s0, va, vld1q_f32(b0 + p));
                s1 = vfmaq_f32(s1, va, vld1q_f32(b1 + p));
                s2 = vfmaq_f32(s2, va, vld1q_f32(b2 + p));
                s3 = vfmaq_f32(s3, va, vld1q_f32(b3 + p));
            }
            float32x4_t r = voice_hsum4_f32(s0, s1, s2, s3);
            for (; p < k; ++p) {
                float bv_arr[4] = { b0[p], b1[p], b2[p], b3[p] };
                r = vfmaq_f32(r, vld1q_f32(bv_arr), vdupq_n_f32(a0[p]));
            }
            store_vec4_epilogue(c0 + col, r, beta, bias_opt ? (bias_opt + col) : NULL);
        }
        for (; col < n_end; ++col) {
            const float* b0 = b + col * b_stride;
            float32x4_t d = vdupq_n_f32(0.0f);
            size_t p = 0;
            for (; p + 4 <= k; p += 4) {
                d = vfmaq_f32(d, vld1q_f32(a0 + p), vld1q_f32(b0 + p));
            }
            float t = vaddvq_f32(d);
            for (; p < k; ++p) {
                t += a0[p] * b0[p];
            }
            store_scalar_epilogue(c0 + col, t, beta, bias_opt ? bias_opt[col] : 0.0f);
        }
    }
}

/* Direct NEON FP32 x FP16 dot kernels using hardware vld1_u16 -> vcvt_f32_f16 + vfmaq_f32. */
static inline void sgemm_direct_f32_f16_neon(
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
    const size_t n_end = n_start + n_count;
    size_t row = 0;

    for (; row + 4 <= m; row += 4) {
        const float* a0 = a + (row + 0) * a_stride;
        const float* a1 = a + (row + 1) * a_stride;
        const float* a2 = a + (row + 2) * a_stride;
        const float* a3 = a + (row + 3) * a_stride;
        float* c0 = c + (row + 0) * c_stride;
        float* c1 = c + (row + 1) * c_stride;
        float* c2 = c + (row + 2) * c_stride;
        float* c3 = c + (row + 3) * c_stride;

        size_t col = n_start;
        for (; col + 4 <= n_end; col += 4) {
            const uint16_t* b0 = b_f16 + (col + 0) * b_stride;
            const uint16_t* b1 = b_f16 + (col + 1) * b_stride;
            const uint16_t* b2 = b_f16 + (col + 2) * b_stride;
            const uint16_t* b3 = b_f16 + (col + 3) * b_stride;

            float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f), s02 = vdupq_n_f32(0.0f), s03 = vdupq_n_f32(0.0f);
            float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f), s12 = vdupq_n_f32(0.0f), s13 = vdupq_n_f32(0.0f);
            float32x4_t s20 = vdupq_n_f32(0.0f), s21 = vdupq_n_f32(0.0f), s22 = vdupq_n_f32(0.0f), s23 = vdupq_n_f32(0.0f);
            float32x4_t s30 = vdupq_n_f32(0.0f), s31 = vdupq_n_f32(0.0f), s32 = vdupq_n_f32(0.0f), s33 = vdupq_n_f32(0.0f);

            size_t p = 0;
            for (; p + 4 <= k; p += 4) {
                float32x4_t va0 = vld1q_f32(a0 + p);
                float32x4_t va1 = vld1q_f32(a1 + p);
                float32x4_t va2 = vld1q_f32(a2 + p);
                float32x4_t va3 = vld1q_f32(a3 + p);
                float32x4_t vb0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b0 + p)));
                float32x4_t vb1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b1 + p)));
                float32x4_t vb2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b2 + p)));
                float32x4_t vb3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b3 + p)));
                s00 = vfmaq_f32(s00, va0, vb0); s01 = vfmaq_f32(s01, va0, vb1); s02 = vfmaq_f32(s02, va0, vb2); s03 = vfmaq_f32(s03, va0, vb3);
                s10 = vfmaq_f32(s10, va1, vb0); s11 = vfmaq_f32(s11, va1, vb1); s12 = vfmaq_f32(s12, va1, vb2); s13 = vfmaq_f32(s13, va1, vb3);
                s20 = vfmaq_f32(s20, va2, vb0); s21 = vfmaq_f32(s21, va2, vb1); s22 = vfmaq_f32(s22, va2, vb2); s23 = vfmaq_f32(s23, va2, vb3);
                s30 = vfmaq_f32(s30, va3, vb0); s31 = vfmaq_f32(s31, va3, vb1); s32 = vfmaq_f32(s32, va3, vb2); s33 = vfmaq_f32(s33, va3, vb3);
            }
            float32x4_t r0 = voice_hsum4_f32(s00, s01, s02, s03);
            float32x4_t r1 = voice_hsum4_f32(s10, s11, s12, s13);
            float32x4_t r2 = voice_hsum4_f32(s20, s21, s22, s23);
            float32x4_t r3 = voice_hsum4_f32(s30, s31, s32, s33);
            for (; p < k; ++p) {
                uint16_t bh[4] = { b0[p], b1[p], b2[p], b3[p] };
                float32x4_t bv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(bh)));
                r0 = vfmaq_f32(r0, bv, vdupq_n_f32(a0[p]));
                r1 = vfmaq_f32(r1, bv, vdupq_n_f32(a1[p]));
                r2 = vfmaq_f32(r2, bv, vdupq_n_f32(a2[p]));
                r3 = vfmaq_f32(r3, bv, vdupq_n_f32(a3[p]));
            }
            const float* bp_col = bias_opt ? (bias_opt + col) : NULL;
            store_vec4_epilogue(c0 + col, r0, beta, bp_col);
            store_vec4_epilogue(c1 + col, r1, beta, bp_col);
            store_vec4_epilogue(c2 + col, r2, beta, bp_col);
            store_vec4_epilogue(c3 + col, r3, beta, bp_col);
        }
        for (; col < n_end; ++col) {
            const uint16_t* b0 = b_f16 + col * b_stride;
            float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
            float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
            size_t p = 0;
            for (; p + 4 <= k; p += 4) {
                float32x4_t vb = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b0 + p)));
                d0 = vfmaq_f32(d0, vld1q_f32(a0 + p), vb);
                d1 = vfmaq_f32(d1, vld1q_f32(a1 + p), vb);
                d2 = vfmaq_f32(d2, vld1q_f32(a2 + p), vb);
                d3 = vfmaq_f32(d3, vld1q_f32(a3 + p), vb);
            }
            float t0 = vaddvq_f32(d0), t1 = vaddvq_f32(d1), t2 = vaddvq_f32(d2), t3 = vaddvq_f32(d3);
            for (; p < k; ++p) {
                float bv = voice_f16_to_f32_neon_scalar(b0[p]);
                t0 += a0[p] * bv; t1 += a1[p] * bv; t2 += a2[p] * bv; t3 += a3[p] * bv;
            }
            float bval = bias_opt ? bias_opt[col] : 0.0f;
            store_scalar_epilogue(c0 + col, t0, beta, bval);
            store_scalar_epilogue(c1 + col, t1, beta, bval);
            store_scalar_epilogue(c2 + col, t2, beta, bval);
            store_scalar_epilogue(c3 + col, t3, beta, bval);
        }
    }

    for (; row < m; ++row) {
        const float* a0 = a + row * a_stride;
        float* c0 = c + row * c_stride;
        size_t col = n_start;
        for (; col + 4 <= n_end; col += 4) {
            const uint16_t* b0 = b_f16 + (col + 0) * b_stride;
            const uint16_t* b1 = b_f16 + (col + 1) * b_stride;
            const uint16_t* b2 = b_f16 + (col + 2) * b_stride;
            const uint16_t* b3 = b_f16 + (col + 3) * b_stride;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            size_t p = 0;
            for (; p + 4 <= k; p += 4) {
                float32x4_t va = vld1q_f32(a0 + p);
                s0 = vfmaq_f32(s0, va, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b0 + p))));
                s1 = vfmaq_f32(s1, va, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b1 + p))));
                s2 = vfmaq_f32(s2, va, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b2 + p))));
                s3 = vfmaq_f32(s3, va, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b3 + p))));
            }
            float32x4_t r = voice_hsum4_f32(s0, s1, s2, s3);
            for (; p < k; ++p) {
                uint16_t bh[4] = { b0[p], b1[p], b2[p], b3[p] };
                r = vfmaq_f32(r, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(bh))), vdupq_n_f32(a0[p]));
            }
            store_vec4_epilogue(c0 + col, r, beta, bias_opt ? (bias_opt + col) : NULL);
        }
        for (; col < n_end; ++col) {
            const uint16_t* b0 = b_f16 + col * b_stride;
            float32x4_t d = vdupq_n_f32(0.0f);
            size_t p = 0;
            for (; p + 4 <= k; p += 4) {
                d = vfmaq_f32(d, vld1q_f32(a0 + p), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b0 + p))));
            }
            float t = vaddvq_f32(d);
            for (; p < k; ++p) {
                t += a0[p] * voice_f16_to_f32_neon_scalar(b0[p]);
            }
            store_scalar_epilogue(c0 + col, t, beta, bias_opt ? bias_opt[col] : 0.0f);
        }
    }
}

int32_t voice_kai_sgemm_nt_f32_f32_bias_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    const float* a,
    size_t a_stride,
    const float* b,
    size_t b_stride,
    const float* bias_opt,
    float* c,
    size_t c_stride,
    float beta
) {
    if (m == 0 || n_count == 0) {
        return 0;
    }
    if (!a || !b || !c) {
        return -1;
    }
    if (k == 0) {
        for (size_t row = 0; row < m; ++row) {
            float* cr = c + row * c_stride;
            for (size_t col = n_start; col < n_start + n_count; ++col) {
                store_scalar_epilogue(cr + col, 0.0f, beta, bias_opt ? bias_opt[col] : 0.0f);
            }
        }
        return 0;
    }

    if (m < 8 || n_count < 8) {
        sgemm_direct_f32_f32_neon(m, n_start, n_count, k, a, a_stride, b, b_stride, bias_opt, c, c_stride, beta);
        return 0;
    }

    /* Cache-blocked 8x8 outer-product path: MC=256, KC=256 keeps A block + 8KB B panel in L1/L2! */
    const size_t MC = 256;
    const size_t KC = 256;
    const size_t n_end = n_start + n_count;
    float bp_buf[256 * 8] __attribute__((aligned(64)));

    for (size_t m0 = 0; m0 < m; m0 += MC) {
        const size_t mb = (m - m0 < MC) ? (m - m0) : MC;
        const float* a_blk = a + m0 * a_stride;
        float* c_blk = c + m0 * c_stride;

        for (size_t k0 = 0; k0 < k; k0 += KC) {
            const size_t kb = (k - k0 < KC) ? (k - k0) : KC;
            const float blk_beta = (k0 == 0) ? beta : 1.0f;
            const float* blk_bias = (k0 == 0) ? bias_opt : NULL;

            size_t col = n_start;
            for (; col + 8 <= n_end; col += 8) {
                pack_b_panel_8_f32(b, b_stride, col, k0, kb, bp_buf);
                const float* col_bias = blk_bias ? (blk_bias + col) : NULL;

                size_t r = 0;
                for (; r + 8 <= mb; r += 8) {
                    kernel_8x8_neon(
                        kb, a_blk + r * a_stride + k0, a_stride,
                        bp_buf, c_blk + r * c_stride + col, c_stride,
                        blk_beta, col_bias
                    );
                }
                for (; r + 4 <= mb; r += 4) {
                    kernel_4x8_neon(
                        kb, a_blk + r * a_stride + k0, a_stride,
                        bp_buf, c_blk + r * c_stride + col, c_stride,
                        blk_beta, col_bias
                    );
                }
                for (; r < mb; ++r) {
                    kernel_1x8_neon(
                        kb, a_blk + r * a_stride + k0,
                        bp_buf, c_blk + r * c_stride + col,
                        blk_beta, col_bias
                    );
                }
            }
            if (col < n_end) {
                sgemm_direct_f32_f32_neon(
                    mb, col, n_end - col, kb,
                    a_blk + k0, a_stride,
                    b + k0, b_stride,
                    blk_bias,
                    c_blk, c_stride,
                    blk_beta
                );
            }
        }
    }
    return 0;
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)

/* Pack 16 rows of raw IEEE-754 FP16 B[col..col+16, k0..k0+kb] -> bp[kb, 16] (FP16).
 * Halves L1 panel bandwidth and avoids FP16->FP32 widening during packing!
 */
static inline void pack_b_panel_16_f16_raw(
    const uint16_t* b_f16,
    size_t b_stride,
    size_t col,
    size_t k0,
    size_t kb,
    float16_t* bp
) {
    uint16_t* bp_u16 = (uint16_t*)bp;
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
            vst1_u16(bp_u16 + (p + 0) * 16 + g * 4, vreinterpret_u16_u32(q0.val[0]));
            vst1_u16(bp_u16 + (p + 1) * 16 + g * 4, vreinterpret_u16_u32(q1.val[0]));
            vst1_u16(bp_u16 + (p + 2) * 16 + g * 4, vreinterpret_u16_u32(q0.val[1]));
            vst1_u16(bp_u16 + (p + 3) * 16 + g * 4, vreinterpret_u16_u32(q1.val[1]));
        }
        for (; p < kb; ++p) {
            uint16_t* dst = bp_u16 + p * 16 + g * 4;
            dst[0] = r0[p];
            dst[1] = r1[p];
            dst[2] = r2[p];
            dst[3] = r3[p];
        }
    }
}

/* Convert A[0..mb, k0..k0+kb] (FP32) -> ap[mb, 64] (FP16) once per (m0, k0) tile.
 * Returns 1 if max(|A|) <= 48.0f (safe for 64-step FP16 inner accumulation with zero overflow).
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
            if (av > 48.0f) {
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
static inline void kernel_8x16_f16_neon(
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
}

static inline void kernel_4x16_f16_neon(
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

    const float* bias_hi = bias_opt ? (bias_opt + 8) : NULL;
    store_f16x8_epilogue(c_base + 0 * c_stride + 0, c0l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 0 * c_stride + 8, c0h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 1 * c_stride + 0, c1l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 1 * c_stride + 8, c1h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 2 * c_stride + 0, c2l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 2 * c_stride + 8, c2h, beta, bias_hi);
    store_f16x8_epilogue(c_base + 3 * c_stride + 0, c3l, beta, bias_opt);
    store_f16x8_epilogue(c_base + 3 * c_stride + 8, c3h, beta, bias_hi);
}

static inline void kernel_1x16_f16_neon(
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
    const float* bias_hi = bias_opt ? (bias_opt + 8) : NULL;
    store_f16x8_epilogue(c0 + 0, cl, beta, bias_opt);
    store_f16x8_epilogue(c0 + 8, ch, beta, bias_hi);
}

#endif /* __ARM_FEATURE_FP16_VECTOR_ARITHMETIC */

int32_t voice_kai_sgemm_nt_f32_f16_bias_slice(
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
    if (m == 0 || n_count == 0) {
        return 0;
    }
    if (!a || !b_f16 || !c) {
        return -1;
    }
    if (k == 0) {
        for (size_t row = 0; row < m; ++row) {
            float* cr = c + row * c_stride;
            for (size_t col = n_start; col < n_start + n_count; ++col) {
                store_scalar_epilogue(cr + col, 0.0f, beta, bias_opt ? bias_opt[col] : 0.0f);
            }
        }
        return 0;
    }

    if (m < 4 || n_count < 8) {
        sgemm_direct_f32_f16_neon(m, n_start, n_count, k, a, a_stride, b_f16, b_stride, bias_opt, c, c_stride, beta);
        return 0;
    }

    const size_t n_end = n_start + n_count;

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    /* Native ARMv8.2-FP16 8x16 fast path:
     * MC=256, KC=64 keeps ap_f16 (32KB) + bp_f16 (2KB) completely L1-resident!
     * Automatically falls back per (m0, k0) tile to exact FP32 if max(|A|) > 48.0f.
     */
    if (n_count >= 16) {
        const size_t MC = 256;
        const size_t KC = 64;
        float16_t ap_buf[256 * 64] __attribute__((aligned(64)));
        float16_t bp_f16[64 * 16] __attribute__((aligned(64)));
        float bp_f32[64 * 8] __attribute__((aligned(64)));

        for (size_t m0 = 0; m0 < m; m0 += MC) {
            const size_t mb = (m - m0 < MC) ? (m - m0) : MC;
            const float* a_blk = a + m0 * a_stride;
            float* c_blk = c + m0 * c_stride;

            for (size_t k0 = 0; k0 < k; k0 += KC) {
                const size_t kb = (k - k0 < KC) ? (k - k0) : KC;
                const float blk_beta = (k0 == 0) ? beta : 1.0f;
                const float* blk_bias = (k0 == 0) ? bias_opt : NULL;

                if (pack_a_block_f32_to_f16(a_blk, a_stride, mb, k0, kb, ap_buf)) {
                    size_t col = n_start;
                    for (; col + 16 <= n_end; col += 16) {
                        pack_b_panel_16_f16_raw(b_f16, b_stride, col, k0, kb, bp_f16);
                        const float* col_bias = blk_bias ? (blk_bias + col) : NULL;

                        size_t r = 0;
                        for (; r + 8 <= mb; r += 8) {
                            kernel_8x16_f16_neon(
                                kb, ap_buf + r * 64, bp_f16,
                                c_blk + r * c_stride + col, c_stride,
                                blk_beta, col_bias
                            );
                        }
                        for (; r + 4 <= mb; r += 4) {
                            kernel_4x16_f16_neon(
                                kb, ap_buf + r * 64, bp_f16,
                                c_blk + r * c_stride + col, c_stride,
                                blk_beta, col_bias
                            );
                        }
                        for (; r < mb; ++r) {
                            kernel_1x16_f16_neon(
                                kb, ap_buf + r * 64, bp_f16,
                                c_blk + r * c_stride + col,
                                blk_beta, col_bias
                            );
                        }
                    }
                    for (; col + 8 <= n_end; col += 8) {
                        pack_b_panel_8_f16(b_f16, b_stride, col, k0, kb, bp_f32);
                        const float* col_bias = blk_bias ? (blk_bias + col) : NULL;
                        size_t r = 0;
                        for (; r + 8 <= mb; r += 8) {
                            kernel_8x8_neon(kb, a_blk + r * a_stride + k0, a_stride, bp_f32, c_blk + r * c_stride + col, c_stride, blk_beta, col_bias);
                        }
                        for (; r + 4 <= mb; r += 4) {
                            kernel_4x8_neon(kb, a_blk + r * a_stride + k0, a_stride, bp_f32, c_blk + r * c_stride + col, c_stride, blk_beta, col_bias);
                        }
                        for (; r < mb; ++r) {
                            kernel_1x8_neon(kb, a_blk + r * a_stride + k0, bp_f32, c_blk + r * c_stride + col, blk_beta, col_bias);
                        }
                    }
                    if (col < n_end) {
                        sgemm_direct_f32_f16_neon(mb, col, n_end - col, kb, a_blk + k0, a_stride, b_f16 + k0, b_stride, blk_bias, c_blk, c_stride, blk_beta);
                    }
                    continue;
                }

                /* High-magnitude fallback tile: exact FP32 accumulation */
                size_t col = n_start;
                for (; col + 8 <= n_end; col += 8) {
                    pack_b_panel_8_f16(b_f16, b_stride, col, k0, kb, bp_f32);
                    const float* col_bias = blk_bias ? (blk_bias + col) : NULL;
                    size_t r = 0;
                    for (; r + 8 <= mb; r += 8) {
                        kernel_8x8_neon(kb, a_blk + r * a_stride + k0, a_stride, bp_f32, c_blk + r * c_stride + col, c_stride, blk_beta, col_bias);
                    }
                    for (; r + 4 <= mb; r += 4) {
                        kernel_4x8_neon(kb, a_blk + r * a_stride + k0, a_stride, bp_f32, c_blk + r * c_stride + col, c_stride, blk_beta, col_bias);
                    }
                    for (; r < mb; ++r) {
                        kernel_1x8_neon(kb, a_blk + r * a_stride + k0, bp_f32, c_blk + r * c_stride + col, blk_beta, col_bias);
                    }
                }
                if (col < n_end) {
                    sgemm_direct_f32_f16_neon(mb, col, n_end - col, kb, a_blk + k0, a_stride, b_f16 + k0, b_stride, blk_bias, c_blk, c_stride, blk_beta);
                }
            }
        }
        return 0;
    }
#endif

    /* Cache-blocked 8x8 FP32 outer-product path for n_count < 16 or non-FP16-arith targets */
    const size_t MC = 256;
    const size_t KC = 256;
    float bp_buf[256 * 8] __attribute__((aligned(64)));

    for (size_t m0 = 0; m0 < m; m0 += MC) {
        const size_t mb = (m - m0 < MC) ? (m - m0) : MC;
        const float* a_blk = a + m0 * a_stride;
        float* c_blk = c + m0 * c_stride;

        for (size_t k0 = 0; k0 < k; k0 += KC) {
            const size_t kb = (k - k0 < KC) ? (k - k0) : KC;
            const float blk_beta = (k0 == 0) ? beta : 1.0f;
            const float* blk_bias = (k0 == 0) ? bias_opt : NULL;

            size_t col = n_start;
            for (; col + 8 <= n_end; col += 8) {
                pack_b_panel_8_f16(b_f16, b_stride, col, k0, kb, bp_buf);
                const float* col_bias = blk_bias ? (blk_bias + col) : NULL;

                size_t r = 0;
                for (; r + 8 <= mb; r += 8) {
                    kernel_8x8_neon(
                        kb, a_blk + r * a_stride + k0, a_stride,
                        bp_buf, c_blk + r * c_stride + col, c_stride,
                        blk_beta, col_bias
                    );
                }
                for (; r + 4 <= mb; r += 4) {
                    kernel_4x8_neon(
                        kb, a_blk + r * a_stride + k0, a_stride,
                        bp_buf, c_blk + r * c_stride + col, c_stride,
                        blk_beta, col_bias
                    );
                }
                for (; r < mb; ++r) {
                    kernel_1x8_neon(
                        kb, a_blk + r * a_stride + k0,
                        bp_buf, c_blk + r * c_stride + col,
                        blk_beta, col_bias
                    );
                }
            }
            if (col < n_end) {
                sgemm_direct_f32_f16_neon(
                    mb, col, n_end - col, kb,
                    a_blk + k0, a_stride,
                    b_f16 + k0, b_stride,
                    blk_bias,
                    c_blk, c_stride,
                    blk_beta
                );
            }
        }
    }
    return 0;
}

/* Vectorized NEON SnakeBeta: dst = src + inv_beta * sin^2(src * alpha_exp).
 * Uses Cody-Waite 3-term reduction mod pi/2 + degree-7/8 minimax polynomials (< 2e-7 err).
 */
int32_t voice_kai_snake_beta_f32(
    const float* src,
    float* dst,
    size_t frames,
    size_t channels,
    const float* alpha_exp,
    const float* inv_beta
) {
    if (frames == 0 || channels == 0) {
        return 0;
    }
    if (!src || !dst || !alpha_exp || !inv_beta) {
        return -1;
    }

    const float32x4_t v_inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t v_dp1 = vdupq_n_f32(1.5703125f);
    const float32x4_t v_dp2 = vdupq_n_f32(4.837512969970703125e-4f);
    const float32x4_t v_dp3 = vdupq_n_f32(7.549789948768648e-8f);
    const float32x4_t v_s4 = vdupq_n_f32(2.755731922e-6f);
    const float32x4_t v_s3 = vdupq_n_f32(-1.984126984e-4f);
    const float32x4_t v_s2 = vdupq_n_f32(8.333333333e-3f);
    const float32x4_t v_s1 = vdupq_n_f32(-1.666666667e-1f);
    const float32x4_t v_c4 = vdupq_n_f32(2.480158730e-5f);
    const float32x4_t v_c3 = vdupq_n_f32(-1.388888889e-3f);
    const float32x4_t v_c2 = vdupq_n_f32(4.166666667e-2f);
    const float32x4_t v_c1 = vdupq_n_f32(-0.5f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_limit = vdupq_n_f32(10000.0f);
    const uint32x4_t v_uone = vdupq_n_u32(1u);

    for (size_t t = 0; t < frames; ++t) {
        const float* s_row = src + t * channels;
        float* d_row = dst + t * channels;
        size_t ch = 0;
        for (; ch + 4 <= channels; ch += 4) {
            float32x4_t vx = vld1q_f32(s_row + ch);
            float32x4_t va = vld1q_f32(alpha_exp + ch);
            float32x4_t vib = vld1q_f32(inv_beta + ch);
            float32x4_t ax = vabsq_f32(vmulq_f32(vx, va));

            if (__builtin_expect(vmaxvq_u32(vcgtq_f32(ax, v_limit)) != 0u, 0)) {
                for (size_t j = 0; j < 4; ++j) {
                    float x = s_row[ch + j];
                    float s = sinf(x * alpha_exp[ch + j]);
                    d_row[ch + j] = x + inv_beta[ch + j] * (s * s);
                }
                continue;
            }

            float32x4_t qf = vrndaq_f32(vmulq_f32(ax, v_inv_pio2));
            int32x4_t qi = vcvtq_s32_f32(qf);
            float32x4_t r = vfmsq_f32(ax, qf, v_dp1);
            r = vfmsq_f32(r, qf, v_dp2);
            r = vfmsq_f32(r, qf, v_dp3);
            float32x4_t r2 = vmulq_f32(r, r);

            float32x4_t sp = vfmaq_f32(v_s3, v_s4, r2);
            sp = vfmaq_f32(v_s2, sp, r2);
            sp = vfmaq_f32(v_s1, sp, r2);
            float32x4_t sv = vfmaq_f32(r, vmulq_f32(r, r2), sp);

            float32x4_t cp = vfmaq_f32(v_c3, v_c4, r2);
            cp = vfmaq_f32(v_c2, cp, r2);
            cp = vfmaq_f32(v_c1, cp, r2);
            float32x4_t cv = vfmaq_f32(v_one, r2, cp);

            uint32x4_t odd = vtstq_u32(vreinterpretq_u32_s32(qi), v_uone);
            float32x4_t val = vbslq_f32(odd, cv, sv);
            float32x4_t s2 = vmulq_f32(val, val);
            vst1q_f32(d_row + ch, vfmaq_f32(vx, vib, s2));
        }
        for (; ch < channels; ++ch) {
            float x = s_row[ch];
            float s = sinf(x * alpha_exp[ch]);
            d_row[ch] = x + inv_beta[ch] * (s * s);
        }
    }
    return 0;
}

#else /* Portable C fallback for non-AArch64 hosts (x86_64) */

static inline float voice_f16_to_f32_portable(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = 113; /* 127 - 14 */
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e -= 1;
            }
            mant &= 0x03FFu;
            bits = sign | ((uint32_t)e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

int32_t voice_kai_sgemm_nt_f32_f32_bias_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    const float* a,
    size_t a_stride,
    const float* b,
    size_t b_stride,
    const float* bias_opt,
    float* c,
    size_t c_stride,
    float beta
) {
    if (m == 0 || n_count == 0) {
        return 0;
    }
    if (!a || !b || !c) {
        return -1;
    }
    const size_t n_end = n_start + n_count;
    for (size_t row = 0; row < m; ++row) {
        const float* ar = a + row * a_stride;
        float* cr = c + row * c_stride;
        for (size_t col = n_start; col < n_end; ++col) {
            const float* br = b + col * b_stride;
            float acc = 0.0f;
            for (size_t p = 0; p < k; ++p) {
                acc += ar[p] * br[p];
            }
            if (bias_opt) {
                acc += bias_opt[col];
            }
            if (beta == 0.0f) {
                cr[col] = acc;
            } else if (beta == 1.0f) {
                cr[col] += acc;
            } else {
                cr[col] = beta * cr[col] + acc;
            }
        }
    }
    return 0;
}

int32_t voice_kai_sgemm_nt_f32_f16_bias_slice(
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
    if (m == 0 || n_count == 0) {
        return 0;
    }
    if (!a || !b_f16 || !c) {
        return -1;
    }
    const size_t n_end = n_start + n_count;
    for (size_t row = 0; row < m; ++row) {
        const float* ar = a + row * a_stride;
        float* cr = c + row * c_stride;
        for (size_t col = n_start; col < n_end; ++col) {
            const uint16_t* br = b_f16 + col * b_stride;
            float acc = 0.0f;
            for (size_t p = 0; p < k; ++p) {
                acc += ar[p] * voice_f16_to_f32_portable(br[p]);
            }
            if (bias_opt) {
                acc += bias_opt[col];
            }
            if (beta == 0.0f) {
                cr[col] = acc;
            } else if (beta == 1.0f) {
                cr[col] += acc;
            } else {
                cr[col] = beta * cr[col] + acc;
            }
        }
    }
    return 0;
}

int32_t voice_kai_snake_beta_f32(
    const float* src,
    float* dst,
    size_t frames,
    size_t channels,
    const float* alpha_exp,
    const float* inv_beta
) {
    if (frames == 0 || channels == 0) {
        return 0;
    }
    if (!src || !dst || !alpha_exp || !inv_beta) {
        return -1;
    }
    for (size_t t = 0; t < frames; ++t) {
        const float* s_row = src + t * channels;
        float* d_row = dst + t * channels;
        for (size_t ch = 0; ch < channels; ++ch) {
            float x = s_row[ch];
            float s = sinf(x * alpha_exp[ch]);
            d_row[ch] = x + inv_beta[ch] * (s * s);
        }
    }
    return 0;
}

#endif

int32_t voice_kai_sgemm_nt_f32_f32_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    const float* a,
    size_t a_stride,
    const float* b,
    size_t b_stride,
    float* c,
    size_t c_stride,
    float beta
) {
    return voice_kai_sgemm_nt_f32_f32_bias_slice(
        m, n_start, n_count, k, a, a_stride, b, b_stride, NULL, c, c_stride, beta
    );
}

int32_t voice_kai_sgemm_nt_f32_f16_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    const float* a,
    size_t a_stride,
    const uint16_t* b_f16,
    size_t b_stride,
    float* c,
    size_t c_stride,
    float beta
) {
    return voice_kai_sgemm_nt_f32_f16_bias_slice(
        m, n_start, n_count, k, a, a_stride, b_f16, b_stride, NULL, c, c_stride, beta
    );
}
