#ifndef VOICE_HAL_KLEIDIAI_BRIDGE_H
#define VOICE_HAL_KLEIDIAI_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Buffer lengths are checked against the Rust slices before crossing the FFI.
 * These internal guards also reject invalid or overflowing index arithmetic. */
static inline int voice_valid_matrix(size_t rows, size_t cols, size_t stride) {
    const size_t max = PTRDIFF_MAX / sizeof(float);
    return rows && cols && cols <= max && stride >= cols &&
           (rows - 1) <= (max - cols) / stride;
}

static inline int voice_valid_output(size_t m, size_t start, size_t count, size_t cs) {
    return count && start <= cs && count <= cs - start && voice_valid_matrix(m, start + count, cs);
}

static inline int voice_valid_sgemm(size_t m, size_t start, size_t count, size_t k,
                                    size_t as, size_t bs, size_t cs) {
    return voice_valid_output(m, start, count, cs) &&
           voice_valid_matrix(m, k, as) && voice_valid_matrix(start + count, k, bs);
}

static inline int voice_valid_q8(size_t m, size_t start, size_t count, size_t k,
                                 size_t bl, size_t stride) {
    return bl && bl % 32 == 0 && bl <= INT32_MAX / (128 * 128) && k % bl == 0 &&
           voice_valid_sgemm(m, start, count, k, k, k, stride);
}

/* ISA dispatch tags (must match Rust `IsaTier` / `.repack` header). */
enum VoiceKaiIsaTag {
    VOICE_KAI_ISA_PORTABLE = 0,
    VOICE_KAI_ISA_ARM_DOTPROD = 1,
    VOICE_KAI_ISA_ARM_I8MM = 2,
    VOICE_KAI_ISA_ARM_SME2 = 3,
};

typedef struct VoiceKaiLayoutInfo {
    size_t packed_bytes;
    size_t nr;
    size_t kr;
    size_t sr;
    size_t n_step;
    size_t rhs_packed_stride;
} VoiceKaiLayoutInfo;

/* Returns 1 if compiled with real Arm KleidiAI AArch64 microkernels, 0 for portable fallback. */
uint32_t voice_kai_has_arm_kernels(void);

/* Query exact repacked RHS layout parameters for canonical Q4_0_G32 (bl=32, bf16 scales). */
int32_t voice_kai_layout_info(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    VoiceKaiLayoutInfo* out_info
);

/* Repack canonical N x K Q4_0_G32 (qsu4c32s1s0 nibbles + bf16 scales) into target ISA layout. */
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
);

/* Compute scratch buffer size in bytes for dynamically quantized & packed LHS (M x K f32). */
size_t voice_kai_lhs_packed_size(
    uint32_t isa_tag,
    size_t m,
    size_t k
);

/* Dynamically quantize and pack LHS (M x K f32) once prior to N-sliced parallel matmul. */
int32_t voice_kai_pack_lhs_f32(
    uint32_t isa_tag,
    size_t m,
    size_t k,
    const float* lhs_f32,
    void* lhs_packed_out,
    size_t lhs_packed_capacity
);

/* expected_bias: -1 for either, otherwise 0 or 1. */
int32_t voice_kai_validate_portable_q4(size_t n, size_t k, size_t bl,
    const void* rhs, size_t bytes, int32_t expected_bias);

/* Run matmul for output column slice [n_start, n_start + n_count).
 * n_start must be a multiple of layout.n_step.
 * dst_f32 points to the start of the full [M, dst_stride_elems] output matrix.
 */
int32_t voice_kai_matmul_q4_g32_slice(
    uint32_t isa_tag,
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const void* lhs_packed,
    const void* rhs_packed,
    size_t lhs_bytes,
    size_t rhs_bytes,
    size_t nr,
    float* dst_f32,
    size_t dst_stride_elems
);

/* Dynamically quantize LHS (M x K f32) per bl-element block (bl multiple of 32)
 * into symmetric int8_t [M, K] and float [M, K / bl] scales (zero-point = 0).
 */
int32_t voice_kai_quantize_lhs_q8_g32(
    size_t m,
    size_t k,
    size_t bl,
    const float* lhs_f32,
    int8_t* lhs_q8_out,
    float* lhs_scales_out
);

/* Run Q8_0_G32 matmul for output column slice [n_start, n_start + n_count).
 * Uses ARM64 NEON vdotq_s32 (4 output columns in parallel, with 4x4/2x4/1x4 row-blocking)
 * on AArch64+DotProd, and an exact portable C fallback on non-AArch64 hosts.
 */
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
);

/* AArch64 only. Caller must check the corresponding hardware feature. */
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
);

/* ARMv8.6-A i8mm SMMLA (vmmlaq_s32) Q8_0_G32 matmul for M >= 2 (4x8 and 2x8 tiles).
 * Must only be invoked after runtime verification of HWCAP2_I8MM on AArch64.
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
);

/* Strided NT SGEMM (FP32 activations x FP32 weights):
 *   C[r * c_stride + col] = beta * C[r * c_stride + col] + dot(A[r, 0..k], B[col, 0..k])
 * for r in [0, m) and col in [n_start, n_start + n_count).
 * When beta == 0.0f, C is overwritten without reading prior values.
 */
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
);

/* Bias-fused strided NT SGEMM (FP32 activations x FP32 weights):
 *   C[r * c_stride + col] = beta * C[...] + dot(A[r, 0..k], B[col, 0..k]) + (bias_opt ? bias_opt[col] : 0)
 */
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
);

/* Strided NT SGEMM (FP32 activations x IEEE-754 FP16 weights):
 * Uses ARMv8.2-FP16 hardware vcvt_f32_f16 + NEON 8x8 outer-product & 4x4 microkernels
 * on AArch64, and an exact portable C fallback on non-AArch64 hosts.
 */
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
);

/* Bias-fused strided NT SGEMM (FP32 activations x IEEE-754 FP16 weights). */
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
);

/* AArch64 only. Caller must check the corresponding hardware feature. */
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
);

/* Vectorized time-major SnakeBeta activation:
 *   dst[t * channels + ch] = src[t * channels + ch] + inv_beta[ch] * sin^2(src[...] * alpha_exp[ch])
 * `src` and `dst` may alias (in-place) or be distinct (fused copy + activation).
 */
int32_t voice_kai_snake_beta_f32(
    const float* src,
    float* dst,
    size_t frames,
    size_t channels,
    const float* alpha_exp,
    const float* inv_beta
);

/* Per-row symmetric INT8 quantization for Code2Wav W8A8 GEMM (`k % 16 == 0`).
 * `a_f32`: [m, k] contiguous; outputs `a_q8`: [m, k] and `a_scales`: [m].
 */
int32_t voice_kai_quantize_rows_i8(
    size_t m,
    size_t k,
    const float* a_f32,
    int8_t* a_q8_out,
    float* a_scales_out
);

/* Pack row-major per-channel INT8 weights `[n, k]` (`n % 8 == 0`, `k % 16 == 0`) into
 * `[n/8][k/8][64B]` 2x8 SMMLA-ready sequential cache-line layout (`n * k` bytes).
 */
int32_t voice_kai_pack_b_w8_smmla(
    size_t n,
    size_t k,
    const int8_t* b_nxk,
    int8_t* b_packed_out
);

/* Portable reference W8A8 NT GEMM operating on `voice_kai_pack_b_w8_smmla` weights. */
int32_t voice_kai_sgemm_nt_w8a8_portable_slice(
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
);

/* ARMv8.6-A pure-INT32-loop 6x8 i8mm SMMLA (`vmmlaq_s32`) W8A8 NT GEMM.
 * Caller must verify `HWCAP2_I8MM && HWCAP_ASIMDDP` on AArch64 before calling.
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
);

#ifdef __cplusplus
}
#endif

#endif /* VOICE_HAL_KLEIDIAI_BRIDGE_H */
