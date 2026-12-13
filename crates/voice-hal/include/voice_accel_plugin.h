#ifndef VOICE_ACCEL_PLUGIN_H
#define VOICE_ACCEL_PLUGIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VOICE_ACCEL_ABI_VERSION 3u

#define VOICE_ACCEL_OK            0
#define VOICE_ACCEL_ERR_INVALID  -1
#define VOICE_ACCEL_ERR_UNSUP    -2
#define VOICE_ACCEL_ERR_IO       -3
#define VOICE_ACCEL_ERR_RUNTIME  -4

#define VOICE_PERF_BURST      0u
#define VOICE_PERF_SUSTAINED  1u
#define VOICE_PERF_BALANCED   2u
#define VOICE_PERF_ECO        3u

#define VOICE_ACCEL_FLAG_BALANCED     (1u << 0)
#define VOICE_ACCEL_FLAG_ZERO_COPY    (1u << 1)
#define VOICE_ACCEL_FLAG_PREPARE      (1u << 2)
#define VOICE_ACCEL_FLAG_NATIVE_W4A16 (1u << 3)
#define VOICE_ACCEL_KNOWN_FLAGS_MASK  \
    (VOICE_ACCEL_FLAG_BALANCED | VOICE_ACCEL_FLAG_ZERO_COPY | VOICE_ACCEL_FLAG_PREPARE | VOICE_ACCEL_FLAG_NATIVE_W4A16)

/* Vendor-agnostic accelerator capability metadata (104 bytes, 4-byte aligned). */
typedef struct {
    uint32_t abi_version;      /* must equal VOICE_ACCEL_ABI_VERSION (3u) */
    uint32_t max_batch;        /* maximum supported batch size (>= 1) */
    uint32_t flags;            /* bitmask of VOICE_ACCEL_FLAG_* */
    uint32_t reserved;         /* must be 0 */
    char     backend_id[24];   /* NUL-terminated ASCII id, e.g. "qnn", "litert", "vulkan" */
    char     target_tag[32];   /* NUL-terminated ASCII tag, e.g. "qnn:v79", "vulkan:adreno" */
    char     backend_name[32]; /* NUL-terminated ASCII label, e.g. "qnn-htp-v79" */
} VoiceAccelInfo;

/* Input tensor descriptor (borrowed synchronously for the duration of voice_accel_run_v3). */
typedef struct {
    const char*  name;
    const float* data;
    uint32_t     rank;
    uint32_t     dims[4];
} VoiceTensorIn;

/* Output tensor descriptor (borrowed exclusively for the duration of voice_accel_run_v3). */
typedef struct {
    const char* name;
    float*      data;
    uint32_t    rank;
    uint32_t    dims[4];
} VoiceTensorOut;

/* Subgraph open configuration (48 bytes, 4-byte aligned). */
typedef struct {
    uint32_t abi_version;       /* must equal VOICE_ACCEL_ABI_VERSION (3u) */
    uint32_t initial_perf_hint; /* VOICE_PERF_* used when creating the runtime session */
    uint32_t flags;             /* must be 0 in ABI v3 */
    uint32_t reserved;          /* must be 0 */
    char     target_tag[32];    /* NUL-terminated HAL/probe-verified target_tag (non-empty) */
} VoiceAccelOpenConfig;

/* Per-invocation static subgraph run parameters (32 bytes, 4-byte aligned).
 * Model-specific diffusion math (Sway / CFG-Zero* / Euler) lives exclusively in Rust;
 * plugins are pure single-step static tensor graph executors. */
typedef struct {
    uint32_t batch_size;        /* active batch lanes (>= 1) */
    uint32_t perf_hint;         /* VOICE_PERF_* */
    uint32_t seq_pos;           /* autoregressive KV sequence position (LM shards; 0 for stateless) */
    uint32_t flags;             /* must be 0 in ABI v3 */
    uint32_t reserved[4];       /* must be 0 */
} VoiceAccelRunParams;

#if defined(__cplusplus)
#define VOICE_ACCEL_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define VOICE_ACCEL_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define VOICE_ACCEL_STATIC_ASSERT(cond, msg)
#endif

VOICE_ACCEL_STATIC_ASSERT(sizeof(VoiceAccelInfo) == 104, "VoiceAccelInfo must be 104 bytes");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelInfo, abi_version) == 0, "abi_version offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelInfo, max_batch) == 4, "max_batch offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelInfo, flags) == 8, "flags offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelInfo, reserved) == 12, "reserved offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelInfo, backend_id) == 16, "backend_id offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelInfo, target_tag) == 40, "target_tag offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelInfo, backend_name) == 72, "backend_name offset");

VOICE_ACCEL_STATIC_ASSERT(sizeof(VoiceAccelOpenConfig) == 48, "VoiceAccelOpenConfig must be 48 bytes");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelOpenConfig, abi_version) == 0, "open abi_version offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelOpenConfig, initial_perf_hint) == 4, "open perf offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelOpenConfig, flags) == 8, "open flags offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelOpenConfig, reserved) == 12, "open reserved offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelOpenConfig, target_tag) == 16, "open target_tag offset");

VOICE_ACCEL_STATIC_ASSERT(sizeof(VoiceAccelRunParams) == 32, "VoiceAccelRunParams must be 32 bytes");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelRunParams, batch_size) == 0, "run batch_size offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelRunParams, perf_hint) == 4, "run perf_hint offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelRunParams, seq_pos) == 8, "run seq_pos offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelRunParams, flags) == 12, "run flags offset");
VOICE_ACCEL_STATIC_ASSERT(offsetof(VoiceAccelRunParams, reserved) == 16, "run reserved offset");

/* 1. Probe hardware/runtime capability without side effects.
 *    `requested_target_tag` is either a non-empty HAL-authoritative tag (e.g. "qnn:v79") or
 *    NULL / "" when HAL explicitly authorizes non-QNN self-probe. */
int32_t voice_accel_probe_v3(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info
);

/* 2. Open a compiled/cached static subgraph bound to model_fp + subgraph_id + explicit config.
 *    On any error, `*out_handle` MUST be set to NULL. */
int32_t voice_accel_open_v3(
    const char*                 runtime_dir,
    const char*                 cache_dir,
    const uint8_t               model_fp[16],
    const char*                 subgraph_id,
    const VoiceAccelOpenConfig* config,
    void**                      out_handle
);

/* 3. Execute one single-step static subgraph synchronously; outputs must be populated before return. */
int32_t voice_accel_run_v3(
    void*                      handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
);

/* 4. Close handle and free device/host resources (safe to call with NULL). */
void voice_accel_close_v3(void* handle);

/* 5. Return last human-readable ASCII error for handle (or global if NULL). */
const char* voice_accel_last_error_v3(void* handle);

/* 6. Optional: compile source graph into cached device context binary on device.
 *    REQUIRED to be exported iff `VOICE_ACCEL_FLAG_PREPARE` is set in `VoiceAccelInfo.flags`. */
int32_t voice_accel_prepare_cache_v3(
    const char* runtime_dir,
    const char* source_path,
    const char* out_ctx_path,
    uint32_t    opt_level
);

#ifdef __cplusplus
}
#endif

#endif /* VOICE_ACCEL_PLUGIN_H */
