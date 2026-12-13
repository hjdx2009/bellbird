#ifndef VOICE_ACCEL_PLUGIN_H
#define VOICE_ACCEL_PLUGIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VOICE_ACCEL_ABI_VERSION 2u

#define VOICE_ACCEL_OK            0
#define VOICE_ACCEL_ERR_INVALID  -1
#define VOICE_ACCEL_ERR_UNSUP    -2
#define VOICE_ACCEL_ERR_IO       -3
#define VOICE_ACCEL_ERR_RUNTIME  -4

#define VOICE_PERF_BURST      0u
#define VOICE_PERF_SUSTAINED  1u
#define VOICE_PERF_BALANCED   2u
#define VOICE_PERF_ECO        3u

#define VOICE_ACCEL_FLAG_BALANCED   (1u << 0)
#define VOICE_ACCEL_FLAG_ZERO_COPY  (1u << 1)
#define VOICE_ACCEL_FLAG_PREPARE    (1u << 2)

typedef struct {
    uint32_t abi_version;
    uint32_t max_batch;
    uint32_t flags;
    uint16_t hexagon_arch; /* 0 if non-Qualcomm; e.g. 69, 73, 75, 79, 81 */
    uint16_t reserved;
    char     backend_name[32];
} VoiceAccelInfo;

typedef struct {
    const char*  name;
    const float* data;
    uint32_t     rank;
    uint32_t     dims[4];
} VoiceTensorIn;

typedef struct {
    const char* name;
    float*      data;
    uint32_t    rank;
    uint32_t    dims[4];
} VoiceTensorOut;

typedef struct {
    uint32_t abi_version;       /* must equal VOICE_ACCEL_ABI_VERSION */
    uint16_t target_arch;       /* HAL-authoritative Hexagon arch (e.g. 69, 73, 75, 79, 81) */
    uint16_t reserved;
    uint32_t initial_perf_hint; /* VOICE_PERF_* used when creating the runtime session */
} VoiceAccelOpenConfig;

typedef struct {
    uint32_t batch_size;
    uint32_t steps;             /* diffusion steps (LocDiT); 0 for non-diffusion subgraphs */
    float    cfg_scale;
    uint32_t use_cfg_zero_star; /* 0 or 1 */
    uint32_t perf_hint;         /* VOICE_PERF_* */
    uint32_t seq_pos;           /* autoregressive KV sequence position (LM shards) */
    uint32_t reserved[2];
} VoiceAccelRunParams;

/* 1. Probe hardware/runtime capability for HAL-authoritative target_arch without side effects. */
int32_t voice_accel_probe_v2(
    const char*     runtime_dir,
    uint16_t        target_arch,
    VoiceAccelInfo* out_info
);

/* 2. Open a compiled/cached static subgraph bound to model_fp + subgraph_id + explicit config. */
int32_t voice_accel_open_v2(
    const char*                 runtime_dir,
    const char*                 cache_dir,
    const uint8_t               model_fp[16],
    const char*                 subgraph_id,
    const VoiceAccelOpenConfig* config,
    void**                      out_handle
);

/* 3. Execute the subgraph synchronously; outputs must be populated before return. */
int32_t voice_accel_run(
    void*                      handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
);

/* 4. Close handle and free device/host resources. */
void voice_accel_close(void* handle);

/* 5. Return last human-readable ASCII error for handle (or global if NULL). */
const char* voice_accel_last_error(void* handle);

/* 6. Optional: compile source graph into cached device context binary on device. */
int32_t voice_accel_prepare_cache(
    const char* runtime_dir,
    const char* source_path,
    const char* out_ctx_path,
    uint32_t    opt_level
);

#ifdef __cplusplus
}
#endif

#endif /* VOICE_ACCEL_PLUGIN_H */
