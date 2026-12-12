#ifndef VOICE_ENGINE_H
#define VOICE_ENGINE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standard output format: 24,000 Hz / 16-bit Signed LE PCM / Mono */
#define VOICE_SAMPLE_RATE 24000
#define VOICE_CHANNELS    1

typedef struct VoiceStreamHandle VoiceStreamHandle;
typedef struct VoiceCancelToken  VoiceCancelToken;

/* Error codes (0 = OK) */
typedef enum {
    VOICE_OK                = 0,
    VOICE_ERR_NOT_INIT      = 1,
    VOICE_ERR_INVALID_ARG   = 2,
    VOICE_ERR_INVALID_MODEL = 3,
    VOICE_ERR_UNKNOWN_VOICE = 4,
    VOICE_ERR_CANCELLED     = 5,
    VOICE_ERR_INTERNAL      = 99
} VoiceStatus;

typedef struct {
    uint32_t bytes_written;
    uint8_t  is_final;
} VoiceChunkMeta;

/* 1a. Initialize from filesystem path (iOS / Desktop / Linux / B2B) */
VoiceStatus voice_init_from_path(const char* model_path, const char* cache_dir);

/* 1b. Initialize zero-copy mmap from open fd (Android APK AssetFileDescriptor) */
VoiceStatus voice_init_from_fd(int32_t fd, uint64_t offset, uint64_t len, const char* cache_dir);

/* 2. List built-in voices as UTF-8 JSON array (caller frees via voice_free_string) */
char* voice_list_voices_json(void);
void  voice_free_string(char* ptr);

/* 3. Create/Cancel atomic cancellation token */
VoiceCancelToken* voice_cancel_token_new(void);
void              voice_cancel(const VoiceCancelToken* token);
void              voice_cancel_token_free(VoiceCancelToken* token);

/* 4. Open Pull-mode synthesis stream */
VoiceStatus voice_synthesize_stream(
    const char* text,
    const char* voice_id,
    float speech_rate,
    const VoiceCancelToken* cancel_token,
    VoiceStreamHandle** out_handle
);

/* 5. Zero-copy Pull into caller-owned buffer (e.g. Android 9.6KB DirectByteBuffer)
 * Returns VOICE_OK with bytes_written == 0 && is_final == 1 on EOF. */
VoiceStatus voice_read_pcm_into(
    VoiceStreamHandle* handle,
    uint8_t* out_buf,
    size_t out_buf_len,
    VoiceChunkMeta* out_meta
);
void voice_stream_free(VoiceStreamHandle* handle);

/* 6. Forward OS thermal pressure (0=None .. 4=Critical) */
void voice_notify_thermal_status(uint8_t level);

#ifdef __cplusplus
}
#endif

#endif /* VOICE_ENGINE_H */
