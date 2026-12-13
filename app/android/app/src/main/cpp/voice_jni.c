#include <jni.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include "voice_engine.h"

// Convert a Java UTF-16 string to standard RFC 3629 UTF-8 instead of JNI Modified UTF-8
// (CESU-8), so supplementary characters (emoji, CJK Extension B such as U+20BB7) always pass
// Rust UTF-8 validation across both Android ART and desktop JVMs. Embedded NULs are replaced
// with spaces and lone surrogates are replaced with U+FFFD.
static char* jstring_to_utf8(JNIEnv* env, jstring jstr) {
    jsize len = (*env)->GetStringLength(env, jstr);
    if (len < 0) {
        return NULL;
    }
    if (len == 0) {
        char* empty = (char*)malloc(1);
        if (empty) {
            empty[0] = '\0';
        }
        return empty;
    }
    if ((size_t)len > (SIZE_MAX - 1) / 3) {
        return NULL;
    }
    const jchar* chars = (*env)->GetStringChars(env, jstr, NULL);
    if (!chars || (*env)->ExceptionCheck(env)) {
        if (chars) {
            (*env)->ReleaseStringChars(env, jstr, chars);
        }
        return NULL;
    }
    char* out = (char*)malloc((size_t)len * 3 + 1);
    if (!out) {
        (*env)->ReleaseStringChars(env, jstr, chars);
        return NULL;
    }
    size_t w = 0;
    for (jsize i = 0; i < len; ++i) {
        uint32_t u = (uint32_t)chars[i];
        if (u == 0) {
            // Preserve a separator instead of fusing tokens across an embedded NUL.
            out[w++] = ' ';
            continue;
        }
        if (u >= 0xD800u && u <= 0xDBFFu) {
            if (i + 1 < len) {
                uint32_t low = (uint32_t)chars[i + 1];
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                    uint32_t cp = 0x10000u + (((u - 0xD800u) << 10) | (low - 0xDC00u));
                    ++i;
                    out[w++] = (char)(0xF0u | (cp >> 18));
                    out[w++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
                    out[w++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    out[w++] = (char)(0x80u | (cp & 0x3Fu));
                    continue;
                }
            }
            out[w++] = (char)0xEFu;
            out[w++] = (char)0xBFu;
            out[w++] = (char)0xBDu;
        } else if (u >= 0xDC00u && u <= 0xDFFFu) {
            out[w++] = (char)0xEFu;
            out[w++] = (char)0xBFu;
            out[w++] = (char)0xBDu;
        } else if (u < 0x80u) {
            out[w++] = (char)u;
        } else if (u < 0x800u) {
            out[w++] = (char)(0xC0u | (u >> 6));
            out[w++] = (char)(0x80u | (u & 0x3Fu));
        } else {
            out[w++] = (char)(0xE0u | (u >> 12));
            out[w++] = (char)(0x80u | ((u >> 6) & 0x3Fu));
            out[w++] = (char)(0x80u | (u & 0x3Fu));
        }
    }
    out[w] = '\0';
    (*env)->ReleaseStringChars(env, jstr, chars);
    return out;
}

// Private companions to voice_engine.h, linked with the matching engine build.
extern VoiceStatus bellbird_stream_enable_audiobook(VoiceStreamHandle* handle);
extern char* bellbird_list_style_presets_json(void);
extern uint8_t bellbird_supports_style_control(void);
extern VoiceStatus bellbird_synthesize_stream_with_control(
    const char* text,
    const char* voice_id,
    float speech_rate,
    const char* control_prompt,
    const VoiceCancelToken* cancel_token,
    VoiceStreamHandle** out_handle
);

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeEnableAudiobookBuffer(
    JNIEnv* env, jclass clazz, jlong stream_ptr
) {
    (void)env;
    (void)clazz;
    return (jint)bellbird_stream_enable_audiobook((VoiceStreamHandle*)(uintptr_t)stream_ptr);
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeListStylePresetsJson(
    JNIEnv* env,
    jclass clazz
) {
    (void)clazz;
    char* json = bellbird_list_style_presets_json();
    if (!json) {
        return (*env)->NewStringUTF(env, "[]");
    }
    jstring result = (*env)->NewStringUTF(env, json);
    voice_free_string(json);
    return result;
}

JNIEXPORT jboolean JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSupportsStyleControl(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return bellbird_supports_style_control() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeInitFromPath(
    JNIEnv* env,
    jclass clazz,
    jstring j_model_path,
    jstring j_cache_dir
) {
    (void)clazz;
    if (!j_model_path || !j_cache_dir) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    const char* model_path = (*env)->GetStringUTFChars(env, j_model_path, NULL);
    const char* cache_dir = (*env)->GetStringUTFChars(env, j_cache_dir, NULL);
    VoiceStatus status = VOICE_ERR_INTERNAL;
    if (model_path && cache_dir) {
        status = voice_init_from_path(model_path, cache_dir);
    }
    if (model_path) {
        (*env)->ReleaseStringUTFChars(env, j_model_path, model_path);
    }
    if (cache_dir) {
        (*env)->ReleaseStringUTFChars(env, j_cache_dir, cache_dir);
    }
    return (jint)status;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeInitFromFd(
    JNIEnv* env,
    jclass clazz,
    jint fd,
    jlong offset,
    jlong len,
    jstring j_cache_dir
) {
    (void)clazz;
    if (!j_cache_dir || offset < 0 || len < 0) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    const char* cache_dir = (*env)->GetStringUTFChars(env, j_cache_dir, NULL);
    VoiceStatus status = VOICE_ERR_INTERNAL;
    if (cache_dir) {
        status = voice_init_from_fd((int32_t)fd, (uint64_t)offset, (uint64_t)len, cache_dir);
        (*env)->ReleaseStringUTFChars(env, j_cache_dir, cache_dir);
    }
    return (jint)status;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeListVoicesJson(
    JNIEnv* env,
    jclass clazz
) {
    (void)clazz;
    char* json = voice_list_voices_json();
    if (!json) {
        return (*env)->NewStringUTF(env, "[]");
    }
    jstring result = (*env)->NewStringUTF(env, json);
    voice_free_string(json);
    return result;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeCancelTokenNew(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return (jlong)(uintptr_t)voice_cancel_token_new();
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeCancel(
    JNIEnv* env,
    jclass clazz,
    jlong token_ptr
) {
    (void)env;
    (void)clazz;
    if (token_ptr != 0) {
        voice_cancel((const VoiceCancelToken*)(uintptr_t)token_ptr);
    }
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeCancelTokenFree(
    JNIEnv* env,
    jclass clazz,
    jlong token_ptr
) {
    (void)env;
    (void)clazz;
    if (token_ptr != 0) {
        voice_cancel_token_free((VoiceCancelToken*)(uintptr_t)token_ptr);
    }
}

static jlong synthesize_stream_impl(
    JNIEnv* env,
    jstring j_text,
    jstring j_voice_id,
    jfloat speech_rate,
    jstring j_control_prompt,
    jlong cancel_token_ptr,
    jintArray j_out_status,
    int use_control_entry
) {
    if (!j_text || !j_voice_id) {
        if (j_out_status && (*env)->GetArrayLength(env, j_out_status) >= 1) {
            jint err = (jint)VOICE_ERR_INVALID_ARG;
            (*env)->SetIntArrayRegion(env, j_out_status, 0, 1, &err);
        }
        return 0;
    }

    char* text = jstring_to_utf8(env, j_text);
    if (!text || (*env)->ExceptionCheck(env)) {
        free(text);
        if (!(*env)->ExceptionCheck(env) && j_out_status &&
            (*env)->GetArrayLength(env, j_out_status) >= 1) {
            jint err = (jint)VOICE_ERR_INTERNAL;
            (*env)->SetIntArrayRegion(env, j_out_status, 0, 1, &err);
        }
        return 0;
    }

    char* control_prompt = NULL;
    if (use_control_entry && j_control_prompt != NULL) {
        control_prompt = jstring_to_utf8(env, j_control_prompt);
        if (!control_prompt || (*env)->ExceptionCheck(env)) {
            free(text);
            free(control_prompt);
            if (!(*env)->ExceptionCheck(env) && j_out_status &&
                (*env)->GetArrayLength(env, j_out_status) >= 1) {
                jint err = (jint)VOICE_ERR_INTERNAL;
                (*env)->SetIntArrayRegion(env, j_out_status, 0, 1, &err);
            }
            return 0;
        }
    }

    const char* voice_id = (*env)->GetStringUTFChars(env, j_voice_id, NULL);
    if (!voice_id || (*env)->ExceptionCheck(env)) {
        free(text);
        free(control_prompt);
        if (voice_id) {
            (*env)->ReleaseStringUTFChars(env, j_voice_id, voice_id);
        }
        if (!(*env)->ExceptionCheck(env) && j_out_status &&
            (*env)->GetArrayLength(env, j_out_status) >= 1) {
            jint err = (jint)VOICE_ERR_INTERNAL;
            (*env)->SetIntArrayRegion(env, j_out_status, 0, 1, &err);
        }
        return 0;
    }

    VoiceStreamHandle* handle = NULL;
    VoiceStatus status;
    if (use_control_entry) {
        status = bellbird_synthesize_stream_with_control(
            text,
            voice_id,
            (float)speech_rate,
            control_prompt,
            (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
            &handle
        );
    } else {
        status = voice_synthesize_stream(
            text,
            voice_id,
            (float)speech_rate,
            (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
            &handle
        );
    }

    free(text);
    free(control_prompt);
    (*env)->ReleaseStringUTFChars(env, j_voice_id, voice_id);

    if (!(*env)->ExceptionCheck(env) && j_out_status &&
        (*env)->GetArrayLength(env, j_out_status) >= 1) {
        jint st = (jint)status;
        (*env)->SetIntArrayRegion(env, j_out_status, 0, 1, &st);
    }
    return (status == VOICE_OK) ? (jlong)(uintptr_t)handle : 0;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStream(
    JNIEnv* env,
    jclass clazz,
    jstring j_text,
    jstring j_voice_id,
    jfloat speech_rate,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    return synthesize_stream_impl(
        env, j_text, j_voice_id, speech_rate, NULL, cancel_token_ptr, j_out_status, 0
    );
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStreamWithControl(
    JNIEnv* env,
    jclass clazz,
    jstring j_text,
    jstring j_voice_id,
    jfloat speech_rate,
    jstring j_control_prompt,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    return synthesize_stream_impl(
        env, j_text, j_voice_id, speech_rate, j_control_prompt, cancel_token_ptr, j_out_status, 1
    );
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeReadPcmInto(
    JNIEnv* env,
    jclass clazz,
    jlong stream_ptr,
    jobject direct_buffer,
    jintArray j_out_meta
) {
    (void)clazz;
    if (stream_ptr == 0 || !direct_buffer || !j_out_meta) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    if ((*env)->GetArrayLength(env, j_out_meta) < 2) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }

    uint8_t* buf_ptr = (uint8_t*)(*env)->GetDirectBufferAddress(env, direct_buffer);
    jlong buf_cap = (*env)->GetDirectBufferCapacity(env, direct_buffer);
    if (!buf_ptr || buf_cap <= 0) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }

    VoiceChunkMeta meta = {0, 0};
    VoiceStatus status = voice_read_pcm_into(
        (VoiceStreamHandle*)(uintptr_t)stream_ptr,
        buf_ptr,
        (size_t)buf_cap,
        &meta
    );

    jint meta_arr[2] = { (jint)meta.bytes_written, (jint)meta.is_final };
    (*env)->SetIntArrayRegion(env, j_out_meta, 0, 2, meta_arr);
    return (jint)status;
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeStreamFree(
    JNIEnv* env,
    jclass clazz,
    jlong stream_ptr
) {
    (void)env;
    (void)clazz;
    if (stream_ptr != 0) {
        voice_stream_free((VoiceStreamHandle*)(uintptr_t)stream_ptr);
    }
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeNotifyThermalStatus(
    JNIEnv* env,
    jclass clazz,
    jint level
) {
    (void)env;
    (void)clazz;
    if (level < 0) level = 0;
    if (level > 4) level = 4;
    voice_notify_thermal_status((uint8_t)level);
}
