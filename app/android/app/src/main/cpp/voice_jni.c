#include <jni.h>
#include <stdint.h>
#include <stddef.h>
#include "voice_engine.h"

// Private companion to voice_engine.h, linked with the matching engine build.
extern VoiceStatus bellbird_stream_enable_audiobook(VoiceStreamHandle* handle);

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeEnableAudiobookBuffer(
    JNIEnv* env, jclass clazz, jlong stream_ptr
) {
    (void)env;
    (void)clazz;
    return (jint)bellbird_stream_enable_audiobook((VoiceStreamHandle*)(uintptr_t)stream_ptr);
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
    if (!j_text || !j_voice_id) {
        if (j_out_status && (*env)->GetArrayLength(env, j_out_status) >= 1) {
            jint err = (jint)VOICE_ERR_INVALID_ARG;
            (*env)->SetIntArrayRegion(env, j_out_status, 0, 1, &err);
        }
        return 0;
    }

    const char* text = (*env)->GetStringUTFChars(env, j_text, NULL);
    const char* voice_id = (*env)->GetStringUTFChars(env, j_voice_id, NULL);
    VoiceStreamHandle* handle = NULL;
    VoiceStatus status = VOICE_ERR_INTERNAL;

    if (text && voice_id) {
        status = voice_synthesize_stream(
            text,
            voice_id,
            (float)speech_rate,
            (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
            &handle
        );
    }

    if (text) {
        (*env)->ReleaseStringUTFChars(env, j_text, text);
    }
    if (voice_id) {
        (*env)->ReleaseStringUTFChars(env, j_voice_id, voice_id);
    }

    if (j_out_status && (*env)->GetArrayLength(env, j_out_status) >= 1) {
        jint st = (jint)status;
        (*env)->SetIntArrayRegion(env, j_out_status, 0, 1, &st);
    }
    return (status == VOICE_OK) ? (jlong)(uintptr_t)handle : 0;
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
