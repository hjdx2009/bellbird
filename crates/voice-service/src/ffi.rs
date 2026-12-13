//! Clean C-ABI (`extern "C"`) matching `crates/voice-contract/include/voice_engine.h`.
//! Used by Android Kotlin JNI (`DirectByteBuffer`), Flutter FFI, and future iOS Swift.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float};
use std::ptr;

use voice_contract::{CancelToken, ModelSource, SynthesisRequest, TtsError};

use crate::{
    cancel, init_engine, list_style_presets, list_voices, notify_thermal_status, read_pcm_into,
    supports_style_control, synthesize_stream_with_control, StreamHandle,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceStatus {
    Ok = 0,
    ErrNotInit = 1,
    ErrInvalidArg = 2,
    ErrInvalidModel = 3,
    ErrUnknownVoice = 4,
    ErrCancelled = 5,
    ErrInternal = 99,
}

#[repr(C)]
pub struct VoiceChunkMeta {
    pub bytes_written: u32,
    pub is_final: u8,
}

fn map_err(err: TtsError) -> VoiceStatus {
    match err {
        TtsError::NotInitialized => VoiceStatus::ErrNotInit,
        TtsError::AlreadyInitialized => VoiceStatus::ErrInvalidModel,
        TtsError::InvalidArgument(_) => VoiceStatus::ErrInvalidArg,
        TtsError::InvalidModel(_) => VoiceStatus::ErrInvalidModel,
        TtsError::UnknownVoice(_) => VoiceStatus::ErrUnknownVoice,
        TtsError::Cancelled => VoiceStatus::ErrCancelled,
        TtsError::Internal(_) => VoiceStatus::ErrInternal,
    }
}

unsafe fn cstr_to_string(ptr: *const c_char) -> Result<String, VoiceStatus> {
    if ptr.is_null() {
        return Err(VoiceStatus::ErrInvalidArg);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_owned())
        .map_err(|_| VoiceStatus::ErrInvalidArg)
}

/// Initialize the global TTS engine from a `.qtts` model file path and cache directory.
///
/// # Safety
/// `model_path` and `cache_dir` must be valid, non-null, NUL-terminated UTF-8 C strings
/// readable for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn voice_init_from_path(
    model_path: *const c_char,
    cache_dir: *const c_char,
) -> VoiceStatus {
    let path = match cstr_to_string(model_path) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let cache = match cstr_to_string(cache_dir) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match init_engine(ModelSource::FilePath(path), cache) {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

/// Initialize the global TTS engine from an open file descriptor, byte slice, and cache directory.
///
/// # Safety
/// `fd` must be a valid open file descriptor with at least `offset + len` readable bytes,
/// and `cache_dir` must be a valid, non-null, NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn voice_init_from_fd(
    fd: i32,
    offset: u64,
    len: u64,
    cache_dir: *const c_char,
) -> VoiceStatus {
    let cache = match cstr_to_string(cache_dir) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match init_engine(ModelSource::MemoryMappedFd { fd, offset, len }, cache) {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[no_mangle]
pub extern "C" fn voice_list_voices_json() -> *mut c_char {
    let voices = list_voices();
    let mut json = String::from("[");
    for (idx, v) in voices.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"voice_id\":\"{}\",\"display_name\":\"{}\",\"language_tag\":\"{}\",\"preview_text\":\"{}\"}}",
            escape_json(&v.voice_id),
            escape_json(&v.display_name),
            escape_json(&v.language_tag),
            escape_json(&v.preview_text),
        ));
    }
    json.push(']');
    match CString::new(json) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Free a C string previously returned by [`voice_list_voices_json`].
///
/// # Safety
/// `ptr` must be either null or a pointer previously returned by `voice_list_voices_json`
/// that has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn voice_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(CString::from_raw(ptr));
    }
}

#[no_mangle]
pub extern "C" fn voice_cancel_token_new() -> *mut CancelToken {
    Box::into_raw(Box::new(CancelToken::new()))
}

/// Signal cancellation on a live [`CancelToken`].
///
/// # Safety
/// `token` must be either null or a valid pointer returned by [`voice_cancel_token_new`]
/// that has not yet been freed via [`voice_cancel_token_free`].
#[no_mangle]
pub unsafe extern "C" fn voice_cancel(token: *const CancelToken) {
    if let Some(tok) = token.as_ref() {
        cancel(tok);
    }
}

/// Free a [`CancelToken`] previously returned by [`voice_cancel_token_new`].
///
/// # Safety
/// `token` must be either null or a live pointer returned by `voice_cancel_token_new`
/// that is no longer accessed concurrently and has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn voice_cancel_token_free(token: *mut CancelToken) {
    if !token.is_null() {
        drop(Box::from_raw(token));
    }
}

unsafe fn synthesize_stream_ffi(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    control_prompt: *const c_char,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    if out_handle.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_handle = ptr::null_mut();
    let text = match cstr_to_string(text) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let voice_id = match cstr_to_string(voice_id) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let control_prompt = if control_prompt.is_null() {
        None
    } else {
        match cstr_to_string(control_prompt) {
            Ok(s) => Some(s),
            Err(st) => return st,
        }
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    match synthesize_stream_with_control(
        SynthesisRequest {
            text,
            voice_id,
            speech_rate,
        },
        control_prompt,
        tok,
    ) {
        Ok(handle) => {
            *out_handle = Box::into_raw(Box::new(handle));
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Start a pull-based PCM16 synthesis stream for `text` using `voice_id` and `speech_rate`.
///
/// # Safety
/// - `text` and `voice_id` must be valid, non-null, NUL-terminated UTF-8 C strings.
/// - `cancel_token` must be either null or a live pointer from [`voice_cancel_token_new`].
/// - `out_handle` must be a valid, writable, non-null pointer to `*mut StreamHandle`.
#[no_mangle]
pub unsafe extern "C" fn voice_synthesize_stream(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    synthesize_stream_ffi(
        text,
        voice_id,
        speech_rate,
        ptr::null(),
        cancel_token,
        out_handle,
    )
}

/// Private adapter for the app bridge, outside the frozen public `voice_*` C-ABI.
/// Lists curated built-in style/pace presets as a UTF-8 JSON array.
/// Caller frees the returned pointer via [`voice_free_string`].
#[no_mangle]
pub extern "C" fn bellbird_list_style_presets_json() -> *mut c_char {
    let presets = list_style_presets();
    let mut json = String::from("[");
    for (idx, p) in presets.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"id\":\"{}\",\"display_name\":\"{}\",\"control_prompt\":\"{}\",\"description\":\"{}\"}}",
            escape_json(p.id),
            escape_json(p.display_name),
            escape_json(p.control_prompt),
            escape_json(p.description),
        ));
    }
    json.push(']');
    match CString::new(json) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Private adapter for the app bridge: returns `1` if the active model natively supports
/// semantic style/pace control prompts, `0` otherwise.
#[no_mangle]
pub extern "C" fn bellbird_supports_style_control() -> u8 {
    u8::from(supports_style_control())
}

/// Private adapter for the app bridge: open a pull-based synthesis stream with an optional
/// UTF-8 `control_prompt` (nullable or empty for neutral delivery).
///
/// # Safety
/// - `text` and `voice_id` must be valid, non-null, NUL-terminated UTF-8 C strings.
/// - `control_prompt` must be either null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` must be either null or a live pointer from [`voice_cancel_token_new`].
/// - `out_handle` must be a valid, writable, non-null pointer to `*mut StreamHandle`.
#[no_mangle]
pub unsafe extern "C" fn bellbird_synthesize_stream_with_control(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    control_prompt: *const c_char,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    synthesize_stream_ffi(
        text,
        voice_id,
        speech_rate,
        control_prompt,
        cancel_token,
        out_handle,
    )
}

/// Private adapter for the app bridge, outside the public voice_* API.
///
/// # Safety
/// A non-null handle must be live and exclusively owned by the calling thread.
#[no_mangle]
pub unsafe extern "C" fn bellbird_stream_enable_audiobook(
    handle: *mut StreamHandle,
) -> VoiceStatus {
    let Some(stream) = handle.as_mut() else {
        return VoiceStatus::ErrInvalidArg;
    };
    let config = voice_models::runtime::buffering::Buffering::audiobook();
    match stream.inner.configure_buffering(config) {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

/// Pull the next PCM16 chunk from `handle` into caller-owned `out_buf`.
///
/// # Safety
/// - `handle` must be a live, exclusively accessed pointer returned by [`voice_synthesize_stream`].
/// - `out_buf` must be writable for at least `out_buf_len` bytes.
/// - `out_meta` must be a valid, writable, non-null pointer to [`VoiceChunkMeta`].
#[no_mangle]
pub unsafe extern "C" fn voice_read_pcm_into(
    handle: *mut StreamHandle,
    out_buf: *mut u8,
    out_buf_len: usize,
    out_meta: *mut VoiceChunkMeta,
) -> VoiceStatus {
    let Some(stream) = handle.as_mut() else {
        return VoiceStatus::ErrInvalidArg;
    };
    if out_meta.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_meta = VoiceChunkMeta {
        bytes_written: 0,
        is_final: 0,
    };
    if out_buf.is_null()
        || out_buf_len < 2
        || out_buf_len > isize::MAX as usize
        || out_buf_len > u32::MAX as usize
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let slice = std::slice::from_raw_parts_mut(out_buf, out_buf_len);
    match read_pcm_into(stream, slice) {
        Ok(Some(meta)) => {
            *out_meta = VoiceChunkMeta {
                bytes_written: meta.bytes_written,
                is_final: u8::from(meta.is_final),
            };
            VoiceStatus::Ok
        }
        Ok(None) => {
            *out_meta = VoiceChunkMeta {
                bytes_written: 0,
                is_final: 1,
            };
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Close and free a [`StreamHandle`] previously returned by [`voice_synthesize_stream`].
///
/// # Safety
/// `handle` must be either null or a live pointer returned by `voice_synthesize_stream`
/// that is no longer accessed concurrently and has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn voice_stream_free(handle: *mut StreamHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub extern "C" fn voice_notify_thermal_status(level: u8) {
    notify_thermal_status(level);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audiobook_adapter_checks_handle_and_propagates_stream_rejection() {
        struct Started;
        impl voice_models::PcmStream for Started {
            fn configure_buffering(
                &mut self,
                _: voice_models::runtime::buffering::Buffering,
            ) -> Result<(), TtsError> {
                Err(TtsError::InvalidArgument("already reading".into()))
            }
            fn read_pcm_into(
                &mut self,
                _: &mut [u8],
            ) -> Result<Option<voice_contract::ChunkMeta>, TtsError> {
                unreachable!()
            }
        }
        let mut stream = StreamHandle {
            inner: Box::new(Started),
        };
        unsafe {
            for handle in [ptr::null_mut(), &mut stream as *mut _] {
                assert_eq!(
                    bellbird_stream_enable_audiobook(handle),
                    VoiceStatus::ErrInvalidArg
                );
            }
        }
    }

    #[test]
    fn rejects_nulls_and_bad_fd() {
        unsafe {
            assert_eq!(
                voice_init_from_path(ptr::null(), ptr::null()),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                voice_init_from_fd(-1, 0, 1, c".".as_ptr()),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                voice_synthesize_stream(
                    ptr::null(),
                    ptr::null(),
                    1.0,
                    ptr::null(),
                    ptr::null_mut()
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                voice_read_pcm_into(ptr::null_mut(), ptr::null_mut(), 0, ptr::null_mut()),
                VoiceStatus::ErrInvalidArg
            );
            voice_cancel(ptr::null());
            voice_cancel_token_free(ptr::null_mut());
            voice_stream_free(ptr::null_mut());
        }
    }

    #[test]
    fn ffi_propagates_stream_failure_and_clears_metadata() {
        struct Failed;
        impl voice_models::PcmStream for Failed {
            fn read_pcm_into(
                &mut self,
                _: &mut [u8],
            ) -> Result<Option<voice_contract::ChunkMeta>, TtsError> {
                Err(TtsError::Internal("worker failed".into()))
            }
        }
        let mut handle = StreamHandle {
            inner: Box::new(Failed),
        };
        let mut meta = VoiceChunkMeta {
            bytes_written: 9,
            is_final: 1,
        };
        let mut buf = [0; 2];
        unsafe {
            for n in [1, usize::MAX] {
                assert_eq!(
                    voice_read_pcm_into(&mut handle, buf.as_mut_ptr(), n, &mut meta),
                    VoiceStatus::ErrInvalidArg
                );
            }
            assert_eq!(
                voice_read_pcm_into(&mut handle, buf.as_mut_ptr(), 2, &mut meta),
                VoiceStatus::ErrInternal
            );
        }
        assert_eq!((meta.bytes_written, meta.is_final), (0, 0));
    }

    #[cfg(all(feature = "mock-backend", not(feature = "kleidiai-backend")))]
    #[test]
    fn ffi_init_identity_unknown_voice_and_cancel() {
        unsafe {
            let cache = c".".as_ptr();
            for _ in 0..2 {
                assert_eq!(
                    voice_init_from_path(c"mock.qtts".as_ptr(), cache),
                    VoiceStatus::Ok
                );
            }
            assert_eq!(
                voice_init_from_path(c"other.qtts".as_ptr(), cache),
                VoiceStatus::ErrInvalidModel
            );
            let token = voice_cancel_token_new();
            let mut handle = ptr::null_mut();
            assert_eq!(
                voice_synthesize_stream(c"text".as_ptr(), c"bad".as_ptr(), 1.0, token, &mut handle),
                VoiceStatus::ErrUnknownVoice
            );
            assert!(handle.is_null());
            assert_eq!(
                voice_synthesize_stream(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    token,
                    &mut handle
                ),
                VoiceStatus::Ok
            );
            assert_eq!(bellbird_stream_enable_audiobook(handle), VoiceStatus::Ok);
            voice_cancel(token);
            voice_cancel_token_free(token);
            let mut meta = VoiceChunkMeta {
                bytes_written: 0,
                is_final: 0,
            };
            let mut buf = [0; 2];
            assert_eq!(
                voice_read_pcm_into(handle, buf.as_mut_ptr(), 2, &mut meta),
                VoiceStatus::ErrCancelled
            );
            voice_stream_free(handle);

            // Private style preset & control-prompt C adapters
            let presets_ptr = bellbird_list_style_presets_json();
            assert!(!presets_ptr.is_null());
            let presets_json = CStr::from_ptr(presets_ptr).to_str().expect("valid UTF-8");
            assert!(presets_json.starts_with('[') && presets_json.ends_with(']'));
            assert!(presets_json.contains("\"id\":\"natural\""));
            assert!(presets_json.contains("\"id\":\"fast_crisp\""));
            voice_free_string(presets_ptr);

            assert_eq!(bellbird_supports_style_control(), 0); // mock backend reports false

            // Null out_handle rejected cleanly
            assert_eq!(
                bellbird_synthesize_stream_with_control(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut()
                ),
                VoiceStatus::ErrInvalidArg
            );

            let mut h2 = ptr::null_mut();
            let bad_utf8: [u8; 2] = [0xFF, 0x00];
            assert_eq!(
                bellbird_synthesize_stream_with_control(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    bad_utf8.as_ptr().cast::<c_char>(),
                    ptr::null(),
                    &mut h2
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert!(h2.is_null());

            // Null, empty, and UTF-8 Chinese control prompts all succeed cleanly
            for ctrl in [ptr::null(), c"".as_ptr(), c"语速很快，紧凑利落".as_ptr()] {
                assert_eq!(
                    bellbird_synthesize_stream_with_control(
                        c"text".as_ptr(),
                        c"zh_story_warm".as_ptr(),
                        1.0,
                        ctrl,
                        ptr::null(),
                        &mut h2
                    ),
                    VoiceStatus::Ok
                );
                assert!(!h2.is_null());
                voice_stream_free(h2);
                h2 = ptr::null_mut();
            }
        }
    }
}
