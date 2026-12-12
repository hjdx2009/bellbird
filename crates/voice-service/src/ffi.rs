//! Clean C-ABI (`extern "C"`) matching `crates/voice-contract/include/voice_engine.h`.
//! Used by Android Kotlin JNI (`DirectByteBuffer`), Flutter FFI, and future iOS Swift.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float};
use std::ptr;

use voice_contract::{CancelToken, ModelSource, SynthesisRequest, TtsError};

use crate::{
    cancel, init_engine, list_voices, notify_thermal_status, read_pcm_into, synthesize_stream,
    StreamHandle,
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
        TtsError::AlreadyInitialized => VoiceStatus::Ok,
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

#[no_mangle]
pub unsafe extern "C" fn voice_cancel(token: *const CancelToken) {
    if let Some(tok) = token.as_ref() {
        cancel(tok);
    }
}

#[no_mangle]
pub unsafe extern "C" fn voice_cancel_token_free(token: *mut CancelToken) {
    if !token.is_null() {
        drop(Box::from_raw(token));
    }
}

#[no_mangle]
pub unsafe extern "C" fn voice_synthesize_stream(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    if out_handle.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    let text = match cstr_to_string(text) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let voice_id = match cstr_to_string(voice_id) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    match synthesize_stream(
        SynthesisRequest {
            text,
            voice_id,
            speech_rate,
        },
        tok,
    ) {
        Ok(handle) => {
            *out_handle = Box::into_raw(Box::new(handle));
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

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
    if out_buf.is_null() || out_meta.is_null() {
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
