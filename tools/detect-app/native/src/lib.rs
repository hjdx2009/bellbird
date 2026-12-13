//! Minimal zero-dependency JNI bridge for `Bellbird-Detect.apk` (`io.bellbird.detect`).
//!
//! Uses ONLY `voice_hal::probe_report` (shared 1:1 with `voice-cli probe-device`),
//! zero vendor SDK static linking, and staged execution so the Android `:probe` service
//! can isolate driver crashes/timeouts while preserving partial results.

use std::ffi::{c_char, c_int, c_void, CStr, CString};

use voice_hal::probe_report::{
    assemble_staged_report_json, assemble_staged_report_markdown, fastrpc_md_values,
    fastrpc_to_json, kleidi_bench_md_value, kleidi_bench_to_json, nnapi_md_value, nnapi_to_json,
    probe_base_info, probe_kleidiai_microbench, probe_nnapi, probe_qualcomm_fastrpc,
    probe_vulkan_compute, vulkan_md_value, vulkan_to_json, FastRpcProbeInfo, KleidiBenchReport,
    NnapiProbeInfo, ProbeCollectorInfo, VulkanProbeInfo,
};

// Minimal JNI C-ABI table subset needed for `NewStringUTF` / `GetStringUTFChars` / `ReleaseStringUTFChars`.
// Offsets verified against standard Android NDK `<jni.h>` `JNINativeInterface`.
#[repr(C)]
pub struct JniNativeInterface {
    _reserved: [*const c_void; 4],
    _fns_4_to_166: [*const c_void; 163],
    // Index 167: NewStringUTF
    new_string_utf: unsafe extern "C" fn(*mut *const JniNativeInterface, *const c_char) -> *mut c_void,
    _fn_168: *const c_void,
    // Index 169: GetStringUTFChars
    get_string_utf_chars:
        unsafe extern "C" fn(*mut *const JniNativeInterface, *mut c_void, *mut u8) -> *const c_char,
    // Index 170: ReleaseStringUTFChars
    release_string_utf_chars:
        unsafe extern "C" fn(*mut *const JniNativeInterface, *mut c_void, *const c_char),
}

type JniEnv = *mut *const JniNativeInterface;
type JObject = *mut c_void;
type JString = *mut c_void;

unsafe fn read_jstring(env: JniEnv, jstr: JString) -> String {
    if env.is_null() || jstr.is_null() {
        return String::new();
    }
    let funcs = &**env;
    let ptr = (funcs.get_string_utf_chars)(env, jstr, std::ptr::null_mut());
    if ptr.is_null() {
        return String::new();
    }
    let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
    (funcs.release_string_utf_chars)(env, jstr, ptr);
    s
}

unsafe fn to_jstring(env: JniEnv, s: &str) -> JString {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let funcs = &**env;
    // Strip interior NULs defensively before passing to JNI NewStringUTF.
    let clean = if s.as_bytes().contains(&0) {
        s.replace('\0', "")
    } else {
        s.to_string()
    };
    let cstr = CString::new(clean).unwrap_or_else(|_| CString::new("").unwrap());
    (funcs.new_string_utf)(env, cstr.as_ptr())
}

/// Encode `(json_fragment, md_value_a, md_value_b)` with ASCII Unit Separator (`\x1f`) so
/// Kotlin passes fragments cleanly across the `:probe` IPC boundary without re-parsing JSON.
fn pack_stage(json: &str, md_a: &str, md_b: &str) -> String {
    let mut out = String::with_capacity(json.len() + md_a.len() + md_b.len() + 2);
    out.push_str(json);
    out.push('\x1f');
    out.push_str(md_a);
    out.push('\x1f');
    out.push_str(md_b);
    out
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_probeKleidiBench(
    env: JniEnv,
    _cls: JObject,
    budget_ms: c_int,
) -> JString {
    let ms = if budget_ms > 0 { budget_ms as u64 } else { 2000 };
    let bench = probe_kleidiai_microbench(ms);
    let packed = pack_stage(&kleidi_bench_to_json(&bench), &kleidi_bench_md_value(&bench), "");
    to_jstring(env, &packed)
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_probeFastRpc(
    env: JniEnv,
    _cls: JObject,
) -> JString {
    let fastrpc = probe_qualcomm_fastrpc();
    let (md_rpc, md_libs) = fastrpc_md_values(&fastrpc);
    let packed = pack_stage(&fastrpc_to_json(&fastrpc), &md_rpc, &md_libs);
    to_jstring(env, &packed)
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_probeNnapi(
    env: JniEnv,
    _cls: JObject,
    sdk_int: c_int,
) -> JString {
    let sdk = (sdk_int > 0).then_some(sdk_int as u32);
    let nnapi = probe_nnapi(sdk);
    let packed = pack_stage(&nnapi_to_json(&nnapi), &nnapi_md_value(&nnapi), "");
    to_jstring(env, &packed)
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_probeVulkan(
    env: JniEnv,
    _cls: JObject,
) -> JString {
    let vk = probe_vulkan_compute();
    let packed = pack_stage(&vulkan_to_json(&vk), &vulkan_md_value(&vk), "");
    to_jstring(env, &packed)
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_fallbackStage(
    env: JniEnv,
    _cls: JObject,
    stage_id: c_int,
    status: JString,
) -> JString {
    let st = read_jstring(env, status);
    let packed = match stage_id {
        1 => {
            let b = KleidiBenchReport::failed(&st);
            pack_stage(&kleidi_bench_to_json(&b), &kleidi_bench_md_value(&b), "")
        }
        2 => {
            let f = FastRpcProbeInfo::failed(&st);
            let (a, b) = fastrpc_md_values(&f);
            pack_stage(&fastrpc_to_json(&f), &a, &b)
        }
        3 => {
            let n = NnapiProbeInfo::failed(&st);
            pack_stage(&nnapi_to_json(&n), &nnapi_md_value(&n), "")
        }
        4 => {
            let v = VulkanProbeInfo::failed(&st);
            pack_stage(&vulkan_to_json(&v), &vulkan_md_value(&v), "")
        }
        _ => pack_stage("{\"status\": \"unknown\"}", "unknown", ""),
    };
    to_jstring(env, &packed)
}

/// Assemble the final `(json, markdown)` pair inside the UI process using safe base info
/// (`probe_base_info`) plus the 4 staged fragments returned from `:probe` (or failure fallbacks).
#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_assembleReport(
    env: JniEnv,
    _cls: JObject,
    app_version: JString,
    bench_json: JString,
    bench_md: JString,
    fastrpc_json: JString,
    fastrpc_md: JString,
    libs_md: JString,
    nnapi_json: JString,
    nnapi_md: JString,
    vulkan_json: JString,
    vulkan_md: JString,
) -> JString {
    let ver = read_jstring(env, app_version);
    let collector = ProbeCollectorInfo::detect_apk(if ver.is_empty() { "0.1.0" } else { &ver });
    let (device, soc, cpu) = probe_base_info();

    let b_json = read_jstring(env, bench_json);
    let b_md = read_jstring(env, bench_md);
    let f_json = read_jstring(env, fastrpc_json);
    let f_md = read_jstring(env, fastrpc_md);
    let l_md = read_jstring(env, libs_md);
    let n_json = read_jstring(env, nnapi_json);
    let n_md = read_jstring(env, nnapi_md);
    let v_json = read_jstring(env, vulkan_json);
    let v_md = read_jstring(env, vulkan_md);

    let full_json = assemble_staged_report_json(
        &collector, &device, &soc, &cpu, &b_json, &f_json, &n_json, &v_json,
    );
    let full_md = assemble_staged_report_markdown(
        &collector, &device, &soc, &cpu, &b_md, &f_md, &l_md, &n_md, &v_md,
    );

    let mut out = String::with_capacity(full_json.len() + full_md.len() + 1);
    out.push_str(&full_json);
    out.push('\x1f');
    out.push_str(&full_md);
    to_jstring(env, &out)
}
