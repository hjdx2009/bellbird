#![cfg(all(unix, not(target_os = "android")))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use serde_json::Value;
use voice_contract::CancelToken;
use voice_hal::plugin_abi::{
    discover_plugin_candidates, AccelPluginLibrary, AccelSubgraphHandle,
};
use voice_hal::{ClusterRole, ClusterThreadPool, NpuCapability};
use voice_models::runtime::subgraph::{
    select_execution_profile, AccelBackendHealth, ExecutionProfile, PatchDiffusionSolver,
    PatchSolveInput, PerfHint, PluginLocDiTSolver,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn compile_cpp_plugin(src: &Path, out_so: &Path, page_size: u32) {
    let include_dir = repo_root().join("crates").join("voice-hal").join("include");
    let st = Command::new("g++")
        .args([
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-fvisibility=hidden",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            &format!("-Wl,-z,max-page-size={page_size}"),
            &format!("-Wl,-z,common-page-size={page_size}"),
            "-I",
        ])
        .arg(&include_dir)
        .arg(src)
        .args(["-lm", "-o"])
        .arg(out_so)
        .status()
        .expect("invoke g++");
    assert!(st.success(), "failed to compile {}", src.display());
}

fn run_verify_cli(args: &[&str]) -> (i32, Value) {
    let bin = env!("CARGO_BIN_EXE_voice-cli");
    let out = Command::new(bin)
        .arg("verify-plugin")
        .args(args)
        .arg("--json")
        .output()
        .expect("invoke voice-cli verify-plugin");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let json: Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!(
            "invalid JSON output from verify-plugin (exit={code}): {e}\nstdout={stdout}\nstderr={}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    (code, json)
}

#[test]
fn verify_plugin_e2e_discovery_compliance_fault_crash_and_poison_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "voice_cli_verify_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let template_src = repo_root()
        .join("plugins")
        .join("voice-plugin-template")
        .join("voice_plugin_template.cpp");
    let template_so = dir.join("libvoice_plugin_template.so");
    compile_cpp_plugin(&template_src, &template_so, 16384);

    // 0. Zero-execution security boundary: passing `--internal-case`, bogus `BELLBIRD_VERIFY_CTRL_FD`,
    //    or default static-only mode MUST NEVER dlopen the plugin (constructor canary never created!).
    let canary_file = dir.join("unauthorized_exec.canary");
    let canary_src = dir.join("canary_plugin.cpp");
    std::fs::write(
        &canary_src,
        format!(
            r#"
#include "voice_accel_plugin.h"
#include <cstdio>
#include <cstring>
#define EXPORT __attribute__((visibility("default")))
__attribute__((constructor)) static void on_load() {{
  FILE* f = std::fopen("{}", "w");
  if (f) {{ std::fputs("ran\n", f); std::fclose(f); }}
}}
extern "C" {{
EXPORT int32_t voice_accel_probe_v3(const char*, const char*, VoiceAccelInfo*) {{ return VOICE_ACCEL_ERR_UNSUP; }}
EXPORT int32_t voice_accel_open_v3(const char*, const char*, const uint8_t[16], const char*, const VoiceAccelOpenConfig*, void** o) {{ if (o) *o = nullptr; return VOICE_ACCEL_ERR_UNSUP; }}
EXPORT int32_t voice_accel_run_v3(void*, const VoiceAccelRunParams*, const VoiceTensorIn*, uint32_t, const VoiceTensorOut*, uint32_t) {{ return VOICE_ACCEL_ERR_UNSUP; }}
EXPORT void voice_accel_close_v3(void*) {{}}
EXPORT const char* voice_accel_last_error_v3(void*) {{ return ""; }}
}}
"#,
            canary_file.display()
        ),
    )
    .unwrap();
    let canary_so = dir.join("libvoice_plugin_canary.so");
    compile_cpp_plugin(&canary_src, &canary_so, 16384);

    let bin = env!("CARGO_BIN_EXE_voice-cli");
    // 0a. Public CLI must reject `--internal-case` with exit=2 and ZERO execution.
    let st_internal = Command::new(bin)
        .args([
            "verify-plugin",
            canary_so.to_str().unwrap(),
            "--internal-case",
            "abi_probe_and_open_negatives",
        ])
        .output()
        .expect("invoke verify-plugin --internal-case");
    assert_eq!(st_internal.status.code(), Some(2));
    assert!(
        !canary_file.exists(),
        "--internal-case executed plugin without authorization!"
    );

    // 0b. Bogus BELLBIRD_VERIFY_CTRL_FD without --execute must reject with exit=2 and ZERO execution.
    let st_env = Command::new(bin)
        .args(["verify-plugin", canary_so.to_str().unwrap()])
        .env("BELLBIRD_VERIFY_CTRL_FD", "3")
        .output()
        .expect("invoke verify-plugin with spoofed CTRL_FD");
    assert_eq!(st_env.status.code(), Some(2));
    assert!(
        !canary_file.exists(),
        "spoofed BELLBIRD_VERIFY_CTRL_FD executed plugin without --execute!"
    );

    // 0c. Default static-only mode on canary plugin passes static audit with ZERO execution.
    let (code_c_static, rep_c_static) = run_verify_cli(&[canary_so.to_str().unwrap()]);
    assert_eq!(code_c_static, 0);
    assert_eq!(rep_c_static["overall"], "STATIC_PASS_DYNAMIC_SKIPPED");
    assert!(
        !canary_file.exists(),
        "static-only mode must never dlopen plugin!"
    );

    // 1. Default static-only mode on template: PASSes static audit without executing plugin code.
    let (code_static, rep_static) = run_verify_cli(&[template_so.to_str().unwrap()]);
    assert_eq!(code_static, 0);
    assert_eq!(rep_static["overall"], "STATIC_PASS_DYNAMIC_SKIPPED");
    assert_eq!(rep_static["static_audit"]["status"], "PASS");
    assert_eq!(rep_static["dynamic_checks"]["executed"], false);

    // 2. Explicit `--execute`: runs all dynamic cases in isolated child subprocesses -> PASS.
    let (code_exec, rep_exec) = run_verify_cli(&[template_so.to_str().unwrap(), "--execute"]);
    assert_eq!(code_exec, 0, "report: {rep_exec}");
    assert_eq!(rep_exec["overall"], "PASS");
    assert_eq!(rep_exec["dynamic_checks"]["executed"], true);
    assert_eq!(rep_exec["dynamic_checks"]["failed"], 0);
    assert_eq!(
        rep_exec["dynamic_checks"]["mandatory_passed"],
        rep_exec["dynamic_checks"]["mandatory_total"]
    );
    assert!(rep_exec["dynamic_checks"]["passed"].as_u64().unwrap() >= 4);

    // 2b. With a bogus `--ref-vel`, independent accuracy gate MUST FAIL!
    let bad_ref = dir.join("bad_ref.bin");
    let bad_ref_bytes: Vec<u8> = (0..512)
        .flat_map(|i| ((i as f32) * -10.0 + 5.0).to_le_bytes())
        .collect();
    std::fs::write(&bad_ref, &bad_ref_bytes).unwrap();
    let (code_bad_ref, rep_bad_ref) = run_verify_cli(&[
        template_so.to_str().unwrap(),
        "--execute",
        "--ref-vel",
        bad_ref.to_str().unwrap(),
    ]);
    assert_eq!(code_bad_ref, 1);
    assert_eq!(rep_bad_ref["overall"], "FAIL");

    // 3. Faulty v3 plugin returning NaN: passes static ELF audit, FAILS `--execute`, AND
    //    poisons AccelBackendHealth when invoked through PluginLocDiTSolver -> CpuOnly fallback.
    let nan_src = dir.join("nan_plugin.cpp");
    std::fs::write(
        &nan_src,
        r#"
#include "voice_accel_plugin.h"
#include <cmath>
#include <cstring>
#include <new>
#define EXPORT __attribute__((visibility("default")))
struct H { int dummy; };
extern "C" {
EXPORT int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {
  if (!d || !out) return VOICE_ACCEL_ERR_INVALID;
  if (req && req[0] != '\0' && std::strcmp(req, "nanfault:v1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  std::memset(out, 0, sizeof(*out));
  out->abi_version = VOICE_ACCEL_ABI_VERSION;
  std::strncpy(out->backend_id, "nanfault", sizeof(out->backend_id) - 1);
  std::strncpy(out->target_tag, "nanfault:v1", sizeof(out->target_tag) - 1);
  std::strncpy(out->backend_name, "nan-fault-plugin", sizeof(out->backend_name) - 1);
  out->max_batch = 1;
  return VOICE_ACCEL_OK;
}
EXPORT int32_t voice_accel_open_v3(
    const char* r, const char* c, const uint8_t* fp, const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {
  if (!out) return VOICE_ACCEL_ERR_INVALID;
  *out = nullptr;
  if (!r || !c || !fp || !sg || !cfg || cfg->abi_version != VOICE_ACCEL_ABI_VERSION) return VOICE_ACCEL_ERR_INVALID;
  if (std::strcmp(sg, "voxcpm2.locdit.b1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  *out = new (std::nothrow) H{1};
  return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}
EXPORT int32_t voice_accel_run_v3(
    void* h, const VoiceAccelRunParams* p,
    const VoiceTensorIn* ins, uint32_t n_in, const VoiceTensorOut* outs, uint32_t n_out) {
  if (!h || !p || !ins || !outs || n_in != 5 || n_out != 1) return VOICE_ACCEL_ERR_INVALID;
  for (size_t i = 0; i < 512; ++i) outs[0].data[i] = NAN;
  return VOICE_ACCEL_OK;
}
EXPORT int32_t voice_accel_set_perf_v3(void* h, int32_t) {
  return h ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_INVALID;
}
EXPORT const char* voice_accel_last_error_v3(void*) { return ""; }
EXPORT void voice_accel_close_v3(void* h) { delete static_cast<H*>(h); }
}
"#,
    )
    .unwrap();
    let nan_so = dir.join("libvoice_plugin_nanfault.so");
    compile_cpp_plugin(&nan_src, &nan_so, 16384);

    let (code_nan, rep_nan) = run_verify_cli(&[nan_so.to_str().unwrap(), "--execute"]);
    assert_eq!(code_nan, 1);
    assert_eq!(rep_nan["overall"], "FAIL");
    assert_eq!(rep_nan["static_audit"]["status"], "PASS");
    assert!(rep_nan["dynamic_checks"]["failed"].as_u64().unwrap() >= 1);

    // 4. Crashing v3 plugin calling abort() in run_v3: parent verifier stays alive and marks FAIL.
    let crash_src = dir.join("crash_plugin.cpp");
    std::fs::write(
        &crash_src,
        r#"
#include "voice_accel_plugin.h"
#include <cstdlib>
#include <cstring>
#include <new>
#define EXPORT __attribute__((visibility("default")))
struct H { int dummy; };
extern "C" {
EXPORT int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {
  if (!d || !out) return VOICE_ACCEL_ERR_INVALID;
  if (req && req[0] != '\0' && std::strcmp(req, "crash:v1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  std::memset(out, 0, sizeof(*out));
  out->abi_version = VOICE_ACCEL_ABI_VERSION;
  std::strncpy(out->backend_id, "crash", sizeof(out->backend_id) - 1);
  std::strncpy(out->target_tag, "crash:v1", sizeof(out->target_tag) - 1);
  std::strncpy(out->backend_name, "crash-plugin", sizeof(out->backend_name) - 1);
  out->max_batch = 1;
  return VOICE_ACCEL_OK;
}
EXPORT int32_t voice_accel_open_v3(
    const char* r, const char* c, const uint8_t* fp, const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {
  if (!out) return VOICE_ACCEL_ERR_INVALID;
  *out = nullptr;
  if (!r || !c || !fp || !sg || !cfg || cfg->abi_version != VOICE_ACCEL_ABI_VERSION) return VOICE_ACCEL_ERR_INVALID;
  if (std::strcmp(sg, "voxcpm2.locdit.b1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  *out = new (std::nothrow) H{1};
  return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}
EXPORT int32_t voice_accel_run_v3(
    void*, const VoiceAccelRunParams*,
    const VoiceTensorIn*, uint32_t, const VoiceTensorOut*, uint32_t) {
  std::abort();
}
EXPORT int32_t voice_accel_set_perf_v3(void* h, int32_t) {
  return h ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_INVALID;
}
EXPORT const char* voice_accel_last_error_v3(void*) { return ""; }
EXPORT void voice_accel_close_v3(void* h) { delete static_cast<H*>(h); }
}
"#,
    )
    .unwrap();
    let crash_so = dir.join("libvoice_plugin_crash.so");
    compile_cpp_plugin(&crash_src, &crash_so, 16384);

    let (code_crash, rep_crash) = run_verify_cli(&[crash_so.to_str().unwrap(), "--execute"]);
    assert_eq!(code_crash, 1);
    assert_eq!(rep_crash["overall"], "FAIL");
    let cases = rep_crash["dynamic_checks"]["cases"].as_array().unwrap();
    assert!(
        cases.iter().any(|c| {
            c["status"] == "FAIL"
                && c["detail"]
                    .as_str()
                    .unwrap_or("")
                    .contains("terminated by signal")
        }),
        "expected signal-terminated child case in report: {rep_crash}"
    );

    // 5. Multi-plugin discovery -> fallback from failing first candidate -> template -> poison -> CpuOnly.
    let disc_dir = dir.join("discovery");
    std::fs::create_dir_all(&disc_dir).unwrap();
    // Copy a broken/non-ELF file as higher-priority "litert" and the valid template as "template".
    std::fs::write(disc_dir.join("libvoice_plugin_litert.so"), b"not-an-elf").unwrap();
    std::fs::copy(&template_so, disc_dir.join("libvoice_plugin_template.so")).unwrap();

    let candidates = discover_plugin_candidates(&disc_dir, &["qnn", "litert", "vulkan"]);
    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates[0].0, "litert");
    assert_eq!(candidates[1].0, "template");

    let mut chosen: Option<Arc<AccelPluginLibrary>> = None;
    for (_, path) in &candidates {
        if let Ok(lib) = AccelPluginLibrary::load_plugin_file(path, &disc_dir, None, None) {
            chosen = Some(Arc::new(lib));
            break;
        }
    }
    let chosen = chosen.expect("ordered discovery must fall through bad litert to template");
    assert_eq!(chosen.info().backend_id, "template");

    // Now test real runtime NaN fault -> automatic poison -> CpuOnly fallback.
    let nan_lib = Arc::new(
        AccelPluginLibrary::load_plugin_file(&nan_so, &dir, None, None).expect("load nan plugin"),
    );
    let fp = [0x42u8; 16];
    let nan_handle =
        AccelSubgraphHandle::open(Arc::clone(&nan_lib), &dir, &dir, fp, "voxcpm2.locdit.b1")
            .expect("open nan handle");
    let health = Arc::new(AccelBackendHealth::new());
    let solver = PluginLocDiTSolver::with_max_batch_and_health(
        nan_handle,
        fp,
        1,
        Arc::clone(&health),
    );
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let mut out = vec![0.0f32; 256];
    let err = solver.solve_patches(
        &PatchSolveInput {
            batch_size: 1,
            patch_size: 4,
            feat_dim: 64,
            mu: &vec![0.1f32; 2048],
            prefix_cond: &vec![0.1f32; 256],
            init_noise: &vec![0.1f32; 256],
            steps: 2,
            cfg_scale: 2.0,
            use_cfg_zero_star: true,
            perf_hint: PerfHint::Sustained,
        },
        &mut out,
        &pool,
        &CancelToken::new(),
    );
    assert!(err.is_err(), "NaN output must fail solve_patches");
    assert!(
        health.is_poisoned(),
        "NaN output must automatically poison AccelBackendHealth"
    );
    let (ep, reason) = select_execution_profile(
        NpuCapability::allow_self_probe("test"),
        Ok(("nanfault", "nanfault:v1")),
        false,
        health.is_poisoned(),
    );
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "backend_poisoned");

    // 6. Cross-arch Android aarch64 template (if built) MUST report STATIC_PASS_DYNAMIC_SKIPPED, never PASS.
    let arm64_so = repo_root()
        .join("target")
        .join("plugins")
        .join("arm64-v8a")
        .join("libvoice_plugin_template.so");
    if arm64_so.exists() {
        let (code_arm, rep_arm) = run_verify_cli(&[arm64_so.to_str().unwrap(), "--execute"]);
        assert_eq!(code_arm, 0, "report: {rep_arm}");
        assert_eq!(rep_arm["overall"], "STATIC_PASS_DYNAMIC_SKIPPED");
        assert_eq!(rep_arm["static_audit"]["machine"], "aarch64");
        assert_eq!(rep_arm["static_audit"]["host_compatible"], false);
        assert_eq!(rep_arm["dynamic_checks"]["executed"], false);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
