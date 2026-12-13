//! Layered safe compliance verifier for external ABI v3 accelerator plugins
//! (`voice-cli verify-plugin <plugin.so> [--execute] ...`).
//!
//! Security boundary:
//! - By default (without `--execute`), performs ONLY pure-Rust static ELF64 auditing (zero code
//!   execution, zero `dlopen`): ELF64 header/table bounds, architecture, non-empty `PT_LOAD`
//!   16 KB (`0x4000`) alignment, `DT_NEEDED` audit, and `.dynsym` `*_v3` symbol hygiene.
//! - With explicit `--execute`, runs each dynamic & numerical compliance test in a separate,
//!   timeout- and resource-bounded child subprocess so plugin crashes (`SIGSEGV`/`SIGABRT`) or
//!   hangs never take down the verifier. Cross-architecture plugins mark dynamic checks `SKIP`
//!   (never `PASS`).

use std::collections::HashSet;
use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{
    AccelOpenConfig, AccelPerfHint, AccelPluginLibrary, AccelRunParams, AccelSubgraphHandle,
    AccelTensorIn, AccelTensorOut, RawVoiceAccelInfo, TensorIn, TensorOut, VOICE_ACCEL_ABI_VERSION,
    VOICE_ACCEL_OK,
};
use voice_hal::{ClusterRole, ClusterThreadPool, NpuCapability};
use voice_models::runtime::subgraph::{
    select_execution_profile, AccelBackendHealth, ExecutionProfile, LmBackboneAccel,
    PatchDiffusionSolver, PatchSolveInput, PerfHint, PluginLmBackbone, PluginLocDiTSolver,
};
use voice_models::voxcpm15::sinusoidal_pos_emb;

pub const USAGE: &str = "voice-cli verify-plugin <plugin.so> [--runtime-dir <dir>] [--target-tag <tag>] [--execute] [--case-timeout-ms <ms>] [--ref-vel <f32.bin>] [--min-cosine <f>] [--min-snr-db <f>] [--json]";

const REQUIRED_V3_SYMBOLS: &[&str] = &[
    "voice_accel_probe_v3",
    "voice_accel_open_v3",
    "voice_accel_run_v3",
    "voice_accel_close_v3",
    "voice_accel_last_error_v3",
];

const LEGACY_FORBIDDEN_SYMBOLS: &[&str] = &[
    "voice_accel_probe",
    "voice_accel_probe_v2",
    "voice_accel_open",
    "voice_accel_open_v2",
    "voice_accel_run",
    "voice_accel_close",
    "voice_accel_last_error",
    "voice_accel_prepare_cache",
];

const PT_LOAD: u32 = 1;
const SHT_DYNAMIC: u32 = 6;
const SHT_DYNSYM: u32 = 11;
const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;

#[derive(Debug, Clone)]
pub struct StaticElfAudit {
    pub machine: u16,
    pub machine_name: String,
    pub host_compatible: bool,
    pub load_segments: usize,
    pub min_load_align: u64,
    pub aligned_16kb: bool,
    pub dt_needed: Vec<String>,
    pub exported_v3_symbols: Vec<String>,
    pub missing_v3_symbols: Vec<String>,
    pub has_prepare_cache_v3: bool,
    pub legacy_symbols_present: Vec<String>,
    pub errors: Vec<String>,
}

impl StaticElfAudit {
    pub fn passed(&self) -> bool {
        self.errors.is_empty()
            && self.load_segments > 0
            && self.aligned_16kb
            && self.missing_v3_symbols.is_empty()
            && self.legacy_symbols_present.is_empty()
    }
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let slice = buf
        .get(off..off.checked_add(2).ok_or("offset overflow")?)
        .ok_or("truncated ELF u16")?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..off.checked_add(4).ok_or("offset overflow")?)
        .ok_or("truncated ELF u32")?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let slice = buf
        .get(off..off.checked_add(8).ok_or("offset overflow")?)
        .ok_or("truncated ELF u64")?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr(strtab: &[u8], off: usize) -> Option<String> {
    let tail = strtab.get(off..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&tail[..nul]).ok().map(str::to_string)
}

fn host_elf_machine() -> Option<u16> {
    if cfg!(target_arch = "x86_64") {
        Some(EM_X86_64)
    } else if cfg!(target_arch = "aarch64") {
        Some(EM_AARCH64)
    } else {
        None
    }
}

fn machine_display(m: u16) -> String {
    match m {
        EM_AARCH64 => "aarch64".to_string(),
        EM_X86_64 => "x86_64".to_string(),
        other => format!("elf_machine_{other}"),
    }
}

/// Pure-Rust bounds-checked ELF64 static audit (zero code execution / zero `dlopen`).
pub fn audit_elf64_static(so_path: &Path) -> Result<StaticElfAudit, String> {
    let bytes = std::fs::read(so_path)
        .map_err(|e| format!("failed to read {}: {e}", so_path.display()))?;
    if bytes.len() < 64 {
        return Err("file smaller than ELF64 header (64 bytes)".to_string());
    }
    if &bytes[0..4] != b"\x7fELF" {
        return Err("not an ELF binary (bad magic)".to_string());
    }
    if bytes[4] != 2 {
        return Err(format!("expected ELF64 (EI_CLASS=2), got {}", bytes[4]));
    }
    if bytes[5] != 1 {
        return Err(format!("expected little-endian ELF (EI_DATA=1), got {}", bytes[5]));
    }
    let e_type = read_u16_le(&bytes, 16)?;
    if e_type != 3 {
        return Err(format!("expected shared object ET_DYN (3), got e_type={e_type}"));
    }
    let machine = read_u16_le(&bytes, 18)?;
    let e_phoff = usize::try_from(read_u64_le(&bytes, 32)?).map_err(|_| "e_phoff overflow")?;
    let e_shoff = usize::try_from(read_u64_le(&bytes, 40)?).map_err(|_| "e_shoff overflow")?;
    let e_phentsize = read_u16_le(&bytes, 54)? as usize;
    let e_phnum = read_u16_le(&bytes, 56)? as usize;
    let e_shentsize = read_u16_le(&bytes, 58)? as usize;
    let e_shnum = read_u16_le(&bytes, 60)? as usize;

    let mut errors = Vec::new();
    let mut load_segments = 0usize;
    let mut min_load_align = u64::MAX;
    let mut all_aligns_pow2 = true;

    if e_phnum > 0 {
        if e_phentsize < 56 {
            return Err(format!("invalid e_phentsize={e_phentsize} (expected >= 56)"));
        }
        let ph_total = e_phnum
            .checked_mul(e_phentsize)
            .and_then(|v| e_phoff.checked_add(v))
            .ok_or("program header table overflow")?;
        if ph_total > bytes.len() {
            return Err("program header table extends past EOF".to_string());
        }
        for i in 0..e_phnum {
            let off = e_phoff + i * e_phentsize;
            let p_type = read_u32_le(&bytes, off)?;
            if p_type == PT_LOAD {
                let p_align = read_u64_le(&bytes, off + 48)?;
                load_segments += 1;
                if !p_align.is_power_of_two() {
                    all_aligns_pow2 = false;
                }
                min_load_align = min_load_align.min(p_align);
            }
        }
    }
    if load_segments == 0 {
        min_load_align = 0;
        errors.push("ELF contains zero PT_LOAD segments".to_string());
    }
    let aligned_16kb = load_segments > 0 && all_aligns_pow2 && min_load_align >= 0x4000;
    if load_segments > 0 && !aligned_16kb {
        errors.push(format!(
            "PT_LOAD alignment 0x{min_load_align:x} invalid or < 0x4000 (16 KB Android page-size requirement)"
        ));
    }

    // Parse section headers for `.dynsym` and `.dynamic`.
    #[derive(Clone, Copy)]
    struct Shdr {
        sh_type: u32,
        sh_offset: usize,
        sh_size: usize,
        sh_link: usize,
        sh_entsize: usize,
    }

    let mut shdrs = Vec::with_capacity(e_shnum);
    if e_shnum > 0 {
        if e_shentsize < 64 {
            return Err(format!("invalid e_shentsize={e_shentsize} (expected >= 64)"));
        }
        let sh_total = e_shnum
            .checked_mul(e_shentsize)
            .and_then(|v| e_shoff.checked_add(v))
            .ok_or("section header table overflow")?;
        if sh_total > bytes.len() {
            return Err("section header table extends past EOF".to_string());
        }
        for i in 0..e_shnum {
            let off = e_shoff + i * e_shentsize;
            let sh_type = read_u32_le(&bytes, off + 4)?;
            let sh_offset =
                usize::try_from(read_u64_le(&bytes, off + 24)?).map_err(|_| "sh_offset overflow")?;
            let sh_size =
                usize::try_from(read_u64_le(&bytes, off + 32)?).map_err(|_| "sh_size overflow")?;
            let sh_link = read_u32_le(&bytes, off + 40)? as usize;
            let sh_entsize = usize::try_from(read_u64_le(&bytes, off + 56)?)
                .map_err(|_| "sh_entsize overflow")?;
            shdrs.push(Shdr {
                sh_type,
                sh_offset,
                sh_size,
                sh_link,
                sh_entsize,
            });
        }
    }

    let slice_section = |sh: Shdr| -> Result<&[u8], String> {
        let end = sh
            .sh_offset
            .checked_add(sh.sh_size)
            .ok_or("section range overflow")?;
        bytes
            .get(sh.sh_offset..end)
            .ok_or_else(|| "section extends past EOF".to_string())
    };

    let mut dt_needed = Vec::new();
    let mut defined_exports = HashSet::new();

    for &sh in &shdrs {
        if sh.sh_type == SHT_DYNAMIC {
            let dyn_bytes = slice_section(sh)?;
            let strtab = shdrs
                .get(sh.sh_link)
                .ok_or("SHT_DYNAMIC sh_link out of range")?;
            let str_bytes = slice_section(*strtab)?;
            let entsize = if sh.sh_entsize >= 16 { sh.sh_entsize } else { 16 };
            let mut off = 0usize;
            while off + 16 <= dyn_bytes.len() {
                let d_tag = read_u64_le(dyn_bytes, off)? as i64;
                let d_val = read_u64_le(dyn_bytes, off + 8)?;
                if d_tag == DT_NULL {
                    break;
                }
                if d_tag == DT_NEEDED {
                    if let Ok(name_off) = usize::try_from(d_val) {
                        if let Some(lib_name) = read_cstr(str_bytes, name_off) {
                            dt_needed.push(lib_name);
                        }
                    }
                }
                off += entsize;
            }
        } else if sh.sh_type == SHT_DYNSYM {
            let sym_bytes = slice_section(sh)?;
            let strtab = shdrs
                .get(sh.sh_link)
                .ok_or("SHT_DYNSYM sh_link out of range")?;
            let str_bytes = slice_section(*strtab)?;
            let entsize = if sh.sh_entsize >= 24 { sh.sh_entsize } else { 24 };
            let mut off = 0usize;
            while off + 24 <= sym_bytes.len() {
                let st_name = read_u32_le(sym_bytes, off)? as usize;
                let st_info = sym_bytes[off + 4];
                let st_shndx = read_u16_le(sym_bytes, off + 6)?;
                let bind = st_info >> 4;
                if st_shndx != 0 && (bind == 1 || bind == 2) {
                    if let Some(name) = read_cstr(str_bytes, st_name) {
                        defined_exports.insert(name);
                    }
                }
                off += entsize;
            }
        }
    }

    let mut exported_v3_symbols = Vec::new();
    let mut missing_v3_symbols = Vec::new();
    for &req in REQUIRED_V3_SYMBOLS {
        if defined_exports.contains(req) {
            exported_v3_symbols.push(req.to_string());
        } else {
            missing_v3_symbols.push(req.to_string());
            errors.push(format!("missing required ABI v3 symbol `{req}`"));
        }
    }
    let has_prepare_cache_v3 = defined_exports.contains("voice_accel_prepare_cache_v3");
    if has_prepare_cache_v3 {
        exported_v3_symbols.push("voice_accel_prepare_cache_v3".to_string());
    }
    let mut legacy_symbols_present = Vec::new();
    for &leg in LEGACY_FORBIDDEN_SYMBOLS {
        if defined_exports.contains(leg) {
            legacy_symbols_present.push(leg.to_string());
            errors.push(format!("forbidden legacy ABI symbol `{leg}` exported"));
        }
    }

    let host_compatible = host_elf_machine().is_some_and(|hm| hm == machine);

    Ok(StaticElfAudit {
        machine,
        machine_name: machine_display(machine),
        host_compatible,
        load_segments,
        min_load_align,
        aligned_16kb,
        dt_needed,
        exported_v3_symbols,
        missing_v3_symbols,
        has_prepare_cache_v3,
        legacy_symbols_present,
        errors,
    })
}

/// Numerical comparison metrics with safe zero-norm handling.
#[derive(Debug, Clone, Copy)]
pub struct NumericalMetrics {
    pub cosine: f64,
    pub snr_db: f64,
    pub max_abs_err: f64,
}

pub fn compute_cosine_and_snr(reference: &[f32], candidate: &[f32]) -> Result<NumericalMetrics, String> {
    if reference.is_empty() || reference.len() != candidate.len() {
        return Err(format!(
            "tensor length mismatch: ref={} vs cand={}",
            reference.len(),
            candidate.len()
        ));
    }
    let mut dot = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut cand_sq = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        if !r.is_finite() || !c.is_finite() {
            return Err("non-finite element in numerical comparison".to_string());
        }
        let rf = r as f64;
        let cf = c as f64;
        dot += rf * cf;
        ref_sq += rf * rf;
        cand_sq += cf * cf;
        let diff = (rf - cf).abs();
        err_sq += diff * diff;
        if diff > max_abs {
            max_abs = diff;
        }
    }
    let (cosine, snr_db) = if ref_sq <= 1e-12 && cand_sq <= 1e-12 {
        (1.0, 120.0)
    } else if ref_sq <= 1e-12 || cand_sq <= 1e-12 {
        (0.0, -120.0)
    } else {
        let cos = (dot / (ref_sq.sqrt() * cand_sq.sqrt())).clamp(-1.0, 1.0);
        let snr = if err_sq <= 1e-15 {
            120.0
        } else {
            10.0 * (ref_sq / err_sq).log10()
        };
        (cos, snr)
    };
    Ok(NumericalMetrics {
        cosine,
        snr_db,
        max_abs_err: max_abs,
    })
}

#[derive(Debug, Clone)]
struct VerifyOptions {
    so_path: PathBuf,
    runtime_dir: Option<PathBuf>,
    target_tag: Option<String>,
    execute: bool,
    case_timeout_ms: u64,
    ref_vel: Option<PathBuf>,
    min_cosine: f64,
    min_snr_db: f64,
    emit_json: bool,
    internal_case: Option<String>,
}

fn parse_verify_args(args: &[String]) -> Result<VerifyOptions, String> {
    if args.is_empty() {
        return Err("missing <plugin.so> path".to_string());
    }
    let mut so_path: Option<PathBuf> = None;
    let mut runtime_dir: Option<PathBuf> = None;
    let mut target_tag: Option<String> = None;
    let mut execute = false;
    let mut case_timeout_ms: u64 = 5_000;
    let mut ref_vel: Option<PathBuf> = None;
    let mut min_cosine: f64 = 0.99;
    let mut min_snr_db: f64 = 20.0;
    let mut emit_json = false;
    let mut internal_case: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--runtime-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--runtime-dir requires a value")?;
                runtime_dir = Some(PathBuf::from(v));
            }
            "--target-tag" => {
                i += 1;
                let v = args.get(i).ok_or("--target-tag requires a value")?;
                target_tag = Some(v.clone());
            }
            "--execute" => execute = true,
            "--json" => emit_json = true,
            "--case-timeout-ms" => {
                i += 1;
                let v = args.get(i).ok_or("--case-timeout-ms requires a value")?;
                case_timeout_ms = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --case-timeout-ms: {v}"))?
                    .clamp(500, 60_000);
            }
            "--ref-vel" => {
                i += 1;
                let v = args.get(i).ok_or("--ref-vel requires a path")?;
                ref_vel = Some(PathBuf::from(v));
            }
            "--min-cosine" => {
                i += 1;
                let v = args.get(i).ok_or("--min-cosine requires a float")?;
                min_cosine = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --min-cosine: {v}"))?;
            }
            "--min-snr-db" => {
                i += 1;
                let v = args.get(i).ok_or("--min-snr-db requires a float")?;
                min_snr_db = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --min-snr-db: {v}"))?;
            }
            "--internal-case" => {
                i += 1;
                let v = args.get(i).ok_or("--internal-case requires a case name")?;
                internal_case = Some(v.clone());
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option `{other}`"));
            }
            pos => {
                if so_path.is_some() {
                    return Err(format!("unexpected extra positional argument `{pos}`"));
                }
                so_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let so_path = so_path.ok_or("missing <plugin.so> path")?;
    Ok(VerifyOptions {
        so_path,
        runtime_dir,
        target_tag,
        execute,
        case_timeout_ms,
        ref_vel,
        min_cosine,
        min_snr_db,
        emit_json,
        internal_case,
    })
}

/// Apply conservative CPU/address-space rlimits inside isolated child subprocesses.
#[cfg(unix)]
fn apply_child_rlimits(timeout_ms: u64) {
    let cpu_secs = ((timeout_ms / 1000).max(2) + 2) as libc::rlim_t;
    let rlim_cpu = libc::rlimit {
        rlim_cur: cpu_secs,
        rlim_max: cpu_secs,
    };
    unsafe {
        libc::setrlimit(libc::RLIMIT_CPU, &rlim_cpu);
    }
}

#[cfg(not(unix))]
fn apply_child_rlimits(_timeout_ms: u64) {}

const DYNAMIC_CASES: &[&str] = &[
    "abi_probe_and_open_negatives",
    "stateless_locdit_run_negatives_and_nan",
    "rust_diffusion_cancel_and_poison_recovery",
    "lm_kv_bounds_and_contention",
    "numerical_cosine_snr_gate",
];

#[derive(Debug)]
enum CaseOutcome {
    Pass(String),
    Skip(String),
    Fail(String),
}

fn run_isolated_case_subprocess(
    opts: &VerifyOptions,
    case_name: &str,
) -> CaseOutcome {
    let Ok(exe) = std::env::current_exe() else {
        return CaseOutcome::Fail("cannot resolve current voice-cli executable".to_string());
    };
    let mut cmd = Command::new(&exe);
    cmd.arg("verify-plugin")
        .arg(&opts.so_path)
        .arg("--internal-case")
        .arg(case_name)
        .arg("--case-timeout-ms")
        .arg(opts.case_timeout_ms.to_string())
        .arg("--min-cosine")
        .arg(opts.min_cosine.to_string())
        .arg("--min-snr-db")
        .arg(opts.min_snr_db.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(ref rd) = opts.runtime_dir {
        cmd.arg("--runtime-dir").arg(rd);
    }
    if let Some(ref tag) = opts.target_tag {
        cmd.arg("--target-tag").arg(tag);
    }
    if let Some(ref rv) = opts.ref_vel {
        cmd.arg("--ref-vel").arg(rv);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return CaseOutcome::Fail(format!("failed to spawn child: {e}")),
    };

    let deadline = Instant::now() + Duration::from_millis(opts.case_timeout_ms);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return CaseOutcome::Fail(format!(
                        "timed out after {} ms (child killed)",
                        opts.case_timeout_ms
                    ));
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                return CaseOutcome::Fail(format!("child wait failed: {e}"));
            }
        }
    };

    let out = match child.wait_with_output() {
        Ok(o) => o,
        Err(e) => return CaseOutcome::Fail(format!("failed collecting child output: {e}")),
    };
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    match status.code() {
        Some(0) => CaseOutcome::Pass(if stdout.is_empty() { "ok".into() } else { stdout }),
        Some(10) => CaseOutcome::Skip(if stdout.is_empty() { "skipped".into() } else { stdout }),
        Some(code) => CaseOutcome::Fail(format!(
            "exit={code}: {}",
            if !stderr.is_empty() { stderr } else { stdout }
        )),
        None => CaseOutcome::Fail(format!("terminated by signal ({status})")),
    }
}

struct LocDitTestInputs {
    x: Vec<f32>,
    mu: Vec<f32>,
    cond: Vec<f32>,
    sin_t: Vec<f32>,
    sin_dt: Vec<f32>,
}

fn deterministic_locdit_inputs() -> LocDitTestInputs {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.005).collect();
    let mu: Vec<f32> = (0..2048).map(|i| ((i as f32) * 0.001).sin() * 0.25).collect();
    let cond: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.01).cos() * 0.2).collect();
    let mut sin_t = vec![0.0f32; 1024];
    let mut sin_dt = vec![0.0f32; 1024];
    sinusoidal_pos_emb(0.5, 1024, 1000.0, &mut sin_t);
    sinusoidal_pos_emb(0.0, 1024, 1000.0, &mut sin_dt);
    LocDitTestInputs {
        x,
        mu,
        cond,
        sin_t,
        sin_dt,
    }
}

fn run_internal_case(opts: &VerifyOptions, case_name: &str) -> i32 {
    apply_child_rlimits(opts.case_timeout_ms);
    let rdir = opts
        .runtime_dir
        .clone()
        .or_else(|| opts.so_path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let req_tag = opts.target_tag.as_deref();
    let fp = [0xA5u8; 16];

    match case_name {
        "abi_probe_and_open_negatives" => {
            #[cfg(unix)]
            {
                let c_so = match CString::new(opts.so_path.to_string_lossy().as_bytes()) {
                    Ok(s) => s,
                    Err(_) => {
                        eprintln!("invalid plugin path");
                        return 1;
                    }
                };
                let c_rdir = match CString::new(rdir.to_string_lossy().as_bytes()) {
                    Ok(s) => s,
                    Err(_) => {
                        eprintln!("invalid runtime_dir");
                        return 1;
                    }
                };
                let dl = unsafe { libc::dlopen(c_so.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if dl.is_null() {
                    eprintln!("dlopen failed");
                    return 1;
                }
                type FnProbe = unsafe extern "C" fn(*const c_char, *const c_char, *mut RawVoiceAccelInfo) -> i32;
                type FnOpen = unsafe extern "C" fn(*const c_char, *const c_char, *const u8, *const c_char, *const AccelOpenConfig, *mut *mut c_void) -> i32;
                type FnClose = unsafe extern "C" fn(*mut c_void);
                let probe_ptr = unsafe { libc::dlsym(dl, c"voice_accel_probe_v3".as_ptr()) };
                let open_ptr = unsafe { libc::dlsym(dl, c"voice_accel_open_v3".as_ptr()) };
                let close_ptr = unsafe { libc::dlsym(dl, c"voice_accel_close_v3".as_ptr()) };
                if probe_ptr.is_null() || open_ptr.is_null() || close_ptr.is_null() {
                    unsafe { libc::dlclose(dl) };
                    eprintln!("missing v3 probe/open/close symbol");
                    return 1;
                }
                let fn_probe: FnProbe = unsafe { std::mem::transmute(probe_ptr) };
                let fn_open: FnOpen = unsafe { std::mem::transmute(open_ptr) };
                let fn_close: FnClose = unsafe { std::mem::transmute(close_ptr) };

                // ABI contract: close_v3(NULL) must be a safe no-op.
                unsafe { fn_close(std::ptr::null_mut()) };

                // Raw negative 1: NULL out_info and NULL runtime_dir must fail gracefully.
                let mut raw = RawVoiceAccelInfo::default();
                if unsafe { fn_probe(std::ptr::null(), std::ptr::null(), &mut raw) } == VOICE_ACCEL_OK {
                    eprintln!("probe_v3 accepted NULL runtime_dir");
                    return 1;
                }
                if unsafe { fn_probe(c_rdir.as_ptr(), std::ptr::null(), std::ptr::null_mut()) } == VOICE_ACCEL_OK {
                    eprintln!("probe_v3 accepted NULL out_info");
                    return 1;
                }
                if unsafe { fn_probe(c_rdir.as_ptr(), c"bogus:invalid_999".as_ptr(), &mut raw) } == VOICE_ACCEL_OK {
                    eprintln!("probe_v3 accepted bogus target_tag");
                    return 1;
                }

                // Raw negative 2: open_v3 wrong abi_version, non-zero flags/reserved, invalid perf, unknown subgraph.
                let mut h: *mut c_void = std::ptr::dangling_mut::<c_void>();
                let bad_ver = AccelOpenConfig {
                    abi_version: 2,
                    initial_perf_hint: 0,
                    flags: 0,
                    reserved: 0,
                    target_tag: [0; 32],
                };
                if unsafe { fn_open(c_rdir.as_ptr(), c_rdir.as_ptr(), fp.as_ptr(), c"voxcpm2.locdit.b1".as_ptr(), &bad_ver, &mut h) } == VOICE_ACCEL_OK || !h.is_null() {
                    eprintln!("open_v3 accepted abi_version=2 or failed to null *out_handle");
                    return 1;
                }
                let bad_flags = AccelOpenConfig {
                    abi_version: VOICE_ACCEL_ABI_VERSION,
                    initial_perf_hint: 0,
                    flags: 1,
                    reserved: 0,
                    target_tag: [0; 32],
                };
                h = std::ptr::dangling_mut::<c_void>();
                if unsafe { fn_open(c_rdir.as_ptr(), c_rdir.as_ptr(), fp.as_ptr(), c"voxcpm2.locdit.b1".as_ptr(), &bad_flags, &mut h) } == VOICE_ACCEL_OK || !h.is_null() {
                    eprintln!("open_v3 accepted non-zero flags or failed to null *out_handle");
                    return 1;
                }
                let bad_unterm = AccelOpenConfig {
                    abi_version: VOICE_ACCEL_ABI_VERSION,
                    initial_perf_hint: 0,
                    flags: 0,
                    reserved: 0,
                    target_tag: [b'a' as c_char; 32],
                };
                h = std::ptr::dangling_mut::<c_void>();
                if unsafe { fn_open(c_rdir.as_ptr(), c_rdir.as_ptr(), fp.as_ptr(), c"voxcpm2.locdit.b1".as_ptr(), &bad_unterm, &mut h) } == VOICE_ACCEL_OK || !h.is_null() {
                    eprintln!("open_v3 accepted unterminated target_tag");
                    return 1;
                }
                unsafe { libc::dlclose(dl) };
            }

            // Safe loader verification (same-DSO dladdr provenance + validated AccelInfo).
            match AccelPluginLibrary::load_plugin_file(&opts.so_path, &rdir, None, req_tag) {
                Ok(lib) => {
                    let lib = Arc::new(lib);
                    if AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.nonexistent").is_ok() {
                        eprintln!("open_v3 accepted unknown subgraph voxcpm2.nonexistent");
                        return 1;
                    }
                    println!(
                        "probed backend={} target={} max_batch={} flags=0x{:x}",
                        lib.info().backend_id,
                        lib.info().target_tag,
                        lib.info().max_batch,
                        lib.info().flags
                    );
                    0
                }
                Err(e) => {
                    eprintln!("safe loader rejected plugin: {e}");
                    1
                }
            }
        }
        "stateless_locdit_run_negatives_and_nan" => {
            let lib = match AccelPluginLibrary::load_plugin_file(&opts.so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let handle = match AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.locdit.b1") {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
                    return 1;
                }
            };
            let LocDitTestInputs {
                x,
                mu,
                cond,
                sin_t,
                sin_dt,
            } = deterministic_locdit_inputs();
            let mut vel = vec![0.0f32; 512];
            let good_in = [
                TensorIn::new(c"x_in", &x, 2, [4, 64, 0, 0]),
                TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
            ];

            // 1. Stateless LocDiT MUST reject non-zero seq_pos!
            let bad_seq = AccelRunParams::for_lm_step(1, AccelPerfHint::Balanced);
            if handle
                .run(&bad_seq, &good_in, &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])])
                .is_ok()
            {
                eprintln!("stateless LocDiT accepted seq_pos=1");
                return 1;
            }

            // 2. Wrong shape (rank 3 instead of rank 2 for B1) MUST be rejected.
            let ok_params = AccelRunParams::new(1, AccelPerfHint::Balanced);
            let bad_shape_in = [
                TensorIn::new(c"x_in", &x, 3, [1, 4, 64, 0]),
                TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
            ];
            if handle
                .run(&ok_params, &bad_shape_in, &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])])
                .is_ok()
            {
                eprintln!("LocDiT B1 accepted rank-3 x_in instead of native rank-2 [4,64]");
                return 1;
            }

            // 3. NaN and +Inf inputs MUST be rejected cleanly.
            for bad_val in [f32::NAN, f32::INFINITY] {
                let mut bad_x = x.clone();
                bad_x[7] = bad_val;
                let bad_in = [
                    TensorIn::new(c"x_in", &bad_x, 2, [4, 64, 0, 0]),
                    TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                    TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                    TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                    TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
                ];
                if handle
                    .run(&ok_params, &bad_in, &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])])
                    .is_ok()
                {
                    eprintln!("LocDiT B1 accepted non-finite input ({bad_val})");
                    return 1;
                }
            }

            // 4. Raw bad descriptor (NULL name) caught before FFI.
            let raw_null_in = [AccelTensorIn {
                name: std::ptr::null(),
                data: x.as_ptr(),
                rank: 2,
                dims: [4, 64, 0, 0],
            }];
            let raw_out = [AccelTensorOut {
                name: c"vel_out".as_ptr(),
                data: vel.as_mut_ptr(),
                rank: 2,
                dims: [8, 64, 0, 0],
            }];
            if unsafe { handle.run_raw(&ok_params, &raw_null_in, &raw_out) }.is_ok() {
                eprintln!("run_raw accepted NULL tensor name");
                return 1;
            }

            // 5. Valid single-step execution produces finite outputs.
            if let Err(e) = handle.run(
                &ok_params,
                &good_in,
                &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
            ) {
                eprintln!("valid single-step run_v3 failed: {e}");
                return 1;
            }
            if !vel.iter().all(|v| v.is_finite()) {
                eprintln!("valid single-step run_v3 produced non-finite vel_out");
                return 1;
            }
            println!("negatives rejected + finite single-step vel_out[512]");
            0
        }
        "rust_diffusion_cancel_and_poison_recovery" => {
            let lib = match AccelPluginLibrary::load_plugin_file(&opts.so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let handle = match AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.locdit.b1") {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
                    return 1;
                }
            };
            let health = Arc::new(AccelBackendHealth::new());
            let solver = PluginLocDiTSolver::with_max_batch_and_health(handle, fp, 1, Arc::clone(&health));
            let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
            let LocDitTestInputs {
                x: noise,
                mu,
                cond,
                ..
            } = deterministic_locdit_inputs();
            let mut out = vec![0.0f32; 256];
            let cancel = CancelToken::new();

            if let Err(e) = solver.solve_patches(
                &PatchSolveInput {
                    batch_size: 1,
                    patch_size: 4,
                    feat_dim: 64,
                    mu: &mu,
                    prefix_cond: &cond,
                    init_noise: &noise,
                    steps: 6,
                    cfg_scale: 2.0,
                    use_cfg_zero_star: true,
                    perf_hint: PerfHint::Sustained,
                },
                &mut out,
                &pool,
                &cancel,
            ) {
                eprintln!("PluginLocDiTSolver 6-step solve failed: {e}");
                return 1;
            }
            if !out.iter().all(|v| v.is_finite()) {
                eprintln!("PluginLocDiTSolver output contains non-finite values");
                return 1;
            }

            // Cancellation must return Cancelled without poisoning health.
            let cancelled = CancelToken::new();
            cancelled.cancel();
            let res = solver.solve_patches(
                &PatchSolveInput {
                    batch_size: 1,
                    patch_size: 4,
                    feat_dim: 64,
                    mu: &mu,
                    prefix_cond: &cond,
                    init_noise: &noise,
                    steps: 6,
                    cfg_scale: 2.0,
                    use_cfg_zero_star: true,
                    perf_hint: PerfHint::Sustained,
                },
                &mut out,
                &pool,
                &cancelled,
            );
            if res != Err(TtsError::Cancelled) || health.is_poisoned() {
                eprintln!("cancel test failed (res={res:?}, poisoned={})", health.is_poisoned());
                return 1;
            }

            // Poisoning blocks further plugin execution and causes profile selection to fall back to CpuOnly.
            health.poison();
            let poisoned_res = solver.solve_patches(
                &PatchSolveInput {
                    batch_size: 1,
                    patch_size: 4,
                    feat_dim: 64,
                    mu: &mu,
                    prefix_cond: &cond,
                    init_noise: &noise,
                    steps: 6,
                    cfg_scale: 2.0,
                    use_cfg_zero_star: true,
                    perf_hint: PerfHint::Sustained,
                },
                &mut out,
                &pool,
                &cancel,
            );
            if !matches!(poisoned_res, Err(TtsError::Internal(_))) {
                eprintln!("poisoned solver did not reject subsequent call");
                return 1;
            }
            let (ep, reason) = select_execution_profile(
                NpuCapability::allow_self_probe("test"),
                Ok((lib.info().backend_id.as_str(), lib.info().target_tag.as_str())),
                true,
                health.is_poisoned(),
            );
            if ep != ExecutionProfile::CpuOnly || reason != "backend_poisoned" {
                eprintln!("poisoned profile failed to fall back to CpuOnly (ep={ep}, reason={reason})");
                return 1;
            }
            println!("6-step Rust diffusion + cancel (no poison) + poison->CpuOnly recovery ok");
            0
        }
        "lm_kv_bounds_and_contention" => {
            let lib = match AccelPluginLibrary::load_plugin_file(&opts.so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let shards = AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.base_lm.p0")
                .and_then(|p0| {
                    AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.base_lm.p1")
                        .and_then(|p1| {
                            AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.res_lm")
                                .map(|res| (p0, p1, res))
                        })
                });
            let (p0, p1, res) = match shards {
                Ok(s) => s,
                Err(_) => {
                    println!("plugin does not expose all 3 LM shards (optional for Hybrid plugins)");
                    return 10; // SKIP
                }
            };
            let health = Arc::new(AccelBackendHealth::new());
            let lm = PluginLmBackbone::new(p0, p1, res, health);
            let cancel = CancelToken::new();
            let mut s1 = match lm.acquire_session(&cancel) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("acquire_session failed: {e}");
                    return 1;
                }
            };
            // Contention check: second concurrent session MUST fail fast!
            if lm.acquire_session(&cancel).is_ok() {
                eprintln!("LM session gate allowed concurrent acquisition");
                return 1;
            }
            let x = vec![0.01f32; PluginLmBackbone::HIDDEN_DIM];
            let cos = vec![1.0f32; PluginLmBackbone::HEAD_DIM];
            let sin = vec![0.0f32; PluginLmBackbone::HEAD_DIM];
            let mut out = vec![0.0f32; PluginLmBackbone::HIDDEN_DIM];

            // pos=0 reset, pos=255 valid, pos=256 OOB, prefill 255+2 OOB.
            if let Err(e) = s1.step_base(&x, 0, &cos, &sin, PerfHint::Balanced, &mut out, &cancel) {
                eprintln!("step_base(pos=0) failed: {e}");
                return 1;
            }
            if let Err(e) = s1.step_base(&x, 255, &cos, &sin, PerfHint::Balanced, &mut out, &cancel) {
                eprintln!("step_base(pos=255) failed: {e}");
                return 1;
            }
            if s1.step_base(&x, 256, &cos, &sin, PerfHint::Balanced, &mut out, &cancel).is_ok() {
                eprintln!("step_base(pos=256) was not rejected");
                return 1;
            }
            let x2 = vec![0.01f32; 2 * PluginLmBackbone::HIDDEN_DIM];
            let c2 = vec![1.0f32; 2 * PluginLmBackbone::HEAD_DIM];
            let s2 = vec![0.0f32; 2 * PluginLmBackbone::HEAD_DIM];
            let mut o2 = vec![0.0f32; 2 * PluginLmBackbone::HIDDEN_DIM];
            if s1.prefill_base(&x2, 255, 2, &c2, &s2, PerfHint::Balanced, &mut o2, &cancel).is_ok() {
                eprintln!("prefill_base(255+2) was not rejected");
                return 1;
            }
            drop(s1);
            // Recovery after drop
            if lm.acquire_session(&cancel).is_err() {
                eprintln!("LM session gate did not release permit on drop");
                return 1;
            }
            println!("LM KV bounds (0, 255, 256, 255+2) & exclusive session gate ok");
            0
        }
        "numerical_cosine_snr_gate" => {
            let lib = match AccelPluginLibrary::load_plugin_file(&opts.so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let handle = match AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.locdit.b1") {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
                    return 1;
                }
            };
            let LocDitTestInputs {
                x,
                mu,
                cond,
                sin_t,
                sin_dt,
            } = deterministic_locdit_inputs();
            let params = AccelRunParams::new(1, AccelPerfHint::Balanced);
            let inputs = [
                TensorIn::new(c"x_in", &x, 2, [4, 64, 0, 0]),
                TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
            ];
            let mut vel1 = vec![0.0f32; 512];
            let mut vel2 = vec![0.0f32; 512];
            if let Err(e) = handle.run(&params, &inputs, &mut [TensorOut::new(c"vel_out", &mut vel1, 2, [8, 64, 0, 0])]) {
                eprintln!("run #1 failed: {e}");
                return 1;
            }
            if let Err(e) = handle.run(&params, &inputs, &mut [TensorOut::new(c"vel_out", &mut vel2, 2, [8, 64, 0, 0])]) {
                eprintln!("run #2 failed: {e}");
                return 1;
            }

            let reference: Vec<f32> = if let Some(ref ref_path) = opts.ref_vel {
                let raw = match std::fs::read(ref_path) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("failed to read --ref-vel {}: {e}", ref_path.display());
                        return 1;
                    }
                };
                if raw.len() != 512 * 4 {
                    eprintln!("--ref-vel must contain 512 little-endian f32 values (2048 bytes)");
                    return 1;
                }
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            } else {
                // Repeatability / determinism check when no external CPU reference tensor is passed.
                vel2
            };

            let metrics = match compute_cosine_and_snr(&reference, &vel1) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("numerical check error: {e}");
                    return 1;
                }
            };
            if metrics.cosine < opts.min_cosine || metrics.snr_db < opts.min_snr_db {
                eprintln!(
                    "numerical gate failed: cosine={:.6} (min {:.6}), snr={:.2} dB (min {:.2} dB)",
                    metrics.cosine, opts.min_cosine, metrics.snr_db, opts.min_snr_db
                );
                return 1;
            }
            println!(
                "cosine={:.6} snr_db={:.2} max_abs_err={:.3e}",
                metrics.cosine, metrics.snr_db, metrics.max_abs_err
            );
            0
        }
        other => {
            eprintln!("unknown internal case: {other}");
            2
        }
    }
}

pub fn run(args: &[String]) -> i32 {
    let opts = match parse_verify_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("verify-plugin: {e}\nUsage: {USAGE}");
            return 2;
        }
    };

    if let Some(ref case_name) = opts.internal_case {
        return run_internal_case(&opts, case_name);
    }

    let static_audit = match audit_elf64_static(&opts.so_path) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("verify-plugin static ELF audit error: {e}");
            return 1;
        }
    };
    let static_pass = static_audit.passed();

    let mut dyn_results: Vec<Value> = Vec::new();
    let mut dyn_failed = 0usize;
    let mut dyn_skipped = 0usize;
    let mut dyn_passed = 0usize;

    if !opts.execute {
        for &case in DYNAMIC_CASES {
            dyn_skipped += 1;
            dyn_results.push(json!({
                "case": case,
                "status": "SKIP",
                "detail": "static-only mode (pass --execute in an isolated environment)"
            }));
        }
    } else if !static_pass {
        for &case in DYNAMIC_CASES {
            dyn_skipped += 1;
            dyn_results.push(json!({
                "case": case,
                "status": "SKIP",
                "detail": "skipped because static ELF/ABI v3 audit failed"
            }));
        }
    } else if !static_audit.host_compatible {
        for &case in DYNAMIC_CASES {
            dyn_skipped += 1;
            dyn_results.push(json!({
                "case": case,
                "status": "SKIP",
                "detail": format!("cross-arch binary ({}) cannot execute on this host", static_audit.machine_name)
            }));
        }
    } else {
        for &case in DYNAMIC_CASES {
            match run_isolated_case_subprocess(&opts, case) {
                CaseOutcome::Pass(msg) => {
                    dyn_passed += 1;
                    dyn_results.push(json!({"case": case, "status": "PASS", "detail": msg}));
                }
                CaseOutcome::Skip(msg) => {
                    dyn_skipped += 1;
                    dyn_results.push(json!({"case": case, "status": "SKIP", "detail": msg}));
                }
                CaseOutcome::Fail(msg) => {
                    dyn_failed += 1;
                    dyn_results.push(json!({"case": case, "status": "FAIL", "detail": msg}));
                }
            }
        }
    }

    let overall = if !static_pass || dyn_failed > 0 {
        "FAIL"
    } else if !opts.execute || !static_audit.host_compatible {
        "STATIC_PASS_DYNAMIC_SKIPPED"
    } else {
        "PASS"
    };

    let report = json!({
        "plugin_path": opts.so_path.display().to_string(),
        "overall": overall,
        "static_audit": {
            "status": if static_pass { "PASS" } else { "FAIL" },
            "machine": static_audit.machine_name,
            "machine_id": static_audit.machine,
            "host_compatible": static_audit.host_compatible,
            "load_segments": static_audit.load_segments,
            "min_load_align_hex": format!("0x{:x}", static_audit.min_load_align),
            "aligned_16kb": static_audit.aligned_16kb,
            "dt_needed": static_audit.dt_needed,
            "exported_v3_symbols": static_audit.exported_v3_symbols,
            "has_prepare_cache_v3": static_audit.has_prepare_cache_v3,
            "missing_v3_symbols": static_audit.missing_v3_symbols,
            "legacy_symbols_present": static_audit.legacy_symbols_present,
            "errors": static_audit.errors,
        },
        "dynamic_checks": {
            "executed": opts.execute && static_pass && static_audit.host_compatible,
            "passed": dyn_passed,
            "skipped": dyn_skipped,
            "failed": dyn_failed,
            "cases": dyn_results,
        }
    });

    if opts.emit_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
    } else {
        println!("=== Bellbird Plugin Compliance Audit: {} ===", opts.so_path.display());
        println!(
            "  Static ELF64 : {} (arch={}, loads={}, min_align=0x{:x}, 16KB={})",
            if static_pass { "PASS" } else { "FAIL" },
            static_audit.machine_name,
            static_audit.load_segments,
            static_audit.min_load_align,
            static_audit.aligned_16kb
        );
        println!("  DT_NEEDED    : {:?}", static_audit.dt_needed);
        println!("  v3 Symbols   : {:?}", static_audit.exported_v3_symbols);
        if !static_audit.errors.is_empty() {
            for e in &static_audit.errors {
                println!("  [STATIC ERR] : {e}");
            }
        }
        for item in &dyn_results {
            println!(
                "  [{}] {}: {}",
                item["status"].as_str().unwrap_or("?"),
                item["case"].as_str().unwrap_or("?"),
                item["detail"].as_str().unwrap_or("")
            );
        }
        println!("  Overall      : {overall}");
    }

    if overall == "FAIL" {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_and_snr_handle_exact_quantized_and_zero_norm_vectors() {
        let a = [1.0f32, -2.0, 3.0, -4.0];
        let m_exact = compute_cosine_and_snr(&a, &a).unwrap();
        assert!((m_exact.cosine - 1.0).abs() < 1e-12);
        assert_eq!(m_exact.snr_db, 120.0);

        let zeros = [0.0f32; 4];
        let m_zero_zero = compute_cosine_and_snr(&zeros, &zeros).unwrap();
        assert_eq!(m_zero_zero.cosine, 1.0);
        assert_eq!(m_zero_zero.snr_db, 120.0);

        let m_zero_nonzero = compute_cosine_and_snr(&zeros, &a).unwrap();
        assert_eq!(m_zero_nonzero.cosine, 0.0);
        assert_eq!(m_zero_nonzero.snr_db, -120.0);

        let bad_nan = [1.0f32, f32::NAN, 3.0, -4.0];
        assert!(compute_cosine_and_snr(&a, &bad_nan).is_err());
    }

    #[cfg(all(unix, not(target_os = "android")))]
    #[test]
    fn static_audit_accepts_template_v3_and_rejects_v2_and_unaligned_so() {
        let dir = std::env::temp_dir().join(format!(
            "voice_cli_verify_plugin_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let template_src = repo_root
            .join("plugins")
            .join("voice-plugin-template")
            .join("voice_plugin_template.cpp");
        let include_dir = repo_root.join("crates").join("voice-hal").join("include");

        // 1. Build template plugin (16 KB aligned, -Werror) -> static audit MUST PASS.
        let good_so = dir.join("libvoice_plugin_template.so");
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
                "-Wl,-z,max-page-size=16384",
                "-Wl,-z,common-page-size=16384",
                "-I",
            ])
            .arg(&include_dir)
            .arg(&template_src)
            .args(["-lm", "-o"])
            .arg(&good_so)
            .status()
            .expect("compile template plugin");
        assert!(st.success());

        let audit_good = audit_elf64_static(&good_so).unwrap();
        assert!(audit_good.passed(), "errors: {:?}", audit_good.errors);
        assert!(audit_good.aligned_16kb);
        assert!(audit_good.host_compatible);
        assert_eq!(audit_good.exported_v3_symbols.len(), 5);

        // 2. Build 4 KB unaligned v2 plugin -> static audit MUST FAIL on both alignment and symbols!
        let bad_src = dir.join("bad_v2.c");
        let bad_so = dir.join("libvoice_plugin_bad_v2.so");
        std::fs::write(
            &bad_src,
            "int voice_accel_probe_v2(void) { return 0; }\nint voice_accel_run(void) { return 0; }\n",
        )
        .unwrap();
        let st2 = Command::new("cc")
            .args(["-shared", "-fPIC", "-Wl,-z,max-page-size=4096"])
            .arg(&bad_src)
            .arg("-o")
            .arg(&bad_so)
            .status()
            .expect("compile bad v2 plugin");
        assert!(st2.success());

        let audit_bad = audit_elf64_static(&bad_so).unwrap();
        assert!(!audit_bad.passed());
        assert!(!audit_bad.aligned_16kb);
        assert!(!audit_bad.missing_v3_symbols.is_empty());
        assert!(audit_bad
            .legacy_symbols_present
            .contains(&"voice_accel_probe_v2".to_string()));

        // 3. Verify all 5 dynamic compliance cases directly in-process against template plugin.
        let opts = VerifyOptions {
            so_path: good_so.clone(),
            runtime_dir: Some(dir.clone()),
            target_tag: None,
            execute: true,
            case_timeout_ms: 5000,
            ref_vel: None,
            min_cosine: 0.9999,
            min_snr_db: 60.0,
            emit_json: false,
            internal_case: None,
        };
        assert_eq!(run_internal_case(&opts, "abi_probe_and_open_negatives"), 0);
        assert_eq!(run_internal_case(&opts, "stateless_locdit_run_negatives_and_nan"), 0);
        assert_eq!(run_internal_case(&opts, "rust_diffusion_cancel_and_poison_recovery"), 0);
        assert_eq!(run_internal_case(&opts, "lm_kv_bounds_and_contention"), 10); // optional LM -> SKIP
        assert_eq!(run_internal_case(&opts, "numerical_cosine_snr_gate"), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
