//! Safe Rust FFI bindings and lazy `dlopen` loader for `voice_accel_plugin.h` (`v2`).
//!
//! Core `libvoice_engine.so` never links vendor NPU SDKs directly; optional accelerator
//! plugins (e.g. `libvoice_plugin_qnn.so`) are loaded lazily at runtime via this 6-function
//! C-ABI and gracefully fall back to CPU whenever unavailable.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const VOICE_ACCEL_ABI_VERSION: u32 = 2;

pub const VOICE_ACCEL_OK: i32 = 0;
pub const VOICE_ACCEL_ERR_INVALID: i32 = -1;
pub const VOICE_ACCEL_ERR_UNSUP: i32 = -2;
pub const VOICE_ACCEL_ERR_IO: i32 = -3;
pub const VOICE_ACCEL_ERR_RUNTIME: i32 = -4;

pub const VOICE_ACCEL_FLAG_BALANCED: u32 = 1 << 0;
pub const VOICE_ACCEL_FLAG_ZERO_COPY: u32 = 1 << 1;
pub const VOICE_ACCEL_FLAG_PREPARE: u32 = 1 << 2;

pub const QNN_PLUGIN_FILENAME: &str = "libvoice_plugin_qnn.so";

/// Discover the directory containing the currently loaded `libvoice_engine.so` (Android's
/// `nativeLibraryDir`) when a sibling `libvoice_plugin_qnn.so` is packaged alongside it.
///
/// Avoids mutating process-global environment variables (`Os.setenv`) from multithreaded Android
/// apps. Returns `None` on non-Android targets (CLI and tests pass an explicit `plugin_dir`).
#[cfg(target_os = "android")]
pub fn discover_sibling_plugin_dir() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;

    let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
    let addr = discover_sibling_plugin_dir as *const () as *const c_void;
    // Safety: `addr` is a valid code address inside this shared object and `info` points to
    // writable stack storage for `libc::Dl_info`.
    let rc = unsafe { libc::dladdr(addr, info.as_mut_ptr()) };
    if rc == 0 {
        return None;
    }
    // Safety: `dladdr` returned non-zero, so `info` is initialized.
    let info = unsafe { info.assume_init() };
    if info.dli_fname.is_null() {
        return None;
    }
    // Safety: `dli_fname` is a non-null, NUL-terminated path owned by the dynamic linker.
    let fname = unsafe { CStr::from_ptr(info.dli_fname) };
    let dir = Path::new(std::ffi::OsStr::from_bytes(fname.to_bytes())).parent()?;
    if dir.join(QNN_PLUGIN_FILENAME).is_file() {
        Some(dir.to_path_buf())
    } else {
        None
    }
}

/// Non-Android stub: returns `None` so CLI and tests pass an explicit `plugin_dir`.
#[cfg(not(target_os = "android"))]
pub fn discover_sibling_plugin_dir() -> Option<PathBuf> {
    None
}

/// Performance hint matching `VOICE_PERF_*` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum AccelPerfHint {
    Burst = 0,
    #[default]
    Sustained = 1,
    Balanced = 2,
    Eco = 3,
}

impl AccelPerfHint {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "burst" => Some(Self::Burst),
            "sustained" => Some(Self::Sustained),
            "balanced" => Some(Self::Balanced),
            "eco" => Some(Self::Eco),
            _ => None,
        }
    }
}

/// Raw C-ABI struct matching `VoiceAccelInfo` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct RawVoiceAccelInfo {
    pub abi_version: u32,
    pub max_batch: u32,
    pub flags: u32,
    pub hexagon_arch: u16,
    pub reserved: u16,
    pub backend_name: [c_char; 32],
}

/// Safe validated accelerator capability metadata returned by `voice_accel_probe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccelInfo {
    pub abi_version: u32,
    pub max_batch: u32,
    pub flags: u32,
    pub hexagon_arch: u16,
    pub backend_name: String,
}

impl AccelInfo {
    /// Validate and convert a raw `VoiceAccelInfo` returned by a plugin.
    pub fn validate_raw(raw: &RawVoiceAccelInfo) -> Result<Self, String> {
        if raw.abi_version != VOICE_ACCEL_ABI_VERSION {
            return Err(format!(
                "unsupported plugin ABI version {} (expected {})",
                raw.abi_version, VOICE_ACCEL_ABI_VERSION
            ));
        }
        if raw.max_batch == 0 {
            return Err("plugin reported invalid max_batch=0".to_string());
        }
        let nul_pos = raw
            .backend_name
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(raw.backend_name.len());
        let bytes: Vec<u8> = raw.backend_name[..nul_pos]
            .iter()
            .map(|&c| c as u8)
            .collect();
        let backend_name = String::from_utf8_lossy(&bytes).trim().to_string();
        if backend_name.is_empty() {
            return Err("plugin reported empty backend_name".to_string());
        }
        Ok(Self {
            abi_version: raw.abi_version,
            max_batch: raw.max_batch,
            flags: raw.flags,
            hexagon_arch: raw.hexagon_arch,
            backend_name,
        })
    }

    pub const fn supports_balanced(&self) -> bool {
        (self.flags & VOICE_ACCEL_FLAG_BALANCED) != 0
    }

    pub const fn supports_prepare(&self) -> bool {
        (self.flags & VOICE_ACCEL_FLAG_PREPARE) != 0
    }
}

/// Safe borrowed input tensor descriptor for [`AccelSubgraphHandle::run`].
///
/// Guarantees valid NUL-terminated `name`, live slice storage, and exact element-count validation
/// before crossing the C-ABI boundary.
#[derive(Debug, Clone, Copy)]
pub struct TensorIn<'a> {
    pub name: &'a CStr,
    pub data: &'a [f32],
    pub rank: u32,
    pub dims: [u32; 4],
}

impl<'a> TensorIn<'a> {
    pub const fn new(name: &'a CStr, data: &'a [f32], rank: u32, dims: [u32; 4]) -> Self {
        Self {
            name,
            data,
            rank,
            dims,
        }
    }
}

/// Safe borrowed mutable output tensor descriptor for [`AccelSubgraphHandle::run`].
///
/// Guarantees exclusive mutable access to `data`, valid NUL-terminated `name`, and exact
/// element-count validation before crossing the C-ABI boundary.
#[derive(Debug)]
pub struct TensorOut<'a> {
    pub name: &'a CStr,
    pub data: &'a mut [f32],
    pub rank: u32,
    pub dims: [u32; 4],
}

impl<'a> TensorOut<'a> {
    pub fn new(name: &'a CStr, data: &'a mut [f32], rank: u32, dims: [u32; 4]) -> Self {
        Self {
            name,
            data,
            rank,
            dims,
        }
    }
}

/// Raw C-ABI struct matching `VoiceTensorIn` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AccelTensorIn {
    pub name: *const c_char,
    pub data: *const f32,
    pub rank: u32,
    pub dims: [u32; 4],
}

/// Raw C-ABI struct matching `VoiceTensorOut` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AccelTensorOut {
    pub name: *const c_char,
    pub data: *mut f32,
    pub rank: u32,
    pub dims: [u32; 4],
}

/// Raw C-ABI struct matching `VoiceAccelOpenConfig` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AccelOpenConfig {
    pub abi_version: u32,
    pub target_arch: u16,
    pub reserved: u16,
    pub initial_perf_hint: u32,
}

impl AccelOpenConfig {
    pub const fn new(target_arch: u16, initial_perf_hint: AccelPerfHint) -> Self {
        Self {
            abi_version: VOICE_ACCEL_ABI_VERSION,
            target_arch,
            reserved: 0,
            initial_perf_hint: initial_perf_hint.as_u32(),
        }
    }
}

/// Raw C-ABI struct matching `VoiceAccelRunParams` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AccelRunParams {
    pub batch_size: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub use_cfg_zero_star: u32,
    pub perf_hint: u32,
    pub seq_pos: u32,
    pub reserved: [u32; 2],
}

impl AccelRunParams {
    pub const fn new(
        batch_size: u32,
        steps: u32,
        cfg_scale: f32,
        use_cfg_zero_star: bool,
        perf_hint: AccelPerfHint,
    ) -> Self {
        Self {
            batch_size,
            steps,
            cfg_scale,
            use_cfg_zero_star: if use_cfg_zero_star { 1 } else { 0 },
            perf_hint: perf_hint.as_u32(),
            seq_pos: 0,
            reserved: [0; 2],
        }
    }

    pub const fn for_lm_step(seq_pos: u32, perf_hint: AccelPerfHint) -> Self {
        Self {
            batch_size: 1,
            steps: 0,
            cfg_scale: 1.0,
            use_cfg_zero_star: 0,
            perf_hint: perf_hint.as_u32(),
            seq_pos,
            reserved: [0; 2],
        }
    }
}

type FnProbe = unsafe extern "C" fn(*const c_char, u16, *mut RawVoiceAccelInfo) -> i32;
type FnOpen = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const u8,
    *const c_char,
    *const AccelOpenConfig,
    *mut *mut c_void,
) -> i32;
type FnRun = unsafe extern "C" fn(
    *mut c_void,
    *const AccelRunParams,
    *const AccelTensorIn,
    u32,
    *const AccelTensorOut,
    u32,
) -> i32;
type FnClose = unsafe extern "C" fn(*mut c_void);
type FnLastError = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnPrepareCache =
    unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, u32) -> i32;

/// Dynamically loaded accelerator plugin library (`libvoice_plugin_qnn.so`).
pub struct AccelPluginLibrary {
    dl_handle: *mut c_void,
    plugin_dir: PathBuf,
    info: AccelInfo,
    fn_open: FnOpen,
    fn_run: FnRun,
    fn_close: FnClose,
    fn_last_error: FnLastError,
    fn_prepare_cache: Option<FnPrepareCache>,
}

// Safety: Function pointers and `dlopen` handles remain valid for the lifetime of
// `AccelPluginLibrary`, which is held via `Arc` by all open `AccelSubgraphHandle`s.
unsafe impl Send for AccelPluginLibrary {}
unsafe impl Sync for AccelPluginLibrary {}

impl Drop for AccelPluginLibrary {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.dl_handle.is_null() {
            unsafe {
                libc::dlclose(self.dl_handle);
            }
            self.dl_handle = std::ptr::null_mut();
        }
    }
}

impl AccelPluginLibrary {
    /// Lazily `dlopen` `libvoice_plugin_qnn.so` inside `plugin_dir`, resolve the 6 ABI v2 C-ABI
    /// entry points, and verify `voice_accel_probe_v2` + `VOICE_ACCEL_ABI_VERSION == 2`.
    pub fn load(plugin_dir: &Path) -> Result<Self, String> {
        Self::load_for_arch(plugin_dir, None)
    }

    /// Load `libvoice_plugin_qnn.so` targeting a HAL-authoritative Hexagon `expected_arch`.
    ///
    /// Passes `expected_arch` directly into `voice_accel_probe_v2` via ABI v2 (zero process-global
    /// `setenv` mutation) so the plugin only validates that exact runtime pair and rejects any
    /// conflicting arch reported by the plugin. Old v1 plugins lack `voice_accel_probe_v2` and are
    /// rejected safely at `dlsym` time before any plugin code is called.
    pub fn load_for_arch(plugin_dir: &Path, expected_arch: Option<u16>) -> Result<Self, String> {
        let so_path = plugin_dir.join(QNN_PLUGIN_FILENAME);
        if !so_path.is_file() {
            return Err(format!(
                "accelerator plugin not found at {}",
                so_path.display()
            ));
        }
        #[cfg(not(unix))]
        {
            let _ = (so_path, expected_arch);
            return Err("dynamic accelerator plugins are only supported on Unix targets".to_string());
        }
        #[cfg(unix)]
        {
            let target_arch = expected_arch.unwrap_or(0);
            let c_so = path_to_cstring(&so_path)?;
            let c_runtime_dir = path_to_cstring(plugin_dir)?;
            // Safety: `c_so` is a NUL-terminated path to an existing shared object.
            let raw_dl = unsafe { libc::dlopen(c_so.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if raw_dl.is_null() {
                return Err(format!(
                    "dlopen({}) failed: {}",
                    so_path.display(),
                    dlerror_string()
                ));
            }
            let mut dl_guard = DlGuard(raw_dl);

            // Safety: `dl_guard.0` is a valid `dlopen` handle and every `Fn*` type matches the
            // ABI v2 signature in `voice_accel_plugin.h`. Resolving the versioned `_v2` symbols
            // ensures a legacy v1 plugin `.so` is rejected cleanly before invocation.
            let (fn_probe, fn_open, fn_run, fn_close, fn_last_error, fn_prepare_cache) = unsafe {
                (
                    resolve_symbol::<FnProbe>(dl_guard.0, &so_path, "voice_accel_probe_v2")?,
                    resolve_symbol::<FnOpen>(dl_guard.0, &so_path, "voice_accel_open_v2")?,
                    resolve_symbol::<FnRun>(dl_guard.0, &so_path, "voice_accel_run")?,
                    resolve_symbol::<FnClose>(dl_guard.0, &so_path, "voice_accel_close")?,
                    resolve_symbol::<FnLastError>(dl_guard.0, &so_path, "voice_accel_last_error")?,
                    resolve_optional_symbol::<FnPrepareCache>(
                        dl_guard.0,
                        "voice_accel_prepare_cache",
                    )?,
                )
            };

            let mut raw_info = RawVoiceAccelInfo::default();
            let rc = unsafe { fn_probe(c_runtime_dir.as_ptr(), target_arch, &mut raw_info) };
            if rc != VOICE_ACCEL_OK {
                let detail = read_last_error(fn_last_error, std::ptr::null_mut());
                return Err(format!("voice_accel_probe_v2 failed (rc={rc}): {detail}"));
            }
            let info = AccelInfo::validate_raw(&raw_info)?;
            if let Some(req_arch) = expected_arch {
                if info.hexagon_arch != req_arch {
                    return Err(format!(
                        "plugin `{}` reported hexagon_arch=v{} which conflicts with HAL device arch v{req_arch}",
                        info.backend_name, info.hexagon_arch
                    ));
                }
            }

            Ok(Self {
                dl_handle: dl_guard.take(),
                plugin_dir: plugin_dir.to_path_buf(),
                info,
                fn_open,
                fn_run,
                fn_close,
                fn_last_error,
                fn_prepare_cache,
            })
        }
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn plugin_dir(&self) -> &Path {
        &self.plugin_dir
    }

    /// Optional on-device cache preparation (`voice_accel_prepare_cache`).
    pub fn prepare_cache(
        &self,
        runtime_dir: &Path,
        source_path: &Path,
        out_ctx_path: &Path,
        opt_level: u32,
    ) -> Result<(), String> {
        let Some(fn_prepare) = self.fn_prepare_cache else {
            return Err("plugin does not export voice_accel_prepare_cache".to_string());
        };
        let c_runtime = path_to_cstring(runtime_dir)?;
        let c_src = path_to_cstring(source_path)?;
        let c_out = path_to_cstring(out_ctx_path)?;
        let rc = unsafe {
            fn_prepare(
                c_runtime.as_ptr(),
                c_src.as_ptr(),
                c_out.as_ptr(),
                opt_level,
            )
        };
        if rc != VOICE_ACCEL_OK {
            let detail = read_last_error(self.fn_last_error, std::ptr::null_mut());
            return Err(format!(
                "voice_accel_prepare_cache failed (rc={rc}): {detail}"
            ));
        }
        Ok(())
    }
}

/// Owned handle to an opened static subgraph inside an accelerator plugin.
pub struct AccelSubgraphHandle {
    lib: Arc<AccelPluginLibrary>,
    raw: *mut c_void,
    run_lock: Mutex<()>,
}

// Safety: `raw` is exclusively owned by this handle, serialized on `run_lock` during
// `run`, and released in `Drop` before `lib` (`Arc<AccelPluginLibrary>`) can be dropped.
unsafe impl Send for AccelSubgraphHandle {}
unsafe impl Sync for AccelSubgraphHandle {}

impl Drop for AccelSubgraphHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _guard = self.run_lock.lock();
            unsafe {
                (self.lib.fn_close)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

impl AccelSubgraphHandle {
    /// Open a static subgraph bound to `model_fp` + `subgraph_id` using `AccelPerfHint::Balanced`.
    pub fn open(
        lib: Arc<AccelPluginLibrary>,
        runtime_dir: &Path,
        cache_dir: &Path,
        model_fp: [u8; 16],
        subgraph_id: &str,
    ) -> Result<Self, String> {
        Self::open_with_perf(
            lib,
            runtime_dir,
            cache_dir,
            model_fp,
            subgraph_id,
            AccelPerfHint::Balanced,
        )
    }

    /// Open a static subgraph bound to `model_fp` + `subgraph_id` with an explicit initial
    /// performance hint and HAL-verified target arch.
    pub fn open_with_perf(
        lib: Arc<AccelPluginLibrary>,
        runtime_dir: &Path,
        cache_dir: &Path,
        model_fp: [u8; 16],
        subgraph_id: &str,
        initial_perf_hint: AccelPerfHint,
    ) -> Result<Self, String> {
        if subgraph_id.is_empty() {
            return Err("subgraph_id must not be empty".to_string());
        }
        let c_runtime = path_to_cstring(runtime_dir)?;
        let c_cache = path_to_cstring(cache_dir)?;
        let c_subgraph = CString::new(subgraph_id)
            .map_err(|_| format!("subgraph_id contains interior NUL: {subgraph_id}"))?;
        let open_cfg = AccelOpenConfig::new(lib.info().hexagon_arch, initial_perf_hint);
        let mut raw: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (lib.fn_open)(
                c_runtime.as_ptr(),
                c_cache.as_ptr(),
                model_fp.as_ptr(),
                c_subgraph.as_ptr(),
                &open_cfg,
                &mut raw,
            )
        };
        if rc != VOICE_ACCEL_OK {
            let detail = read_last_error(lib.fn_last_error, raw);
            if !raw.is_null() {
                unsafe {
                    (lib.fn_close)(raw);
                }
            }
            return Err(format!(
                "voice_accel_open({subgraph_id}) failed (rc={rc}): {detail}"
            ));
        }
        if raw.is_null() {
            return Err(format!(
                "voice_accel_open({subgraph_id}) returned OK with NULL handle"
            ));
        }
        Ok(Self {
            lib,
            raw,
            run_lock: Mutex::new(()),
        })
    }

    pub fn info(&self) -> &AccelInfo {
        self.lib.info()
    }

    /// Execute the static subgraph synchronously using safe borrowed tensor slices.
    ///
    /// Validates every tensor rank, shape overflow, and exact slice length against its shape
    /// before constructing raw C-ABI descriptors internally for the duration of the synchronous
    /// plugin call.
    pub fn run(
        &self,
        params: &AccelRunParams,
        inputs: &[TensorIn<'_>],
        outputs: &mut [TensorOut<'_>],
    ) -> Result<(), String> {
        let (raw_in, raw_out) = build_checked_raw_descriptors(params, inputs, outputs)?;
        // Safety: `raw_in` and `raw_out` borrow exclusively from `inputs` and `outputs`, whose
        // NUL-terminated `CStr` names and exact-length slices remain live and non-aliasing for
        // the entire synchronous `voice_accel_run` call.
        unsafe { self.run_raw(params, &raw_in, &raw_out) }
    }

    /// Execute the static subgraph synchronously with raw C-ABI tensor descriptors.
    ///
    /// # Safety
    /// Every `AccelTensorIn` and `AccelTensorOut` must satisfy all of:
    /// - `name` points to a valid NUL-terminated C string for the duration of the call.
    /// - `data` points to valid storage of at least `product(dims[..rank])` `f32` elements
    ///   (readable for inputs, exclusively writable and non-aliasing for outputs) for the
    ///   entire synchronous call.
    pub unsafe fn run_raw(
        &self,
        params: &AccelRunParams,
        inputs: &[AccelTensorIn],
        outputs: &[AccelTensorOut],
    ) -> Result<(), String> {
        validate_run_descriptors(params, inputs, outputs)?;
        let _guard = self
            .run_lock
            .lock()
            .map_err(|_| "accelerator handle mutex poisoned".to_string())?;
        let rc = (self.lib.fn_run)(
            self.raw,
            params as *const AccelRunParams,
            inputs.as_ptr(),
            inputs.len() as u32,
            outputs.as_ptr(),
            outputs.len() as u32,
        );
        if rc != VOICE_ACCEL_OK {
            let detail = read_last_error(self.lib.fn_last_error, self.raw);
            return Err(format!("voice_accel_run failed (rc={rc}): {detail}"));
        }
        Ok(())
    }

    /// Delegate optional cache preparation to the backing plugin library.
    pub fn prepare_cache(
        &self,
        runtime_dir: &Path,
        source_path: &Path,
        out_ctx_path: &Path,
        opt_level: u32,
    ) -> Result<(), String> {
        self.lib
            .prepare_cache(runtime_dir, source_path, out_ctx_path, opt_level)
    }
}

pub(crate) fn build_checked_raw_descriptors(
    params: &AccelRunParams,
    inputs: &[TensorIn<'_>],
    outputs: &mut [TensorOut<'_>],
) -> Result<(Vec<AccelTensorIn>, Vec<AccelTensorOut>), String> {
    if params.batch_size == 0 {
        return Err("AccelRunParams.batch_size must be >= 1".to_string());
    }
    if inputs.is_empty() {
        return Err("voice_accel_run requires at least one input tensor".to_string());
    }
    if outputs.is_empty() {
        return Err("voice_accel_run requires at least one output tensor".to_string());
    }
    let mut raw_in = Vec::with_capacity(inputs.len());
    for (idx, t) in inputs.iter().enumerate() {
        if t.name.to_bytes().is_empty() {
            return Err(format!("input tensor [{idx}] has empty name"));
        }
        if t.rank == 0 || t.rank > 4 {
            return Err(format!("input tensor [{idx}] has invalid rank {}", t.rank));
        }
        let elems = checked_tensor_elems(t.rank, &t.dims)?;
        if t.data.len() != elems {
            return Err(format!(
                "input tensor [{idx}] slice len {} != shape product {elems}",
                t.data.len()
            ));
        }
        raw_in.push(AccelTensorIn {
            name: t.name.as_ptr(),
            data: t.data.as_ptr(),
            rank: t.rank,
            dims: t.dims,
        });
    }
    let mut raw_out = Vec::with_capacity(outputs.len());
    for (idx, t) in outputs.iter_mut().enumerate() {
        if t.name.to_bytes().is_empty() {
            return Err(format!("output tensor [{idx}] has empty name"));
        }
        if t.rank == 0 || t.rank > 4 {
            return Err(format!("output tensor [{idx}] has invalid rank {}", t.rank));
        }
        let elems = checked_tensor_elems(t.rank, &t.dims)?;
        if t.data.len() != elems {
            return Err(format!(
                "output tensor [{idx}] slice len {} != shape product {elems}",
                t.data.len()
            ));
        }
        raw_out.push(AccelTensorOut {
            name: t.name.as_ptr(),
            data: t.data.as_mut_ptr(),
            rank: t.rank,
            dims: t.dims,
        });
    }
    Ok((raw_in, raw_out))
}

pub(crate) fn validate_run_descriptors(
    params: &AccelRunParams,
    inputs: &[AccelTensorIn],
    outputs: &[AccelTensorOut],
) -> Result<(), String> {
    if params.batch_size == 0 {
        return Err("AccelRunParams.batch_size must be >= 1".to_string());
    }
    if inputs.is_empty() {
        return Err("voice_accel_run requires at least one input tensor".to_string());
    }
    if outputs.is_empty() {
        return Err("voice_accel_run requires at least one output tensor".to_string());
    }
    for (idx, t) in inputs.iter().enumerate() {
        if t.name.is_null() {
            return Err(format!("input tensor [{idx}] has NULL name"));
        }
        if t.rank == 0 || t.rank > 4 {
            return Err(format!("input tensor [{idx}] has invalid rank {}", t.rank));
        }
        let elems = checked_tensor_elems(t.rank, &t.dims)?;
        if elems > 0 && t.data.is_null() {
            return Err(format!("input tensor [{idx}] has NULL data pointer"));
        }
    }
    for (idx, t) in outputs.iter().enumerate() {
        if t.name.is_null() {
            return Err(format!("output tensor [{idx}] has NULL name"));
        }
        if t.rank == 0 || t.rank > 4 {
            return Err(format!("output tensor [{idx}] has invalid rank {}", t.rank));
        }
        let elems = checked_tensor_elems(t.rank, &t.dims)?;
        if elems > 0 && t.data.is_null() {
            return Err(format!("output tensor [{idx}] has NULL data pointer"));
        }
    }
    Ok(())
}

fn checked_tensor_elems(rank: u32, dims: &[u32; 4]) -> Result<usize, String> {
    let mut elems: usize = 1;
    for &d in &dims[..rank as usize] {
        elems = elems
            .checked_mul(d as usize)
            .ok_or_else(|| format!("tensor dims overflow usize: {dims:?}"))?;
    }
    Ok(elems)
}

fn path_to_cstring(path: &Path) -> Result<CString, String> {
    let s = path
        .to_str()
        .ok_or_else(|| format!("non-UTF8 path: {}", path.display()))?;
    CString::new(s).map_err(|_| format!("path contains interior NUL: {}", path.display()))
}

fn read_last_error(fn_last_error: FnLastError, handle: *mut c_void) -> String {
    let ptr = unsafe { fn_last_error(handle) };
    if ptr.is_null() {
        return "no diagnostic message".to_string();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .trim()
        .to_string()
}

#[cfg(unix)]
struct DlGuard(*mut c_void);

#[cfg(unix)]
impl DlGuard {
    fn take(&mut self) -> *mut c_void {
        std::mem::replace(&mut self.0, std::ptr::null_mut())
    }
}

#[cfg(unix)]
impl Drop for DlGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // Safety: `self.0` is an un-transferred handle returned by `libc::dlopen`.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }
}

/// Resolve a required symbol from `dl_handle` and reinterpret it as function pointer `T`.
///
/// # Safety
/// - `dl_handle` must be a valid non-null handle returned by `libc::dlopen`.
/// - `T` must be a `Copy` function pointer type of size `size_of::<*mut c_void>()` matching
///   the exact C-ABI signature exported by `name`.
#[cfg(unix)]
unsafe fn resolve_symbol<T: Copy>(
    dl_handle: *mut c_void,
    so_path: &Path,
    name: &str,
) -> Result<T, String> {
    resolve_optional_symbol(dl_handle, name)?.ok_or_else(|| {
        format!(
            "missing required symbol `{name}` in {}: {}",
            so_path.display(),
            dlerror_string()
        )
    })
}

/// Resolve an optional symbol from `dl_handle`, returning `Ok(None)` when absent.
///
/// # Safety
/// Same requirements as [`resolve_symbol`].
#[cfg(unix)]
unsafe fn resolve_optional_symbol<T: Copy>(
    dl_handle: *mut c_void,
    name: &str,
) -> Result<Option<T>, String> {
    const {
        assert!(std::mem::size_of::<T>() == std::mem::size_of::<*mut c_void>());
    }
    let c_sym = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
    let ptr = libc::dlsym(dl_handle, c_sym.as_ptr());
    if ptr.is_null() {
        Ok(None)
    } else {
        Ok(Some(std::mem::transmute_copy(&ptr)))
    }
}

#[cfg(unix)]
fn dlerror_string() -> String {
    let err = unsafe { libc::dlerror() };
    if err.is_null() {
        "unknown dlopen/dlsym error".to_string()
    } else {
        unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{NpuCapability, NpuVendor};
    use std::ffi::CString;

    #[test]
    fn c_abi_struct_sizes_match_header_contract() {
        assert_eq!(std::mem::size_of::<RawVoiceAccelInfo>(), 48);
        assert_eq!(std::mem::size_of::<AccelOpenConfig>(), 12);
        assert_eq!(std::mem::size_of::<AccelRunParams>(), 32);
        assert_eq!(AccelPerfHint::Burst.as_u32(), 0);
        assert_eq!(AccelPerfHint::Sustained.as_u32(), 1);
        assert_eq!(AccelPerfHint::Balanced.as_u32(), 2);
        assert_eq!(AccelPerfHint::Eco.as_u32(), 3);
        assert_eq!(AccelPerfHint::from_str_name("Balanced"), Some(AccelPerfHint::Balanced));
        assert_eq!(AccelPerfHint::from_str_name("unknown"), None);
        let lm_params = AccelRunParams::for_lm_step(42, AccelPerfHint::Balanced);
        assert_eq!(lm_params.batch_size, 1);
        assert_eq!(lm_params.steps, 0);
        assert_eq!(lm_params.seq_pos, 42);
        assert_eq!(lm_params.perf_hint, AccelPerfHint::Balanced.as_u32());
    }

    #[test]
    fn missing_plugin_returns_graceful_err() {
        let missing = Path::new("/tmp/voice-hal-nonexistent-plugin-dir-9999");
        let err = match AccelPluginLibrary::load(missing) {
            Ok(_) => panic!("missing plugin dir must fail gracefully"),
            Err(e) => e,
        };
        assert!(err.contains(QNN_PLUGIN_FILENAME), "unexpected err: {err}");
    }

    #[test]
    fn rejects_invalid_abi_and_null_descriptors() {
        let mut raw = RawVoiceAccelInfo {
            abi_version: 1,
            max_batch: 4,
            flags: VOICE_ACCEL_FLAG_BALANCED,
            hexagon_arch: 69,
            reserved: 0,
            backend_name: [0; 32],
        };
        for (i, b) in b"qnn-htp-v69".iter().enumerate() {
            raw.backend_name[i] = *b as c_char;
        }
        let err = AccelInfo::validate_raw(&raw).unwrap_err();
        assert!(err.contains("ABI version"));

        raw.abi_version = VOICE_ACCEL_ABI_VERSION;
        raw.max_batch = 0;
        assert!(AccelInfo::validate_raw(&raw).is_err());

        raw.max_batch = 4;
        let info = AccelInfo::validate_raw(&raw).unwrap();
        assert_eq!(info.backend_name, "qnn-htp-v69");
        assert_eq!(info.hexagon_arch, 69);
        assert!(info.supports_balanced());
        assert!(!info.supports_prepare());

        // Null pointer & invalid batch checks on run descriptors
        let cname = CString::new("mu").unwrap();
        let mut out_buf = [0.0f32; 4];
        let good_in = AccelTensorIn {
            name: cname.as_ptr(),
            data: out_buf.as_ptr(),
            rank: 2,
            dims: [1, 4, 0, 0],
        };
        let good_out = AccelTensorOut {
            name: cname.as_ptr(),
            data: out_buf.as_mut_ptr(),
            rank: 2,
            dims: [1, 4, 0, 0],
        };
        let bad_params = AccelRunParams::new(0, 6, 2.0, true, AccelPerfHint::Balanced);
        assert!(validate_run_descriptors(&bad_params, &[good_in], &[good_out]).is_err());

        let good_params = AccelRunParams::new(1, 6, 2.0, true, AccelPerfHint::Balanced);
        assert!(validate_run_descriptors(&good_params, &[good_in], &[good_out]).is_ok());

        let null_name_in = AccelTensorIn {
            name: std::ptr::null(),
            ..good_in
        };
        assert!(validate_run_descriptors(&good_params, &[null_name_in], &[good_out]).is_err());

        let null_data_out = AccelTensorOut {
            data: std::ptr::null_mut(),
            ..good_out
        };
        assert!(validate_run_descriptors(&good_params, &[good_in], &[null_data_out]).is_err());
    }

    #[test]
    fn parses_qualcomm_npu_soc_models_ids_and_htp_stubs() {
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8475"), Some(69));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8550"), Some(73));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8650"), Some(75));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8750"), Some(79));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8850"), Some(81));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("MT6989"), None);

        assert_eq!(NpuCapability::parse_qualcomm_soc_id("530\n"), Some(69));
        assert_eq!(NpuCapability::parse_qualcomm_soc_id("618"), Some(79));
        assert_eq!(NpuCapability::parse_qualcomm_soc_id("999999"), None);

        assert_eq!(NpuCapability::parse_htp_stub_filename("libSnpeHtpV69Stub.so"), Some(69));
        assert_eq!(NpuCapability::parse_htp_stub_filename("libSnpeHtpV79Stub.so"), Some(79));
        assert_eq!(NpuCapability::parse_htp_stub_filename("libQnnHtpV75Stub.so"), Some(75));
        assert_eq!(NpuCapability::parse_htp_stub_filename("libcdsprpc.so"), None);

        let cap = NpuCapability {
            vendor: NpuVendor::QualcommHexagon { arch: 69 },
            fast_rpc_accessible: true,
        };
        assert_eq!(cap.qualcomm_arch(), Some(69));
        assert_eq!(NpuCapability::default().qualcomm_arch(), None);

        // Single-source-of-truth arch resolution rules
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8475"), None, None),
            Some(69)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8475"), None, Some("530")),
            Some(69)
        );
        // Conflicting signals (e.g. model=SM8475 vs soc_id=618) must return None (stay on CPU)
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8475"), None, Some("618")),
            None
        );
        // Unknown / non-Qualcomm SoC or unverified ID 603 must return None
        assert_eq!(NpuCapability::resolve_qualcomm_arch(Some("MT6989"), None, None), None);
        assert_eq!(NpuCapability::resolve_qualcomm_arch(None, None, Some("603")), None);
        // Numeric soc_id alone without positive Qualcomm vendor evidence is fail-closed (candidate only).
        assert_eq!(NpuCapability::resolve_qualcomm_arch(None, None, Some("639")), None);
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch_with_signals(&crate::soc_registry::SocSignals {
                soc_manufacturer: Some("Qualcomm"),
                soc_id: Some("639"),
                ..Default::default()
            }),
            Some(79)
        );
    }

    #[test]
    fn safe_tensor_wrapper_validates_exact_slice_lengths() {
        let name_in = CString::new("mu").unwrap();
        let name_out = CString::new("out_patch").unwrap();
        let params = AccelRunParams::new(1, 6, 2.0, true, AccelPerfHint::Sustained);

        let in_data = [1.0f32; 4];
        let mut out_data = [0.0f32; 4];

        // Exact length matches shape [1, 4]
        let ok = build_checked_raw_descriptors(
            &params,
            &[TensorIn::new(&name_in, &in_data, 2, [1, 4, 0, 0])],
            &mut [TensorOut::new(&name_out, &mut out_data, 2, [1, 4, 0, 0])],
        );
        assert!(ok.is_ok());

        // Short input slice must fail safely before crossing FFI
        let bad_in = build_checked_raw_descriptors(
            &params,
            &[TensorIn::new(&name_in, &in_data[..3], 2, [1, 4, 0, 0])],
            &mut [TensorOut::new(&name_out, &mut out_data, 2, [1, 4, 0, 0])],
        );
        assert!(bad_in.unwrap_err().contains("slice len 3 != shape product 4"));

        // Short output slice must fail safely before crossing FFI
        let mut short_out = [0.0f32; 2];
        let bad_out = build_checked_raw_descriptors(
            &params,
            &[TensorIn::new(&name_in, &in_data, 2, [1, 4, 0, 0])],
            &mut [TensorOut::new(&name_out, &mut short_out, 2, [1, 4, 0, 0])],
        );
        assert!(bad_out.unwrap_err().contains("slice len 2 != shape product 4"));
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn discover_sibling_plugin_dir_returns_none_on_non_android() {
        assert!(discover_sibling_plugin_dir().is_none());
    }

    #[cfg(all(unix, not(target_os = "android")))]
    #[test]
    fn rejects_legacy_v1_plugin_so_safely_before_invoking_v1_probe() {
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!(
            "voice_hal_v1_plugin_reject_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let src = dir.join("v1_dummy.c");
        let so = dir.join(QNN_PLUGIN_FILENAME);
        std::fs::write(
            &src,
            r#"
            #include <stdlib.h>
            #include <stdint.h>
            int32_t voice_accel_probe(const char* d, void* out) { (void)d; (void)out; abort(); }
            int32_t voice_accel_open(const char* a, const char* b, const uint8_t* c, const char* d, void** e) {
                (void)a; (void)b; (void)c; (void)d; (void)e; abort();
            }
            int32_t voice_accel_run(void* h, const void* p, const void* i, uint32_t ni, const void* o, uint32_t no) {
                (void)h; (void)p; (void)i; (void)ni; (void)o; (void)no; return -1;
            }
            void voice_accel_close(void* h) { (void)h; }
            const char* voice_accel_last_error(void* h) { (void)h; return "v1"; }
            "#,
        )
        .unwrap();

        let cc_status = Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&src)
            .arg("-o")
            .arg(&so)
            .status()
            .expect("invoke system C compiler for v1 rejection test");
        assert!(cc_status.success(), "failed to compile dummy v1 plugin .so");

        let err = match AccelPluginLibrary::load_for_arch(&dir, Some(79)) {
            Ok(_) => panic!("legacy v1 plugin must be rejected by v2 loader"),
            Err(e) => e,
        };
        assert!(
            err.contains("voice_accel_probe_v2"),
            "expected missing v2 probe symbol error, got: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
