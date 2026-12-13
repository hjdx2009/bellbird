//! Optional, numerical-only measurements. No strings from a request enter the log.
use crate::qwen3_ar::ArGenerateOutput;

#[cfg(target_os = "android")]
mod android {
    use std::ffi::{c_char, c_int, CString};
    const DEBUG: c_int = 3;
    const TAG: &[u8] = b"BellbirdPerf\0";
    #[link(name = "log")]
    extern "C" {
        fn __android_log_is_loggable(prio: c_int, tag: *const c_char, default: c_int) -> c_int;
        fn __android_log_write(prio: c_int, tag: *const c_char, message: *const c_char) -> c_int;
    }
    pub(super) fn enabled() -> bool {
        // SAFETY: TAG is a static NUL-terminated string. Default priority is INFO.
        unsafe { __android_log_is_loggable(DEBUG, TAG.as_ptr().cast(), 4) != 0 }
    }
    pub(super) fn write(line: String) {
        if let Ok(message) = CString::new(line) {
            // SAFETY: both strings remain live through this synchronous call.
            unsafe {
                __android_log_write(DEBUG, TAG.as_ptr().cast(), message.as_ptr());
            }
        }
    }
}

fn env_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VOICE_PROFILE").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

pub(crate) fn enabled() -> bool {
    #[cfg(target_os = "android")]
    if android::enabled() {
        return true;
    }
    env_profile_enabled()
}

pub(crate) fn log(make: impl FnOnce() -> String) {
    if env_profile_enabled() {
        eprintln!("{}", make());
    } else {
        #[cfg(target_os = "android")]
        if android::enabled() {
            android::write(make());
        }
    }
}

fn active_steps(lengths: impl Iterator<Item = usize>) -> [usize; 4] {
    // Each lane starts at step zero and retires at EOS. Sort end positions
    // to count steps with exactly 1, 2, 3 or 4 active code predictors.
    let mut counts = [0; 4];
    for (slot, frames) in counts.iter_mut().zip(lengths) {
        *slot = frames;
    }
    counts.sort_unstable_by(|a, b| b.cmp(a));
    for i in 0..3 {
        counts[i] -= counts[i + 1];
    }
    counts
}

pub(crate) fn ar(outputs: &[ArGenerateOutput]) {
    log(|| {
        let [b1, b2, b3, b4] = active_steps(outputs.iter().map(|o| o.frames.len()));
        let mut prefill = 0.;
        let mut talker = 0.;
        let mut cp = 0.;
        for o in outputs {
            prefill += o.timing.prefill_ms;
            talker += o.timing.talker_decode_ms;
            cp += o.timing.cp_total_ms;
        }
        format!("stage=ar sentences={} b1={b1} b2={b2} b3={b3} b4={b4} prefill_ms={prefill:.2} talker_ms={talker:.2} cp_ms={cp:.2}", outputs.len())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counts_active_cp_steps_not_planned_batch() {
        assert_eq!(active_steps([8, 3, 5, 5].into_iter()), [3, 0, 2, 3]);
        assert_eq!(active_steps([0, 7].into_iter()), [7, 0, 0, 0]);
    }
}
