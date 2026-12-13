//! Concrete `voice_accel_v2` C-ABI plugin adapters and Qualcomm Hexagon HTP bundle resolver.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{
    AccelInfo, AccelPluginLibrary, AccelRunParams, AccelSubgraphHandle, TensorIn, TensorOut,
};
use voice_hal::{ClusterThreadPool, DeviceProfile};

use super::{
    select_execution_profile, validate_patch_encode_io, validate_patch_solve_io,
    AccelBackendHealth, ExecutionProfile, HtpOffloadConfig, LmBackboneAccel, LmBackboneSession,
    PatchDiffusionSolver, PatchEncodeInput, PatchEncoder, PatchSolveInput, PerfHint,
    VoxCpmHtpBundle,
};

/// Accelerator plugin-backed `PatchDiffusionSolver` (`voice_accel_v2` C-ABI).
pub struct PluginLocDiTSolver {
    handle: AccelSubgraphHandle,
    info: AccelInfo,
    model_fp: [u8; 16],
    supported_batches: Vec<usize>,
    health: Arc<AccelBackendHealth>,
}

impl PluginLocDiTSolver {
    pub fn new(handle: AccelSubgraphHandle, model_fp: [u8; 16]) -> Self {
        let max_b = (handle.info().max_batch as usize).max(1);
        Self::with_max_batch_and_health(handle, model_fp, max_b, Arc::new(AccelBackendHealth::new()))
    }

    pub fn with_max_batch(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
    ) -> Self {
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_batch,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch_and_health(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let info = handle.info().clone();
        let max_b = max_batch.max(1);
        let supported_batches = (1..=max_b).collect();
        Self {
            handle,
            info,
            model_fp,
            supported_batches,
            health,
        }
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }

    pub fn is_poisoned(&self) -> bool {
        self.health.is_poisoned()
    }
}

impl PatchDiffusionSolver for PluginLocDiTSolver {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn supported_batches(&self) -> &[usize] {
        &self.supported_batches
    }

    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],
        _pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let mu_dim = validate_patch_solve_io(&self.supported_batches, input, out_patches)?;

        let b_u32 = u32::try_from(input.batch_size)
            .map_err(|_| TtsError::InvalidArgument("batch_size exceeds u32".into()))?;
        let mu_dim_u32 = u32::try_from(mu_dim)
            .map_err(|_| TtsError::InvalidArgument("mu_dim exceeds u32".into()))?;
        let p_u32 = u32::try_from(input.patch_size)
            .map_err(|_| TtsError::InvalidArgument("patch_size exceeds u32".into()))?;
        let d_u32 = u32::try_from(input.feat_dim)
            .map_err(|_| TtsError::InvalidArgument("feat_dim exceeds u32".into()))?;
        let steps_u32 = u32::try_from(input.steps)
            .map_err(|_| TtsError::InvalidArgument("steps exceeds u32".into()))?;

        let params = AccelRunParams::new(
            b_u32,
            steps_u32,
            input.cfg_scale,
            input.use_cfg_zero_star,
            input.perf_hint.to_abi(),
        );

        let name_mu = c"mu";
        let name_cond = c"prefix_cond";
        let name_noise = c"init_noise";
        let name_out = c"out_patch";

        let inputs = [
            TensorIn::new(name_mu, input.mu, 2, [b_u32, mu_dim_u32, 0, 0]),
            TensorIn::new(name_cond, input.prefix_cond, 3, [b_u32, p_u32, d_u32, 0]),
            TensorIn::new(name_noise, input.init_noise, 3, [b_u32, p_u32, d_u32, 0]),
        ];
        self.health
            .execute_guarded("LocDiT", &self.info.backend_name, cancel, || {
                {
                    let mut outputs = [TensorOut::new(
                        name_out,
                        out_patches,
                        3,
                        [b_u32, p_u32, d_u32, 0],
                    )];
                    self.handle
                        .run(&params, &inputs, &mut outputs)
                        .map_err(|e| e.to_string())?;
                }
                Ok(out_patches.iter().all(|v| v.is_finite()))
            })
    }
}

/// Accelerator plugin-backed `PatchEncoder` (`voice_accel_v2` C-ABI).
///
/// Invokes subgraph `"patch_feat"` (`[B, P, D]`) -> `"lm_embed"` (`[B, H_lm]`).
pub struct PluginPatchEncoder {
    handle: AccelSubgraphHandle,
    info: AccelInfo,
    model_fp: [u8; 16],
    max_batch: usize,
    health: Arc<AccelBackendHealth>,
}

impl PluginPatchEncoder {
    pub fn new(handle: AccelSubgraphHandle, model_fp: [u8; 16]) -> Self {
        let max_b = (handle.info().max_batch as usize).max(1);
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_b,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
    ) -> Self {
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_batch,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch_and_health(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let info = handle.info().clone();
        Self {
            handle,
            info,
            model_fp,
            max_batch: max_batch.max(1),
            health,
        }
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }
}

impl PatchEncoder for PluginPatchEncoder {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn encode_patches(
        &self,
        input: &PatchEncodeInput<'_>,
        out_lm_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let h_lm = validate_patch_encode_io(self.max_batch, input, out_lm_embed)?;

        let b_u32 = u32::try_from(input.batch_size)
            .map_err(|_| TtsError::InvalidArgument("batch_size exceeds u32".into()))?;
        let p_u32 = u32::try_from(input.patch_size)
            .map_err(|_| TtsError::InvalidArgument("patch_size exceeds u32".into()))?;
        let d_u32 = u32::try_from(input.feat_dim)
            .map_err(|_| TtsError::InvalidArgument("feat_dim exceeds u32".into()))?;
        let h_u32 = u32::try_from(h_lm)
            .map_err(|_| TtsError::InvalidArgument("h_lm exceeds u32".into()))?;

        let name_in = c"patch_feat";
        let name_out = c"lm_embed";

        let params = AccelRunParams::new(b_u32, 0, 1.0, false, input.perf_hint.to_abi());
        let inputs = [TensorIn::new(
            name_in,
            input.patch_feat,
            3,
            [b_u32, p_u32, d_u32, 0],
        )];
        self.health
            .execute_guarded("LocEnc", &self.info.backend_name, cancel, || {
                {
                    let mut outputs = [TensorOut::new(
                        name_out,
                        out_lm_embed,
                        2,
                        [b_u32, h_u32, 0, 0],
                    )];
                    self.handle
                        .run(&params, &inputs, &mut outputs)
                        .map_err(|e| e.to_string())?;
                }
                Ok(out_lm_embed.iter().all(|v| v.is_finite()))
            })
    }
}

/// Exclusive non-blocking utterance permit guarding stateful accelerator KV buffers.
///
/// Full-NPU LM handles own a single mutable KV buffer whose lifetime spans an entire utterance
/// (including caller-provided streaming callbacks). Failing fast on contention guarantees a slow
/// consumer or re-entrant callback can never deadlock another stream or corrupt KV state.
#[derive(Debug, Default)]
pub(super) struct LmSessionGate {
    busy: AtomicBool,
}

pub(super) struct LmSessionPermit<'a> {
    gate: &'a LmSessionGate,
}

impl Drop for LmSessionPermit<'_> {
    fn drop(&mut self) {
        self.gate.busy.store(false, Ordering::Release);
    }
}

impl LmSessionGate {
    pub(super) fn try_acquire<'a>(
        &'a self,
        backend_name: &str,
        health: &AccelBackendHealth,
        cancel: &CancelToken,
    ) -> Result<LmSessionPermit<'a>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if health.is_poisoned() {
            return Err(TtsError::Internal(format!(
                "HTP LM ({backend_name}) disabled after prior backend failure"
            )));
        }
        if self
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(TtsError::Internal(format!(
                "HTP LM ({backend_name}) busy with another active synthesis stream"
            )));
        }
        Ok(LmSessionPermit { gate: self })
    }
}

/// Stateful prefix-cache metadata guarding persistent HTP LM KV buffers across utterances.
#[derive(Debug, Default)]
pub(super) struct LmPrefixCacheState {
    cached: Mutex<Option<(u64, usize)>>,
}

impl LmPrefixCacheState {
    pub(super) fn has(
        &self,
        prefix_hash: u64,
        prefix_len: usize,
        max_seq: usize,
        poisoned: bool,
    ) -> bool {
        if prefix_len == 0 || prefix_len >= max_seq || poisoned {
            return false;
        }
        matches!(
            *self.cached.lock().unwrap_or_else(|e| e.into_inner()),
            Some((h, l)) if h == prefix_hash && l == prefix_len
        )
    }

    pub(super) fn mark(&self, prefix_hash: u64, prefix_len: usize, max_seq: usize) {
        let mut g = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if prefix_len == 0 || prefix_len >= max_seq {
            *g = None;
        } else {
            *g = Some((prefix_hash, prefix_len));
        }
    }

    pub(super) fn clear(&self) {
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Invalidate cached prefix metadata whenever a write starts at `pos == 0` or overlaps
    /// any position inside `[0..cached_len)`, preventing KV drift on partial rewinds.
    pub(super) fn invalidate_if_overwritten(&self, pos: usize) {
        let mut g = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if pos == 0 || matches!(*g, Some((_, cached_len)) if pos < cached_len) {
            *g = None;
        }
    }
}

/// Plugin-backed 3-shard W4A16 LM accelerator (`base_lm.p0` + `base_lm.p1` + `res_lm`).
pub struct PluginLmBackbone {
    base_p0: AccelSubgraphHandle,
    base_p1: AccelSubgraphHandle,
    res_lm: AccelSubgraphHandle,
    info: AccelInfo,
    max_seq: usize,
    health: Arc<AccelBackendHealth>,
    session_gate: LmSessionGate,
    cached_prefix: LmPrefixCacheState,
}

impl PluginLmBackbone {
    pub const STATIC_MAX_SEQ: usize = 256;
    pub const PREFILL_CHUNK: usize = 16;
    pub const HIDDEN_DIM: usize = 2048;
    pub const HEAD_DIM: usize = 128;

    pub fn new(
        base_p0: AccelSubgraphHandle,
        base_p1: AccelSubgraphHandle,
        res_lm: AccelSubgraphHandle,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let info = base_p0.info().clone();
        Self {
            base_p0,
            base_p1,
            res_lm,
            info,
            max_seq: Self::STATIC_MAX_SEQ,
            health,
            session_gate: LmSessionGate::default(),
            cached_prefix: LmPrefixCacheState::default(),
        }
    }
}

struct PluginLmSession<'a> {
    parent: &'a PluginLmBackbone,
    _permit: LmSessionPermit<'a>,
}

impl LmBackboneAccel for PluginLmBackbone {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn acquire_session<'a>(
        &'a self,
        cancel: &CancelToken,
    ) -> Result<Box<dyn LmBackboneSession + 'a>, TtsError> {
        let permit = self
            .session_gate
            .try_acquire(&self.info.backend_name, &self.health, cancel)?;
        Ok(Box::new(PluginLmSession {
            parent: self,
            _permit: permit,
        }))
    }
}

impl LmBackboneSession for PluginLmSession<'_> {
    fn max_seq(&self) -> usize {
        self.parent.max_seq
    }

    fn has_cached_prefix(&self, prefix_hash: u64, prefix_len: usize) -> bool {
        self.parent.cached_prefix.has(
            prefix_hash,
            prefix_len,
            self.parent.max_seq,
            self.parent.health.is_poisoned(),
        )
    }

    fn mark_prefix_cached(&mut self, prefix_hash: u64, prefix_len: usize) {
        self.parent
            .cached_prefix
            .mark(prefix_hash, prefix_len, self.parent.max_seq);
    }

    fn clear_cached_prefix(&mut self) {
        self.parent.cached_prefix.clear();
    }

    fn step_base(
        &mut self,
        x_in: &[f32],
        pos: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP base_lm pos={pos} exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        if x_in.len() != PluginLmBackbone::HIDDEN_DIM
            || x_out.len() != PluginLmBackbone::HIDDEN_DIM
            || cos_t.len() != PluginLmBackbone::HEAD_DIM
            || sin_t.len() != PluginLmBackbone::HEAD_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm input/output tensor length mismatch".into(),
            ));
        }

        self.parent.cached_prefix.invalidate_if_overwritten(pos);
        let params = AccelRunParams::for_lm_step(pos as u32, perf_hint.to_abi());
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let hd = PluginLmBackbone::HEAD_DIM as u32;

        let res = self.parent
            .health
            .execute_guarded("BaseLM", &self.parent.info.backend_name, cancel, || {
                let mut h_mid = [0.0f32; PluginLmBackbone::HIDDEN_DIM];
                {
                    let in0 = [
                        TensorIn::new(c"x_in", x_in, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(c"cos_t", cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(c"sin_t", sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out0 = [TensorOut::new(c"x_out", &mut h_mid, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .base_p0
                        .run(&params, &in0, &mut out0)
                        .map_err(|e| e.to_string())?;
                }
                {
                    let in1 = [
                        TensorIn::new(c"x_in", &h_mid, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(c"cos_t", cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(c"sin_t", sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out1 = [TensorOut::new(c"x_out", x_out, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .base_p1
                        .run(&params, &in1, &mut out1)
                        .map_err(|e| e.to_string())?;
                }
                Ok(x_out.iter().all(|v| v.is_finite()))
            });
        if res.is_err() {
            self.clear_cached_prefix();
        }
        res
    }

    fn step_res(
        &mut self,
        x_in: &[f32],
        pos: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP res_lm pos={pos} exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        if x_in.len() != PluginLmBackbone::HIDDEN_DIM
            || x_out.len() != PluginLmBackbone::HIDDEN_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm input/output tensor length mismatch".into(),
            ));
        }

        self.parent.cached_prefix.invalidate_if_overwritten(pos);
        let params = AccelRunParams::for_lm_step(pos as u32, perf_hint.to_abi());
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;

        let res = self.parent
            .health
            .execute_guarded("ResLM", &self.parent.info.backend_name, cancel, || {
                {
                    let ins = [TensorIn::new(c"x_in", x_in, 3, [1, 1, h_dim, 0])];
                    let mut outs = [TensorOut::new(c"x_out", x_out, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .res_lm
                        .run(&params, &ins, &mut outs)
                        .map_err(|e| e.to_string())?;
                }
                Ok(x_out.iter().all(|v| v.is_finite()))
            });
        if res.is_err() {
            self.clear_cached_prefix();
        }
        res
    }

    fn prefill_base(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if seq_len == 0 {
            return Ok(());
        }
        match start_pos.checked_add(seq_len) {
            Some(end) if end <= self.parent.max_seq => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "HTP base_lm prefill [{start_pos}..+{seq_len}) exceeds static KV max_seq={}",
                    self.parent.max_seq
                )));
            }
        }
        let expected_h = seq_len.saturating_mul(PluginLmBackbone::HIDDEN_DIM);
        let expected_hd = seq_len.saturating_mul(PluginLmBackbone::HEAD_DIM);
        if x_in.len() != expected_h
            || x_out.len() != expected_h
            || cos_t.len() != expected_hd
            || sin_t.len() != expected_hd
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm prefill tensor length mismatch".into(),
            ));
        }

        self.parent
            .cached_prefix
            .invalidate_if_overwritten(start_pos);
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let hd = PluginLmBackbone::HEAD_DIM as u32;
        let mut h_mid = vec![0.0f32; PluginLmBackbone::PREFILL_CHUNK * PluginLmBackbone::HIDDEN_DIM];
        let mut offset = 0usize;
        while offset < seq_len {
            if cancel.is_cancelled() {
                self.clear_cached_prefix();
                return Err(TtsError::Cancelled);
            }
            let chunk = (seq_len - offset).min(PluginLmBackbone::PREFILL_CHUNK);
            let cur_pos = start_pos + offset;
            let params = AccelRunParams::for_lm_step(cur_pos as u32, perf_hint.to_abi());
            let x_slice = &x_in[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let out_slice = &mut x_out[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let cos_slice = &cos_t[offset * PluginLmBackbone::HEAD_DIM
                ..(offset + chunk) * PluginLmBackbone::HEAD_DIM];
            let sin_slice = &sin_t[offset * PluginLmBackbone::HEAD_DIM
                ..(offset + chunk) * PluginLmBackbone::HEAD_DIM];
            let mid_slice = &mut h_mid[..chunk * PluginLmBackbone::HIDDEN_DIM];
            let c_u32 = chunk as u32;

            let step_res = self.parent.health.execute_guarded(
                "BaseLM",
                &self.parent.info.backend_name,
                cancel,
                || {
                    {
                        let in0 = [
                            TensorIn::new(c"x_in", x_slice, 3, [1, c_u32, h_dim, 0]),
                            TensorIn::new(c"cos_t", cos_slice, 4, [1, 1, c_u32, hd]),
                            TensorIn::new(c"sin_t", sin_slice, 4, [1, 1, c_u32, hd]),
                        ];
                        let mut out0 =
                            [TensorOut::new(c"x_out", mid_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .base_p0
                            .run(&params, &in0, &mut out0)
                            .map_err(|e| e.to_string())?;
                    }
                    {
                        let in1 = [
                            TensorIn::new(c"x_in", mid_slice, 3, [1, c_u32, h_dim, 0]),
                            TensorIn::new(c"cos_t", cos_slice, 4, [1, 1, c_u32, hd]),
                            TensorIn::new(c"sin_t", sin_slice, 4, [1, 1, c_u32, hd]),
                        ];
                        let mut out1 =
                            [TensorOut::new(c"x_out", out_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .base_p1
                            .run(&params, &in1, &mut out1)
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(out_slice.iter().all(|v| v.is_finite()))
                },
            );
            if let Err(err) = step_res {
                self.clear_cached_prefix();
                return Err(err);
            }
            offset += chunk;
        }
        Ok(())
    }

    fn prefill_res(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if seq_len == 0 {
            return Ok(());
        }
        match start_pos.checked_add(seq_len) {
            Some(end) if end <= self.parent.max_seq => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "HTP res_lm prefill [{start_pos}..+{seq_len}) exceeds static KV max_seq={}",
                    self.parent.max_seq
                )));
            }
        }
        let expected_h = seq_len.saturating_mul(PluginLmBackbone::HIDDEN_DIM);
        if x_in.len() != expected_h || x_out.len() != expected_h {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm prefill tensor length mismatch".into(),
            ));
        }

        self.parent
            .cached_prefix
            .invalidate_if_overwritten(start_pos);
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let mut offset = 0usize;
        while offset < seq_len {
            if cancel.is_cancelled() {
                self.clear_cached_prefix();
                return Err(TtsError::Cancelled);
            }
            let chunk = (seq_len - offset).min(PluginLmBackbone::PREFILL_CHUNK);
            let cur_pos = start_pos + offset;
            let params = AccelRunParams::for_lm_step(cur_pos as u32, perf_hint.to_abi());
            let x_slice = &x_in[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let out_slice = &mut x_out[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let c_u32 = chunk as u32;

            let step_res = self.parent.health.execute_guarded(
                "ResLM",
                &self.parent.info.backend_name,
                cancel,
                || {
                    {
                        let ins = [TensorIn::new(c"x_in", x_slice, 3, [1, c_u32, h_dim, 0])];
                        let mut outs =
                            [TensorOut::new(c"x_out", out_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .res_lm
                            .run(&params, &ins, &mut outs)
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(out_slice.iter().all(|v| v.is_finite()))
                },
            );
            if let Err(err) = step_res {
                self.clear_cached_prefix();
                return Err(err);
            }
            offset += chunk;
        }
        Ok(())
    }
}

/// Resolve optional HTP subgraph handles for VoxCPM (`locdit.b1`, plus optional `locdit.b4`,
/// `locenc.b1`, `locenc.b4`, and Full-NPU `base_lm`/`res_lm`), keeping `ExecutionProfile`
/// strictly closed and HAL-authoritative.
pub fn resolve_voxcpm_htp_bundle(
    profile: &DeviceProfile,
    cache_dir: &Path,
    model_fp: [u8; 16],
    is_v2: bool,
    config: &HtpOffloadConfig,
) -> VoxCpmHtpBundle {
    let Some(dir) = config.plugin_dir.as_deref() else {
        return VoxCpmHtpBundle::cpu_only();
    };

    let Some(hal_arch) = profile.npu.qualcomm_arch() else {
        crate::diagnostics::log(|| {
            "[voice-hetero] HAL did not identify a supported Qualcomm Hexagon SoC; staying on CpuOnly"
                .into()
        });
        return VoxCpmHtpBundle::cpu_only();
    };
    if !profile.npu.fast_rpc_accessible {
        crate::diagnostics::log(|| {
            "[voice-hetero] FastRPC is not accessible on this device; staying on CpuOnly".into()
        });
        return VoxCpmHtpBundle::cpu_only();
    }

    let lib = match AccelPluginLibrary::load_for_arch(dir, Some(hal_arch)) {
        Ok(lib) => Arc::new(lib),
        Err(err) => {
            crate::diagnostics::log(|| {
                format!("[voice-hetero] plugin load failed ({err}); falling back to CpuOnly")
            });
            return VoxCpmHtpBundle::cpu_only();
        }
    };

    let (ep, reason) = select_execution_profile(
        profile.npu,
        Ok(lib.info().hexagon_arch),
        true,
        false,
    );
    if !ep.offloads_loc_dit() {
        crate::diagnostics::log(|| {
            format!("[voice-hetero] profile selection declined HTP ({reason}); staying on CpuOnly")
        });
        return VoxCpmHtpBundle::cpu_only();
    }

    let init_perf = config.initial_perf_hint.to_abi();
    let health = Arc::new(AccelBackendHealth::new());
    let prefix = if is_v2 { "voxcpm2" } else { "voxcpm15" };
    let open = |subgraph_id: &str| {
        AccelSubgraphHandle::open_with_perf(
            Arc::clone(&lib),
            dir,
            cache_dir,
            model_fp,
            subgraph_id,
            init_perf,
        )
    };
    let open_optional = |enabled: bool, subgraph_id: &str, fallback_note: &str| {
        if !enabled {
            return None;
        }
        match open(subgraph_id) {
            Ok(handle) => Some(handle),
            Err(err) => {
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] optional subgraph `{subgraph_id}` unavailable ({err}); {fallback_note}"
                    )
                });
                None
            }
        }
    };

    let locdit_b1_id = format!("{prefix}.locdit.b1");
    let loc_dit_b1_handle = match open(&locdit_b1_id) {
        Ok(h) => h,
        Err(err) => {
            crate::diagnostics::log(|| {
                format!(
                    "[voice-hetero] subgraph `{locdit_b1_id}` open failed ({err}); falling back to CpuOnly"
                )
            });
            return VoxCpmHtpBundle::cpu_only();
        }
    };
    let loc_dit_b1: Arc<dyn PatchDiffusionSolver> = Arc::new(
        PluginLocDiTSolver::with_max_batch_and_health(
            loc_dit_b1_handle,
            model_fp,
            1,
            Arc::clone(&health),
        ),
    );

    let loc_dit_b4: Option<Arc<dyn PatchDiffusionSolver>> = open_optional(
        config.enable_batch4,
        &format!("{prefix}.locdit.b4"),
        "B=4 will loop B=1",
    )
    .map(|h| {
        Arc::new(PluginLocDiTSolver::with_max_batch_and_health(
            h,
            model_fp,
            4,
            Arc::clone(&health),
        )) as Arc<dyn PatchDiffusionSolver>
    });

    let loc_enc_b1: Option<Arc<dyn PatchEncoder>> = open_optional(
        config.enable_locenc,
        &format!("{prefix}.locenc.b1"),
        "LocEnc stays on CPU",
    )
    .map(|h| {
        Arc::new(PluginPatchEncoder::with_max_batch_and_health(
            h,
            model_fp,
            1,
            Arc::clone(&health),
        )) as Arc<dyn PatchEncoder>
    });

    let loc_enc_b4: Option<Arc<dyn PatchEncoder>> = open_optional(
        config.enable_locenc && config.enable_batch4,
        &format!("{prefix}.locenc.b4"),
        "B=4 LocEnc will fall back",
    )
    .map(|h| {
        Arc::new(PluginPatchEncoder::with_max_batch_and_health(
            h,
            model_fp,
            4,
            Arc::clone(&health),
        )) as Arc<dyn PatchEncoder>
    });

    // Declarative Full-NPU LM offload: only on native-W4A16 Hexagon SoCs (v73/v75/v79/v81)
    // when pure B=1 LocDiT + LocEnc are active and all 3 LM shards open cleanly (short-circuiting
    // on the first failure so unused shards are never loaded).
    let native_w4a16 = profile
        .npu
        .hexagon_capabilities()
        .is_some_and(|c| c.native_w4a16);
    let (ep, lm_backbone) = if is_v2
        && !config.enable_batch4
        && loc_enc_b1.is_some()
        && native_w4a16
        && config.enable_lm
    {
        let shards = open("voxcpm2.base_lm.p0").and_then(|p0| {
            open("voxcpm2.base_lm.p1")
                .and_then(|p1| open("voxcpm2.res_lm").map(|res| (p0, p1, res)))
        });
        match shards {
            Ok((p0, p1, res)) => {
                crate::diagnostics::log(|| format!(
                    "[voice-hetero] Full-NPU VoxCPM2 active on Hexagon v{hal_arch} (base_lm.p0 + base_lm.p1 + res_lm + locdit.b1 + locenc.b1)"
                ));
                let lm: Arc<dyn LmBackboneAccel> =
                    Arc::new(PluginLmBackbone::new(p0, p1, res, Arc::clone(&health)));
                (
                    ExecutionProfile::FullHtpVox2 {
                        hexagon_arch: hal_arch,
                    },
                    Some(lm),
                )
            }
            Err(first_err) => {
                crate::diagnostics::log(|| format!(
                    "[voice-hetero] optional Full-NPU LM shards unavailable ({first_err}); staying on {ep}"
                ));
                (ep, None)
            }
        }
    } else {
        (ep, None)
    };

    VoxCpmHtpBundle {
        profile: ep,
        loc_dit_b1: Some(loc_dit_b1),
        loc_dit_b4,
        loc_enc_b1,
        loc_enc_b4,
        lm_backbone,
        health,
    }
}

