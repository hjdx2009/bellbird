//! Shared tap order for whole-sentence and incremental convolution.
//! History contains input rows carried over from the previous chunk.
use super::{ClusterThreadPool, Conv1dWeights, TransConv1dWeights, WeightScratch};
use voice_hal::ops::{quantize_rows_i8, sgemm_nt_f32_f16, sgemm_nt_w8a8};

#[derive(Clone, Copy)]
pub(super) enum PackedTaps<'a> {
    Fp16(&'a [u16]),
    Int8 {
        weights: &'a [i8],
        scales: &'a [f32],
    },
}

struct TapProduct<'a> {
    pool: &'a ClusterThreadPool,
    taps: PackedTaps<'a>,
    input: &'a [f32],
    scratch: &'a WeightScratch,
    bias: &'a [f32],
    cin: usize,
    rows: usize,
    history: usize,
}

impl<'a> TapProduct<'a> {
    fn new(
        pool: &'a ClusterThreadPool,
        taps: PackedTaps<'a>,
        input: &'a [f32],
        cin: usize,
        bias: &'a [f32],
        history: usize,
        scratch: &'a mut WeightScratch,
    ) -> Self {
        let rows = input.len() / cin;
        if matches!(taps, PackedTaps::Int8 { .. }) {
            scratch.a_q8_buf.resize(input.len(), 0);
            scratch.a_sc_buf.resize(rows, 0.);
            quantize_rows_i8(
                pool,
                rows,
                cin,
                input,
                &mut scratch.a_q8_buf,
                &mut scratch.a_sc_buf,
            );
        }
        Self {
            pool,
            taps,
            input,
            scratch,
            bias,
            cin,
            rows: rows - history,
            history,
        }
    }

    /// Without history the first 'lag' rows have no input. With history the
    /// same tap reads earlier rows and contributes to the entire output.
    fn tap(&self, k: usize, lag: usize, out: &mut [f32], stride: usize, add: bool) {
        let skip = lag.saturating_sub(self.history);
        if skip >= self.rows {
            return;
        }
        let start = self.history.saturating_sub(lag);
        let m = self.rows - skip;
        let n = self.bias.len();
        let cin = self.cin;
        let input = start * cin..(start + m) * cin;
        let weight = k * n * cin..(k + 1) * n * cin;
        let bias = (lag == 0).then_some(self.bias);
        let beta = if lag == 0 && !add { 0. } else { 1. };
        let dst = &mut out[skip * stride..];
        match self.taps {
            PackedTaps::Fp16(weights) => sgemm_nt_f32_f16(
                self.pool,
                m,
                n,
                cin,
                &self.input[input],
                cin,
                &weights[weight],
                cin,
                bias,
                dst,
                stride,
                beta,
            ),
            PackedTaps::Int8 { weights, scales } => sgemm_nt_w8a8(
                self.pool,
                m,
                n,
                cin,
                &self.scratch.a_q8_buf[input],
                &self.scratch.a_sc_buf[start..start + m],
                &weights[weight],
                &scales[k * n..(k + 1) * n],
                bias,
                dst,
                stride,
                beta,
            ),
        }
    }
}

impl PackedTaps<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convolve(
        self,
        pool: &ClusterThreadPool,
        input: &[f32],
        conv: &Conv1dWeights<'_>,
        dilation: usize,
        history: usize,
        scratch: &mut WeightScratch,
        out: &mut [f32],
        add: bool,
    ) {
        let product = TapProduct::new(pool, self, input, conv.c_in, &conv.bias, history, scratch);
        for k in (0..conv.kernel).rev() {
            product.tap(k, (conv.kernel - 1 - k) * dilation, out, conv.c_out, add);
        }
    }

    pub(super) fn transpose(
        self,
        pool: &ClusterThreadPool,
        input: &[f32],
        conv: &TransConv1dWeights<'_>,
        history: usize,
        scratch: &mut WeightScratch,
        out: &mut [f32],
    ) {
        let product = TapProduct::new(pool, self, input, conv.c_in, &conv.bias, history, scratch);
        for phase in 0..conv.stride {
            let dst = &mut out[phase * conv.c_out..];
            for (lag, k) in (phase..conv.kernel).step_by(conv.stride).enumerate() {
                product.tap(k, lag, dst, conv.stride * conv.c_out, false);
            }
        }
    }
}
