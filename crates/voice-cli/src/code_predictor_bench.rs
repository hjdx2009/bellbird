//! 5-Layer `Code Predictor` Static Micro-Loop (`L <= 16` L1-Resident KV Cache).
//!
//! Architecture (identical for both `Qwen3-TTS-12Hz-0.6B` and `1.7B`):
//! - 5 Transformer layers: `H = 1024`, `I = 3072`, `heads = 16`, `kv_heads = 8`, `head_dim = 128`
//! - 15 sequential autoregressive steps per 80ms audio frame (187.5 steps/second)
//! - Sequence length strictly bounded to `L <= 16` (step 0 = Talker hidden + CB0, steps 1..15 = CB1..15)
//! - Zero heap allocations inside the 15-step micro-loop (`StaticArena` + pre-allocated L1 KV cache)
//! - Mixed precision: 5L backbone in repacked `Q4_0_G32` (KleidiAI `i8mm`/`SME2`/`sdot`),
//!   15 `lm_head`s in `Q8_0_G32` (`vocab = 2048`), norms in `FP32`.
//! - Supports both `Batch = 1` (首句 S1 流式) and `Batch = 4` (段内 S2..S5 并行)!

use std::time::Instant;

use voice_hal::arena::StaticArena;
use voice_hal::kleidiai::{KleidiCpuBackend, RepackedQ4Matrix};
use voice_hal::ops::{gqa_short_seq_attn, matmul_q8_g32, rmsnorm_batch, silu_mul, RopeTable};
use voice_hal::quant::CanonicalQ8G32;
use voice_hal::thread_pool::ClusterThreadPool;
use voice_hal::topology::IsaTier;

pub const CP_MAX_SEQ: usize = 16;

/// Architectural configuration of the Qwen3-TTS 5-layer Code Predictor.
#[derive(Debug, Clone, Copy)]
pub struct CodePredictorConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub num_steps: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

impl CodePredictorConfig {
    /// Exact official `Qwen3-TTS-12Hz` 5-layer Code Predictor dimensions (shared by 0.6B & 1.7B).
    pub const fn qwen3_tts_12hz_official() -> Self {
        Self {
            num_layers: 5,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_heads: 16,
            num_kv_heads: 8,
            head_dim: 128,
            vocab_size: 2048,
            num_steps: 15,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
        }
    }

    /// Compact config for fast unit-test FP32 numerical equivalence verification.
    #[cfg(test)]
    pub const fn tiny_test() -> Self {
        Self {
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 128,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            vocab_size: 64,
            num_steps: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
        }
    }

    pub const fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Total bytes of L1/L2-resident KV cache for `batch` parallel utterances (`L <= 16`).
    pub const fn kv_cache_bytes(&self, batch: usize) -> usize {
        // 2 (K & V) * batch * layers * CP_MAX_SEQ * kv_dim * sizeof(f32)
        2 * batch * self.num_layers * CP_MAX_SEQ * self.kv_dim() * 4
    }
}

/// Repacked weights for one Transformer layer of the Code Predictor.
pub struct CodePredictorLayerWeights {
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub q_proj: RepackedQ4Matrix,    // [q_dim, hidden]
    pub k_proj: RepackedQ4Matrix,    // [kv_dim, hidden]
    pub v_proj: RepackedQ4Matrix,    // [kv_dim, hidden]
    pub o_proj: RepackedQ4Matrix,    // [hidden, q_dim]
    pub gate_proj: RepackedQ4Matrix, // [intermediate, hidden]
    pub up_proj: RepackedQ4Matrix,   // [intermediate, hidden]
    pub down_proj: RepackedQ4Matrix, // [hidden, intermediate]
}

/// Full 5-layer Code Predictor static runner (repacked Q4 backbone + Q8_0 `lm_head`s).
pub struct CodePredictorRunner {
    pub cfg: CodePredictorConfig,
    pub backend: KleidiCpuBackend,
    pub layers: Vec<CodePredictorLayerWeights>,
    pub final_norm: Vec<f32>,
    pub lm_heads: Vec<CanonicalQ8G32>,    // [num_steps] of [vocab_size, hidden]
    pub codebook_embs: Vec<Vec<f32>>,     // [num_steps] of [vocab_size * hidden]
    pub rope: RopeTable,
}

/// Performance benchmark report for the 5-layer Code Predictor static micro-loop.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CodePredictorBenchReport {
    pub backend_name: &'static str,
    pub isa_tier: IsaTier,
    pub threads: usize,
    pub batch_size: usize,
    pub frames_run: usize,
    pub steps_per_frame: usize,
    pub total_ms: f64,
    pub ms_per_batch_frame: f64,
    pub ms_per_effective_frame: f64,
    pub cp_effective_rtf: f64,
    pub backbone_weight_mb: f64,
    pub kv_cache_kb: f64,
    pub sample_codes: Vec<u16>,
}

impl CodePredictorRunner {
    /// Synthesize deterministic realistic-scale weights for benchmarking and verification.
    pub fn synthetic(cfg: CodePredictorConfig, isa: IsaTier) -> Result<Self, String> {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_mat = |rows: usize, cols: usize, scale: f32| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * cols];
            for v in &mut out {
                // Xorshift64* deterministic pseudo-random in [-scale, +scale]
                seed ^= seed >> 12;
                seed ^= seed << 25;
                seed ^= seed >> 27;
                let r = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let u = ((r >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                *v = u * scale;
            }
            out
        };

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let w_scale = (1.0f32 / (h as f32).sqrt()) * 0.5;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            layers.push(CodePredictorLayerWeights {
                input_norm: vec![1.0f32; h],
                post_attn_norm: vec![1.0f32; h],
                q_proj: RepackedQ4Matrix::quantize_and_repack(isa, &next_mat(qd, h, w_scale), qd, h, None)?,
                k_proj: RepackedQ4Matrix::quantize_and_repack(isa, &next_mat(kvd, h, w_scale), kvd, h, None)?,
                v_proj: RepackedQ4Matrix::quantize_and_repack(isa, &next_mat(kvd, h, w_scale), kvd, h, None)?,
                o_proj: RepackedQ4Matrix::quantize_and_repack(isa, &next_mat(h, qd, w_scale), h, qd, None)?,
                gate_proj: RepackedQ4Matrix::quantize_and_repack(isa, &next_mat(inter, h, w_scale), inter, h, None)?,
                up_proj: RepackedQ4Matrix::quantize_and_repack(isa, &next_mat(inter, h, w_scale), inter, h, None)?,
                down_proj: RepackedQ4Matrix::quantize_and_repack(
                    isa,
                    &next_mat(h, inter, (1.0 / (inter as f32).sqrt()) * 0.5),
                    h,
                    inter,
                    None,
                )?,
            });
        }

        let mut lm_heads = Vec::with_capacity(cfg.num_steps);
        let mut codebook_embs = Vec::with_capacity(cfg.num_steps);
        for _ in 0..cfg.num_steps {
            let head_f32 = next_mat(cfg.vocab_size, h, w_scale);
            lm_heads.push(CanonicalQ8G32::quantize_from_f32(&head_f32, cfg.vocab_size, h, 32));
            codebook_embs.push(next_mat(cfg.vocab_size, h, 0.2));
        }

        Ok(Self {
            cfg,
            backend: KleidiCpuBackend::new(isa),
            layers,
            final_norm: vec![1.0f32; h],
            lm_heads,
            codebook_embs,
            rope: RopeTable::new(cfg.head_dim, CP_MAX_SEQ, cfg.rope_theta),
        })
    }

    pub fn backbone_weight_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.q_proj.data.len()
                    + l.k_proj.data.len()
                    + l.v_proj.data.len()
                    + l.o_proj.data.len()
                    + l.gate_proj.data.len()
                    + l.up_proj.data.len()
                    + l.down_proj.data.len()
            })
            .sum()
    }

    /// Execute one complete 15-step acoustic frame prediction for `batch` utterances
    /// with ZERO heap allocation inside the micro-loop!
    ///
    /// `talker_hidden`: `[batch, hidden_size]` input conditioning from Talker + CB0.
    /// `out_codes`: `[batch, num_steps]` sampled discrete codebook tokens (CB1..CB15).
    pub fn predict_frame_static(
        &self,
        pool: &ClusterThreadPool,
        arena: &mut StaticArena,
        batch: usize,
        talker_hidden: &[f32],
        out_codes: &mut [u16],
    ) {
        let cfg = self.cfg;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        debug_assert_eq!(talker_hidden.len(), batch * h);
        debug_assert_eq!(out_codes.len(), batch * cfg.num_steps);
        debug_assert!(cfg.num_steps <= CP_MAX_SEQ);

        let frame_cp = arena.checkpoint();
        {
            // Pre-allocate static L1/L2 KV Cache and step scratch once per frame (zero malloc!)
            let kv_per_layer = CP_MAX_SEQ * kvd;
            let kv_per_batch = cfg.num_layers * kv_per_layer;
            let k_cache = arena.alloc_f32(batch * kv_per_batch);
            let v_cache = arena.alloc_f32(batch * kv_per_batch);

            let x = arena.alloc_f32(batch * h);
            x.copy_from_slice(talker_hidden);
            let norm_buf = arena.alloc_f32(batch * h);
            let q_buf = arena.alloc_f32(batch * qd);
            let k_buf = arena.alloc_f32(batch * kvd);
            let v_buf = arena.alloc_f32(batch * kvd);
            let attn_out = arena.alloc_f32(batch * qd);
            let o_buf = arena.alloc_f32(batch * h);
            let gate_buf = arena.alloc_f32(batch * inter);
            let up_buf = arena.alloc_f32(batch * inter);
            let swiglu_buf = arena.alloc_f32(batch * inter);
            let logits_buf = arena.alloc_f32(batch * cfg.vocab_size);

            // Remaining arena space is used by `KleidiCpuBackend` for transient packed LHS!
            for step in 0..cfg.num_steps {
                let seq_len = step + 1;

                for (layer_idx, layer) in self.layers.iter().enumerate() {
                    // 1. Pre-attention RMSNorm
                    rmsnorm_batch(x, &layer.input_norm, h, cfg.rms_norm_eps, norm_buf);

                    // 2. Q / K / V projections via KleidiAI repacked Q4_0_G32
                    self.backend
                        .matmul_q4_g32(pool, arena, batch, norm_buf, layer.q_proj.as_view(), q_buf);
                    self.backend
                        .matmul_q4_g32(pool, arena, batch, norm_buf, layer.k_proj.as_view(), k_buf);
                    self.backend
                        .matmul_q4_g32(pool, arena, batch, norm_buf, layer.v_proj.as_view(), v_buf);

                    // 3. Per-batch RoPE + KV Cache write + branchless L<=16 L1-resident GQA Attention
                    for b in 0..batch {
                        let q_b = &mut q_buf[b * qd..(b + 1) * qd];
                        let k_b = &mut k_buf[b * kvd..(b + 1) * kvd];
                        let v_b = &v_buf[b * kvd..(b + 1) * kvd];
                        self.rope.apply_inplace(q_b, cfg.num_heads, step);
                        self.rope.apply_inplace(k_b, cfg.num_kv_heads, step);

                        let layer_kv_base = b * kv_per_batch + layer_idx * kv_per_layer;
                        let step_kv_off = layer_kv_base + step * kvd;
                        k_cache[step_kv_off..step_kv_off + kvd].copy_from_slice(k_b);
                        v_cache[step_kv_off..step_kv_off + kvd].copy_from_slice(v_b);

                        gqa_short_seq_attn(
                            q_b,
                            &k_cache[layer_kv_base..layer_kv_base + seq_len * kvd],
                            &v_cache[layer_kv_base..layer_kv_base + seq_len * kvd],
                            seq_len,
                            cfg.num_heads,
                            cfg.num_kv_heads,
                            cfg.head_dim,
                            &mut attn_out[b * qd..(b + 1) * qd],
                        );
                    }

                    // 4. Output projection + residual add
                    self.backend
                        .matmul_q4_g32(pool, arena, batch, attn_out, layer.o_proj.as_view(), o_buf);
                    for i in 0..batch * h {
                        x[i] += o_buf[i];
                    }

                    // 5. Post-attention RMSNorm + SwiGLU MLP + residual add
                    rmsnorm_batch(x, &layer.post_attn_norm, h, cfg.rms_norm_eps, norm_buf);
                    self.backend.matmul_q4_g32(
                        pool,
                        arena,
                        batch,
                        norm_buf,
                        layer.gate_proj.as_view(),
                        gate_buf,
                    );
                    self.backend.matmul_q4_g32(
                        pool,
                        arena,
                        batch,
                        norm_buf,
                        layer.up_proj.as_view(),
                        up_buf,
                    );
                    silu_mul(gate_buf, up_buf, swiglu_buf);
                    self.backend.matmul_q4_g32(
                        pool,
                        arena,
                        batch,
                        swiglu_buf,
                        layer.down_proj.as_view(),
                        o_buf,
                    );
                    for i in 0..batch * h {
                        x[i] += o_buf[i];
                    }
                }

                // 6. Final RMSNorm + step-specific Q8_0 `lm_head[step]` + greedy argmax sample
                rmsnorm_batch(x, &self.final_norm, h, cfg.rms_norm_eps, norm_buf);
                matmul_q8_g32(pool, batch, norm_buf, &self.lm_heads[step], logits_buf);

                for b in 0..batch {
                    let row_logits = &logits_buf[b * cfg.vocab_size..(b + 1) * cfg.vocab_size];
                    let mut best_id = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    for (idx, &val) in row_logits.iter().enumerate() {
                        if val > best_val {
                            best_val = val;
                            best_id = idx;
                        }
                    }
                    out_codes[b * cfg.num_steps + step] = best_id as u16;

                    // Feed sampled token embedding into next step `x`
                    if step + 1 < cfg.num_steps {
                        let emb = &self.codebook_embs[step][best_id * h..(best_id + 1) * h];
                        x[b * h..(b + 1) * h].copy_from_slice(emb);
                    }
                }
            }
        }
        arena.restore(frame_cp);
    }

    /// Run a timed micro-benchmark of the 5-layer Code Predictor static micro-loop.
    pub fn benchmark(
        &self,
        pool: &ClusterThreadPool,
        batch_size: usize,
        warmup_frames: usize,
        measure_frames: usize,
    ) -> CodePredictorBenchReport {
        let arena_bytes = self.cfg.kv_cache_bytes(batch_size) + 16 * 1024 * 1024;
        let mut arena = StaticArena::new(arena_bytes);
        let input: Vec<f32> = (0..batch_size * self.cfg.hidden_size)
            .map(|i| ((i as f32 * 0.017).sin()) * 0.3)
            .collect();
        let mut codes = vec![0u16; batch_size * self.cfg.num_steps];

        for _ in 0..warmup_frames {
            self.predict_frame_static(pool, &mut arena, batch_size, &input, &mut codes);
        }
        let t0 = Instant::now();
        for _ in 0..measure_frames {
            self.predict_frame_static(pool, &mut arena, batch_size, &input, &mut codes);
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_batch_frame = total_ms / (measure_frames.max(1) as f64);
        let ms_per_effective_frame = ms_per_batch_frame / (batch_size.max(1) as f64);
        // 12.5 Hz => 80.0 ms audio per frame
        let cp_effective_rtf = ms_per_effective_frame / 80.0;

        CodePredictorBenchReport {
            backend_name: self.backend.name(),
            isa_tier: self.backend.isa_tier(),
            threads: pool.num_threads(),
            batch_size,
            frames_run: measure_frames,
            steps_per_frame: self.cfg.num_steps,
            total_ms,
            ms_per_batch_frame,
            ms_per_effective_frame,
            cp_effective_rtf,
            backbone_weight_mb: self.backbone_weight_bytes() as f64 / (1024.0 * 1024.0),
            kv_cache_kb: self.cfg.kv_cache_bytes(batch_size) as f64 / 1024.0,
            sample_codes: codes[..self.cfg.num_steps.min(codes.len())].to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::thread_pool::ClusterRole;
    use voice_hal::topology::DeviceProfile;

    #[test]
    fn code_predictor_static_micro_loop_b1_and_b4_consistency() {
        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
        let cfg = CodePredictorConfig::tiny_test();
        let runner = CodePredictorRunner::synthetic(cfg, profile.isa_tier).expect("runner");
        let mut arena = StaticArena::new(4 * 1024 * 1024);

        let inp1: Vec<f32> = (0..cfg.hidden_size).map(|i| (i as f32 * 0.05).cos()).collect();
        let mut codes_b1 = vec![0u16; cfg.num_steps];
        runner.predict_frame_static(&pool, &mut arena, 1, &inp1, &mut codes_b1);
        assert_eq!(arena.used_bytes(), 0, "arena must reset cleanly with zero leaks");

        // Repeat same input across Batch=4: every lane in Batch=4 must produce identical codes to Batch=1!
        let mut inp4 = Vec::with_capacity(4 * cfg.hidden_size);
        for _ in 0..4 {
            inp4.extend_from_slice(&inp1);
        }
        let mut codes_b4 = vec![0u16; 4 * cfg.num_steps];
        runner.predict_frame_static(&pool, &mut arena, 4, &inp4, &mut codes_b4);
        assert_eq!(arena.used_bytes(), 0);

        for b in 0..4 {
            assert_eq!(
                &codes_b4[b * cfg.num_steps..(b + 1) * cfg.num_steps],
                &codes_b1[..],
                "Batch=4 lane {b} diverged from Batch=1!"
            );
        }
    }
}
