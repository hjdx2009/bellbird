//! Real `Qwen3-TTS-12Hz-1.7B-CustomVoice` Autoregressive Engine:
//! - 28-layer Talker (`H=2048, I=6144, heads=16, kv_heads=8, head_dim=128`, QK-Norm, RoPE `theta=1e6`)
//! - 5-layer Code Predictor (`H=1024, I=3072, heads=16, kv_heads=8, head_dim=128`, QK-Norm, `L<=16`)
//! - Zero-copy weights directly from `mmap`'d `.qtts` (`F16` text_embedding, `Q8_0_G32` sensitive/head/embed)
//!   and `mmap`'d `.repack` (`Q4_0_G32` Arm KleidiAI `SME2`/`i8mm`/`dotprod` or portable fallback).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use voice_contract::{CancelToken, TtsError};
use voice_hal::ops::{
    gqa_short_seq_attn, matmul_q8_g32_view, rmsnorm, rmsnorm_batch, rmsnorm_inplace, silu_mul,
    RopeTable,
};
use voice_hal::quant::{f16_to_f32, CanonicalQ8G32View, QuantDType};
use voice_hal::{
    ClusterThreadPool, IsaTier, KleidiCpuBackend, RepackCache, RepackedQ4View, StaticArena,
};

use crate::qtts_format::QttsContainer;
use crate::qwen3_tokenizer::Qwen3Tokenizer;

/// Official Qwen3-TTS-12Hz codec control token IDs (from `config.json`).
pub const CODEC_VOCAB_AUDIO_LIMIT: u32 = 2048;
pub const CODEC_PAD_ID: u32 = 2148;
pub const CODEC_BOS_ID: u32 = 2149;
pub const CODEC_EOS_ID: u32 = 2150;
pub const CODEC_THINK_ID: u32 = 2154;
pub const CODEC_NOTHINK_ID: u32 = 2155;
pub const CODEC_THINK_BOS_ID: u32 = 2156;
pub const CODEC_THINK_EOS_ID: u32 = 2157;

pub const NUM_CODEBOOKS: usize = 16;
/// Maximum simultaneous sentences per AR batch (SM8750 KleidiAI `i8mm` 4×8 TinyGEMM sweet spot).
pub const MAX_AR_BATCH_SIZE: usize = 4;
const CP_MAX_SEQ: usize = 16;
const DEFAULT_RMS_EPS: f32 = 1e-6;
const DEFAULT_ROPE_THETA: f32 = 1_000_000.0;
const PREFILL_CHUNK: usize = 32;

/// Generation parameters for `Qwen3ArEngine::generate_codes`.
#[derive(Debug, Clone)]
pub struct ArGenerateConfig {
    pub text: String,
    pub speaker: String,
    pub language: String,
    pub max_frames: usize,
    pub min_frames: usize,
    /// `true` matches official `generate_custom_voice(..., non_streaming_mode=True)`.
    /// `false` feeds text tokens one-by-one alongside codec frames (streaming text mode).
    pub non_streaming_mode: bool,
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub subtalker_do_sample: bool,
    pub subtalker_temperature: f32,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub seed: u64,
}

impl Default for ArGenerateConfig {
    fn default() -> Self {
        Self {
            text: String::new(),
            speaker: "uncle_fu".to_string(),
            language: "chinese".to_string(),
            max_frames: 80,
            min_frames: 2,
            non_streaming_mode: true,
            do_sample: true,
            // Audiobook-calibrated sampling: keeps natural prosody while preventing
            // dramatic delivery swings & acoustic timbre drift across sentences.
            temperature: 0.60,
            top_k: 24,
            top_p: 0.82,
            repetition_penalty: 1.05,
            subtalker_do_sample: true,
            subtalker_temperature: 0.40,
            subtalker_top_k: 16,
            subtalker_top_p: 0.80,
            seed: 42,
        }
    }
}

/// Detailed per-stage latency breakdown for AR generation.
#[derive(Debug, Clone, Default)]
pub struct ArTimingStats {
    pub text_token_count: usize,
    pub prefill_tokens: usize,
    pub frames_generated: usize,
    pub prefill_ms: f64,
    pub talker_decode_ms: f64,
    pub cp_total_ms: f64,
    pub total_ms: f64,
}

impl ArTimingStats {
    pub fn talker_ms_per_frame(&self) -> f64 {
        if self.frames_generated == 0 {
            0.0
        } else {
            self.talker_decode_ms / self.frames_generated as f64
        }
    }

    pub fn cp_ms_per_frame(&self) -> f64 {
        if self.frames_generated == 0 {
            0.0
        } else {
            self.cp_total_ms / self.frames_generated as f64
        }
    }

    pub fn total_ms_per_frame(&self) -> f64 {
        if self.frames_generated == 0 {
            0.0
        } else {
            (self.talker_decode_ms + self.cp_total_ms) / self.frames_generated as f64
        }
    }

    /// Real-time factor for steady-state AR decoding (12.5 Hz => 80 ms audio per frame).
    pub fn steady_ar_rtf(&self) -> f64 {
        self.total_ms_per_frame() / 80.0
    }
}

/// Streaming event emitted during batched AR synthesis (`B = 1..=4`).
pub enum BatchStreamEvent<'a> {
    /// A newly generated 12.5 Hz RVQ frame for `lane_idx`.
    Frame(usize, [u16; NUM_CODEBOOKS]),
    /// `lane_idx` reached `CODEC_EOS_ID` or `max_frames`; slice contains all generated frames.
    LaneComplete(usize, &'a [[u16; NUM_CODEBOOKS]]),
}

/// Output of `Qwen3ArEngine::generate_codes`: `[T, 16]` RVQ codes ready for `Code2Wav`.
#[derive(Debug, Clone)]
pub struct ArGenerateOutput {
    pub frames: Vec<[u16; NUM_CODEBOOKS]>,
    pub stopped_by_eos: bool,
    pub text_tokens: Vec<u32>,
    pub speaker_id: Option<u32>,
    pub language_id: Option<u32>,
    pub timing: ArTimingStats,
}

/// Zero-copy linear weight dispatch (`Q4_0_G32` from `.repack` or `Q8_0_G32` from `.qtts`).
#[derive(Clone, Copy)]
enum LinearWeight<'a> {
    Q4(RepackedQ4View<'a>),
    Q8(CanonicalQ8G32View<'a>),
}

impl<'a> LinearWeight<'a> {
    fn matches(&self, rows: usize, cols: usize) -> bool {
        let k = match self {
            Self::Q4(v) => v.k,
            Self::Q8(v) => v.k,
        };
        self.n() == rows && k == cols && rows > 0 && cols > 0
    }

    #[inline]
    fn n(&self) -> usize {
        match self {
            Self::Q4(v) => v.n,
            Self::Q8(v) => v.n,
        }
    }

    #[inline]
    fn matmul(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) {
        match *self {
            Self::Q4(v) => backend.matmul_q4_g32(pool, arena, m, lhs, v, dst),
            Self::Q8(v) => matmul_q8_g32_view(pool, m, lhs, v, dst),
        }
    }
}

/// Zero-copy embedding table (`F16` for `text_embedding`, `Q8_0_G32` for `codec_embedding`).
#[derive(Clone, Copy)]
enum EmbeddingTable<'a> {
    F16 {
        rows: usize,
        dim: usize,
        bytes: &'a [u8],
    },
    Q8(CanonicalQ8G32View<'a>),
}

impl<'a> EmbeddingTable<'a> {
    #[inline]
    fn rows(&self) -> usize {
        match self {
            Self::F16 { rows, .. } => *rows,
            Self::Q8(v) => v.n,
        }
    }

    #[inline]
    fn dim(&self) -> usize {
        match self {
            Self::F16 { dim, .. } => *dim,
            Self::Q8(v) => v.k,
        }
    }

    #[inline]
    fn lookup(&self, idx: usize, dst: &mut [f32]) {
        debug_assert!(idx < self.rows());
        debug_assert_eq!(dst.len(), self.dim());
        match *self {
            Self::F16 { dim, bytes, .. } => {
                let start = idx * dim * 2;
                let row_bytes = &bytes[start..start + dim * 2];
                for (i, chunk) in row_bytes.chunks_exact(2).enumerate() {
                    dst[i] = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            Self::Q8(v) => v.dequantize_row(idx, dst),
        }
    }

    #[inline]
    fn add_lookup(&self, idx: usize, dst: &mut [f32]) {
        debug_assert!(idx < self.rows());
        debug_assert_eq!(dst.len(), self.dim());
        match *self {
            Self::F16 { dim, bytes, .. } => {
                let start = idx * dim * 2;
                let row_bytes = &bytes[start..start + dim * 2];
                for (i, chunk) in row_bytes.chunks_exact(2).enumerate() {
                    dst[i] += f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            Self::Q8(v) => v.add_dequantized_row(idx, dst),
        }
    }
}

struct DecoderLayerWeights<'a> {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q_proj: LinearWeight<'a>,
    k_proj: LinearWeight<'a>,
    v_proj: LinearWeight<'a>,
    o_proj: LinearWeight<'a>,
    gate_proj: LinearWeight<'a>,
    up_proj: LinearWeight<'a>,
    down_proj: LinearWeight<'a>,
}

/// Validate the shared dimensions before deriving head counts or building RoPE.
fn validate_decoder_layers(layers: &[DecoderLayerWeights<'_>], name: &str) -> Result<(), TtsError> {
    let first = layers
        .first()
        .ok_or_else(|| TtsError::InvalidModel(format!("empty {name}")))?;
    let h = first.input_norm.len();
    let d = first.q_norm.len();
    let q = first.q_proj.n();
    let kv = first.k_proj.n();
    let inter = first.gate_proj.n();
    if d == 0 || d % 2 != 0 || q == 0 || kv == 0 || kv % d != 0 || q % kv != 0 {
        return Err(TtsError::InvalidModel(format!(
            "invalid {name} GQA q={q}, kv={kv}, head_dim={d}"
        )));
    }
    for (i, l) in layers.iter().enumerate() {
        if l.input_norm.len() != h
            || l.post_attn_norm.len() != h
            || l.q_norm.len() != d
            || l.k_norm.len() != d
            || !l.q_proj.matches(q, h)
            || !l.k_proj.matches(kv, h)
            || !l.v_proj.matches(kv, h)
            || !l.o_proj.matches(h, q)
            || !l.gate_proj.matches(inter, h)
            || !l.up_proj.matches(inter, h)
            || !l.down_proj.matches(h, inter)
        {
            return Err(TtsError::InvalidModel(format!(
                "inconsistent {name} layer {i}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_layer_indices(
    container: &QttsContainer,
    prefix: &str,
    count: usize,
) -> Result<(), TtsError> {
    for entry in &container.tensors {
        if let Some(suffix) = entry.name.strip_prefix(prefix) {
            if suffix
                .split('.')
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .is_none_or(|i| i >= count)
            {
                return Err(TtsError::InvalidModel(format!(
                    "unexpected layer tensor {}",
                    entry.name
                )));
            }
        }
    }
    Ok(())
}

struct TextProjectionWeights<'a> {
    fc1_w: LinearWeight<'a>,
    fc1_b: Vec<f32>,
    fc2_w: LinearWeight<'a>,
    fc2_b: Vec<f32>,
}

struct CodePredictorWeights<'a> {
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    num_steps: usize,
    small_to_mtp_w: Option<LinearWeight<'a>>,
    small_to_mtp_b: Option<Vec<f32>>,
    layers: Vec<DecoderLayerWeights<'a>>,
    final_norm: Vec<f32>,
    lm_heads: Vec<LinearWeight<'a>>,
    codec_embeddings: Vec<EmbeddingTable<'a>>,
    rope: RopeTable,
}

/// Model dimensions discovered directly from `.qtts` tensor shapes.
#[derive(Debug, Clone, Copy)]
pub struct Qwen3ArDims {
    pub talker_layers: usize,
    pub talker_hidden: usize,
    pub talker_intermediate: usize,
    pub talker_heads: usize,
    pub talker_kv_heads: usize,
    pub talker_head_dim: usize,
    pub talker_codec_vocab: usize,
    pub cp_layers: usize,
    pub cp_hidden: usize,
    pub cp_intermediate: usize,
    pub cp_heads: usize,
    pub cp_kv_heads: usize,
    pub cp_head_dim: usize,
    pub cp_vocab: usize,
    pub cp_steps: usize,
}

/// Cached head-major KV snapshot for a speaker/language fixed prompt prefix (`0..prefix_tokens`),
/// eliminating redundant Talker prefill on every subsequent sentence & warm synthesis call.
pub struct PrefixKvSnapshot {
    prefix_tokens: usize,
    k_layers: Vec<Vec<f32>>, // [layer][kv_head * prefix_tokens * head_dim]
    v_layers: Vec<Vec<f32>>, // [layer][kv_head * prefix_tokens * head_dim]
}

/// Persistent process-wide AR state shared across `Qwen3TtsPipeline::synthesize_stream` calls
/// so 45K BPE tokenizer parsing and speaker/language Prefix KV caches survive every utterance.
pub struct Qwen3ArSharedCache {
    pub tokenizer: Arc<Qwen3Tokenizer>,
    prefix_kv_cache: Arc<Mutex<HashMap<(Option<u32>, Option<u32>), Arc<PrefixKvSnapshot>>>>,
}

impl Qwen3ArSharedCache {
    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        Ok(Self {
            tokenizer: Arc::new(Qwen3Tokenizer::from_qtts(container)?),
            prefix_kv_cache: Arc::new(Mutex::new(HashMap::new())),
        })
    }
}

/// One idle B=1 slot per bound model. Keep short utterances only. Keys and
/// values are cleared before reuse even when the next request has a different
/// stride. No lock is held during inference, cancellation or a PCM callback.
#[derive(Default)]
struct TalkerWorkspace {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl TalkerWorkspace {
    const LIMIT: usize = 32 * 1024 * 1024;

    fn reset(&mut self, layers: usize, elements: usize) {
        for tables in [&mut self.keys, &mut self.values] {
            tables.resize_with(layers, Vec::new);
            for layer in tables {
                layer.clear();
                layer.reserve_exact(elements);
                layer.resize(elements, 0.0);
            }
        }
    }

    fn retained_bytes(&self) -> usize {
        self.keys.iter().chain(&self.values).map(|v| v.capacity() * std::mem::size_of::<f32>()).sum()
    }
}

/// Zero-copy `Qwen3-TTS-12Hz-1.7B-CustomVoice` AR engine borrowing weights directly from
/// `QttsContainer` (`mmap`) and `RepackCache` (`mmap`).
pub struct Qwen3ArEngine<'a> {
    idle_talker: Mutex<Option<TalkerWorkspace>>,
    pub(crate) thermal_status: Option<Arc<std::sync::atomic::AtomicU8>>,
    pub dims: Qwen3ArDims,
    pub tokenizer: Arc<Qwen3Tokenizer>,
    backend: KleidiCpuBackend,
    text_embedding: EmbeddingTable<'a>,
    text_projection: TextProjectionWeights<'a>,
    talker_codec_embedding: EmbeddingTable<'a>,
    talker_codec_head: LinearWeight<'a>,
    talker_layers: Vec<DecoderLayerWeights<'a>>,
    talker_final_norm: Vec<f32>,
    cp: CodePredictorWeights<'a>,
    speaker_ids: HashMap<String, u32>,
    language_ids: HashMap<String, u32>,
    prefix_kv_cache: Arc<Mutex<HashMap<(Option<u32>, Option<u32>), Arc<PrefixKvSnapshot>>>>,
}

impl<'a> Qwen3ArEngine<'a> {
    /// Load the real 1.7B Talker + 5L Code Predictor + BPE Tokenizer zero-copy from `.qtts` & `.repack`.
    pub fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
    ) -> Result<Self, TtsError> {
        let shared = Qwen3ArSharedCache::from_qtts(container)?;
        Self::load_with_shared(container, repack, isa, &shared)
    }

    /// Zero-parse load reusing a persistent `Qwen3ArSharedCache` (tokenizer + Prefix KV cache).
    pub fn load_with_shared(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &Qwen3ArSharedCache,
    ) -> Result<Self, TtsError> {
        let tokenizer = Arc::clone(&shared.tokenizer);
        let text_embedding = load_embedding(container, "talker.model.text_embedding.weight")?;
        let talker_codec_embedding =
            load_embedding(container, "talker.model.codec_embedding.weight")?;
        let talker_codec_head = load_linear(container, repack, "talker.codec_head.weight")?;
        let talker_final_norm = container.tensor_f32_vec("talker.model.norm.weight")?;

        let text_projection = TextProjectionWeights {
            fc1_w: load_linear(container, repack, "talker.text_projection.linear_fc1.weight")?,
            fc1_b: container.tensor_f32_vec("talker.text_projection.linear_fc1.bias")?,
            fc2_w: load_linear(container, repack, "talker.text_projection.linear_fc2.weight")?,
            fc2_b: container.tensor_f32_vec("talker.text_projection.linear_fc2.bias")?,
        };

        // Discover Talker layer count from tensor index (28 for official 1.7B / 0.6B).
        let mut talker_layers = Vec::new();
        loop {
            let prefix = format!("talker.model.layers.{}", talker_layers.len());
            if container
                .tensor_bytes(&format!("{prefix}.input_layernorm.weight"))
                .is_none()
            {
                break;
            }
            talker_layers.push(load_decoder_layer(container, repack, &prefix)?);
        }
        if talker_layers.is_empty() {
            return Err(TtsError::InvalidModel(
                "no talker.model.layers.* found in .qtts".into(),
            ));
        }

        check_layer_indices(container, "talker.model.layers.", talker_layers.len())?;
        validate_decoder_layers(&talker_layers, "Talker")?;
        let t0 = &talker_layers[0];
        let talker_hidden = t0.input_norm.len();
        let talker_head_dim = t0.q_norm.len();
        let talker_heads = t0.q_proj.n() / talker_head_dim;
        let talker_kv_heads = t0.k_proj.n() / talker_head_dim;
        let talker_intermediate = t0.gate_proj.n();
        let talker_codec_vocab = talker_codec_head.n();

        // Discover Code Predictor layers (5 for official Qwen3-TTS-12Hz).
        let mut cp_layers = Vec::new();
        loop {
            let prefix = format!("talker.code_predictor.model.layers.{}", cp_layers.len());
            if container
                .tensor_bytes(&format!("{prefix}.input_layernorm.weight"))
                .is_none()
            {
                break;
            }
            cp_layers.push(load_decoder_layer(container, repack, &prefix)?);
        }
        if cp_layers.is_empty() {
            return Err(TtsError::InvalidModel(
                "no talker.code_predictor.model.layers.* found in .qtts".into(),
            ));
        }

        check_layer_indices(
            container,
            "talker.code_predictor.model.layers.",
            cp_layers.len(),
        )?;
        validate_decoder_layers(&cp_layers, "Code Predictor")?;
        let cp0 = &cp_layers[0];
        let cp_hidden = cp0.input_norm.len();
        let cp_head_dim = cp0.q_norm.len();
        let cp_heads = cp0.q_proj.n() / cp_head_dim;
        let cp_kv_heads = cp0.k_proj.n() / cp_head_dim;
        let cp_intermediate = cp0.gate_proj.n();
        let cp_final_norm =
            container.tensor_f32_vec("talker.code_predictor.model.norm.weight")?;

        let (small_to_mtp_w, small_to_mtp_b) = if container
            .tensor_bytes("talker.code_predictor.small_to_mtp_projection.weight")
            .is_some()
        {
            let w = load_linear(
                container,
                repack,
                "talker.code_predictor.small_to_mtp_projection.weight",
            )?;
            let bias_name = "talker.code_predictor.small_to_mtp_projection.bias";
            let b = container
                .tensor_bytes(bias_name)
                .map(|_| container.tensor_f32_vec(bias_name))
                .transpose()?;
            (Some(w), b)
        } else {
            (None, None)
        };

        let mut lm_heads = Vec::with_capacity(NUM_CODEBOOKS - 1);
        let mut codec_embeddings = Vec::with_capacity(NUM_CODEBOOKS - 1);
        for i in 0..(NUM_CODEBOOKS - 1) {
            let h_name = format!("talker.code_predictor.lm_head.{i}.weight");
            let e_name = format!("talker.code_predictor.model.codec_embedding.{i}.weight");
            if container.tensor_bytes(&h_name).is_none() {
                break;
            }
            lm_heads.push(load_linear(container, repack, &h_name)?);
            codec_embeddings.push(load_embedding(container, &e_name)?);
        }
        if lm_heads.is_empty() {
            return Err(TtsError::InvalidModel(
                "no talker.code_predictor.lm_head.* found in .qtts".into(),
            ));
        }
        let cp_vocab = lm_heads[0].n();
        let cp_steps = lm_heads.len();

        let mid = text_projection.fc1_b.len();
        if text_embedding.rows() != tokenizer.vocab_size
            || !text_projection.fc1_w.matches(mid, text_embedding.dim())
            || !text_projection.fc2_w.matches(talker_hidden, mid)
            || text_projection.fc2_b.len() != talker_hidden
            || talker_final_norm.len() != talker_hidden
            || talker_codec_embedding.dim() != talker_hidden
            || talker_codec_embedding.rows() != talker_codec_vocab
            || !talker_codec_head.matches(talker_codec_vocab, talker_hidden)
            || talker_codec_vocab > u16::MAX as usize + 1
        {
            return Err(TtsError::InvalidModel(
                "inconsistent Talker embedding, projection or output shape".into(),
            ));
        }
        if cp_steps != NUM_CODEBOOKS - 1
            || cp_final_norm.len() != cp_hidden
            || cp_vocab > u16::MAX as usize + 1
            || !small_to_mtp_w
                .as_ref()
                .map_or(cp_hidden == talker_hidden, |w| {
                    w.matches(cp_hidden, talker_hidden)
                })
            || small_to_mtp_b
                .as_ref()
                .is_some_and(|b| b.len() != cp_hidden)
            || lm_heads.iter().any(|w| !w.matches(cp_vocab, cp_hidden))
            || codec_embeddings
                .iter()
                .any(|e| e.rows() != cp_vocab || e.dim() != talker_hidden)
        {
            return Err(TtsError::InvalidModel(
                "inconsistent Code Predictor projection, heads or embeddings".into(),
            ));
        }

        let dims = Qwen3ArDims {
            talker_layers: talker_layers.len(),
            talker_hidden,
            talker_intermediate,
            talker_heads,
            talker_kv_heads,
            talker_head_dim,
            talker_codec_vocab,
            cp_layers: cp_layers.len(),
            cp_hidden,
            cp_intermediate,
            cp_heads,
            cp_kv_heads,
            cp_head_dim,
            cp_vocab,
            cp_steps,
        };

        let mut speaker_ids = default_speaker_ids();
        for (k, &v) in &container.metadata.speaker_ids {
            speaker_ids.insert(k.to_ascii_lowercase(), v);
        }
        let mut language_ids = default_language_ids();
        for (k, &v) in &container.metadata.language_ids {
            language_ids.insert(k.to_ascii_lowercase(), v);
        }

        let cp = CodePredictorWeights {
            num_layers: cp_layers.len(),
            hidden_size: cp_hidden,
            intermediate_size: cp_intermediate,
            num_heads: cp_heads,
            num_kv_heads: cp_kv_heads,
            head_dim: cp_head_dim,
            vocab_size: cp_vocab,
            num_steps: cp_steps,
            small_to_mtp_w,
            small_to_mtp_b,
            layers: cp_layers,
            final_norm: cp_final_norm,
            lm_heads,
            codec_embeddings,
            rope: RopeTable::new(cp_head_dim, CP_MAX_SEQ + 2, DEFAULT_ROPE_THETA),
        };

        Ok(Self {
            idle_talker: Mutex::new(None),
            thermal_status: None,
            dims,
            tokenizer,
            backend: KleidiCpuBackend::new(isa),
            text_embedding,
            text_projection,
            talker_codec_embedding,
            talker_codec_head,
            talker_layers,
            talker_final_norm,
            cp,
            speaker_ids,
            language_ids,
            prefix_kv_cache: Arc::clone(&shared.prefix_kv_cache),
        })
    }

    pub fn backend_name(&self) -> &'static str {
        use voice_hal::ComputeBackend;
        self.backend.name()
    }

    /// Resolve a speaker name (or curated audiobook voice ID alias) to its official codec `spk_id`.
    pub fn resolve_speaker_id(&self, speaker: &str) -> Result<Option<u32>, TtsError> {
        let low = speaker.trim().to_ascii_lowercase();
        if low.is_empty() || low == "none" {
            return Ok(None);
        }
        let canonical = match low.as_str() {
            "zh_narrator_calm" => "uncle_fu",
            "zh_story_warm" => "serena",
            "zh_youth_clear" => "vivian",
            "en_narrator_studio" => "ryan",
            other => other,
        };
        self.speaker_ids
            .get(canonical)
            .copied()
            .map(Some)
            .ok_or_else(|| {
                let mut keys: Vec<&String> = self.speaker_ids.keys().collect();
                keys.sort();
                TtsError::UnknownVoice(format!(
                    "unknown speaker '{speaker}'; supported: {keys:?}"
                ))
            })
    }

    /// Resolve a language string (applying official dialect overrides for `eric`/`dylan`).
    pub fn resolve_language_id(
        &self,
        language: &str,
        speaker: &str,
    ) -> Result<Option<u32>, TtsError> {
        let low = language.trim().to_ascii_lowercase();
        let spk = speaker.trim().to_ascii_lowercase();
        let mut lang_id = if low.is_empty() || low == "auto" {
            None
        } else {
            let id = self.language_ids.get(&low).copied().ok_or_else(|| {
                TtsError::InvalidArgument(format!("unknown language '{language}'"))
            })?;
            Some(id)
        };
        // Exact dialect mapping from `modeling_qwen3_tts.py` lines 2118-2122
        if low.is_empty() || low == "chinese" || low == "auto" {
            if spk == "eric" {
                if let Some(&id) = self.language_ids.get("sichuan_dialect") {
                    lang_id = Some(id);
                }
            } else if spk == "dylan" {
                if let Some(&id) = self.language_ids.get("beijing_dialect") {
                    lang_id = Some(id);
                }
            }
        }
        Ok(lang_id)
    }

    /// Compute `text_projection(text_embedding(token_id))` -> `[talker_hidden]`.
    fn project_text_token(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        token_id: u32,
        emb_buf: &mut [f32],
        mid_buf: &mut [f32],
        out_buf: &mut [f32],
    ) {
        self.text_embedding.lookup(token_id as usize, emb_buf);
        self.text_projection
            .fc1_w
            .matmul(&self.backend, pool, arena, 1, emb_buf, mid_buf);
        for i in 0..mid_buf.len() {
            let x = mid_buf[i] + self.text_projection.fc1_b[i];
            mid_buf[i] = x / (1.0 + (-x).exp());
        }
        self.text_projection
            .fc2_w
            .matmul(&self.backend, pool, arena, 1, mid_buf, out_buf);
        for i in 0..out_buf.len() {
            out_buf[i] += self.text_projection.fc2_b[i];
        }
    }

    /// Compute shared `[tts_pad, tts_bos, tts_eos]` projected embeddings once per generation/batch.
    fn compute_tts_special_embeds(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = self.dims.talker_hidden;
        let mut emb_tmp = vec![0.0f32; self.text_embedding.dim()];
        let mut mid_tmp = vec![0.0f32; self.text_projection.fc1_w.n()];
        let mut tts_pad_embed = vec![0.0f32; h];
        let mut tts_bos_embed = vec![0.0f32; h];
        let mut tts_eos_embed = vec![0.0f32; h];
        self.project_text_token(
            pool,
            arena,
            self.tokenizer.control.tts_pad,
            &mut emb_tmp,
            &mut mid_tmp,
            &mut tts_pad_embed,
        );
        self.project_text_token(
            pool,
            arena,
            self.tokenizer.control.tts_bos,
            &mut emb_tmp,
            &mut mid_tmp,
            &mut tts_bos_embed,
        );
        self.project_text_token(
            pool,
            arena,
            self.tokenizer.control.tts_eos,
            &mut emb_tmp,
            &mut mid_tmp,
            &mut tts_eos_embed,
        );
        (tts_pad_embed, tts_bos_embed, tts_eos_embed)
    }

    /// Build exact Qwen3-TTS-12Hz CustomVoice dual-stream prefill embeddings & trailing text hiddens
    /// for a single utterance (shared by `B=1` and `B=2..=4` paths for bit-identical prompt construction).
    fn build_prompt_embeddings(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        cfg: &ArGenerateConfig,
        tts_pad_embed: &[f32],
        tts_bos_embed: &[f32],
        tts_eos_embed: &[f32],
    ) -> Result<BuiltPrompt, TtsError> {
        let text_tokens = self.tokenizer.encode(&cfg.text);
        if text_tokens.is_empty() {
            return Err(TtsError::InvalidArgument(
                "input text tokenized to 0 tokens".into(),
            ));
        }
        let speaker_id = self.resolve_speaker_id(&cfg.speaker)?;
        let language_id = self.resolve_language_id(&cfg.language, &cfg.speaker)?;
        let h = self.dims.talker_hidden;

        let mut emb_tmp = vec![0.0f32; self.text_embedding.dim()];
        let mut mid_tmp = vec![0.0f32; self.text_projection.fc1_w.n()];

        let mut codec_prefill_ids = Vec::with_capacity(8);
        if let Some(lid) = language_id {
            codec_prefill_ids.push(CODEC_THINK_ID);
            codec_prefill_ids.push(CODEC_THINK_BOS_ID);
            codec_prefill_ids.push(lid);
            codec_prefill_ids.push(CODEC_THINK_EOS_ID);
        } else {
            codec_prefill_ids.push(CODEC_NOTHINK_ID);
            codec_prefill_ids.push(CODEC_THINK_BOS_ID);
            codec_prefill_ids.push(CODEC_THINK_EOS_ID);
        }
        if let Some(sid) = speaker_id {
            codec_prefill_ids.push(sid);
        }
        codec_prefill_ids.push(CODEC_PAD_ID);
        codec_prefill_ids.push(CODEC_BOS_ID);

        let mut prefill_embeds: Vec<f32> = Vec::new();
        let mut row_buf = vec![0.0f32; h];

        // 1. Role prefix: `<|im_start|>assistant\n` (text-only, NO codec embedding added)
        for &ctrl_tok in &[
            self.tokenizer.control.im_start,
            self.tokenizer.control.assistant,
            self.tokenizer.control.newline,
        ] {
            self.project_text_token(pool, arena, ctrl_tok, &mut emb_tmp, &mut mid_tmp, &mut row_buf);
            prefill_embeds.extend_from_slice(&row_buf);
        }

        // 2. Dual-stream header: `(tts_pad * (len-2) + tts_bos) + codec_emb(codec_prefill_ids[0..len-1])`
        let header_len = codec_prefill_ids.len() - 1;
        for i in 0..header_len {
            let text_side = if i + 1 < header_len {
                tts_pad_embed
            } else {
                tts_bos_embed
            };
            row_buf.copy_from_slice(text_side);
            let cid = codec_prefill_ids[i] as usize;
            if cid < self.talker_codec_embedding.rows() {
                self.talker_codec_embedding.add_lookup(cid, &mut row_buf);
            }
            prefill_embeds.extend_from_slice(&row_buf);
        }

        let fixed_prefix_tokens = 3 + header_len;

        // 3. Text stream + codec BOS (non-streaming vs streaming mode)
        let mut trailing_text_hiddens: Vec<Vec<f32>> = Vec::new();
        if cfg.non_streaming_mode {
            let mut codec_pad_vec = vec![0.0f32; h];
            if (CODEC_PAD_ID as usize) < self.talker_codec_embedding.rows() {
                self.talker_codec_embedding
                    .lookup(CODEC_PAD_ID as usize, &mut codec_pad_vec);
            }
            for &tid in &text_tokens {
                self.project_text_token(pool, arena, tid, &mut emb_tmp, &mut mid_tmp, &mut row_buf);
                for j in 0..h {
                    row_buf[j] += codec_pad_vec[j];
                }
                prefill_embeds.extend_from_slice(&row_buf);
            }
            for j in 0..h {
                row_buf[j] = tts_eos_embed[j] + codec_pad_vec[j];
            }
            prefill_embeds.extend_from_slice(&row_buf);

            row_buf.copy_from_slice(tts_pad_embed);
            if (CODEC_BOS_ID as usize) < self.talker_codec_embedding.rows() {
                self.talker_codec_embedding
                    .add_lookup(CODEC_BOS_ID as usize, &mut row_buf);
            }
            prefill_embeds.extend_from_slice(&row_buf);
        } else {
            self.project_text_token(
                pool,
                arena,
                text_tokens[0],
                &mut emb_tmp,
                &mut mid_tmp,
                &mut row_buf,
            );
            if (CODEC_BOS_ID as usize) < self.talker_codec_embedding.rows() {
                self.talker_codec_embedding
                    .add_lookup(CODEC_BOS_ID as usize, &mut row_buf);
            }
            prefill_embeds.extend_from_slice(&row_buf);

            for &tid in &text_tokens[1..] {
                let mut v = vec![0.0f32; h];
                self.project_text_token(pool, arena, tid, &mut emb_tmp, &mut mid_tmp, &mut v);
                trailing_text_hiddens.push(v);
            }
            trailing_text_hiddens.push(tts_eos_embed.to_vec());
        }

        let prefill_tokens = prefill_embeds.len() / h;
        Ok(BuiltPrompt {
            text_tokens,
            speaker_id,
            language_id,
            prefill_embeds,
            prefill_tokens,
            fixed_prefix_tokens,
            trailing_text_hiddens,
        })
    }

    /// Restore cached speaker/language prefix KV into `k_cache`/`v_cache` (or prefill & cache it on
    /// first encounter), returning the starting `pos_offset` for the variable text tokens.
    #[allow(clippy::too_many_arguments)]
    fn restore_or_build_prefix_kv(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        prompt: &BuiltPrompt,
        max_seq: usize,
        talker_rope: &RopeTable,
        cancel: Option<&CancelToken>,
        t_hidden: &mut [f32],
        t_normed: &mut [f32],
        t_q: &mut [f32],
        t_k: &mut [f32],
        t_v: &mut [f32],
        t_attn_out: &mut [f32],
        t_proj_out: &mut [f32],
        t_gate: &mut [f32],
        t_up: &mut [f32],
        k_cache: &mut [Vec<f32>],
        v_cache: &mut [Vec<f32>],
    ) -> Result<usize, TtsError> {
        let p_len = prompt.fixed_prefix_tokens;
        if p_len == 0 || p_len >= prompt.prefill_tokens || p_len > PREFILL_CHUNK {
            return Ok(0);
        }
        let key = (prompt.speaker_id, prompt.language_id);
        let n_kv = self.dims.talker_kv_heads;
        let hd = self.dims.talker_head_dim;

        if let Some(snap) = self
            .prefix_kv_cache
            .lock()
            .ok()
            .and_then(|g| g.get(&key).cloned())
        {
            if snap.prefix_tokens == p_len {
                for l in 0..self.dims.talker_layers {
                    for kvh in 0..n_kv {
                        let src_off = kvh * p_len * hd;
                        let dst_off = kvh * max_seq * hd;
                        k_cache[l][dst_off..dst_off + p_len * hd]
                            .copy_from_slice(&snap.k_layers[l][src_off..src_off + p_len * hd]);
                        v_cache[l][dst_off..dst_off + p_len * hd]
                            .copy_from_slice(&snap.v_layers[l][src_off..src_off + p_len * hd]);
                    }
                }
                return Ok(p_len);
            }
        }

        let h = self.dims.talker_hidden;
        let q_dim = self.dims.talker_heads * hd;
        let kv_dim = n_kv * hd;
        let inter = self.dims.talker_intermediate;
        t_hidden[..p_len * h].copy_from_slice(&prompt.prefill_embeds[..p_len * h]);
        self.run_talker_layers(
            pool,
            arena,
            p_len,
            0,
            max_seq,
            talker_rope,
            cancel,
            &mut t_hidden[..p_len * h],
            &mut t_normed[..p_len * h],
            &mut t_q[..p_len * q_dim],
            &mut t_k[..p_len * kv_dim],
            &mut t_v[..p_len * kv_dim],
            &mut t_attn_out[..p_len * q_dim],
            &mut t_proj_out[..p_len * h],
            &mut t_gate[..p_len * inter],
            &mut t_up[..p_len * inter],
            k_cache,
            v_cache,
        )?;

        let mut k_layers = Vec::with_capacity(self.dims.talker_layers);
        let mut v_layers = Vec::with_capacity(self.dims.talker_layers);
        for l in 0..self.dims.talker_layers {
            let mut kl = vec![0.0f32; n_kv * p_len * hd];
            let mut vl = vec![0.0f32; n_kv * p_len * hd];
            for kvh in 0..n_kv {
                let src_off = kvh * max_seq * hd;
                let dst_off = kvh * p_len * hd;
                kl[dst_off..dst_off + p_len * hd]
                    .copy_from_slice(&k_cache[l][src_off..src_off + p_len * hd]);
                vl[dst_off..dst_off + p_len * hd]
                    .copy_from_slice(&v_cache[l][src_off..src_off + p_len * hd]);
            }
            k_layers.push(kl);
            v_layers.push(vl);
        }
        if let Ok(mut guard) = self.prefix_kv_cache.lock() {
            guard.insert(
                key,
                Arc::new(PrefixKvSnapshot {
                    prefix_tokens: p_len,
                    k_layers,
                    v_layers,
                }),
            );
        }
        Ok(p_len)
    }

    /// Run end-to-end AR synthesis (`Talker 28L + 5L Code Predictor`) producing `[T, 16]` RVQ codes.
    pub fn generate_codes(
        &self,
        pool: &ClusterThreadPool,
        cfg: &ArGenerateConfig,
    ) -> Result<ArGenerateOutput, TtsError> {
        self.generate_codes_cancellable(pool, cfg, None, |_| Ok(()))
    }

    /// Batched AR synthesis (`Talker 28L + 5L Code Predictor`) decoding `B = 1..=4` sentences
    /// simultaneously in lockstep while reading the 1.7B weights ONCE per step.
    ///
    /// - Automatically dispatches Arm KleidiAI `i8mm` 4×8 TinyGEMM (`SMMLA`) on Q4 weights when
    ///   `active_b >= 2` and NEON 4×4 `sdot` tiles on Q8 weights (`v_proj`/`down_proj`/`lm_heads`).
    /// - Compactly retires lanes as soon as they hit `CODEC_EOS_ID` or `max_frames`.
    /// - Checks `cancel` at every Talker layer and AR frame (`< 20ms` cancellation SLA).
    pub fn generate_codes_batch(
        &self,
        pool: &ClusterThreadPool,
        requests: &[ArGenerateConfig],
        cancel: &CancelToken,
    ) -> Result<Vec<ArGenerateOutput>, TtsError> {
        self.generate_codes_batch_cancellable(pool, requests, Some(cancel), |_, _| Ok(()))
    }

    /// Batched & cancellable AR synthesis invoking `on_lane_complete(lane_idx, frames)` as soon as
    /// each sentence finishes (hitting `CODEC_EOS_ID` or `max_frames`), enabling immediate async
    /// Prime-core `Code2Wav` overlap while longer lanes in the batch finish decoding.
    pub fn generate_codes_batch_cancellable<F>(
        &self,
        pool: &ClusterThreadPool,
        requests: &[ArGenerateConfig],
        cancel: Option<&CancelToken>,
        mut on_lane_complete: F,
    ) -> Result<Vec<ArGenerateOutput>, TtsError>
    where
        F: FnMut(usize, &[[u16; NUM_CODEBOOKS]]) -> Result<(), TtsError>,
    {
        self.generate_codes_batch_streaming(pool, requests, cancel, |ev| match ev {
            BatchStreamEvent::Frame(_, _) => Ok(()),
            BatchStreamEvent::LaneComplete(idx, frames) => on_lane_complete(idx, frames),
        })
    }

    /// Live-streaming batched AR synthesis invoking `on_event` for every newly generated frame AND
    /// every lane completion, allowing the frontmost sentence in a batch to stream immediately into
    /// `Code2Wav` with ZERO inter-sentence stall!
    pub fn generate_codes_batch_streaming<F>(
        &self,
        pool: &ClusterThreadPool,
        requests: &[ArGenerateConfig],
        cancel: Option<&CancelToken>,
        mut on_event: F,
    ) -> Result<Vec<ArGenerateOutput>, TtsError>
    where
        F: FnMut(BatchStreamEvent<'_>) -> Result<(), TtsError>,
    {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(tok) = cancel {
            if tok.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
        }
        if requests.len() == 1 {
            let out = self.generate_codes_cancellable(pool, &requests[0], cancel, |frame| {
                on_event(BatchStreamEvent::Frame(0, frame))
            })?;
            on_event(BatchStreamEvent::LaneComplete(0, &out.frames))?;
            return Ok(vec![out]);
        }

        // Process in groups of at most `MAX_AR_BATCH_SIZE` (4) to stay inside the L2 sweet spot.
        let mut all_outputs = Vec::with_capacity(requests.len());
        for (chunk_idx, chunk) in requests.chunks(MAX_AR_BATCH_SIZE).enumerate() {
            let base = chunk_idx * MAX_AR_BATCH_SIZE;
            if chunk.len() == 1 {
                let out = self.generate_codes_cancellable(pool, &chunk[0], cancel, |frame| {
                    on_event(BatchStreamEvent::Frame(base, frame))
                })?;
                on_event(BatchStreamEvent::LaneComplete(base, &out.frames))?;
                all_outputs.push(out);
            } else {
                let mut group = self.run_batch_group(pool, chunk, cancel, |ev| match ev {
                    BatchStreamEvent::Frame(local_idx, frame) => {
                        on_event(BatchStreamEvent::Frame(base + local_idx, frame))
                    }
                    BatchStreamEvent::LaneComplete(local_idx, frames) => {
                        on_event(BatchStreamEvent::LaneComplete(base + local_idx, frames))
                    }
                })?;
                all_outputs.append(&mut group);
            }
        }
        Ok(all_outputs)
    }

    fn run_batch_group<F>(
        &self,
        pool: &ClusterThreadPool,
        requests: &[ArGenerateConfig],
        cancel: Option<&CancelToken>,
        mut on_event: F,
    ) -> Result<Vec<ArGenerateOutput>, TtsError>
    where
        F: FnMut(BatchStreamEvent<'_>) -> Result<(), TtsError>,
    {
        let batch = requests.len();
        debug_assert!((2..=MAX_AR_BATCH_SIZE).contains(&batch));

        let h = self.dims.talker_hidden;
        let inter = self.dims.talker_intermediate;
        let q_dim = self.dims.talker_heads * self.dims.talker_head_dim;
        let kv_dim = self.dims.talker_kv_heads * self.dims.talker_head_dim;
        let codec_vocab = self.dims.talker_codec_vocab;
        let mut sampling = SamplingScratch::new(codec_vocab);

        let arena = StaticArena::new(4 * 1024 * 1024);
        let (tts_pad_embed, tts_bos_embed, tts_eos_embed) =
            self.compute_tts_special_embeds(pool, &arena);

        let mut prompts = Vec::with_capacity(batch);
        let mut lane_max_seqs = Vec::with_capacity(batch);
        let mut max_prefill_tokens = 1usize;
        for cfg in requests {
            if let Some(tok) = cancel {
                if tok.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
            }
            let p = self.build_prompt_embeddings(
                pool,
                &arena,
                cfg,
                &tts_pad_embed,
                &tts_bos_embed,
                &tts_eos_embed,
            )?;
            max_prefill_tokens = max_prefill_tokens.max(p.prefill_tokens);
            lane_max_seqs.push(p.prefill_tokens + cfg.max_frames + 4);
            prompts.push(p);
        }

        let global_max_seq = lane_max_seqs.iter().copied().max().unwrap_or(1);
        let talker_rope = RopeTable::new(
            self.dims.talker_head_dim,
            global_max_seq,
            DEFAULT_ROPE_THETA,
        );

        // Per-lane head-major Talker KV cache: [lane][layer][kv_head * max_seq_b * head_dim]
        let mut lane_k_caches: Vec<Vec<Vec<f32>>> = Vec::with_capacity(batch);
        let mut lane_v_caches: Vec<Vec<Vec<f32>>> = Vec::with_capacity(batch);
        for &max_seq_b in &lane_max_seqs {
            let kv_layer_elems = self.dims.talker_kv_heads * max_seq_b * self.dims.talker_head_dim;
            lane_k_caches.push(vec![vec![0.0f32; kv_layer_elems]; self.dims.talker_layers]);
            lane_v_caches.push(vec![vec![0.0f32; kv_layer_elems]; self.dims.talker_layers]);
        }

        // Talker scratch buffers sized for both chunked prefill and batched decode (`max_m >= batch`)
        let max_m = max_prefill_tokens.min(PREFILL_CHUNK).max(batch);
        let mut t_hidden = vec![0.0f32; max_m * h];
        let mut t_normed = vec![0.0f32; max_m * h];
        let mut t_q = vec![0.0f32; max_m * q_dim];
        let mut t_k = vec![0.0f32; max_m * kv_dim];
        let mut t_v = vec![0.0f32; max_m * kv_dim];
        let mut t_attn_out = vec![0.0f32; max_m * q_dim];
        let mut t_proj_out = vec![0.0f32; max_m * h];
        let mut t_gate = vec![0.0f32; max_m * inter];
        let mut t_up = vec![0.0f32; max_m * inter];
        let mut talker_logits_batch = vec![0.0f32; batch * codec_vocab];

        let mut past_hidden: Vec<Vec<f32>> = vec![vec![0.0f32; h]; batch];
        let mut rngs: Vec<SplitMix64> = requests.iter().map(|c| SplitMix64::new(c.seed)).collect();
        let mut generated_cb0: Vec<Vec<u32>> = requests
            .iter()
            .map(|c| Vec::with_capacity(c.max_frames))
            .collect();
        let mut frames: Vec<Vec<[u16; NUM_CODEBOOKS]>> = requests
            .iter()
            .map(|c| Vec::with_capacity(c.max_frames))
            .collect();
        let mut cb0 = vec![0u32; batch];
        let mut pos = vec![0usize; batch];
        let mut step_idx = vec![0usize; batch];
        let mut finished = vec![false; batch];
        let mut stopped_by_eos = vec![false; batch];
        let mut prefill_ms = vec![0.0f64; batch];
        let mut talker_decode_ms = vec![0.0f64; batch];
        let mut cp_total_ms = vec![0.0f64; batch];

        // --- Stage 1: Per-lane Talker Prefill (reuses cached speaker/language prefix KV!) ---
        for b in 0..batch {
            if let Some(tok) = cancel {
                if tok.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
            }
            let t_pre = Instant::now();
            let prefill_tokens = prompts[b].prefill_tokens;
            let max_seq_b = lane_max_seqs[b];
            let mut pos_offset = self.restore_or_build_prefix_kv(
                pool,
                &arena,
                &prompts[b],
                max_seq_b,
                &talker_rope,
                cancel,
                &mut t_hidden,
                &mut t_normed,
                &mut t_q,
                &mut t_k,
                &mut t_v,
                &mut t_attn_out,
                &mut t_proj_out,
                &mut t_gate,
                &mut t_up,
                &mut lane_k_caches[b],
                &mut lane_v_caches[b],
            )?;
            let mut last_chunk_m = pos_offset;
            while pos_offset < prefill_tokens {
                let chunk_m = (prefill_tokens - pos_offset).min(PREFILL_CHUNK);
                t_hidden[..chunk_m * h].copy_from_slice(
                    &prompts[b].prefill_embeds[pos_offset * h..(pos_offset + chunk_m) * h],
                );
                self.run_talker_layers(
                    pool,
                    &arena,
                    chunk_m,
                    pos_offset,
                    max_seq_b,
                    &talker_rope,
                    cancel,
                    &mut t_hidden[..chunk_m * h],
                    &mut t_normed[..chunk_m * h],
                    &mut t_q[..chunk_m * q_dim],
                    &mut t_k[..chunk_m * kv_dim],
                    &mut t_v[..chunk_m * kv_dim],
                    &mut t_attn_out[..chunk_m * q_dim],
                    &mut t_proj_out[..chunk_m * h],
                    &mut t_gate[..chunk_m * inter],
                    &mut t_up[..chunk_m * inter],
                    &mut lane_k_caches[b],
                    &mut lane_v_caches[b],
                )?;
                pos_offset += chunk_m;
                last_chunk_m = chunk_m;
            }
            let last_row = &t_hidden[(last_chunk_m - 1) * h..last_chunk_m * h];
            rmsnorm(
                last_row,
                &self.talker_final_norm,
                DEFAULT_RMS_EPS,
                &mut past_hidden[b],
            );
            self.talker_codec_head.matmul(
                &self.backend,
                pool,
                &arena,
                1,
                &past_hidden[b],
                &mut talker_logits_batch[..codec_vocab],
            );
            prefill_ms[b] = t_pre.elapsed().as_secs_f64() * 1000.0;
            pos[b] = prefill_tokens;

            cb0[b] = sample_talker_cb0(
                &mut sampling,
                &mut talker_logits_batch[..codec_vocab],
                &generated_cb0[b],
                0,
                &requests[b],
                &mut rngs[b],
            );
            if cb0[b] == CODEC_EOS_ID {
                stopped_by_eos[b] = true;
                finished[b] = true;
                on_event(BatchStreamEvent::LaneComplete(b, &frames[b]))?;
            } else if requests[b].max_frames == 0 {
                finished[b] = true;
                on_event(BatchStreamEvent::LaneComplete(b, &frames[b]))?;
            }
        }

        // --- Stage 2: Batched Autoregressive Frame Loop (active-lane compaction) ---
        let mut cp_scratch = CpBatchScratch::new(&self.cp, batch);
        let mut batch_past_hidden = vec![0.0f32; batch * h];
        let mut batch_cb0_emb = vec![0.0f32; batch * h];
        let mut batch_next_talker_in = vec![0.0f32; batch * h];
        let mut batch_frames = vec![[0u16; NUM_CODEBOOKS]; batch];
        let mut active_cp: Vec<usize> = Vec::with_capacity(batch);
        let mut active_talker: Vec<(usize, usize)> = Vec::with_capacity(batch);
        let mut talker_lane_ids: Vec<usize> = Vec::with_capacity(batch);
        let mut talker_lane_pos: Vec<usize> = Vec::with_capacity(batch);

        let mut limited = None;
        loop {
            if let Some(tok) = cancel {
                if tok.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
            }
            active_cp.clear();
            let pool =
                crate::runtime::thermal::frame_pool(pool, &mut limited, self.thermal_status.as_deref());
            for b in 0..batch {
                if !finished[b] {
                    active_cp.push(b);
                }
            }
            if active_cp.is_empty() {
                break;
            }
            let m_cp = active_cp.len();

            // 2a. Batched 5L Code Predictor (`m = active_cp.len()`)
            for (a, &b) in active_cp.iter().enumerate() {
                generated_cb0[b].push(cb0[b]);
                self.talker_codec_embedding
                    .lookup(cb0[b] as usize, &mut batch_cb0_emb[a * h..(a + 1) * h]);
                batch_past_hidden[a * h..(a + 1) * h].copy_from_slice(&past_hidden[b]);
                batch_next_talker_in[a * h..(a + 1) * h]
                    .copy_from_slice(&batch_cb0_emb[a * h..(a + 1) * h]);
                batch_frames[a] = [0u16; NUM_CODEBOOKS];
                batch_frames[a][0] = cb0[b] as u16;
            }

            let t_cp = Instant::now();
            self.run_code_predictor_frame_batch(
                pool,
                &arena,
                m_cp,
                &active_cp,
                &batch_past_hidden[..m_cp * h],
                &batch_cb0_emb[..m_cp * h],
                requests,
                &mut rngs,
                &mut cp_scratch,
                &mut batch_frames[..m_cp],
                &mut batch_next_talker_in[..m_cp * h],
                cancel,
            )?;
            let cp_step_ms = t_cp.elapsed().as_secs_f64() * 1000.0;
            let cp_share = cp_step_ms / (m_cp as f64);

            active_talker.clear();
            for (a, &b) in active_cp.iter().enumerate() {
                cp_total_ms[b] += cp_share;
                let frame = batch_frames[a];
                frames[b].push(frame);
                on_event(BatchStreamEvent::Frame(b, frame))?;
                if frames[b].len() >= requests[b].max_frames {
                    finished[b] = true;
                    on_event(BatchStreamEvent::LaneComplete(b, &frames[b]))?;
                } else {
                    active_talker.push((a, b));
                }
            }

            if let Some(tok) = cancel {
                if tok.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
            }
            if active_talker.is_empty() {
                break;
            }

            // 2b. Pack next Talker inputs (codec sum + trailing text / tts_pad)
            let m_t = active_talker.len();
            talker_lane_ids.clear();
            talker_lane_pos.clear();
            for (ti, &(cp_a, b)) in active_talker.iter().enumerate() {
                let dst_row = &mut t_hidden[ti * h..(ti + 1) * h];
                dst_row.copy_from_slice(&batch_next_talker_in[cp_a * h..(cp_a + 1) * h]);
                let step = step_idx[b];
                let text_add = if step < prompts[b].trailing_text_hiddens.len() {
                    &prompts[b].trailing_text_hiddens[step]
                } else {
                    &tts_pad_embed
                };
                for j in 0..h {
                    dst_row[j] += text_add[j];
                }
                talker_lane_ids.push(b);
                talker_lane_pos.push(pos[b]);
                step_idx[b] += 1;
                pos[b] += 1;
            }

            // 2c. Batched 28L Talker decode step (`m = m_t`, 1× weight read via KleidiAI i8mm!)
            let t_talk = Instant::now();
            self.run_talker_layers_batched(
                pool,
                &arena,
                &talker_lane_ids,
                &talker_lane_pos,
                &lane_max_seqs,
                &talker_rope,
                cancel,
                &mut t_hidden[..m_t * h],
                &mut t_normed[..m_t * h],
                &mut t_q[..m_t * q_dim],
                &mut t_k[..m_t * kv_dim],
                &mut t_v[..m_t * kv_dim],
                &mut t_attn_out[..m_t * q_dim],
                &mut t_proj_out[..m_t * h],
                &mut t_gate[..m_t * inter],
                &mut t_up[..m_t * inter],
                &mut lane_k_caches,
                &mut lane_v_caches,
            )?;
            rmsnorm_batch(
                &t_hidden[..m_t * h],
                &self.talker_final_norm,
                h,
                DEFAULT_RMS_EPS,
                &mut t_normed[..m_t * h],
            );
            self.talker_codec_head.matmul(
                &self.backend,
                pool,
                &arena,
                m_t,
                &t_normed[..m_t * h],
                &mut talker_logits_batch[..m_t * codec_vocab],
            );
            let talk_step_ms = t_talk.elapsed().as_secs_f64() * 1000.0;
            let talk_share = talk_step_ms / (m_t as f64);

            for (ti, &b) in talker_lane_ids.iter().enumerate() {
                talker_decode_ms[b] += talk_share;
                past_hidden[b].copy_from_slice(&t_normed[ti * h..(ti + 1) * h]);
                let next_cb0 = sample_talker_cb0(
                    &mut sampling,
                    &mut talker_logits_batch[ti * codec_vocab..(ti + 1) * codec_vocab],
                    &generated_cb0[b],
                    frames[b].len(),
                    &requests[b],
                    &mut rngs[b],
                );
                cb0[b] = next_cb0;
                if next_cb0 == CODEC_EOS_ID {
                    stopped_by_eos[b] = true;
                    finished[b] = true;
                    on_event(BatchStreamEvent::LaneComplete(b, &frames[b]))?;
                }
            }
        }

        let mut outputs = Vec::with_capacity(batch);
        for (b, prompt) in prompts.into_iter().enumerate() {
            let lane_frames = std::mem::take(&mut frames[b]);
            let frames_generated = lane_frames.len();
            let text_token_count = prompt.text_tokens.len();
            let total_ms = prefill_ms[b] + talker_decode_ms[b] + cp_total_ms[b];
            outputs.push(ArGenerateOutput {
                frames: lane_frames,
                stopped_by_eos: stopped_by_eos[b],
                text_tokens: prompt.text_tokens,
                speaker_id: prompt.speaker_id,
                language_id: prompt.language_id,
                timing: ArTimingStats {
                    text_token_count,
                    prefill_tokens: prompt.prefill_tokens,
                    frames_generated,
                    prefill_ms: prefill_ms[b],
                    talker_decode_ms: talker_decode_ms[b],
                    cp_total_ms: cp_total_ms[b],
                    total_ms,
                },
            });
        }
        crate::diagnostics::ar(&outputs);
        Ok(outputs)
    }

    /// Streaming & cancellable AR synthesis invoking `on_frame` as each 12.5 Hz `[16]` RVQ frame is
    /// produced and checking `cancel` at every Talker layer & AR step (`< 20ms` cancellation SLA).
    pub fn generate_codes_cancellable<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &ArGenerateConfig,
        cancel: Option<&CancelToken>,
        mut on_frame: F,
    ) -> Result<ArGenerateOutput, TtsError>
    where
        F: FnMut([u16; NUM_CODEBOOKS]) -> Result<(), TtsError>,
    {
        if let Some(tok) = cancel {
            if tok.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
        }
        let t_all = Instant::now();

        let h = self.dims.talker_hidden;
        let inter = self.dims.talker_intermediate;
        let q_dim = self.dims.talker_heads * self.dims.talker_head_dim;
        let kv_dim = self.dims.talker_kv_heads * self.dims.talker_head_dim;
        let codec_vocab = self.dims.talker_codec_vocab;
        let mut sampling = SamplingScratch::new(codec_vocab);

        // 4 MiB arena handles batched prefill LHS packing up to PREFILL_CHUNK * 6144 effortlessly.
        let arena = StaticArena::new(4 * 1024 * 1024);

        let (tts_pad_embed, tts_bos_embed, tts_eos_embed) =
            self.compute_tts_special_embeds(pool, &arena);
        let built = self.build_prompt_embeddings(
            pool,
            &arena,
            cfg,
            &tts_pad_embed,
            &tts_bos_embed,
            &tts_eos_embed,
        )?;
        let prefill_tokens = built.prefill_tokens;
        let speaker_id = built.speaker_id;
        let language_id = built.language_id;

        let max_talker_seq = prefill_tokens + cfg.max_frames + 4;
        let talker_rope = RopeTable::new(
            self.dims.talker_head_dim,
            max_talker_seq,
            DEFAULT_ROPE_THETA,
        );

        // Allocate Talker head-major KV cache: [layer][kv_head * max_seq * head_dim]
        let kv_layer_elems = self.dims.talker_kv_heads * max_talker_seq * self.dims.talker_head_dim;
        let mut workspace = self.idle_talker.lock().unwrap_or_else(|e| e.into_inner())
            .take().unwrap_or_default();
        workspace.reset(self.dims.talker_layers, kv_layer_elems);
        let TalkerWorkspace { keys: talker_k_cache, values: talker_v_cache } = &mut workspace;

        // Talker scratch buffers (reused across prefill chunks and all decode steps)
        let max_m = prefill_tokens.min(PREFILL_CHUNK).max(1);
        let mut t_hidden = vec![0.0f32; max_m * h];
        let mut t_normed = vec![0.0f32; max_m * h];
        let mut t_q = vec![0.0f32; max_m * q_dim];
        let mut t_k = vec![0.0f32; max_m * kv_dim];
        let mut t_v = vec![0.0f32; max_m * kv_dim];
        let mut t_attn_out = vec![0.0f32; max_m * q_dim];
        let mut t_proj_out = vec![0.0f32; max_m * h];
        let mut t_gate = vec![0.0f32; max_m * inter];
        let mut t_up = vec![0.0f32; max_m * inter];
        let mut past_hidden = vec![0.0f32; h];
        let mut talker_logits = vec![0.0f32; codec_vocab];

        // --- Stage 1: Talker Prefill (reuses cached speaker/language prefix KV!) ---
        let t_prefill = Instant::now();
        let mut pos_offset = self.restore_or_build_prefix_kv(
            pool,
            &arena,
            &built,
            max_talker_seq,
            &talker_rope,
            cancel,
            &mut t_hidden,
            &mut t_normed,
            &mut t_q,
            &mut t_k,
            &mut t_v,
            &mut t_attn_out,
            &mut t_proj_out,
            &mut t_gate,
            &mut t_up,
            talker_k_cache,
            talker_v_cache,
        )?;
        let mut last_chunk_m = pos_offset;
        while pos_offset < prefill_tokens {
            let chunk_m = (prefill_tokens - pos_offset).min(PREFILL_CHUNK);
            t_hidden[..chunk_m * h]
                .copy_from_slice(&built.prefill_embeds[pos_offset * h..(pos_offset + chunk_m) * h]);
            self.run_talker_layers(
                pool,
                &arena,
                chunk_m,
                pos_offset,
                max_talker_seq,
                &talker_rope,
                cancel,
                &mut t_hidden[..chunk_m * h],
                &mut t_normed[..chunk_m * h],
                &mut t_q[..chunk_m * q_dim],
                &mut t_k[..chunk_m * kv_dim],
                &mut t_v[..chunk_m * kv_dim],
                &mut t_attn_out[..chunk_m * q_dim],
                &mut t_proj_out[..chunk_m * h],
                &mut t_gate[..chunk_m * inter],
                &mut t_up[..chunk_m * inter],
                talker_k_cache,
                talker_v_cache,
            )?;
            pos_offset += chunk_m;
            last_chunk_m = chunk_m;
        }
        // Final RMSNorm on last prefill position -> `past_hidden` & first `cb0` logits
        let last_row = &t_hidden[(last_chunk_m - 1) * h..last_chunk_m * h];
        let text_tokens = built.text_tokens;
        let trailing_text_hiddens = built.trailing_text_hiddens;
        rmsnorm(last_row, &self.talker_final_norm, DEFAULT_RMS_EPS, &mut past_hidden);
        self.talker_codec_head.matmul(
            &self.backend,
            pool,
            &arena,
            1,
            &past_hidden,
            &mut talker_logits,
        );
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // Allocate Code Predictor zero-alloc scratch buffers once (reused for all frames)
        let mut cp_scratch = CpScratch::new(&self.cp);

        // --- Stage 2: Autoregressive Frame Loop (Talker + 5L Code Predictor) ---
        let mut rng = SplitMix64::new(cfg.seed);
        let mut generated_cb0: Vec<u32> = Vec::with_capacity(cfg.max_frames);
        let mut frames: Vec<[u16; NUM_CODEBOOKS]> = Vec::with_capacity(cfg.max_frames);
        let mut stopped_by_eos = false;
        let mut talker_decode_ms = 0.0f64;
        let mut cp_total_ms = 0.0f64;

        let mut cb0_emb = vec![0.0f32; h];
        let mut next_talker_in = vec![0.0f32; h];

        // Sample initial `cb0` from prefill logits
        let mut cb0 = sample_talker_cb0(
            &mut sampling,
            &mut talker_logits,
            &generated_cb0,
            frames.len(),
            cfg,
            &mut rng,
        );

        let mut limited = None;
        for step in 0..cfg.max_frames {
            let pool =
                crate::runtime::thermal::frame_pool(pool, &mut limited, self.thermal_status.as_deref());
            if let Some(tok) = cancel {
                if tok.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
            }
            if cb0 == CODEC_EOS_ID {
                stopped_by_eos = true;
                break;
            }
            generated_cb0.push(cb0);

            // Lookup `talker.model.codec_embedding[cb0]`
            self.talker_codec_embedding
                .lookup(cb0 as usize, &mut cb0_emb);

            // 2a. Run 5-layer Code Predictor for cb1..cb15 (and accumulate sum of all 16 codec embeddings)
            let t_cp = Instant::now();
            next_talker_in.copy_from_slice(&cb0_emb);
            let mut frame = [0u16; NUM_CODEBOOKS];
            frame[0] = cb0 as u16;
            self.run_code_predictor_frame(
                pool,
                &arena,
                &past_hidden,
                &cb0_emb,
                cfg,
                &mut rng,
                &mut cp_scratch,
                &mut frame,
                &mut next_talker_in,
                cancel,
            )?;
            cp_total_ms += t_cp.elapsed().as_secs_f64() * 1000.0;
            frames.push(frame);
            on_frame(frame)?;

            if let Some(tok) = cancel {
                if tok.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
            }

            // Stop immediately if we hit `max_frames` without wasting a trailing Talker step.
            if frames.len() >= cfg.max_frames {
                break;
            }

            // 2b. Add text stream hidden (`trailing_text_hidden[step]` or `tts_pad_embed`)
            let text_add = if step < trailing_text_hiddens.len() {
                &trailing_text_hiddens[step]
            } else {
                &tts_pad_embed
            };
            for j in 0..h {
                next_talker_in[j] += text_add[j];
            }

            // 2c. Run 1 Talker decode step
            let t_talk = Instant::now();
            t_hidden[..h].copy_from_slice(&next_talker_in);
            self.run_talker_layers(
                pool,
                &arena,
                1,
                prefill_tokens + step,
                max_talker_seq,
                &talker_rope,
                cancel,
                &mut t_hidden[..h],
                &mut t_normed[..h],
                &mut t_q[..q_dim],
                &mut t_k[..kv_dim],
                &mut t_v[..kv_dim],
                &mut t_attn_out[..q_dim],
                &mut t_proj_out[..h],
                &mut t_gate[..inter],
                &mut t_up[..inter],
                talker_k_cache,
                talker_v_cache,
            )?;
            rmsnorm(
                &t_hidden[..h],
                &self.talker_final_norm,
                DEFAULT_RMS_EPS,
                &mut past_hidden,
            );
            self.talker_codec_head.matmul(
                &self.backend,
                pool,
                &arena,
                1,
                &past_hidden,
                &mut talker_logits,
            );
            cb0 = sample_talker_cb0(
                &mut sampling,
                &mut talker_logits,
                &generated_cb0,
                frames.len(),
                cfg,
                &mut rng,
            );
            talker_decode_ms += t_talk.elapsed().as_secs_f64() * 1000.0;

            if cb0 == CODEC_EOS_ID {
                stopped_by_eos = true;
                break;
            }
        }

        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let frames_generated = frames.len();
        let text_token_count = text_tokens.len();
        // Error and cancellation paths simply drop the workspace.
        if workspace.retained_bytes() <= TalkerWorkspace::LIMIT
            && !cancel.is_some_and(|c| c.is_cancelled())
        {
            let mut idle = self.idle_talker.lock().unwrap_or_else(|e| e.into_inner());
            if idle.is_none() {
                *idle = Some(workspace);
            }
        }
        let output = ArGenerateOutput {
            frames,
            stopped_by_eos,
            text_tokens,
            speaker_id,
            language_id,
            timing: ArTimingStats {
                text_token_count,
                prefill_tokens,
                frames_generated,
                prefill_ms,
                talker_decode_ms,
                cp_total_ms,
                total_ms,
            },
        };
        crate::diagnostics::ar(std::slice::from_ref(&output));
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_talker_layers(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        pos_start: usize,
        max_seq: usize,
        rope: &RopeTable,
        cancel: Option<&CancelToken>,
        hidden: &mut [f32],
        normed: &mut [f32],
        q_buf: &mut [f32],
        k_buf: &mut [f32],
        v_buf: &mut [f32],
        attn_out: &mut [f32],
        proj_out: &mut [f32],
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        k_caches: &mut [Vec<f32>],
        v_caches: &mut [Vec<f32>],
    ) -> Result<(), TtsError> {
        let h = self.dims.talker_hidden;
        let num_heads = self.dims.talker_heads;
        let num_kv_heads = self.dims.talker_kv_heads;
        let head_dim = self.dims.talker_head_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        for (layer_idx, layer) in self.talker_layers.iter().enumerate() {
            if let Some(tok) = cancel {
                if tok.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
            }
            // 1. Pre-attention RMSNorm
            rmsnorm_batch(hidden, &layer.input_norm, h, DEFAULT_RMS_EPS, normed);

            // 2. Q / K / V projections
            layer.q_proj.matmul(&self.backend, pool, arena, m, normed, q_buf);
            layer.k_proj.matmul(&self.backend, pool, arena, m, normed, k_buf);
            layer.v_proj.matmul(&self.backend, pool, arena, m, normed, v_buf);

            // 3. Per-head QK-Norm -> RoPE -> write head-major KV cache
            let k_cache = &mut k_caches[layer_idx];
            let v_cache = &mut v_caches[layer_idx];
            for t in 0..m {
                let pos = pos_start + t;
                let q_row = &mut q_buf[t * q_dim..(t + 1) * q_dim];
                for head in 0..num_heads {
                    rmsnorm_inplace(
                        &mut q_row[head * head_dim..(head + 1) * head_dim],
                        &layer.q_norm,
                        DEFAULT_RMS_EPS,
                    );
                }
                rope.apply_inplace(q_row, num_heads, pos);

                let k_row = &mut k_buf[t * kv_dim..(t + 1) * kv_dim];
                let v_row = &v_buf[t * kv_dim..(t + 1) * kv_dim];
                for kh in 0..num_kv_heads {
                    rmsnorm_inplace(
                        &mut k_row[kh * head_dim..(kh + 1) * head_dim],
                        &layer.k_norm,
                        DEFAULT_RMS_EPS,
                    );
                }
                rope.apply_inplace(k_row, num_kv_heads, pos);

                for kh in 0..num_kv_heads {
                    let dst_off = (kh * max_seq + pos) * head_dim;
                    k_cache[dst_off..dst_off + head_dim]
                        .copy_from_slice(&k_row[kh * head_dim..(kh + 1) * head_dim]);
                    v_cache[dst_off..dst_off + head_dim]
                        .copy_from_slice(&v_row[kh * head_dim..(kh + 1) * head_dim]);
                }
            }

            // 4. Causal GQA Attention parallelized across query heads
            gqa_causal_attn_head_major(
                pool,
                q_buf,
                k_cache,
                v_cache,
                m,
                pos_start,
                max_seq,
                num_heads,
                num_kv_heads,
                head_dim,
                attn_out,
            );

            // 5. Output projection + residual add
            layer
                .o_proj
                .matmul(&self.backend, pool, arena, m, attn_out, proj_out);
            for i in 0..m * h {
                hidden[i] += proj_out[i];
            }

            // 6. Post-attention RMSNorm + SwiGLU MLP + residual add
            rmsnorm_batch(hidden, &layer.post_attn_norm, h, DEFAULT_RMS_EPS, normed);
            layer
                .gate_proj
                .matmul(&self.backend, pool, arena, m, normed, gate_buf);
            layer
                .up_proj
                .matmul(&self.backend, pool, arena, m, normed, up_buf);
            // Fused SwiGLU in-place into `gate_buf`
            for i in 0..gate_buf.len() {
                let g = gate_buf[i];
                gate_buf[i] = (g / (1.0 + (-g).exp())) * up_buf[i];
            }
            layer
                .down_proj
                .matmul(&self.backend, pool, arena, m, gate_buf, proj_out);
            for i in 0..m * h {
                hidden[i] += proj_out[i];
            }
        }
        Ok(())
    }

    /// Batched Talker decode across `m = lane_ids.len()` active sentences simultaneously,
    /// where each active lane `ti` decodes at its own position `lane_pos[ti]` against its own
    /// KV cache slice `lane_k_caches[lane_ids[ti]]` / `lane_v_caches[lane_ids[ti]]`.
    #[allow(clippy::too_many_arguments)]
    fn run_talker_layers_batched(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        lane_ids: &[usize],
        lane_pos: &[usize],
        lane_max_seqs: &[usize],
        rope: &RopeTable,
        cancel: Option<&CancelToken>,
        hidden: &mut [f32],
        normed: &mut [f32],
        q_buf: &mut [f32],
        k_buf: &mut [f32],
        v_buf: &mut [f32],
        attn_out: &mut [f32],
        proj_out: &mut [f32],
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        lane_k_caches: &mut [Vec<Vec<f32>>],
        lane_v_caches: &mut [Vec<Vec<f32>>],
    ) -> Result<(), TtsError> {
        let m = lane_ids.len();
        let h = self.dims.talker_hidden;
        let num_heads = self.dims.talker_heads;
        let num_kv_heads = self.dims.talker_kv_heads;
        let head_dim = self.dims.talker_head_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let mut k_ptrs = [0usize; MAX_AR_BATCH_SIZE];
        let mut v_ptrs = [0usize; MAX_AR_BATCH_SIZE];

        for (layer_idx, layer) in self.talker_layers.iter().enumerate() {
            if let Some(tok) = cancel {
                if tok.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
            }
            // 1. Pre-attention RMSNorm (`m` active lanes)
            rmsnorm_batch(hidden, &layer.input_norm, h, DEFAULT_RMS_EPS, normed);

            // 2. Batched Q / K / V projections (`m >= 2` -> KleidiAI i8mm 4x8 TinyGEMM + NEON Q8 4x4!)
            layer.q_proj.matmul(&self.backend, pool, arena, m, normed, q_buf);
            layer.k_proj.matmul(&self.backend, pool, arena, m, normed, k_buf);
            layer.v_proj.matmul(&self.backend, pool, arena, m, normed, v_buf);

            // 3. Per-lane QK-Norm -> RoPE(pos[b]) -> write lane's head-major KV cache
            for ti in 0..m {
                let b = lane_ids[ti];
                let pos = lane_pos[ti];
                let max_seq_b = lane_max_seqs[b];

                let q_row = &mut q_buf[ti * q_dim..(ti + 1) * q_dim];
                for head in 0..num_heads {
                    rmsnorm_inplace(
                        &mut q_row[head * head_dim..(head + 1) * head_dim],
                        &layer.q_norm,
                        DEFAULT_RMS_EPS,
                    );
                }
                rope.apply_inplace(q_row, num_heads, pos);

                let k_row = &mut k_buf[ti * kv_dim..(ti + 1) * kv_dim];
                let v_row = &v_buf[ti * kv_dim..(ti + 1) * kv_dim];
                for kh in 0..num_kv_heads {
                    rmsnorm_inplace(
                        &mut k_row[kh * head_dim..(kh + 1) * head_dim],
                        &layer.k_norm,
                        DEFAULT_RMS_EPS,
                    );
                }
                rope.apply_inplace(k_row, num_kv_heads, pos);

                let k_cache = &mut lane_k_caches[b][layer_idx];
                let v_cache = &mut lane_v_caches[b][layer_idx];
                for kh in 0..num_kv_heads {
                    let dst_off = (kh * max_seq_b + pos) * head_dim;
                    k_cache[dst_off..dst_off + head_dim]
                        .copy_from_slice(&k_row[kh * head_dim..(kh + 1) * head_dim]);
                    v_cache[dst_off..dst_off + head_dim]
                        .copy_from_slice(&v_row[kh * head_dim..(kh + 1) * head_dim]);
                }
                k_ptrs[ti] = k_cache.as_ptr() as usize;
                v_ptrs[ti] = v_cache.as_ptr() as usize;
            }

            // 4. Batched GQA Attention across all `(lane, head)` pairs in parallel
            gqa_causal_attn_head_major_batched(
                pool,
                q_buf,
                &k_ptrs[..m],
                &v_ptrs[..m],
                lane_ids,
                lane_pos,
                lane_max_seqs,
                num_heads,
                num_kv_heads,
                head_dim,
                attn_out,
            );

            // 5. Batched Output projection + residual add
            layer
                .o_proj
                .matmul(&self.backend, pool, arena, m, attn_out, proj_out);
            for i in 0..m * h {
                hidden[i] += proj_out[i];
            }

            // 6. Batched Post-attention RMSNorm + SwiGLU MLP + residual add
            rmsnorm_batch(hidden, &layer.post_attn_norm, h, DEFAULT_RMS_EPS, normed);
            layer
                .gate_proj
                .matmul(&self.backend, pool, arena, m, normed, gate_buf);
            layer
                .up_proj
                .matmul(&self.backend, pool, arena, m, normed, up_buf);
            for i in 0..gate_buf.len() {
                let g = gate_buf[i];
                gate_buf[i] = (g / (1.0 + (-g).exp())) * up_buf[i];
            }
            layer
                .down_proj
                .matmul(&self.backend, pool, arena, m, gate_buf, proj_out);
            for i in 0..m * h {
                hidden[i] += proj_out[i];
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_code_predictor_frame(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        past_hidden: &[f32],
        cb0_emb: &[f32],
        cfg: &ArGenerateConfig,
        rng: &mut SplitMix64,
        sc: &mut CpScratch,
        frame_out: &mut [u16; NUM_CODEBOOKS],
        talker_sum_out: &mut [f32],
        cancel: Option<&CancelToken>,
    ) -> Result<(), TtsError> {
        let cp = &self.cp;
        let h = cp.hidden_size;
        let q_dim = cp.num_heads * cp.head_dim;
        let kv_dim = cp.num_kv_heads * cp.head_dim;
        let inter = cp.intermediate_size;
        let talker_h = past_hidden.len();

        // Step A: Prefill 2 tokens `[small_to_mtp(past_hidden), small_to_mtp(cb0_emb)]` -> predicts `cb1` via `lm_head[0]`
        sc.mtp_in_2[..talker_h].copy_from_slice(past_hidden);
        sc.mtp_in_2[talker_h..2 * talker_h].copy_from_slice(cb0_emb);
        self.project_small_to_mtp(pool, arena, 2, &sc.mtp_in_2, &mut sc.hidden_2);

        // Run 5 CP layers for 2 prefill tokens (pos 0, pos 1)
        for (l_idx, layer) in cp.layers.iter().enumerate() {
            if cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(TtsError::Cancelled);
            }
            rmsnorm_batch(
                &sc.hidden_2,
                &layer.input_norm,
                h,
                DEFAULT_RMS_EPS,
                &mut sc.normed_2,
            );
            layer
                .q_proj
                .matmul(&self.backend, pool, arena, 2, &sc.normed_2, &mut sc.q_2);
            layer
                .k_proj
                .matmul(&self.backend, pool, arena, 2, &sc.normed_2, &mut sc.k_2);
            layer
                .v_proj
                .matmul(&self.backend, pool, arena, 2, &sc.normed_2, &mut sc.v_2);

            let k_cache = &mut sc.k_cache[l_idx];
            let v_cache = &mut sc.v_cache[l_idx];
            for pos in 0..2usize {
                let q_row = &mut sc.q_2[pos * q_dim..(pos + 1) * q_dim];
                for head in 0..cp.num_heads {
                    rmsnorm_inplace(
                        &mut q_row[head * cp.head_dim..(head + 1) * cp.head_dim],
                        &layer.q_norm,
                        DEFAULT_RMS_EPS,
                    );
                }
                cp.rope.apply_inplace(q_row, cp.num_heads, pos);

                let k_row = &mut sc.k_2[pos * kv_dim..(pos + 1) * kv_dim];
                for kh in 0..cp.num_kv_heads {
                    rmsnorm_inplace(
                        &mut k_row[kh * cp.head_dim..(kh + 1) * cp.head_dim],
                        &layer.k_norm,
                        DEFAULT_RMS_EPS,
                    );
                }
                cp.rope.apply_inplace(k_row, cp.num_kv_heads, pos);

                k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(k_row);
                v_cache[pos * kv_dim..(pos + 1) * kv_dim]
                    .copy_from_slice(&sc.v_2[pos * kv_dim..(pos + 1) * kv_dim]);

                gqa_short_seq_attn(
                    q_row,
                    k_cache,
                    v_cache,
                    pos + 1,
                    cp.num_heads,
                    cp.num_kv_heads,
                    cp.head_dim,
                    &mut sc.attn_2[pos * q_dim..(pos + 1) * q_dim],
                );
            }

            layer
                .o_proj
                .matmul(&self.backend, pool, arena, 2, &sc.attn_2, &mut sc.proj_2);
            for i in 0..2 * h {
                sc.hidden_2[i] += sc.proj_2[i];
            }

            rmsnorm_batch(
                &sc.hidden_2,
                &layer.post_attn_norm,
                h,
                DEFAULT_RMS_EPS,
                &mut sc.normed_2,
            );
            layer
                .gate_proj
                .matmul(&self.backend, pool, arena, 2, &sc.normed_2, &mut sc.gate_2);
            layer
                .up_proj
                .matmul(&self.backend, pool, arena, 2, &sc.normed_2, &mut sc.up_2);
            silu_mul(&sc.gate_2, &sc.up_2, &mut sc.swiglu_2);
            layer
                .down_proj
                .matmul(&self.backend, pool, arena, 2, &sc.swiglu_2, &mut sc.proj_2);
            for i in 0..2 * h {
                sc.hidden_2[i] += sc.proj_2[i];
            }
        }

        // Final norm on position 1 -> `lm_head[0]` -> sample `cb1`
        rmsnorm(
            &sc.hidden_2[h..2 * h],
            &cp.final_norm,
            DEFAULT_RMS_EPS,
            &mut sc.normed_1,
        );
        cp.lm_heads[0].matmul(&self.backend, pool, arena, 1, &sc.normed_1, &mut sc.logits);
        let mut prev_cb = sample_subtalker(&mut sc.sampling, &mut sc.logits, cfg, rng);
        frame_out[1] = prev_cb as u16;

        // Step B: Autoregressive CP steps `g = 1 .. cp.num_steps` (generating `cb2..cb15`)
        for g in 1..cp.num_steps {
            if cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(TtsError::Cancelled);
            }
            // Embed `prev_cb` (`cb_g`) using `cp.codec_embeddings[g - 1]` (2048-d), accumulate into `talker_sum_out`,
            // and project through `small_to_mtp_projection` (2048 -> 1024).
            cp.codec_embeddings[g - 1].lookup(prev_cb as usize, &mut sc.emb_2048);
            for j in 0..talker_h {
                talker_sum_out[j] += sc.emb_2048[j];
            }
            self.project_small_to_mtp(pool, arena, 1, &sc.emb_2048, &mut sc.hidden_1);

            let pos = g + 1; // pos = 2..15, seq_len = pos + 1 <= 16
            let seq_len = pos + 1;

            for (l_idx, layer) in cp.layers.iter().enumerate() {
                if cancel.is_some_and(CancelToken::is_cancelled) {
                    return Err(TtsError::Cancelled);
                }
                rmsnorm(
                    &sc.hidden_1,
                    &layer.input_norm,
                    DEFAULT_RMS_EPS,
                    &mut sc.normed_1,
                );
                layer
                    .q_proj
                    .matmul(&self.backend, pool, arena, 1, &sc.normed_1, &mut sc.q_1);
                layer
                    .k_proj
                    .matmul(&self.backend, pool, arena, 1, &sc.normed_1, &mut sc.k_1);
                layer
                    .v_proj
                    .matmul(&self.backend, pool, arena, 1, &sc.normed_1, &mut sc.v_1);

                for head in 0..cp.num_heads {
                    rmsnorm_inplace(
                        &mut sc.q_1[head * cp.head_dim..(head + 1) * cp.head_dim],
                        &layer.q_norm,
                        DEFAULT_RMS_EPS,
                    );
                }
                cp.rope.apply_inplace(&mut sc.q_1, cp.num_heads, pos);

                for kh in 0..cp.num_kv_heads {
                    rmsnorm_inplace(
                        &mut sc.k_1[kh * cp.head_dim..(kh + 1) * cp.head_dim],
                        &layer.k_norm,
                        DEFAULT_RMS_EPS,
                    );
                }
                cp.rope.apply_inplace(&mut sc.k_1, cp.num_kv_heads, pos);

                let k_cache = &mut sc.k_cache[l_idx];
                let v_cache = &mut sc.v_cache[l_idx];
                k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&sc.k_1);
                v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&sc.v_1);

                gqa_short_seq_attn(
                    &sc.q_1,
                    k_cache,
                    v_cache,
                    seq_len,
                    cp.num_heads,
                    cp.num_kv_heads,
                    cp.head_dim,
                    &mut sc.attn_1,
                );

                layer
                    .o_proj
                    .matmul(&self.backend, pool, arena, 1, &sc.attn_1, &mut sc.proj_1);
                for i in 0..h {
                    sc.hidden_1[i] += sc.proj_1[i];
                }

                rmsnorm(
                    &sc.hidden_1,
                    &layer.post_attn_norm,
                    DEFAULT_RMS_EPS,
                    &mut sc.normed_1,
                );
                layer
                    .gate_proj
                    .matmul(&self.backend, pool, arena, 1, &sc.normed_1, &mut sc.gate_1);
                layer
                    .up_proj
                    .matmul(&self.backend, pool, arena, 1, &sc.normed_1, &mut sc.up_1);
                silu_mul(&sc.gate_1[..inter], &sc.up_1[..inter], &mut sc.swiglu_1[..inter]);
                layer
                    .down_proj
                    .matmul(&self.backend, pool, arena, 1, &sc.swiglu_1, &mut sc.proj_1);
                for i in 0..h {
                    sc.hidden_1[i] += sc.proj_1[i];
                }
            }

            rmsnorm(&sc.hidden_1, &cp.final_norm, DEFAULT_RMS_EPS, &mut sc.normed_1);
            cp.lm_heads[g].matmul(&self.backend, pool, arena, 1, &sc.normed_1, &mut sc.logits);
            prev_cb = sample_subtalker(&mut sc.sampling, &mut sc.logits, cfg, rng);
            frame_out[g + 1] = prev_cb as u16;
        }

        // Accumulate final codebook embedding `cp.codec_embeddings[cp_steps - 1][cb_last]` into `talker_sum_out`!
        cp.codec_embeddings[cp.num_steps - 1].add_lookup(prev_cb as usize, talker_sum_out);
        Ok(())
    }

    /// Batched 5-layer Code Predictor (`L <= 16` L1-resident KV per lane) decoding `cb1..cb15`
    /// simultaneously across `m` active sentences (reading 5L backbone + 15 lm_heads ONCE!).
    #[allow(clippy::too_many_arguments)]
    fn run_code_predictor_frame_batch(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        active_lanes: &[usize],
        past_hidden_batch: &[f32],
        cb0_emb_batch: &[f32],
        requests: &[ArGenerateConfig],
        rngs: &mut [SplitMix64],
        sc: &mut CpBatchScratch,
        frames_out: &mut [[u16; NUM_CODEBOOKS]],
        talker_sum_out: &mut [f32],
        cancel: Option<&CancelToken>,
    ) -> Result<(), TtsError> {
        let cp = &self.cp;
        let h = cp.hidden_size;
        let q_dim = cp.num_heads * cp.head_dim;
        let kv_dim = cp.num_kv_heads * cp.head_dim;
        let inter = cp.intermediate_size;
        let vocab = cp.vocab_size;
        let talker_h = self.dims.talker_hidden;
        let m2 = 2 * m;

        // Step A: Prefill 2 tokens per active lane (`[past_hidden[a], cb0_emb[a]]`, total `m2 = 2 * m` rows)
        for a in 0..m {
            let dst0 = (2 * a) * talker_h;
            let dst1 = (2 * a + 1) * talker_h;
            sc.mtp_in_2[dst0..dst0 + talker_h]
                .copy_from_slice(&past_hidden_batch[a * talker_h..(a + 1) * talker_h]);
            sc.mtp_in_2[dst1..dst1 + talker_h]
                .copy_from_slice(&cb0_emb_batch[a * talker_h..(a + 1) * talker_h]);
        }
        self.project_small_to_mtp(
            pool,
            arena,
            m2,
            &sc.mtp_in_2[..m2 * talker_h],
            &mut sc.hidden_2[..m2 * h],
        );

        for (l_idx, layer) in cp.layers.iter().enumerate() {
            if cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(TtsError::Cancelled);
            }
            rmsnorm_batch(
                &sc.hidden_2[..m2 * h],
                &layer.input_norm,
                h,
                DEFAULT_RMS_EPS,
                &mut sc.normed_2[..m2 * h],
            );
            layer.q_proj.matmul(
                &self.backend,
                pool,
                arena,
                m2,
                &sc.normed_2[..m2 * h],
                &mut sc.q_2[..m2 * q_dim],
            );
            layer.k_proj.matmul(
                &self.backend,
                pool,
                arena,
                m2,
                &sc.normed_2[..m2 * h],
                &mut sc.k_2[..m2 * kv_dim],
            );
            layer.v_proj.matmul(
                &self.backend,
                pool,
                arena,
                m2,
                &sc.normed_2[..m2 * h],
                &mut sc.v_2[..m2 * kv_dim],
            );

            for a in 0..m {
                let k_cache = &mut sc.k_cache[a][l_idx];
                let v_cache = &mut sc.v_cache[a][l_idx];
                for pos in 0..2usize {
                    let row = 2 * a + pos;
                    let q_row = &mut sc.q_2[row * q_dim..(row + 1) * q_dim];
                    for head in 0..cp.num_heads {
                        rmsnorm_inplace(
                            &mut q_row[head * cp.head_dim..(head + 1) * cp.head_dim],
                            &layer.q_norm,
                            DEFAULT_RMS_EPS,
                        );
                    }
                    cp.rope.apply_inplace(q_row, cp.num_heads, pos);

                    let k_row = &mut sc.k_2[row * kv_dim..(row + 1) * kv_dim];
                    for kh in 0..cp.num_kv_heads {
                        rmsnorm_inplace(
                            &mut k_row[kh * cp.head_dim..(kh + 1) * cp.head_dim],
                            &layer.k_norm,
                            DEFAULT_RMS_EPS,
                        );
                    }
                    cp.rope.apply_inplace(k_row, cp.num_kv_heads, pos);

                    k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(k_row);
                    v_cache[pos * kv_dim..(pos + 1) * kv_dim]
                        .copy_from_slice(&sc.v_2[row * kv_dim..(row + 1) * kv_dim]);

                    gqa_short_seq_attn(
                        q_row,
                        k_cache,
                        v_cache,
                        pos + 1,
                        cp.num_heads,
                        cp.num_kv_heads,
                        cp.head_dim,
                        &mut sc.attn_2[row * q_dim..(row + 1) * q_dim],
                    );
                }
            }

            layer.o_proj.matmul(
                &self.backend,
                pool,
                arena,
                m2,
                &sc.attn_2[..m2 * q_dim],
                &mut sc.proj_2[..m2 * h],
            );
            for i in 0..m2 * h {
                sc.hidden_2[i] += sc.proj_2[i];
            }

            rmsnorm_batch(
                &sc.hidden_2[..m2 * h],
                &layer.post_attn_norm,
                h,
                DEFAULT_RMS_EPS,
                &mut sc.normed_2[..m2 * h],
            );
            layer.gate_proj.matmul(
                &self.backend,
                pool,
                arena,
                m2,
                &sc.normed_2[..m2 * h],
                &mut sc.gate_2[..m2 * inter],
            );
            layer.up_proj.matmul(
                &self.backend,
                pool,
                arena,
                m2,
                &sc.normed_2[..m2 * h],
                &mut sc.up_2[..m2 * inter],
            );
            silu_mul(
                &sc.gate_2[..m2 * inter],
                &sc.up_2[..m2 * inter],
                &mut sc.swiglu_2[..m2 * inter],
            );
            layer.down_proj.matmul(
                &self.backend,
                pool,
                arena,
                m2,
                &sc.swiglu_2[..m2 * inter],
                &mut sc.proj_2[..m2 * h],
            );
            for i in 0..m2 * h {
                sc.hidden_2[i] += sc.proj_2[i];
            }
        }

        // Final norm on position 1 of each lane -> `lm_head[0]` (batched `m`) -> sample `cb1`
        for a in 0..m {
            let row1 = (2 * a + 1) * h;
            rmsnorm(
                &sc.hidden_2[row1..row1 + h],
                &cp.final_norm,
                DEFAULT_RMS_EPS,
                &mut sc.normed_1[a * h..(a + 1) * h],
            );
        }
        cp.lm_heads[0].matmul(
            &self.backend,
            pool,
            arena,
            m,
            &sc.normed_1[..m * h],
            &mut sc.logits[..m * vocab],
        );
        let mut prev_cb = [0u32; MAX_AR_BATCH_SIZE];
        for a in 0..m {
            let b = active_lanes[a];
            let c = sample_subtalker(
                &mut sc.sampling,
                &mut sc.logits[a * vocab..(a + 1) * vocab],
                &requests[b],
                &mut rngs[b],
            );
            prev_cb[a] = c;
            frames_out[a][1] = c as u16;
        }

        // Step B: Autoregressive CP steps `g = 1 .. cp.num_steps` (`cb2..cb15`, batched `m`)
        for g in 1..cp.num_steps {
            if cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(TtsError::Cancelled);
            }
            for a in 0..m {
                let emb_slice = &mut sc.emb_2048[a * talker_h..(a + 1) * talker_h];
                cp.codec_embeddings[g - 1].lookup(prev_cb[a] as usize, emb_slice);
                let sum_slice = &mut talker_sum_out[a * talker_h..(a + 1) * talker_h];
                for j in 0..talker_h {
                    sum_slice[j] += emb_slice[j];
                }
            }
            self.project_small_to_mtp(
                pool,
                arena,
                m,
                &sc.emb_2048[..m * talker_h],
                &mut sc.hidden_1[..m * h],
            );

            let pos = g + 1;
            let seq_len = pos + 1;

            for (l_idx, layer) in cp.layers.iter().enumerate() {
                if cancel.is_some_and(CancelToken::is_cancelled) {
                    return Err(TtsError::Cancelled);
                }
                rmsnorm_batch(
                    &sc.hidden_1[..m * h],
                    &layer.input_norm,
                    h,
                    DEFAULT_RMS_EPS,
                    &mut sc.normed_1[..m * h],
                );
                layer.q_proj.matmul(
                    &self.backend,
                    pool,
                    arena,
                    m,
                    &sc.normed_1[..m * h],
                    &mut sc.q_1[..m * q_dim],
                );
                layer.k_proj.matmul(
                    &self.backend,
                    pool,
                    arena,
                    m,
                    &sc.normed_1[..m * h],
                    &mut sc.k_1[..m * kv_dim],
                );
                layer.v_proj.matmul(
                    &self.backend,
                    pool,
                    arena,
                    m,
                    &sc.normed_1[..m * h],
                    &mut sc.v_1[..m * kv_dim],
                );

                for a in 0..m {
                    let q_row = &mut sc.q_1[a * q_dim..(a + 1) * q_dim];
                    for head in 0..cp.num_heads {
                        rmsnorm_inplace(
                            &mut q_row[head * cp.head_dim..(head + 1) * cp.head_dim],
                            &layer.q_norm,
                            DEFAULT_RMS_EPS,
                        );
                    }
                    cp.rope.apply_inplace(q_row, cp.num_heads, pos);

                    let k_row = &mut sc.k_1[a * kv_dim..(a + 1) * kv_dim];
                    for kh in 0..cp.num_kv_heads {
                        rmsnorm_inplace(
                            &mut k_row[kh * cp.head_dim..(kh + 1) * cp.head_dim],
                            &layer.k_norm,
                            DEFAULT_RMS_EPS,
                        );
                    }
                    cp.rope.apply_inplace(k_row, cp.num_kv_heads, pos);

                    let k_cache = &mut sc.k_cache[a][l_idx];
                    let v_cache = &mut sc.v_cache[a][l_idx];
                    k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(k_row);
                    v_cache[pos * kv_dim..(pos + 1) * kv_dim]
                        .copy_from_slice(&sc.v_1[a * kv_dim..(a + 1) * kv_dim]);

                    gqa_short_seq_attn(
                        q_row,
                        k_cache,
                        v_cache,
                        seq_len,
                        cp.num_heads,
                        cp.num_kv_heads,
                        cp.head_dim,
                        &mut sc.attn_1[a * q_dim..(a + 1) * q_dim],
                    );
                }

                layer.o_proj.matmul(
                    &self.backend,
                    pool,
                    arena,
                    m,
                    &sc.attn_1[..m * q_dim],
                    &mut sc.proj_1[..m * h],
                );
                for i in 0..m * h {
                    sc.hidden_1[i] += sc.proj_1[i];
                }

                rmsnorm_batch(
                    &sc.hidden_1[..m * h],
                    &layer.post_attn_norm,
                    h,
                    DEFAULT_RMS_EPS,
                    &mut sc.normed_1[..m * h],
                );
                layer.gate_proj.matmul(
                    &self.backend,
                    pool,
                    arena,
                    m,
                    &sc.normed_1[..m * h],
                    &mut sc.gate_1[..m * inter],
                );
                layer.up_proj.matmul(
                    &self.backend,
                    pool,
                    arena,
                    m,
                    &sc.normed_1[..m * h],
                    &mut sc.up_1[..m * inter],
                );
                silu_mul(
                    &sc.gate_1[..m * inter],
                    &sc.up_1[..m * inter],
                    &mut sc.swiglu_1[..m * inter],
                );
                layer.down_proj.matmul(
                    &self.backend,
                    pool,
                    arena,
                    m,
                    &sc.swiglu_1[..m * inter],
                    &mut sc.proj_1[..m * h],
                );
                for i in 0..m * h {
                    sc.hidden_1[i] += sc.proj_1[i];
                }
            }

            rmsnorm_batch(
                &sc.hidden_1[..m * h],
                &cp.final_norm,
                h,
                DEFAULT_RMS_EPS,
                &mut sc.normed_1[..m * h],
            );
            cp.lm_heads[g].matmul(
                &self.backend,
                pool,
                arena,
                m,
                &sc.normed_1[..m * h],
                &mut sc.logits[..m * vocab],
            );
            for a in 0..m {
                let b = active_lanes[a];
                let c = sample_subtalker(
                    &mut sc.sampling,
                    &mut sc.logits[a * vocab..(a + 1) * vocab],
                    &requests[b],
                    &mut rngs[b],
                );
                prev_cb[a] = c;
                frames_out[a][g + 1] = c as u16;
            }
        }

        // Accumulate final codebook embedding into each active lane's `talker_sum_out`
        for a in 0..m {
            cp.codec_embeddings[cp.num_steps - 1].add_lookup(
                prev_cb[a] as usize,
                &mut talker_sum_out[a * talker_h..(a + 1) * talker_h],
            );
        }
        Ok(())
    }

    #[inline]
    fn project_small_to_mtp(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        inp: &[f32],
        out: &mut [f32],
    ) {
        if let Some(w) = self.cp.small_to_mtp_w {
            w.matmul(&self.backend, pool, arena, m, inp, out);
            if let Some(bias) = &self.cp.small_to_mtp_b {
                let n = w.n();
                for r in 0..m {
                    let row = &mut out[r * n..(r + 1) * n];
                    for i in 0..n {
                        row[i] += bias[i];
                    }
                }
            }
        } else {
            out.copy_from_slice(inp);
        }
    }
}

struct BuiltPrompt {
    text_tokens: Vec<u32>,
    speaker_id: Option<u32>,
    language_id: Option<u32>,
    prefill_embeds: Vec<f32>,
    prefill_tokens: usize,
    fixed_prefix_tokens: usize,
    trailing_text_hiddens: Vec<Vec<f32>>,
}

/// Reusable zero-allocation scratchpad for the 5L Code Predictor (`L <= 16`).
struct CpScratch {
    sampling: SamplingScratch,
    mtp_in_2: Vec<f32>,
    hidden_2: Vec<f32>,
    normed_2: Vec<f32>,
    q_2: Vec<f32>,
    k_2: Vec<f32>,
    v_2: Vec<f32>,
    attn_2: Vec<f32>,
    proj_2: Vec<f32>,
    gate_2: Vec<f32>,
    up_2: Vec<f32>,
    swiglu_2: Vec<f32>,

    emb_2048: Vec<f32>,
    hidden_1: Vec<f32>,
    normed_1: Vec<f32>,
    q_1: Vec<f32>,
    k_1: Vec<f32>,
    v_1: Vec<f32>,
    attn_1: Vec<f32>,
    proj_1: Vec<f32>,
    gate_1: Vec<f32>,
    up_1: Vec<f32>,
    swiglu_1: Vec<f32>,
    logits: Vec<f32>,

    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

impl CpScratch {
    fn new(cp: &CodePredictorWeights<'_>) -> Self {
        let h = cp.hidden_size;
        let q_dim = cp.num_heads * cp.head_dim;
        let kv_dim = cp.num_kv_heads * cp.head_dim;
        let inter = cp.intermediate_size;
        let emb_dim = cp.codec_embeddings[0].dim();
        Self {
            sampling: SamplingScratch::new(cp.vocab_size),
            mtp_in_2: vec![0.0f32; 2 * emb_dim],
            hidden_2: vec![0.0f32; 2 * h],
            normed_2: vec![0.0f32; 2 * h],
            q_2: vec![0.0f32; 2 * q_dim],
            k_2: vec![0.0f32; 2 * kv_dim],
            v_2: vec![0.0f32; 2 * kv_dim],
            attn_2: vec![0.0f32; 2 * q_dim],
            proj_2: vec![0.0f32; 2 * h],
            gate_2: vec![0.0f32; 2 * inter],
            up_2: vec![0.0f32; 2 * inter],
            swiglu_2: vec![0.0f32; 2 * inter],

            emb_2048: vec![0.0f32; emb_dim],
            hidden_1: vec![0.0f32; h],
            normed_1: vec![0.0f32; h],
            q_1: vec![0.0f32; q_dim],
            k_1: vec![0.0f32; kv_dim],
            v_1: vec![0.0f32; kv_dim],
            attn_1: vec![0.0f32; q_dim],
            proj_1: vec![0.0f32; h],
            gate_1: vec![0.0f32; inter],
            up_1: vec![0.0f32; inter],
            swiglu_1: vec![0.0f32; inter],
            logits: vec![0.0f32; cp.vocab_size],

            k_cache: vec![vec![0.0f32; CP_MAX_SEQ * kv_dim]; cp.num_layers],
            v_cache: vec![vec![0.0f32; CP_MAX_SEQ * kv_dim]; cp.num_layers],
        }
    }
}

/// Reusable zero-allocation scratchpad for batched 5L Code Predictor (`B = 1..=4`, `L <= 16` per lane).
struct CpBatchScratch {
    sampling: SamplingScratch,
    mtp_in_2: Vec<f32>,
    hidden_2: Vec<f32>,
    normed_2: Vec<f32>,
    q_2: Vec<f32>,
    k_2: Vec<f32>,
    v_2: Vec<f32>,
    attn_2: Vec<f32>,
    proj_2: Vec<f32>,
    gate_2: Vec<f32>,
    up_2: Vec<f32>,
    swiglu_2: Vec<f32>,

    emb_2048: Vec<f32>,
    hidden_1: Vec<f32>,
    normed_1: Vec<f32>,
    q_1: Vec<f32>,
    k_1: Vec<f32>,
    v_1: Vec<f32>,
    attn_1: Vec<f32>,
    proj_1: Vec<f32>,
    gate_1: Vec<f32>,
    up_1: Vec<f32>,
    swiglu_1: Vec<f32>,
    logits: Vec<f32>,

    /// Per-lane L1/L2-resident KV cache: `[lane][layer][CP_MAX_SEQ * kv_dim]`.
    k_cache: Vec<Vec<Vec<f32>>>,
    v_cache: Vec<Vec<Vec<f32>>>,
}

impl CpBatchScratch {
    fn new(cp: &CodePredictorWeights<'_>, max_batch: usize) -> Self {
        let h = cp.hidden_size;
        let q_dim = cp.num_heads * cp.head_dim;
        let kv_dim = cp.num_kv_heads * cp.head_dim;
        let inter = cp.intermediate_size;
        let emb_dim = cp.codec_embeddings[0].dim();
        let m2 = 2 * max_batch;
        Self {
            sampling: SamplingScratch::new(cp.vocab_size),
            mtp_in_2: vec![0.0f32; m2 * emb_dim],
            hidden_2: vec![0.0f32; m2 * h],
            normed_2: vec![0.0f32; m2 * h],
            q_2: vec![0.0f32; m2 * q_dim],
            k_2: vec![0.0f32; m2 * kv_dim],
            v_2: vec![0.0f32; m2 * kv_dim],
            attn_2: vec![0.0f32; m2 * q_dim],
            proj_2: vec![0.0f32; m2 * h],
            gate_2: vec![0.0f32; m2 * inter],
            up_2: vec![0.0f32; m2 * inter],
            swiglu_2: vec![0.0f32; m2 * inter],

            emb_2048: vec![0.0f32; max_batch * emb_dim],
            hidden_1: vec![0.0f32; max_batch * h],
            normed_1: vec![0.0f32; max_batch * h],
            q_1: vec![0.0f32; max_batch * q_dim],
            k_1: vec![0.0f32; max_batch * kv_dim],
            v_1: vec![0.0f32; max_batch * kv_dim],
            attn_1: vec![0.0f32; max_batch * q_dim],
            proj_1: vec![0.0f32; max_batch * h],
            gate_1: vec![0.0f32; max_batch * inter],
            up_1: vec![0.0f32; max_batch * inter],
            swiglu_1: vec![0.0f32; max_batch * inter],
            logits: vec![0.0f32; max_batch * cp.vocab_size],

            k_cache: vec![vec![vec![0.0f32; CP_MAX_SEQ * kv_dim]; cp.num_layers]; max_batch],
            v_cache: vec![vec![vec![0.0f32; CP_MAX_SEQ * kv_dim]; cp.num_layers]; max_batch],
        }
    }
}

// Each worker reuses its own stack slice across heads/queries. Longer
// contexts spill to a temporary allocation that is never retained.
const STACK_SCORES: usize = 1024;

fn attention_scores<'a>(
    len: usize,
    stack: &'a mut [f32; STACK_SCORES],
    spill: &'a mut Vec<f32>,
) -> &'a mut [f32] {
    if len <= stack.len() {
        &mut stack[..len]
    } else {
        spill.resize(len, 0.0);
        spill
    }
}

/// Parallel head-major causal GQA attention across `m` batched active sentences where each lane `ti`
/// attends over its own `[0..=lane_pos[ti]]` slice of its per-lane KV cache.
#[allow(clippy::too_many_arguments)]
fn gqa_causal_attn_head_major_batched(
    pool: &ClusterThreadPool,
    q: &[f32],
    k_ptrs: &[usize],
    v_ptrs: &[usize],
    lane_ids: &[usize],
    lane_pos: &[usize],
    lane_max_seqs: &[usize],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let m = lane_ids.len();
    let group_size = num_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let q_dim = num_heads * head_dim;
    let max_seq_len = lane_pos.iter().copied().max().unwrap_or(0) + 1;

    let q_addr = q.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;

    pool.parallel_for(m * num_heads, 2, |item_start, item_end| {
        let mut stack = [0.0; STACK_SCORES];
        let mut spill = Vec::new();
        let scores = attention_scores(max_seq_len, &mut stack, &mut spill);
        let q_ptr = q_addr as *const f32;
        let o_ptr = out_addr as *mut f32;

        for idx in item_start..item_end {
            let ti = idx / num_heads;
            let h = idx % num_heads;
            let kv_h = h / group_size;
            let b = lane_ids[ti];
            let seq_len = lane_pos[ti] + 1;
            let max_seq_b = lane_max_seqs[b];
            let kv_base = kv_h * max_seq_b * head_dim;
            let k_ptr = k_ptrs[ti] as *const f32;
            let v_ptr = v_ptrs[ti] as *const f32;

            let q_head = unsafe {
                std::slice::from_raw_parts(q_ptr.add(ti * q_dim + h * head_dim), head_dim)
            };
            let o_head = unsafe {
                std::slice::from_raw_parts_mut(o_ptr.add(ti * q_dim + h * head_dim), head_dim)
            };

            let mut max_score = f32::NEG_INFINITY;
            for tk in 0..seq_len {
                let k_head = unsafe {
                    std::slice::from_raw_parts(k_ptr.add(kv_base + tk * head_dim), head_dim)
                };
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_head[d] * k_head[d];
                }
                let sc = dot * inv_sqrt_d;
                scores[tk] = sc;
                if sc > max_score {
                    max_score = sc;
                }
            }

            let mut sum_exp = 0.0f32;
            for tk in 0..seq_len {
                let e = (scores[tk] - max_score).exp();
                scores[tk] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0f32 / sum_exp;

            o_head.fill(0.0);
            for tk in 0..seq_len {
                let w = scores[tk] * inv_sum;
                let v_head = unsafe {
                    std::slice::from_raw_parts(v_ptr.add(kv_base + tk * head_dim), head_dim)
                };
                for d in 0..head_dim {
                    o_head[d] += w * v_head[d];
                }
            }
        }
    });
}

/// Parallel head-major causal GQA attention for Talker (`M` queries at `pos_start..pos_start+M`).
/// `k_cache` and `v_cache` have layout `[num_kv_heads, max_seq, head_dim]`.
#[allow(clippy::too_many_arguments)]
fn gqa_causal_attn_head_major(
    pool: &ClusterThreadPool,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    m: usize,
    pos_start: usize,
    max_seq: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let group_size = num_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let q_dim = num_heads * head_dim;

    let q_addr = q.as_ptr() as usize;
    let k_addr = k_cache.as_ptr() as usize;
    let v_addr = v_cache.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;

    pool.parallel_for(num_heads, 2, |h_start, h_end| {
        let max_len = pos_start + m;
        let mut stack = [0.0; STACK_SCORES];
        let mut spill = Vec::new();
        let scores = attention_scores(max_len, &mut stack, &mut spill);
        let q_ptr = q_addr as *const f32;
        let k_ptr = k_addr as *const f32;
        let v_ptr = v_addr as *const f32;
        let o_ptr = out_addr as *mut f32;

        for h in h_start..h_end {
            let kv_h = h / group_size;
            let kv_base = kv_h * max_seq * head_dim;

            for tq in 0..m {
                let seq_len = pos_start + tq + 1;
                let q_head = unsafe {
                    std::slice::from_raw_parts(q_ptr.add(tq * q_dim + h * head_dim), head_dim)
                };
                let o_head = unsafe {
                    std::slice::from_raw_parts_mut(o_ptr.add(tq * q_dim + h * head_dim), head_dim)
                };

                let mut max_score = f32::NEG_INFINITY;
                for tk in 0..seq_len {
                    let k_head = unsafe {
                        std::slice::from_raw_parts(k_ptr.add(kv_base + tk * head_dim), head_dim)
                    };
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_head[d] * k_head[d];
                    }
                    let sc = dot * inv_sqrt_d;
                    scores[tk] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }

                let mut sum_exp = 0.0f32;
                for tk in 0..seq_len {
                    let e = (scores[tk] - max_score).exp();
                    scores[tk] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;

                o_head.fill(0.0);
                for tk in 0..seq_len {
                    let w = scores[tk] * inv_sum;
                    let v_head = unsafe {
                        std::slice::from_raw_parts(v_ptr.add(kv_base + tk * head_dim), head_dim)
                    };
                    for d in 0..head_dim {
                        o_head[d] += w * v_head[d];
                    }
                }
            }
        }
    });
}

fn load_linear<'a>(
    container: &'a QttsContainer,
    repack: &'a RepackCache,
    name: &str,
) -> Result<LinearWeight<'a>, TtsError> {
    let (entry, _) = container
        .tensor_bytes(name)
        .ok_or_else(|| TtsError::InvalidModel(format!("missing linear tensor: {name}")))?;
    match entry.dtype {
        QuantDType::Q4_0G32 => {
            let view = repack.get(name).ok_or_else(|| {
                TtsError::InvalidModel(format!("missing repacked Q4 tensor in RepackCache: {name}"))
            })?;
            if entry.ndim != 2 || entry.shape[..2] != [view.n as u64, view.k as u64] {
                return Err(TtsError::InvalidModel(format!(
                    "repacked dimensions differ for {name}"
                )));
            }
            Ok(LinearWeight::Q4(view))
        }
        QuantDType::Q8_0G32 => Ok(LinearWeight::Q8(container.tensor_q8_view(name)?)),
        other => Err(TtsError::InvalidModel(format!(
            "unsupported linear weight dtype {other:?} for {name}"
        ))),
    }
}

fn load_embedding<'a>(
    container: &'a QttsContainer,
    name: &str,
) -> Result<EmbeddingTable<'a>, TtsError> {
    let (entry, bytes) = container
        .tensor_bytes(name)
        .ok_or_else(|| TtsError::InvalidModel(format!("missing embedding tensor: {name}")))?;
    if entry.ndim != 2 {
        return Err(TtsError::InvalidModel(format!(
            "embedding {name} must be 2D, got ndim={}",
            entry.ndim
        )));
    }
    let rows = entry.shape[0] as usize;
    let dim = entry.shape[1] as usize;
    match entry.dtype {
        QuantDType::F16 => {
            if rows.checked_mul(dim).and_then(|n| n.checked_mul(2)) != Some(bytes.len()) {
                return Err(TtsError::InvalidModel(format!(
                    "truncated F16 embedding {name}"
                )));
            }
            Ok(EmbeddingTable::F16 { rows, dim, bytes })
        }
        QuantDType::Q8_0G32 => Ok(EmbeddingTable::Q8(container.tensor_q8_view(name)?)),
        other => Err(TtsError::InvalidModel(format!(
            "unsupported embedding dtype {other:?} for {name}"
        ))),
    }
}

fn load_decoder_layer<'a>(
    container: &'a QttsContainer,
    repack: &'a RepackCache,
    prefix: &str,
) -> Result<DecoderLayerWeights<'a>, TtsError> {
    Ok(DecoderLayerWeights {
        input_norm: container.tensor_f32_vec(&format!("{prefix}.input_layernorm.weight"))?,
        post_attn_norm: container
            .tensor_f32_vec(&format!("{prefix}.post_attention_layernorm.weight"))?,
        q_norm: container.tensor_f32_vec(&format!("{prefix}.self_attn.q_norm.weight"))?,
        k_norm: container.tensor_f32_vec(&format!("{prefix}.self_attn.k_norm.weight"))?,
        q_proj: load_linear(container, repack, &format!("{prefix}.self_attn.q_proj.weight"))?,
        k_proj: load_linear(container, repack, &format!("{prefix}.self_attn.k_proj.weight"))?,
        v_proj: load_linear(container, repack, &format!("{prefix}.self_attn.v_proj.weight"))?,
        o_proj: load_linear(container, repack, &format!("{prefix}.self_attn.o_proj.weight"))?,
        gate_proj: load_linear(container, repack, &format!("{prefix}.mlp.gate_proj.weight"))?,
        up_proj: load_linear(container, repack, &format!("{prefix}.mlp.up_proj.weight"))?,
        down_proj: load_linear(container, repack, &format!("{prefix}.mlp.down_proj.weight"))?,
    })
}

// One workspace per generation and decoder, shared serially by active lanes.
// Both vocabulary sizes are checked at bind time. No state enters the shared cache.
struct SamplingScratch {
    candidates: Vec<(usize, f32)>,
    seen: Vec<bool>,
}

impl SamplingScratch {
    fn new(vocab: usize) -> Self {
        assert!(vocab <= u16::MAX as usize + 1);
        Self {
            candidates: Vec::with_capacity(vocab),
            seen: Vec::new(),
        }
    }
}

/// Apply official Qwen3-TTS Talker suppression mask, repetition penalty, min_new_tokens,
/// and top-k/top-p/temperature sampling (or greedy argmax).
fn sample_talker_cb0(
    scratch: &mut SamplingScratch,
    logits: &mut [f32],
    history: &[u32],
    frames_generated: usize,
    cfg: &ArGenerateConfig,
    rng: &mut SplitMix64,
) -> u32 {
    let vocab = logits.len();
    // 1. Suppress control tokens `[vocab - 1024 .. vocab)` except `CODEC_EOS_ID`
    // (matches `modeling_qwen3_tts.py` lines 2059-2063).
    let suppress_start = vocab.saturating_sub(1024);
    for (id, v) in logits.iter_mut().enumerate().skip(suppress_start) {
        if id as u32 != CODEC_EOS_ID {
            *v = f32::NEG_INFINITY;
        }
    }
    // 2. Enforce `min_new_tokens`
    if frames_generated < cfg.min_frames && (CODEC_EOS_ID as usize) < vocab {
        logits[CODEC_EOS_ID as usize] = f32::NEG_INFINITY;
    }
    // 3. HuggingFace-style repetition penalty on previously emitted `cb0` tokens
    if cfg.repetition_penalty > 1.0 && !history.is_empty() {
        let pen = cfg.repetition_penalty;
        // Deduplicate by scanning history (short sequence, <= max_frames)
        let seen = &mut scratch.seen;
        seen.clear();
        seen.resize(vocab, false);
        for &tok in history {
            let idx = tok as usize;
            if idx < vocab && !seen[idx] {
                seen[idx] = true;
                let v = logits[idx];
                if v.is_finite() {
                    logits[idx] = if v < 0.0 { v * pen } else { v / pen };
                }
            }
        }
    }
    sample_logits(
        &mut scratch.candidates,
        logits,
        cfg.do_sample,
        cfg.temperature,
        cfg.top_k,
        cfg.top_p,
        rng,
    )
}

fn sample_subtalker(
    scratch: &mut SamplingScratch,
    logits: &mut [f32],
    cfg: &ArGenerateConfig,
    rng: &mut SplitMix64,
) -> u32 {
    sample_logits(
        &mut scratch.candidates,
        logits,
        cfg.subtalker_do_sample,
        cfg.subtalker_temperature,
        cfg.subtalker_top_k,
        cfg.subtalker_top_p,
        rng,
    )
}

fn sample_logits(
    candidates: &mut Vec<(usize, f32)>,
    logits: &[f32],
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SplitMix64,
) -> u32 {
    if !do_sample || temperature <= 1e-5 {
        return argmax(logits);
    }

    rank_candidates(candidates, logits, temperature, top_k);
    if candidates.is_empty() {
        return 0;
    }
    draw_candidate(candidates, top_p, rng)
}

fn rank_candidates(
    candidates: &mut Vec<(usize, f32)>,
    logits: &[f32],
    temperature: f32,
    top_k: usize,
) {
    let inv_t = 1.0 / temperature;
    let refill = |dst: &mut Vec<(usize, f32)>| {
        dst.clear();
        for (id, &v) in logits.iter().enumerate() {
            if v.is_finite() {
                dst.push((id, v * inv_t));
            }
        }
    };
    refill(candidates);
    let descending = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1);
    if top_k > 0 && top_k < candidates.len() {
        // The pivot is the best excluded score. Ties below it cannot affect
        // the selected prefix. Compare scaled scores, including signed zero.
        let (prefix, pivot, _) = candidates.select_nth_unstable_by(top_k, descending);
        prefix.sort_unstable_by(descending);
        if !prefix.windows(2).any(|w| descending(&w[0], &w[1]).is_eq())
            && !descending(&prefix[top_k - 1], pivot).is_eq()
        {
            candidates.truncate(top_k);
            return;
        }
        // Unstable sort's tie order depends on the original input permutation.
        refill(candidates);
    }
    candidates.sort_unstable_by(descending);
    if top_k > 0 {
        candidates.truncate(top_k);
    }
}

fn draw_candidate(
    candidates: &mut Vec<(usize, f32)>,
    top_p: f32,
    rng: &mut SplitMix64,
) -> u32 {
    let max_l = candidates[0].1;
    let mut sum = 0.0f32;
    for (_, v) in candidates.iter_mut() {
        *v = (*v - max_l).exp();
        sum += *v;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return candidates[0].0 as u32;
    }
    for (_, v) in candidates.iter_mut() {
        *v /= sum;
    }

    if top_p < 1.0 && top_p > 0.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in candidates.iter() {
            cum += *p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        candidates.truncate(keep.max(1));
        let renorm: f32 = candidates.iter().map(|(_, p)| *p).sum();
        if renorm > 0.0 {
            for (_, p) in candidates.iter_mut() {
                *p /= renorm;
            }
        }
    }

    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for &(idx, p) in candidates.iter() {
        acc += p;
        if r <= acc {
            return idx as u32;
        }
    }
    candidates.last().map_or(0, |&(idx, _)| idx as u32)
}

#[inline]
fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32;
        u / ((1u32 << 24) as f32)
    }
}

fn default_speaker_ids() -> HashMap<String, u32> {
    HashMap::from([
        ("serena".into(), 3066),
        ("vivian".into(), 3065),
        ("uncle_fu".into(), 3010),
        ("ryan".into(), 3061),
        ("aiden".into(), 2861),
        ("ono_anna".into(), 2873),
        ("sohee".into(), 2864),
        ("eric".into(), 2875),
        ("dylan".into(), 2878),
    ])
}

fn default_language_ids() -> HashMap<String, u32> {
    HashMap::from([
        ("chinese".into(), 2055),
        ("english".into(), 2050),
        ("german".into(), 2053),
        ("italian".into(), 2070),
        ("portuguese".into(), 2071),
        ("spanish".into(), 2054),
        ("japanese".into(), 2058),
        ("korean".into(), 2064),
        ("french".into(), 2061),
        ("russian".into(), 2069),
        ("beijing_dialect".into(), 2074),
        ("sichuan_dialect".into(), 2062),
    ])
}

/// Write `[T, 16]` RVQ codes to a simple binary file (`[magic: "QCOD0001", T: u32 LE, C: u32 LE, codes: T*C u16 LE]`)
/// so downstream `Code2Wav` tools and validators can consume them directly.
pub fn write_codes_bin(path: &std::path::Path, frames: &[[u16; NUM_CODEBOOKS]]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"QCOD0001")?;
    f.write_all(&(frames.len() as u32).to_le_bytes())?;
    f.write_all(&(NUM_CODEBOOKS as u32).to_le_bytes())?;
    for frame in frames {
        for &code in frame {
            f.write_all(&code.to_le_bytes())?;
        }
    }
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qtts_format::{crc32_ieee, QTTS_HEADER_LEN, QTTS_MAGIC, QTTS_VERSION};
    use crate::qwen3_tokenizer::{
        build_gpt2_byte_tables, ORIG_ASSISTANT_ID, ORIG_IM_END_ID, ORIG_IM_START_ID,
        ORIG_NEWLINE_ID, ORIG_TTS_BOS_ID, ORIG_TTS_EOS_ID, ORIG_TTS_PAD_ID,
    };
    use std::io::Write;
    use voice_contract::ModelSource;
    use voice_hal::arena::align_up;
    use voice_hal::quant::{f16_from_f32, CanonicalQ4G32, CanonicalQ8G32};
    use voice_hal::{ClusterRole, DeviceProfile};

    #[test]
    fn talker_workspace_reuses_capacity_but_never_prior_samples() {
        let mut workspace = TalkerWorkspace::default();
        workspace.reset(2, 120);
        let bytes = workspace.retained_bytes();
        workspace.keys[0].fill(42.0);
        workspace.values[1].fill(-1.0);
        for len in [17, 120] {
            workspace.reset(2, len);
            assert_eq!(workspace.retained_bytes(), bytes);
            for layer in workspace.keys.iter().chain(&workspace.values) {
                assert_eq!(layer.len(), len);
                assert!(layer.iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn partial_selection_matches_full_sort_and_seeded_top_p() {
        let mut data = SplitMix64::new(123);
        let cases = [
            (0..2048).map(|_| data.next_f32()).collect::<Vec<_>>(),
            (0..257).map(|i| ((i * 31) % 17) as f32).collect(),
            vec![1.0; 128],
            vec![3.0, 1.0, 2.0, 2.0, 0.0],
            vec![3.0, 3.0, 2.0, 1.0, 0.0],
            vec![f32::NAN, -0.0, 0.0, f32::INFINITY, 1.0, f32::NEG_INFINITY],
            vec![f32::MAX, f32::MAX, 0.0],
            vec![f32::NEG_INFINITY, f32::NAN],
        ];
        let mut scratch = SamplingScratch::new(2048);
        let ptr = scratch.candidates.as_ptr();
        for logits in cases {
            for temp in [0.4_f32, 0.6, 1.0] {
                for k in [0, 1, 2, 3, 16, 24, logits.len() - 1, logits.len(), usize::MAX] {
                    // Original full sort in token order, before softmax/Top-P.
                    let inv_t = 1.0 / temp;
                    let mut full: Vec<_> = logits.iter().enumerate()
                        .filter(|(_, &v)| v.is_finite())
                        .map(|(id, &v)| (id, v * inv_t))
                        .collect();
                    full.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    if k > 0 {
                        full.truncate(k);
                    }
                    rank_candidates(&mut scratch.candidates, &logits, temp, k);
                    assert_eq!(scratch.candidates, full);
                    for seed in [0, 42, u64::MAX] {
                        let mut expected = SplitMix64::new(seed);
                        let mut actual = SplitMix64::new(seed);
                        for p in [0.0, 0.01, 0.8, 0.82, 1.0] {
                            let want = if full.is_empty() {
                                0
                            } else {
                                draw_candidate(&mut full.clone(), p, &mut expected)
                            };
                            let got = sample_logits(
                                &mut scratch.candidates, &logits, true, temp, k, p, &mut actual,
                            );
                            assert_eq!(got, want, "seed={seed}, temp={temp}, k={k}, p={p}");
                            assert_eq!(actual.state, expected.state);
                        }
                    }
                }
            }
        }
        assert_eq!(scratch.candidates.as_ptr(), ptr);
    }

    #[test]
    fn talker_scratch_resets_repetition_mask_between_lanes() {
        let mut scratch = SamplingScratch::new(2048);
        let cfg = ArGenerateConfig {
            do_sample: false,
            repetition_penalty: 2.0,
            ..Default::default()
        };
        let mut rng = SplitMix64::new(42);
        for id in [0, 1, 0, 0] {
            let mut logits = vec![0.0; 2048];
            logits[..2].fill(1.0);
            let got = sample_talker_cb0(&mut scratch, &mut logits, &[id, id], 2, &cfg, &mut rng);
            assert_eq!(got, 1 - id);
            assert_eq!(logits[id as usize], 0.5);
        }
    }

    #[test]
    fn attention_scores_spill_only_above_stack_limit() {
        let mut stack = [0.0; STACK_SCORES];
        let mut spill = Vec::new();
        for len in [1, STACK_SCORES, STACK_SCORES + 1] {
            let scores = attention_scores(len, &mut stack, &mut spill);
            assert_eq!(scores.len(), len);
            scores[len - 1] = 1.0;
            assert_eq!(spill.is_empty(), len <= STACK_SCORES);
        }
    }

    /// Build a compact synthetic `.qtts` container with real Talker (2L) + Code Predictor (2L, 15 heads)
    /// dimensions (`H=64, I=128, CP_H=32, CP_I=64, head_dim=16, heads=4, kv=2, codec_vocab=2200, cp_vocab=64`)
    /// so `cargo test --workspace` exercises the entire AR engine end-to-end in milliseconds!
    fn build_tiny_qtts(path: &std::path::Path) {
        let th = 64usize;
        let ti = 128usize;
        let cph = 32usize;
        let cpi = 64usize;
        let hd = 16usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let qd = heads * hd; // 64
        let kvd = kv_heads * hd; // 32
        let codec_vocab = 2200usize;
        let cp_vocab = 64usize;

        // Build minimal pruned vocab (256 bytes + 6 control tokens = 262 rows)
        let (b2c, _) = build_gpt2_byte_tables();
        let mut vocab_map = serde_json::Map::new();
        let mut remap: Vec<u32> = Vec::new();
        let mut next_orig = 0u32;
        for b in 0..256usize {
            let oid = if b == 0x0A {
                ORIG_NEWLINE_ID
            } else {
                if next_orig == ORIG_NEWLINE_ID {
                    next_orig += 1;
                }
                let v = next_orig;
                next_orig += 1;
                v
            };
            let pid = remap.len() as u32;
            remap.push(oid);
            vocab_map.insert(b2c[b].to_string(), serde_json::Value::from(pid));
        }
        for &(lbl, oid) in &[
            ("<assistant_token_id>", ORIG_ASSISTANT_ID),
            ("<|im_start|>", ORIG_IM_START_ID),
            ("<|im_end|>", ORIG_IM_END_ID),
            ("<tts_pad>", ORIG_TTS_PAD_ID),
            ("<tts_text_bos>", ORIG_TTS_BOS_ID),
            ("<tts_text_eod>", ORIG_TTS_EOS_ID),
        ] {
            let pid = remap.len() as u32;
            remap.push(oid);
            vocab_map.insert(lbl.to_string(), serde_json::Value::from(pid));
        }
        let text_vocab = remap.len();
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": { "type": "BPE", "vocab": vocab_map }
        })
        .to_string()
        .into_bytes();

        let mut rng = SplitMix64::new(12345);
        let mut rand_mat = |rows: usize, cols: usize, scale: f32| -> Vec<f32> {
            (0..rows * cols)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                .collect()
        };

        struct Blob {
            name: String,
            module: u16,
            dtype: QuantDType,
            gs: u16,
            shape: Vec<u64>,
            data: Vec<u8>,
        }
        let mut blobs: Vec<Blob> = Vec::new();

        let push_f32 = |blobs: &mut Vec<Blob>, name: String, module: u16, v: &[f32]| {
            let mut data = Vec::with_capacity(v.len() * 4);
            for &x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            blobs.push(Blob {
                name,
                module,
                dtype: QuantDType::F32,
                gs: 0,
                shape: vec![v.len() as u64],
                data,
            });
        };
        let push_q4 = |blobs: &mut Vec<Blob>, name: String, module: u16, w: &[f32], n: usize, k: usize| {
            let q4 = CanonicalQ4G32::quantize_from_f32(w, n, k, 32);
            blobs.push(Blob {
                name,
                module,
                dtype: QuantDType::Q4_0G32,
                gs: 32,
                shape: vec![n as u64, k as u64],
                data: q4.to_payload_bytes(),
            });
        };
        let push_q8 = |blobs: &mut Vec<Blob>, name: String, module: u16, w: &[f32], n: usize, k: usize| {
            let q8 = CanonicalQ8G32::quantize_from_f32(w, n, k, 32);
            blobs.push(Blob {
                name,
                module,
                dtype: QuantDType::Q8_0G32,
                gs: 32,
                shape: vec![n as u64, k as u64],
                data: q8.to_payload_bytes(),
            });
        };

        // Text embedding (F16)
        let te = rand_mat(text_vocab, th, 0.2);
        let mut te_bytes = Vec::with_capacity(te.len() * 2);
        for &v in &te {
            te_bytes.extend_from_slice(&f16_from_f32(v).to_le_bytes());
        }
        blobs.push(Blob {
            name: "talker.model.text_embedding.weight".into(),
            module: 0,
            dtype: QuantDType::F16,
            gs: 0,
            shape: vec![text_vocab as u64, th as u64],
            data: te_bytes,
        });

        // Text projection
        push_q4(&mut blobs, "talker.text_projection.linear_fc1.weight".into(), 1, &rand_mat(th, th, 0.1), th, th);
        push_f32(&mut blobs, "talker.text_projection.linear_fc1.bias".into(), 1, &vec![0.0; th]);
        push_q4(&mut blobs, "talker.text_projection.linear_fc2.weight".into(), 1, &rand_mat(th, th, 0.1), th, th);
        push_f32(&mut blobs, "talker.text_projection.linear_fc2.bias".into(), 1, &vec![0.0; th]);

        // Talker codec embedding & head (bias EOS row slightly so tiny model can hit EOS cleanly)
        push_q8(&mut blobs, "talker.model.codec_embedding.weight".into(), 1, &rand_mat(codec_vocab, th, 0.1), codec_vocab, th);
        push_q8(&mut blobs, "talker.codec_head.weight".into(), 1, &rand_mat(codec_vocab, th, 0.1), codec_vocab, th);
        push_f32(&mut blobs, "talker.model.norm.weight".into(), 1, &vec![1.0; th]);

        for l in 0..2 {
            let p = format!("talker.model.layers.{l}");
            push_f32(&mut blobs, format!("{p}.input_layernorm.weight"), 1, &vec![1.0; th]);
            push_f32(&mut blobs, format!("{p}.post_attention_layernorm.weight"), 1, &vec![1.0; th]);
            push_f32(&mut blobs, format!("{p}.self_attn.q_norm.weight"), 1, &vec![1.0; hd]);
            push_f32(&mut blobs, format!("{p}.self_attn.k_norm.weight"), 1, &vec![1.0; hd]);
            push_q4(&mut blobs, format!("{p}.self_attn.q_proj.weight"), 1, &rand_mat(qd, th, 0.1), qd, th);
            push_q4(&mut blobs, format!("{p}.self_attn.k_proj.weight"), 1, &rand_mat(kvd, th, 0.1), kvd, th);
            push_q8(&mut blobs, format!("{p}.self_attn.v_proj.weight"), 1, &rand_mat(kvd, th, 0.1), kvd, th);
            push_q4(&mut blobs, format!("{p}.self_attn.o_proj.weight"), 1, &rand_mat(th, qd, 0.1), th, qd);
            push_q4(&mut blobs, format!("{p}.mlp.gate_proj.weight"), 1, &rand_mat(ti, th, 0.1), ti, th);
            push_q4(&mut blobs, format!("{p}.mlp.up_proj.weight"), 1, &rand_mat(ti, th, 0.1), ti, th);
            push_q8(&mut blobs, format!("{p}.mlp.down_proj.weight"), 1, &rand_mat(th, ti, 0.1), th, ti);
        }

        // Code Predictor (2L + small_to_mtp + 15 heads + 15 embeddings)
        push_q8(&mut blobs, "talker.code_predictor.small_to_mtp_projection.weight".into(), 2, &rand_mat(cph, th, 0.1), cph, th);
        push_f32(&mut blobs, "talker.code_predictor.small_to_mtp_projection.bias".into(), 2, &vec![0.0; cph]);
        push_f32(&mut blobs, "talker.code_predictor.model.norm.weight".into(), 2, &vec![1.0; cph]);

        for l in 0..2 {
            let p = format!("talker.code_predictor.model.layers.{l}");
            push_f32(&mut blobs, format!("{p}.input_layernorm.weight"), 2, &vec![1.0; cph]);
            push_f32(&mut blobs, format!("{p}.post_attention_layernorm.weight"), 2, &vec![1.0; cph]);
            push_f32(&mut blobs, format!("{p}.self_attn.q_norm.weight"), 2, &vec![1.0; hd]);
            push_f32(&mut blobs, format!("{p}.self_attn.k_norm.weight"), 2, &vec![1.0; hd]);
            push_q4(&mut blobs, format!("{p}.self_attn.q_proj.weight"), 2, &rand_mat(qd, cph, 0.1), qd, cph);
            push_q4(&mut blobs, format!("{p}.self_attn.k_proj.weight"), 2, &rand_mat(kvd, cph, 0.1), kvd, cph);
            push_q4(&mut blobs, format!("{p}.self_attn.v_proj.weight"), 2, &rand_mat(kvd, cph, 0.1), kvd, cph);
            push_q4(&mut blobs, format!("{p}.self_attn.o_proj.weight"), 2, &rand_mat(cph, qd, 0.1), cph, qd);
            push_q4(&mut blobs, format!("{p}.mlp.gate_proj.weight"), 2, &rand_mat(cpi, cph, 0.1), cpi, cph);
            push_q4(&mut blobs, format!("{p}.mlp.up_proj.weight"), 2, &rand_mat(cpi, cph, 0.1), cpi, cph);
            push_q4(&mut blobs, format!("{p}.mlp.down_proj.weight"), 2, &rand_mat(cph, cpi, 0.1), cph, cpi);
        }
        for i in 0..15 {
            push_q8(&mut blobs, format!("talker.code_predictor.lm_head.{i}.weight"), 2, &rand_mat(cp_vocab, cph, 0.1), cp_vocab, cph);
            push_q8(&mut blobs, format!("talker.code_predictor.model.codec_embedding.{i}.weight"), 2, &rand_mat(cp_vocab, th, 0.1), cp_vocab, th);
        }

        // Assemble QTTS0001 binary
        let meta_bytes = serde_json::json!({
            "model_id": "tiny-test-qwen3-tts",
            "preset": "tiny-test",
            "sample_rate": 24000,
            "frame_rate_hz": 12.5,
            "num_codebooks": 16,
            "voices": [],
            "speaker_ids": { "uncle_fu": 2100 },
            "language_ids": { "chinese": 2055 }
        })
        .to_string()
        .into_bytes();

        let mut vocab_sec = Vec::new();
        vocab_sec.extend_from_slice(&(remap.len() as u32).to_le_bytes());
        vocab_sec.extend_from_slice(&151_936u32.to_le_bytes());
        vocab_sec.extend_from_slice(&(tok_json.len() as u32).to_le_bytes());
        vocab_sec.extend_from_slice(&0u32.to_le_bytes());
        for &oid in &remap {
            vocab_sec.extend_from_slice(&oid.to_le_bytes());
        }
        vocab_sec.extend_from_slice(&tok_json);

        let meta_off = QTTS_HEADER_LEN;
        let vocab_off = align_up(meta_off + meta_bytes.len(), 64);
        let idx_off = align_up(vocab_off + vocab_sec.len(), 64);

        let idx_len: usize = blobs.iter().map(|b| 4 + b.name.len() + 56).sum();
        let mut data_cursor = align_up(idx_off + idx_len, 64);
        let mut offsets = Vec::with_capacity(blobs.len());
        for b in &blobs {
            data_cursor = align_up(data_cursor, 64);
            offsets.push(data_cursor);
            data_cursor += b.data.len();
        }

        let mut idx_sec = Vec::with_capacity(idx_len);
        for (b, &doff) in blobs.iter().zip(offsets.iter()) {
            idx_sec.extend_from_slice(&(b.name.len() as u32).to_le_bytes());
            idx_sec.extend_from_slice(b.name.as_bytes());
            idx_sec.extend_from_slice(&b.module.to_le_bytes());
            idx_sec.extend_from_slice(&(b.dtype as u16).to_le_bytes());
            idx_sec.extend_from_slice(&b.gs.to_le_bytes());
            idx_sec.extend_from_slice(&(b.shape.len() as u16).to_le_bytes());
            for d in 0..4 {
                let dim = b.shape.get(d).copied().unwrap_or(0);
                idx_sec.extend_from_slice(&dim.to_le_bytes());
            }
            idx_sec.extend_from_slice(&(doff as u64).to_le_bytes());
            idx_sec.extend_from_slice(&(b.data.len() as u64).to_le_bytes());
        }

        let mut hdr = [0u8; QTTS_HEADER_LEN];
        hdr[0..8].copy_from_slice(QTTS_MAGIC);
        hdr[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
        hdr[16..32].copy_from_slice(&[0xAB; 16]);
        hdr[32..40].copy_from_slice(&(meta_off as u64).to_le_bytes());
        hdr[40..48].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        hdr[48..56].copy_from_slice(&(vocab_off as u64).to_le_bytes());
        hdr[56..64].copy_from_slice(&(vocab_sec.len() as u64).to_le_bytes());
        hdr[80..88].copy_from_slice(&(idx_off as u64).to_le_bytes());
        hdr[88..96].copy_from_slice(&(idx_sec.len() as u64).to_le_bytes());
        hdr[96..100].copy_from_slice(&(blobs.len() as u32).to_le_bytes());
        let crc = crc32_ieee(&hdr[0..100]);
        hdr[100..104].copy_from_slice(&crc.to_le_bytes());

        let mut file_buf = vec![0u8; data_cursor];
        file_buf[..QTTS_HEADER_LEN].copy_from_slice(&hdr);
        file_buf[meta_off..meta_off + meta_bytes.len()].copy_from_slice(&meta_bytes);
        file_buf[vocab_off..vocab_off + vocab_sec.len()].copy_from_slice(&vocab_sec);
        file_buf[idx_off..idx_off + idx_sec.len()].copy_from_slice(&idx_sec);
        for (b, &doff) in blobs.iter().zip(offsets.iter()) {
            file_buf[doff..doff + b.data.len()].copy_from_slice(&b.data);
        }

        let mut f = std::fs::File::create(path).expect("create tiny qtts");
        f.write_all(&file_buf).expect("write tiny qtts");
    }

    #[test]
    fn rejects_mismatched_late_decoder_layers_and_invalid_gqa() {
        let tmp = std::env::temp_dir().join(format!("voice_ar_shapes_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let path = tmp.join("tiny.qtts");
        build_tiny_qtts(&path);
        let profile = DeviceProfile::probe();
        let mut container =
            QttsContainer::open(&ModelSource::FilePath(path.to_string_lossy().into_owned()))
                .unwrap();
        let repack = container
            .open_or_build_repack_cache(&tmp.join("repack"), profile.isa_tier)
            .unwrap();
        for name in [
            "talker.model.layers.1.self_attn.v_proj.weight",
            "talker.code_predictor.lm_head.14.weight",
        ] {
            let idx = container
                .tensors
                .iter()
                .position(|e| e.name == name)
                .unwrap();
            // Preserve payload size, group alignment, and rank while changing matrix dimensions.
            let original = container.tensors[idx].shape;
            container.tensors[idx].shape[0] /= 2;
            container.tensors[idx].shape[1] *= 2;
            assert!(matches!(
                Qwen3ArEngine::load(&container, &repack, profile.isa_tier),
                Err(TtsError::InvalidModel(_))
            ));
            container.tensors[idx].shape = original;
        }
        let mut engine = Qwen3ArEngine::load(&container, &repack, profile.isa_tier).unwrap();
        engine.talker_layers[0].q_norm.clear();
        assert!(validate_decoder_layers(&engine.talker_layers, "Talker").is_err());
        if let LinearWeight::Q4(ref mut k) = engine.cp.layers[0].k_proj {
            k.n = 48; // 4 query heads cannot be grouped into 3 KV heads.
        }
        assert!(
            matches!(validate_decoder_layers(&engine.cp.layers, "CP"), Err(TtsError::InvalidModel(msg)) if msg.contains("GQA"))
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tiny_qwen3_ar_engine_runs_end_to_end_both_modes() {
        let tmp = std::env::temp_dir().join(format!("voice_tiny_ar_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let qtts_path = tmp.join("tiny.qtts");
        build_tiny_qtts(&qtts_path);

        let profile = DeviceProfile::probe();
        let container = QttsContainer::open(&ModelSource::FilePath(
            qtts_path.to_string_lossy().into_owned(),
        ))
        .expect("open tiny qtts");
        let repack = container
            .open_or_build_repack_cache(&tmp.join("repack"), profile.isa_tier)
            .expect("repack tiny qtts");

        let engine = Qwen3ArEngine::load(&container, &repack, profile.isa_tier).expect("load AR");
        assert_eq!(engine.dims.talker_layers, 2);
        assert_eq!(engine.dims.cp_layers, 2);
        assert_eq!(engine.dims.cp_steps, 15);

        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
        // Call CP directly so no outer Talker cancellation check can mask a missing CP check.
        let token = CancelToken::new();
        token.cancel();
        let h = engine.dims.talker_hidden;
        let arena = StaticArena::new(1024 * 1024);
        let mut scratch = CpScratch::new(&engine.cp);
        let mut frame = [0; NUM_CODEBOOKS];
        let mut sum = vec![0.; h];
        let input = vec![0.; h];
        let mut rng = SplitMix64::new(42);
        assert_eq!(
            engine.run_code_predictor_frame(
                &pool,
                &arena,
                &input,
                &input,
                &ArGenerateConfig::default(),
                &mut rng,
                &mut scratch,
                &mut frame,
                &mut sum,
                Some(&token)
            ),
            Err(TtsError::Cancelled)
        );
        for non_streaming in [true, false] {
            let out = engine
                .generate_codes(
                    &pool,
                    &ArGenerateConfig {
                        text: "你好 Hello".into(),
                        speaker: "uncle_fu".into(),
                        language: "chinese".into(),
                        max_frames: 6,
                        non_streaming_mode: non_streaming,
                        do_sample: false,
                        subtalker_do_sample: false,
                        ..Default::default()
                    },
                )
                .expect("generate codes");
            assert!(!out.frames.is_empty() && out.frames.len() <= 6);
            for frame in &out.frames {
                assert!((frame[0] as u32) < CODEC_VOCAB_AUDIO_LIMIT);
                for &c in &frame[1..] {
                    assert!((c as usize) < 64);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tiny_qwen3_ar_batch4_matches_batch1_greedy() {
        let tmp = std::env::temp_dir().join(format!(
            "voice_tiny_ar_batch4_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let qtts_path = tmp.join("tiny_b4.qtts");
        build_tiny_qtts(&qtts_path);

        let profile = DeviceProfile::probe();
        let container = QttsContainer::open(&ModelSource::FilePath(
            qtts_path.to_string_lossy().into_owned(),
        ))
        .expect("open tiny qtts");
        let repack = container
            .open_or_build_repack_cache(&tmp.join("repack"), profile.isa_tier)
            .expect("repack tiny qtts");

        let engine = Qwen3ArEngine::load(&container, &repack, profile.isa_tier).expect("load AR");
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));

        // Test 4 distinct sentences with different text lengths and different max_frames
        // so active-lane compaction (4 -> 3 -> 2 -> 1) and per-lane RoPE/KV offsets are all exercised!
        let specs: [(&str, usize); 4] = [
            ("你好 Hello", 6),
            ("夜色如墨，风穿过青石长街。", 4),
            ("A", 7),
            ("测试并行批处理解码 12345", 5),
        ];

        for non_streaming in [true, false] {
            let cfgs: Vec<ArGenerateConfig> = specs
                .iter()
                .enumerate()
                .map(|(idx, &(txt, max_f))| ArGenerateConfig {
                    text: txt.to_string(),
                    speaker: "uncle_fu".into(),
                    language: "chinese".into(),
                    max_frames: max_f,
                    min_frames: 2,
                    non_streaming_mode: non_streaming,
                    do_sample: false,
                    subtalker_do_sample: false,
                    seed: 100 + idx as u64,
                    ..Default::default()
                })
                .collect();

            // Reference: run each sentence individually at B = 1
            let refs: Vec<ArGenerateOutput> = cfgs
                .iter()
                .map(|c| engine.generate_codes(&pool, c).expect("B=1 ref ok"))
                .collect();

            // Batched: run all 4 sentences simultaneously at B = 4
            let cancel = CancelToken::new();
            let batch_outs = engine
                .generate_codes_batch(&pool, &cfgs, &cancel)
                .expect("B=4 batch ok");

            assert_eq!(batch_outs.len(), 4);
            for i in 0..4 {
                assert_eq!(
                    batch_outs[i].frames, refs[i].frames,
                    "lane {i} (non_streaming={non_streaming}) frames diverged from B=1 reference"
                );
                assert_eq!(
                    batch_outs[i].stopped_by_eos, refs[i].stopped_by_eos,
                    "lane {i} (non_streaming={non_streaming}) eos flag diverged from B=1 reference"
                );
                assert_eq!(batch_outs[i].text_tokens, refs[i].text_tokens);
            }

            // Also verify 4 identical sentences produce bit-identical sequences across all 4 lanes
            let identical_cfgs = vec![cfgs[0].clone(); 4];
            let identical_outs = engine
                .generate_codes_batch(&pool, &identical_cfgs, &cancel)
                .expect("B=4 identical ok");
            for i in 0..4 {
                assert_eq!(identical_outs[i].frames, refs[0].frames);
            }
        }

        // Verify cancellation inside generate_codes_batch returns Err(TtsError::Cancelled)
        let cancel_now = CancelToken::new();
        cancel_now.cancel();
        let cfgs_cancel = vec![ArGenerateConfig {
            text: "测试取消".into(),
            max_frames: 6,
            ..Default::default()
        }; 2];
        assert_eq!(
            engine
                .generate_codes_batch(&pool, &cfgs_cancel, &cancel_now)
                .unwrap_err(),
            TtsError::Cancelled
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
