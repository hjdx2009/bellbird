//! End-to-end **VoxCPM 1.5** (`44.1 kHz` / `6.25 Hz`) multi-model plugin for `voice-models`.
//!
//! Architecture (100% faithful to `OpenBMB/VoxCPM` 1.5, reusing `voice-hal` primitives):
//! - **Tokenizer**: Pure-Rust SentencePiece-style Llama BPE (`tokenizer.json` embedded in `.qtts`)
//!   + `mask_multichar_chinese_tokens` post-pass + `<|audio_start|>` (`101`).
//! - **Unified `MiniCpmBlock`** (`H=1024, I=4096, 16 heads / 2 kv_heads, head_dim=64`, RMSNorm `1e-5`,
//!   LongRoPE `theta=10000`, SwiGLU, Arm KleidiAI `Q4_0_G32` + NEON `Q8_0_G32`) powering all **48 layers**:
//!   - `base_lm` (24L causal with KV cache)
//!   - `residual_lm` (8L causal with KV cache)
//!   - `feat_encoder` (`VoxCPMLocEnc`, 8L bidirectional, `L = 5`)
//!   - `feat_decoder` (`VoxCPMLocDiT` + `UnifiedCFM` CFG-Zero* Euler solver, 8L bidirectional,
//!     batched `CFG=2` with `m = 2 * 9 = 18` for peak Arm KleidiAI `i8mm SMMLA` throughput!)
//! - **FSQ + Stop Predictor**: `ScalarQuantizationLayer` (`256`, `scale=9`, `round_ties_even`)
//!   and `stop_proj -> SiLU -> stop_head`.
//! - **44.1 kHz Causal `AudioVAE` Decoder**: DAC causal ConvNet (`[7, 7, 6, 3, 2]` = `1764×`,
//!   `patch_size = 4` → `7056` samples/patch @ `44.1 kHz`) using M3 ARM64 NEON FP16-weight
//!   `sgemm_nt_f32_f16`, unit-stride depthwise causal conv1d, NEON `Snake1d`, and exact stateful
//!   causal ring-buffer streaming (0 redundant overlap recomputation, mathematically identical to
//!   full-sequence decode).
//! - **Unified `VoicePipeline`**: Resamples `44.1 kHz -> 24 kHz` via stateful windowed-sinc filter
//!   for the frozen 24 kHz `voice-contract` C-ABI while exposing native `44.1 kHz` synthesis to CLI.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::f32::consts::PI;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Deserialize;
use voice_contract::{
    CancelToken, ModelSource, SynthesisRequest, ThermalLevel, TtsError, VoiceInfo,
    AUDIO_BYTES_PER_SAMPLE, AUDIO_SAMPLE_RATE,
};
use voice_hal::dsp::{f32_to_pcm16_le, SonicStreamScaler};
use voice_hal::ops::{
    has_arm_i8mm_w8a8, matmul_q8_g32_view, pack_b_w8_smmla, quantize_rows_i8, rmsnorm,
    rmsnorm_batch, sgemm_nt_f32_f16, sgemm_nt_f32_f32, sgemm_nt_w8a8, silu_mul,
    snake_beta_inplace_time_major, snake_beta_time_major,
};
use voice_hal::quant::{bf16_to_f32, f16_to_f32, CanonicalQ8G32View, QuantDType};
use voice_hal::{
    ClusterRole, ClusterThreadPool, ComputeBackend, DeviceProfile, IsaTier, KleidiCpuBackend,
    RepackCache, RepackedQ4View, StaticArena,
};

use crate::qtts_format::QttsContainer;
use crate::runtime::decoder::{AudioVaeStage, DecoderFactory, DecoderSession};
use crate::runtime::profile::{Stage, StageTimer};
use crate::runtime::stream::{StreamItem, StreamSender, WorkerPcmStream, WorkerPermit, STREAM_CHANNEL_CAPACITY};
use crate::runtime::subgraph::{
    encode_patches_checked, solve_patches_checked, ExecutionProfile, PatchDiffusionSolver,
    PatchEncodeInput, PatchEncoder, PatchSolveInput, PerfHint, TensorView, VoxCpmHtpBundle,
};
use crate::runtime::INTER_SENTENCE_PAUSE_MS;
use crate::text_frontend::split_sentences;
use crate::{PcmStream, VoicePipeline};

pub const VOXCPM15_SAMPLE_RATE: u32 = 44_100;
pub const VOXCPM15_AUDIO_START_TOKEN: u32 = 101;
pub const VOXCPM15_AUDIO_END_TOKEN: u32 = 102;
pub const VOXCPM15_DEFAULT_PATCH_SIZE: usize = 4;
pub const VOXCPM15_DEFAULT_FEAT_DIM: usize = 64;
pub const VOXCPM15_DEFAULT_HOP_LENGTH: usize = 1764;
pub const VOXCPM15_DEFAULT_PATCH_SAMPLES: usize =
    VOXCPM15_DEFAULT_PATCH_SIZE * VOXCPM15_DEFAULT_HOP_LENGTH; // 7056 @ 44.1kHz

const DEFAULT_RMS_EPS: f32 = 1e-5;
const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const SNAKE1D_EPS: f32 = 1e-9;
const RESUNIT_DILATIONS: [usize; 3] = [1, 3, 9];
const PREFILL_CHUNK: usize = 32;
const VOCODER_JOB_QUEUE_CAPACITY: usize = 32;

// ============================================================================
// 1. Configuration parsed from `.qtts` embedded `model_config`
// ============================================================================

#[inline]
fn vae_int8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("VOICE_VAE_INT8") {
        Ok(v) => !matches!(v.trim(), "0" | "false" | "FALSE" | "off" | "OFF"),
        Err(_) => has_arm_i8mm_w8a8(),
    })
}

/// Canonical subgraph ID for VoxCPM LocDiT batch-1 offload.
pub const fn voxcpm_locdit_subgraph_id(is_v2: bool) -> &'static str {
    if is_v2 {
        "voxcpm2.locdit.b1"
    } else {
        "voxcpm15.locdit.b1"
    }
}

#[derive(Debug, Clone)]
pub struct VoxCpm15Dims {
    pub is_v2: bool,
    pub residual_lm_no_rope: bool,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub enc_hidden_size: usize,
    pub enc_intermediate_size: usize,
    pub enc_num_heads: usize,
    pub enc_head_dim: usize,
    pub dit_hidden_size: usize,
    pub dit_intermediate_size: usize,
    pub dit_num_heads: usize,
    pub dit_head_dim: usize,
    pub base_lm_layers: usize,
    pub residual_lm_layers: usize,
    pub encoder_layers: usize,
    pub dit_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub original_max_position_embeddings: usize,
    pub short_factor: Vec<f32>,
    pub long_factor: Vec<f32>,
    pub use_mup: bool,
    pub scale_emb: f32,
    pub scale_depth: f32,
    pub patch_size: usize,
    pub feat_dim: usize,
    pub fsq_latent_dim: usize,
    pub fsq_scale: f32,
    pub dit_mean_mode: bool,
    pub default_cfg_value: f32,
    pub sample_rate: u32,
    pub sr_bin_boundaries: Vec<u32>,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub hop_length: usize,
    pub max_length: usize,
}

impl VoxCpm15Dims {
    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        let cfg = &container.metadata.model_config;
        let lm = &cfg["lm_config"];
        let enc = &cfg["encoder_config"];
        let dit = &cfg["dit_config"];
        let vae = &cfg["audio_vae_config"];

        let is_v2 = cfg["architecture"]
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("voxcpm2"))
            || container.metadata.model_arch.eq_ignore_ascii_case("voxcpm2")
            || container.tensor_bytes("fusion_concat_proj.weight").is_some();
        let residual_lm_no_rope = cfg["residual_lm_no_rope"].as_bool().unwrap_or(false);

        let hidden_size = lm["hidden_size"]
            .as_u64()
            .unwrap_or(if is_v2 { 2048 } else { 1024 }) as usize;
        let intermediate_size = lm["intermediate_size"]
            .as_u64()
            .unwrap_or(if is_v2 { 6144 } else { 4096 }) as usize;
        let num_heads = lm["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        let num_kv_heads = lm["num_key_value_heads"].as_u64().unwrap_or(2) as usize;
        let head_dim = lm["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_heads.max(1));

        let enc_hidden_size = enc["hidden_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size);
        let enc_intermediate_size = enc["ffn_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(intermediate_size);
        let enc_num_heads = enc["num_heads"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        let enc_head_dim = enc["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(head_dim);

        let dit_hidden_size = dit["hidden_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size);
        let dit_intermediate_size = dit["ffn_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(intermediate_size);
        let dit_num_heads = dit["num_heads"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        let dit_head_dim = dit["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(head_dim);

        let base_lm_layers = lm["num_hidden_layers"]
            .as_u64()
            .unwrap_or(if is_v2 { 28 } else { 24 }) as usize;
        let residual_lm_layers = cfg["residual_lm_num_layers"].as_u64().unwrap_or(8) as usize;
        let encoder_layers = enc["num_layers"]
            .as_u64()
            .unwrap_or(if is_v2 { 12 } else { 8 }) as usize;
        let dit_layers = dit["num_layers"]
            .as_u64()
            .unwrap_or(if is_v2 { 12 } else { 8 }) as usize;
        let vocab_size = lm["vocab_size"].as_u64().unwrap_or(73448) as usize;
        let rms_norm_eps = lm["rms_norm_eps"]
            .as_f64()
            .map(|v| v as f32)
            .unwrap_or(DEFAULT_RMS_EPS);
        let rope_theta = lm["rope_theta"]
            .as_f64()
            .map(|v| v as f32)
            .unwrap_or(DEFAULT_ROPE_THETA);
        let max_position_embeddings = lm["max_position_embeddings"]
            .as_u64()
            .unwrap_or(32768) as usize;
        let rope_scaling = &lm["rope_scaling"];
        let original_max_position_embeddings = rope_scaling["original_max_position_embeddings"]
            .as_u64()
            .unwrap_or(max_position_embeddings as u64)
            as usize;

        // Reject impossible metadata before allocating RoPE tables or layer vectors.
        if hidden_size < 4
            || hidden_size % 2 != 0
            || intermediate_size == 0
            || num_heads == 0
            || num_kv_heads == 0
            || num_heads % num_kv_heads != 0
            || head_dim == 0
            || head_dim % 2 != 0
            || enc_hidden_size < 4
            || enc_hidden_size % 2 != 0
            || enc_intermediate_size == 0
            || enc_num_heads == 0
            || enc_num_heads % num_kv_heads != 0
            || enc_head_dim != head_dim
            || dit_hidden_size < 4
            || dit_hidden_size % 2 != 0
            || dit_intermediate_size == 0
            || dit_num_heads == 0
            || dit_num_heads % num_kv_heads != 0
            || dit_head_dim != head_dim
            || [
                base_lm_layers,
                residual_lm_layers,
                encoder_layers,
                dit_layers,
            ]
            .iter()
            .any(|&n| n == 0 || n > container.tensors.len())
            || container
                .tensor_bytes("base_lm.embed_tokens.weight")
                .is_none_or(|(entry, _)| {
                    entry.ndim != 2 || entry.shape[..2] != [vocab_size as u64, hidden_size as u64]
                })
        {
            return Err(TtsError::InvalidModel(
                "invalid VoxCPM embedding, layer count or GQA dimensions".into(),
            ));
        }

        let parse_factors = |v: &serde_json::Value| -> Vec<f32> {
            if let Some(arr) = v.as_array() {
                let parsed: Vec<f32> = arr
                    .iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect();
                if parsed.len() == head_dim / 2 {
                    return parsed;
                }
            }
            vec![1.0f32; head_dim / 2]
        };
        let short_factor = parse_factors(&rope_scaling["short_factor"]);
        let long_factor = parse_factors(&rope_scaling["long_factor"]);

        let use_mup = lm["use_mup"].as_bool().unwrap_or(false);
        let scale_emb = lm["scale_emb"].as_f64().unwrap_or(12.0) as f32;
        let scale_depth = lm["scale_depth"].as_f64().unwrap_or(1.4) as f32;

        let patch_size = cfg["patch_size"]
            .as_u64()
            .unwrap_or(VOXCPM15_DEFAULT_PATCH_SIZE as u64) as usize;
        let feat_dim = cfg["feat_dim"]
            .as_u64()
            .unwrap_or(VOXCPM15_DEFAULT_FEAT_DIM as u64) as usize;
        let fsq_latent_dim = cfg["scalar_quantization_latent_dim"]
            .as_u64()
            .unwrap_or(if is_v2 { 512 } else { 256 }) as usize;
        let fsq_scale = cfg["scalar_quantization_scale"].as_f64().unwrap_or(9.0) as f32;
        let dit_mean_mode = dit["mean_mode"]
            .as_bool()
            .or_else(|| cfg["dit_mean_mode"].as_bool())
            .unwrap_or(false);
        let default_cfg_value = dit["cfm_config"]["inference_cfg_rate"]
            .as_f64()
            .unwrap_or(2.0) as f32;

        let sample_rate = vae["out_sample_rate"]
            .as_u64()
            .or_else(|| vae["sample_rate"].as_u64())
            .map(|v| v as u32)
            .unwrap_or(container.metadata.sample_rate)
            .max(16_000);
        let sr_bin_boundaries: Vec<u32> = vae["sr_bin_boundaries"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as u32))
                    .collect()
            })
            .unwrap_or_default();
        let decoder_dim = vae["decoder_dim"].as_u64().unwrap_or(2048) as usize;
        let decoder_rates: Vec<usize> = vae["decoder_rates"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| {
                if is_v2 {
                    vec![8, 6, 5, 2, 2, 2]
                } else {
                    vec![7, 7, 6, 3, 2]
                }
            });
        let hop_length = decoder_rates
            .iter()
            .try_fold(1usize, |n, &stride| {
                if stride == 0 || stride.checked_mul(2).is_none() {
                    None
                } else {
                    n.checked_mul(stride)
                }
            })
            .ok_or_else(|| TtsError::InvalidModel("invalid AudioVAE decoder stride".into()))?;
        if feat_dim == 0
            || patch_size == 0
            || patch_size.checked_mul(hop_length).is_none()
            || patch_size.checked_mul(feat_dim).is_none()
            || patch_size > (max_position_embeddings.saturating_sub(3) / 2)
        {
            return Err(TtsError::InvalidModel(
                "invalid VoxCPM patch dimensions".into(),
            ));
        }
        let max_length = cfg["max_length"].as_u64().unwrap_or(8192) as usize;
        if patch_size > (max_length.clamp(512, 4096) - 3) / 2 {
            return Err(TtsError::InvalidModel(
                "LocDiT patch exceeds RoPE window".into(),
            ));
        }

        Ok(Self {
            is_v2,
            residual_lm_no_rope,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            enc_hidden_size,
            enc_intermediate_size,
            enc_num_heads,
            enc_head_dim,
            dit_hidden_size,
            dit_intermediate_size,
            dit_num_heads,
            dit_head_dim,
            base_lm_layers,
            residual_lm_layers,
            encoder_layers,
            dit_layers,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            original_max_position_embeddings,
            short_factor,
            long_factor,
            use_mup,
            scale_emb,
            scale_depth,
            patch_size,
            feat_dim,
            fsq_latent_dim,
            fsq_scale,
            dit_mean_mode,
            default_cfg_value,
            sample_rate,
            sr_bin_boundaries,
            decoder_dim,
            decoder_rates,
            hop_length,
            max_length,
        })
    }

    pub fn patch_samples(&self) -> usize {
        self.patch_size * self.hop_length
    }
}

// ============================================================================
// 2. Pure-Rust Llama BPE Tokenizer + `mask_multichar_chinese_tokens`
// ============================================================================

#[derive(Deserialize)]
struct RawTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    model: RawBpeModel,
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMergeEntry {
    Str(String),
    Pair(String, String),
}

#[derive(Deserialize)]
struct RawBpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<RawMergeEntry>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    fuse_unk: bool,
}

/// Pure-Rust SentencePiece-style Llama BPE tokenizer with VoxCPM's
/// `mask_multichar_chinese_tokens` post-pass.
#[derive(Debug, Clone)]
pub struct VoxCpmTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (id_a, id_b) -> (rank, merged_id)
    special_tokens: Vec<(String, u32)>,      // sorted longest-first for verbatim matching
    byte_ids: Option<[u32; 256]>,
    unk_id: u32,
    fuse_unk: bool,
    multichar_chinese_split: HashMap<u32, Vec<u32>>,
}

#[inline]
fn is_cjk_ideograph(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

impl VoxCpmTokenizer {
    /// Load directly from Section 2 (`tokenizer.json`) of a `.qtts` container.
    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        let bytes = container.tokenizer_json_bytes().ok_or_else(|| {
            TtsError::InvalidModel("VoxCPM .qtts missing embedded tokenizer.json".into())
        })?;
        Self::from_json_bytes(bytes)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TtsError> {
        let raw: RawTokenizerJson = serde_json::from_slice(bytes)
            .map_err(|e| TtsError::InvalidModel(format!("invalid VoxCPM tokenizer.json: {e}")))?;

        let mut vocab = raw.model.vocab;
        let mut special_tokens = Vec::new();
        for tok in raw.added_tokens {
            vocab.entry(tok.content.clone()).or_insert(tok.id);
            if tok.special && !tok.content.is_empty() {
                special_tokens.push((tok.content, tok.id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let unk_id = raw
            .model
            .unk_token
            .as_deref()
            .and_then(|s| vocab.get(s).copied())
            .unwrap_or(0);

        let mut merges = HashMap::with_capacity(raw.model.merges.len());
        for (rank, entry) in raw.model.merges.into_iter().enumerate() {
            let (a, b) = match entry {
                RawMergeEntry::Str(s) => {
                    let Some((lhs, rhs)) = s.split_once(' ') else {
                        continue;
                    };
                    (lhs.to_owned(), rhs.to_owned())
                }
                RawMergeEntry::Pair(lhs, rhs) => (lhs, rhs),
            };
            if let (Some(&id_a), Some(&id_b)) = (vocab.get(&a), vocab.get(&b)) {
                let mut merged = String::with_capacity(a.len() + b.len());
                merged.push_str(&a);
                merged.push_str(&b);
                if let Some(&id_m) = vocab.get(&merged) {
                    merges.entry((id_a, id_b)).or_insert((rank as u32, id_m));
                }
            }
        }

        let byte_ids = if raw.model.byte_fallback {
            let mut tbl = [unk_id; 256];
            let mut all_present = true;
            for b in 0..256usize {
                let key = format!("<0x{b:02X}>");
                if let Some(&id) = vocab.get(&key) {
                    tbl[b] = id;
                } else {
                    all_present = false;
                }
            }
            if all_present {
                Some(tbl)
            } else {
                None
            }
        } else {
            None
        };

        // Precompute `mask_multichar_chinese_tokens` lookup:
        // multichar_tokens = { tok in vocab | len(tok) >= 2 and all('\u4e00' <= c <= '\u9fff') }
        let multichar_set: HashSet<String> = vocab
            .keys()
            .filter(|tok| {
                let mut cnt = 0usize;
                let mut all_cjk = true;
                for c in tok.chars() {
                    cnt += 1;
                    if !is_cjk_ideograph(c) {
                        all_cjk = false;
                        break;
                    }
                }
                cnt >= 2 && all_cjk
            })
            .cloned()
            .collect();

        let mut multichar_chinese_split = HashMap::new();
        let mut char_buf = [0u8; 4];
        for (tok, &id) in &vocab {
            let clean = tok.replace('\u{2581}', "");
            if multichar_set.contains(&clean) {
                let split_ids: Vec<u32> = clean
                    .chars()
                    .map(|c| {
                        let s = c.encode_utf8(&mut char_buf);
                        vocab.get(s).copied().unwrap_or(unk_id)
                    })
                    .collect();
                multichar_chinese_split.insert(id, split_ids);
            }
        }

        Ok(Self {
            vocab,
            merges,
            special_tokens,
            byte_ids,
            unk_id,
            fuse_unk: raw.model.fuse_unk,
            multichar_chinese_split,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Official VoxCPM text whitespace normalization (`core.py`):
    /// `text = re.sub(r"\s+", " ", text.replace("\n", " "))`.
    pub fn normalize_input_text(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut in_ws = false;
        for c in text.chars() {
            if c == '\n' || c.is_whitespace() {
                if !in_ws {
                    out.push(' ');
                    in_ws = true;
                }
            } else {
                out.push(c);
                in_ws = false;
            }
        }
        out
    }

    /// Run base SentencePiece-style Llama BPE (`Prepend("▁")`, `Replace(" ", "▁")`, BPE merges).
    pub fn encode_base(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        // Split around special added tokens (if any appear verbatim in text)
        let mut out = Vec::new();
        let mut rest = text;
        let mut is_first_segment = true;

        while !rest.is_empty() {
            // Find earliest matching special token
            let mut best_match: Option<(usize, usize, u32)> = None;
            for (stok, sid) in &self.special_tokens {
                if let Some(pos) = rest.find(stok.as_str()) {
                    let take = match best_match {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && stok.len() > best_len)
                        }
                    };
                    if take {
                        best_match = Some((pos, stok.len(), *sid));
                    }
                }
            }

            match best_match {
                Some((pos, len, sid)) => {
                    if pos > 0 {
                        self.encode_bpe_segment(&rest[..pos], is_first_segment, &mut out);
                    }
                    out.push(sid);
                    is_first_segment = false;
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_bpe_segment(rest, is_first_segment, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_bpe_segment(&self, seg: &str, prepend_sp: bool, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        // Normalizer: Prepend("▁") + Replace(" ", "▁")
        let mut norm = String::with_capacity(seg.len() + 3);
        if prepend_sp {
            norm.push('\u{2581}');
        }
        for c in seg.chars() {
            if c == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(c);
            }
        }

        // Convert normalized chars into initial token IDs (with byte fallback)
        let mut ids: Vec<u32> = Vec::with_capacity(norm.len());
        let mut char_buf = [0u8; 4];
        for c in norm.chars() {
            let s = c.encode_utf8(&mut char_buf);
            if let Some(&id) = self.vocab.get(s) {
                ids.push(id);
            } else if let Some(ref byte_ids) = self.byte_ids {
                for &b in s.as_bytes() {
                    ids.push(byte_ids[b as usize]);
                }
            } else if !(self.fuse_unk && ids.last() == Some(&self.unk_id)) {
                ids.push(self.unk_id);
            }
        }

        let n = ids.len();
        if n <= 1 {
            out.extend_from_slice(&ids);
            return;
        }

        // O(N log N) BPE merge matching HF `tokenizers`: lowest rank, ties broken leftmost.
        let mut prev: Vec<usize> = (0..n)
            .map(|i| if i == 0 { usize::MAX } else { i - 1 })
            .collect();
        let mut next: Vec<usize> = (0..n)
            .map(|i| if i + 1 == n { usize::MAX } else { i + 1 })
            .collect();
        let mut alive = vec![true; n];

        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some(&(rank, _)) = self.merges.get(&(ids[i], ids[i + 1])) {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((rank, left))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let right = next[left];
            if right == usize::MAX || !alive[right] {
                continue;
            }
            let Some(&(cur_rank, merged_id)) = self.merges.get(&(ids[left], ids[right])) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }

            // Merge right into left
            ids[left] = merged_id;
            alive[right] = false;
            let after = next[right];
            next[left] = after;
            if after != usize::MAX {
                prev[after] = left;
            }

            let before = prev[left];
            if before != usize::MAX && alive[before] {
                if let Some(&(r, _)) = self.merges.get(&(ids[before], ids[left])) {
                    heap.push(Reverse((r, before)));
                }
            }
            if after != usize::MAX && alive[after] {
                if let Some(&(r, _)) = self.merges.get(&(ids[left], ids[after])) {
                    heap.push(Reverse((r, left)));
                }
            }
        }

        let mut cur = 0usize;
        while cur != usize::MAX {
            if alive[cur] {
                out.push(ids[cur]);
            }
            cur = next[cur];
        }
    }

    /// Encode text with VoxCPM's `mask_multichar_chinese_tokens` post-pass (no BOS `<s>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let base_ids = self.encode_base(text);
        let mut out = Vec::with_capacity(base_ids.len() * 2);
        for id in base_ids {
            if let Some(split) = self.multichar_chinese_split.get(&id) {
                out.extend_from_slice(split);
            } else {
                out.push(id);
            }
        }
        out
    }

    /// Normalize input text, tokenize with `mask_multichar_chinese_tokens`, and append
    /// `<|audio_start|>` (`101`). Returns `(prompt_tokens, target_text_token_len)`.
    pub fn encode_tts_prompt(&self, raw_text: &str) -> (Vec<u32>, usize) {
        let norm = Self::normalize_input_text(raw_text);
        let mut tokens = self.encode(&norm);
        let text_len = tokens.len();
        tokens.push(VOXCPM15_AUDIO_START_TOKEN);
        (tokens, text_len)
    }
}

// ============================================================================
// 3. LongRoPE Table (`MiniCPMLongRoPE`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct LongRopeTable {
    pub head_dim: usize,
    pub max_seq: usize,
    pub cos: Vec<f32>, // [max_seq, head_dim / 2]
    pub sin: Vec<f32>, // [max_seq, head_dim / 2]
}

impl LongRopeTable {
    pub fn new(
        head_dim: usize,
        max_seq: usize,
        theta: f32,
        max_position_embeddings: usize,
        original_max_position_embeddings: usize,
        short_factor: &[f32],
    ) -> Self {
        let half = head_dim / 2;
        let scale = (max_position_embeddings as f64)
            / (original_max_position_embeddings.max(2) as f64);
        let scaling_factor = (1.0
            + scale.ln() / (original_max_position_embeddings.max(2) as f64).ln())
        .sqrt() as f32;

        let mut inv_freq = vec![0.0f32; half];
        for i in 0..half {
            let ext = short_factor.get(i).copied().unwrap_or(1.0);
            let base_inv = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            inv_freq[i] = base_inv / ext;
        }

        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            let p = pos as f32;
            let row = pos * half;
            for i in 0..half {
                let angle = p * inv_freq[i];
                cos[row + i] = angle.cos() * scaling_factor;
                sin[row + i] = angle.sin() * scaling_factor;
            }
        }
        Self {
            head_dim,
            max_seq,
            cos,
            sin,
        }
    }

    /// Apply split-half LongRoPE in-place to `num_heads` contiguous heads at `pos`.
    #[inline]
    pub fn apply_inplace(&self, vec: &mut [f32], num_heads: usize, pos: usize) {
        let half = self.head_dim / 2;
        debug_assert!(pos < self.max_seq);
        debug_assert_eq!(vec.len(), num_heads * self.head_dim);
        let c = &self.cos[pos * half..(pos + 1) * half];
        let s = &self.sin[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let head = &mut vec[h * self.head_dim..(h + 1) * self.head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c[i] - x1 * s[i];
                head[i + half] = x1 * c[i] + x0 * s[i];
            }
        }
    }
}

// ============================================================================
// 4. Zero-Copy Weight Wrappers & Unified `MiniCpmBlock` (48 layers total!)
// ============================================================================

/// Zero-copy linear weight dispatch (`Q4_0_G32` from `.repack` or `Q8_0_G32` from `.qtts`).
#[derive(Clone, Copy)]
enum LinearWeight<'a> {
    Q4(RepackedQ4View<'a>),
    Q8(CanonicalQ8G32View<'a>),
}

impl<'a> LinearWeight<'a> {
    fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        name: &str,
    ) -> Result<Self, TtsError> {
        let (entry, _) = container
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing VoxCPM tensor: {name}")))?;
        match entry.dtype {
            QuantDType::Q4_0G32 => {
                let view = repack.get(name).ok_or_else(|| {
                    TtsError::InvalidModel(format!("missing repacked Q4 tensor: {name}"))
                })?;
                if entry.ndim != 2 || entry.shape[..2] != [view.n as u64, view.k as u64] {
                    return Err(TtsError::InvalidModel(format!(
                        "repacked dimensions differ for {name}"
                    )));
                }
                Ok(Self::Q4(view))
            }
            QuantDType::Q8_0G32 => Ok(Self::Q8(container.tensor_q8_view(name)?)),
            other => Err(TtsError::InvalidModel(format!(
                "VoxCPM linear weight {name} expected Q4_0G32 or Q8_0G32, got {other:?}"
            ))),
        }
    }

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

struct BiasedLinear<'a> {
    weight: LinearWeight<'a>,
    bias: Vec<f32>,
}

impl<'a> BiasedLinear<'a> {
    fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        prefix: &str,
    ) -> Result<Self, TtsError> {
        let weight = LinearWeight::load(container, repack, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if bias.len() != weight.n() {
            return Err(TtsError::InvalidModel(format!(
                "{prefix} bias len {} != weight n {}",
                bias.len(),
                weight.n()
            )));
        }
        Ok(Self { weight, bias })
    }

    fn forward(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) {
        let n = self.weight.n();
        self.weight.matmul(backend, pool, arena, m, lhs, dst);
        for row in 0..m {
            let r = &mut dst[row * n..(row + 1) * n];
            for j in 0..n {
                r[j] += self.bias[j];
            }
        }
    }
}

#[derive(Clone, Copy)]
struct F16Embedding<'a> {
    rows: usize,
    dim: usize,
    bytes: &'a [u8],
}

impl<'a> F16Embedding<'a> {
    fn load(container: &'a QttsContainer, name: &str) -> Result<Self, TtsError> {
        let (entry, bytes) = container
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing embedding tensor: {name}")))?;
        if entry.dtype != QuantDType::F16 || entry.ndim != 2 {
            return Err(TtsError::InvalidModel(format!(
                "embedding {name} expected 2D F16, got {:?} ndim={}",
                entry.dtype, entry.ndim
            )));
        }
        Ok(Self {
            rows: entry.shape[0] as usize,
            dim: entry.shape[1] as usize,
            bytes,
        })
    }

    #[inline]
    fn lookup_scaled(&self, idx: usize, scale: f32, dst: &mut [f32]) {
        let id = idx.min(self.rows.saturating_sub(1));
        let start = id * self.dim * 2;
        let row = &self.bytes[start..start + self.dim * 2];
        for (i, ch) in row.chunks_exact(2).enumerate() {
            dst[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])) * scale;
        }
    }
}

/// Unified MiniCPM-4 transformer block powering `base_lm` (24L), `residual_lm` (8L),
/// `feat_encoder` (8L), and `feat_decoder` / `LocDiT` (8L).
struct MiniCpmBlock<'a> {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_proj: LinearWeight<'a>,
    k_proj: LinearWeight<'a>,
    v_proj: LinearWeight<'a>,
    o_proj: LinearWeight<'a>,
    gate_proj: LinearWeight<'a>,
    up_proj: LinearWeight<'a>,
    down_proj: LinearWeight<'a>,
}

impl<'a> MiniCpmBlock<'a> {
    fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        prefix: &str,
    ) -> Result<Self, TtsError> {
        Ok(Self {
            input_norm: container.tensor_f32_vec(&format!("{prefix}.input_layernorm.weight"))?,
            post_attn_norm: container
                .tensor_f32_vec(&format!("{prefix}.post_attention_layernorm.weight"))?,
            q_proj: LinearWeight::load(container, repack, &format!("{prefix}.self_attn.q_proj.weight"))?,
            k_proj: LinearWeight::load(container, repack, &format!("{prefix}.self_attn.k_proj.weight"))?,
            v_proj: LinearWeight::load(container, repack, &format!("{prefix}.self_attn.v_proj.weight"))?,
            o_proj: LinearWeight::load(container, repack, &format!("{prefix}.self_attn.o_proj.weight"))?,
            gate_proj: LinearWeight::load(container, repack, &format!("{prefix}.mlp.gate_proj.weight"))?,
            up_proj: LinearWeight::load(container, repack, &format!("{prefix}.mlp.up_proj.weight"))?,
            down_proj: LinearWeight::load(container, repack, &format!("{prefix}.mlp.down_proj.weight"))?,
        })
    }
}

struct MiniCpmBackbone<'a> {
    layers: Vec<MiniCpmBlock<'a>>,
    final_norm: Vec<f32>,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    residual_scale: f32,
    use_rope: bool,
}

impl<'a> MiniCpmBackbone<'a> {
    #[allow(clippy::too_many_arguments)]
    fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        prefix: &str,
        num_layers: usize,
        h: usize,
        inter: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        use_rope: bool,
        dims: &VoxCpm15Dims,
    ) -> Result<Self, TtsError> {
        crate::qwen3_ar::check_layer_indices(container, &format!("{prefix}.layers."), num_layers)?;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(MiniCpmBlock::load(
                container,
                repack,
                &format!("{prefix}.layers.{i}"),
            )?);
        }
        let final_norm = container.tensor_f32_vec(&format!("{prefix}.norm.weight"))?;
        let q = num_heads * head_dim;
        let kv = num_kv_heads * head_dim;
        if final_norm.len() != h {
            return Err(TtsError::InvalidModel(format!(
                "{prefix} final norm length mismatch"
            )));
        }
        for (i, l) in layers.iter().enumerate() {
            if l.input_norm.len() != h
                || l.post_attn_norm.len() != h
                || !l.q_proj.matches(q, h)
                || !l.k_proj.matches(kv, h)
                || !l.v_proj.matches(kv, h)
                || !l.o_proj.matches(h, q)
                || !l.gate_proj.matches(inter, h)
                || !l.up_proj.matches(inter, h)
                || !l.down_proj.matches(h, inter)
            {
                return Err(TtsError::InvalidModel(format!(
                    "inconsistent {prefix}.layers.{i}"
                )));
            }
        }
        let residual_scale = if dims.use_mup {
            dims.scale_depth / (num_layers as f32).sqrt()
        } else {
            1.0f32
        };
        Ok(Self {
            layers,
            final_norm,
            hidden_size: h,
            intermediate_size: inter,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_eps: dims.rms_norm_eps,
            residual_scale,
            use_rope,
        })
    }

    /// Causal prefill over `seq_len` positions `[0..seq_len)`, filling `kv_cache` and writing
    /// final post-norm hidden states `[seq_len, H]` into `hidden` in-place.
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_causal(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        hidden: &mut [f32],
        seq_len: usize,
        kv_cache: &mut BackboneKvCache,
        scratch: &mut MiniCpmScratch,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let group_size = self.num_heads / self.num_kv_heads;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let res_scale = self.residual_scale;

        kv_cache.ensure_capacity(seq_len);

        let mut start = 0usize;
        while start < seq_len {
            let chunk = (seq_len - start).min(PREFILL_CHUNK);
            scratch.ensure(chunk, h, q_dim, kv_dim, inter);
            let h_chunk = &mut hidden[start * h..(start + chunk) * h];

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }

                let norm = &mut scratch.norm[..chunk * h];
                rmsnorm_batch(h_chunk, &layer.input_norm, h, self.rms_eps, norm);

                let q = &mut scratch.q[..chunk * q_dim];
                let k = &mut scratch.k[..chunk * kv_dim];
                let v = &mut scratch.v[..chunk * kv_dim];
                layer.q_proj.matmul(backend, pool, arena, chunk, norm, q);
                layer.k_proj.matmul(backend, pool, arena, chunk, norm, k);
                layer.v_proj.matmul(backend, pool, arena, chunk, norm, v);

                let (k_cache, v_cache) = kv_cache.layer_mut(layer_idx);
                for c in 0..chunk {
                    let pos = start + c;
                    if self.use_rope {
                        rope.apply_inplace(&mut q[c * q_dim..(c + 1) * q_dim], self.num_heads, pos);
                        rope.apply_inplace(
                            &mut k[c * kv_dim..(c + 1) * kv_dim],
                            self.num_kv_heads,
                            pos,
                        );
                    }
                    k_cache[pos * kv_dim..(pos + 1) * kv_dim]
                        .copy_from_slice(&k[c * kv_dim..(c + 1) * kv_dim]);
                    v_cache[pos * kv_dim..(pos + 1) * kv_dim]
                        .copy_from_slice(&v[c * kv_dim..(c + 1) * kv_dim]);
                }

                // Causal GQA attention for each token c in 0..chunk attending to 0..=(start + c)
                let attn_out = &mut scratch.attn_out[..chunk * q_dim];
                let scores = &mut scratch.scores;
                for c in 0..chunk {
                    let cur_len = start + c + 1;
                    if scores.len() < cur_len {
                        scores.resize(cur_len, 0.0);
                    }
                    let q_tok = &q[c * q_dim..(c + 1) * q_dim];
                    let o_tok = &mut attn_out[c * q_dim..(c + 1) * q_dim];
                    gqa_attend_single(
                        q_tok,
                        k_cache,
                        v_cache,
                        cur_len,
                        self.num_heads,
                        group_size,
                        self.head_dim,
                        kv_dim,
                        scale,
                        &mut scores[..cur_len],
                        o_tok,
                    );
                }

                let proj_out = &mut scratch.proj_out[..chunk * h];
                layer
                    .o_proj
                    .matmul(backend, pool, arena, chunk, attn_out, proj_out);
                for i in 0..chunk * h {
                    h_chunk[i] += proj_out[i] * res_scale;
                }

                rmsnorm_batch(h_chunk, &layer.post_attn_norm, h, self.rms_eps, norm);
                let gate = &mut scratch.gate[..chunk * inter];
                let up = &mut scratch.up[..chunk * inter];
                layer.gate_proj.matmul(backend, pool, arena, chunk, norm, gate);
                layer.up_proj.matmul(backend, pool, arena, chunk, norm, up);
                let act = &mut scratch.act[..chunk * inter];
                silu_mul(gate, up, act);
                layer
                    .down_proj
                    .matmul(backend, pool, arena, chunk, act, proj_out);
                for i in 0..chunk * h {
                    h_chunk[i] += proj_out[i] * res_scale;
                }
            }

            // Final RMSNorm in-place for this chunk
            let norm = &mut scratch.norm[..chunk * h];
            rmsnorm_batch(h_chunk, &self.final_norm, h, self.rms_eps, norm);
            h_chunk.copy_from_slice(norm);

            start += chunk;
        }

        kv_cache.len = seq_len;
        Ok(())
    }

    /// Single-token causal decode step at position `pos`, updating `kv_cache` and writing
    /// post-norm hidden state `[H]` into `out`.
    #[allow(clippy::too_many_arguments)]
    fn forward_step_causal(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        input: &[f32],
        pos: usize,
        kv_cache: &mut BackboneKvCache,
        scratch: &mut MiniCpmScratch,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let group_size = self.num_heads / self.num_kv_heads;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let res_scale = self.residual_scale;
        let cur_len = pos + 1;

        kv_cache.ensure_capacity(cur_len);
        scratch.ensure(1, h, q_dim, kv_dim, inter);
        if scratch.scores.len() < cur_len {
            scratch.scores.resize(cur_len, 0.0);
        }

        out.copy_from_slice(input);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }

            let norm = &mut scratch.norm[..h];
            rmsnorm(out, &layer.input_norm, self.rms_eps, norm);

            let q = &mut scratch.q[..q_dim];
            let k = &mut scratch.k[..kv_dim];
            let v = &mut scratch.v[..kv_dim];
            layer.q_proj.matmul(backend, pool, arena, 1, norm, q);
            layer.k_proj.matmul(backend, pool, arena, 1, norm, k);
            layer.v_proj.matmul(backend, pool, arena, 1, norm, v);

            if self.use_rope {
                rope.apply_inplace(q, self.num_heads, pos);
                rope.apply_inplace(k, self.num_kv_heads, pos);
            }

            let (k_cache, v_cache) = kv_cache.layer_mut(layer_idx);
            k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(k);
            v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(v);

            let attn_out = &mut scratch.attn_out[..q_dim];
            gqa_attend_single(
                q,
                k_cache,
                v_cache,
                cur_len,
                self.num_heads,
                group_size,
                self.head_dim,
                kv_dim,
                scale,
                &mut scratch.scores[..cur_len],
                attn_out,
            );

            let proj_out = &mut scratch.proj_out[..h];
            layer
                .o_proj
                .matmul(backend, pool, arena, 1, attn_out, proj_out);
            for i in 0..h {
                out[i] += proj_out[i] * res_scale;
            }

            rmsnorm(out, &layer.post_attn_norm, self.rms_eps, norm);
            let gate = &mut scratch.gate[..inter];
            let up = &mut scratch.up[..inter];
            layer.gate_proj.matmul(backend, pool, arena, 1, norm, gate);
            layer.up_proj.matmul(backend, pool, arena, 1, norm, up);
            let act = &mut scratch.act[..inter];
            silu_mul(gate, up, act);
            layer
                .down_proj
                .matmul(backend, pool, arena, 1, act, proj_out);
            for i in 0..h {
                out[i] += proj_out[i] * res_scale;
            }
        }

        let norm = &mut scratch.norm[..h];
        rmsnorm(out, &self.final_norm, self.rms_eps, norm);
        out.copy_from_slice(norm);
        kv_cache.len = cur_len;
        Ok(())
    }

    /// Batched causal decode step across `batch_size = active_lanes.len()` (`1..=4`) independent
    /// sentences simultaneously, reading all backbone weights ONCE via KleidiAI `i8mm SMMLA`
    /// while each lane attends against its own independent `BackboneKvCache` at `kv_cache.len`.
    #[allow(clippy::too_many_arguments)]
    fn decode_step_batch(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        active_lanes: &[usize],
        inputs: &[f32],
        kv_caches: &mut [BackboneKvCache],
        scratch: &mut MiniCpmScratch,
        out_hidden: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let batch_size = active_lanes.len();
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let group_size = self.num_heads / self.num_kv_heads;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let res_scale = self.residual_scale;

        if batch_size == 0 || batch_size > 4 {
            return Err(TtsError::InvalidArgument(format!(
                "MiniCpmBackbone::decode_step_batch expects 1..=4 active lanes, got {batch_size}"
            )));
        }
        if inputs.len() != batch_size * h || out_hidden.len() != batch_size * h {
            return Err(TtsError::InvalidArgument(format!(
                "decode_step_batch tensor length mismatch: inputs={} out={} expected={}",
                inputs.len(),
                out_hidden.len(),
                batch_size * h
            )));
        }

        let mut max_cur_len = 0usize;
        for (i, &lane) in active_lanes.iter().enumerate() {
            if lane >= kv_caches.len() {
                return Err(TtsError::InvalidArgument(format!(
                    "active lane {lane} out of bounds for {} kv_caches",
                    kv_caches.len()
                )));
            }
            if active_lanes[..i].contains(&lane) {
                return Err(TtsError::InvalidArgument(format!(
                    "duplicate active lane {lane} in decode_step_batch"
                )));
            }
            let pos = kv_caches[lane].len;
            if self.use_rope && pos >= rope.max_seq {
                return Err(TtsError::InvalidArgument(format!(
                    "lane {lane} position {pos} exceeds LongRopeTable max_seq {}",
                    rope.max_seq
                )));
            }
            let cur_len = pos + 1;
            kv_caches[lane].ensure_capacity(cur_len);
            max_cur_len = max_cur_len.max(cur_len);
        }

        scratch.ensure(batch_size, h, q_dim, kv_dim, inter);
        if scratch.scores.len() < max_cur_len {
            scratch.scores.resize(max_cur_len, 0.0);
        }

        out_hidden.copy_from_slice(inputs);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }

            let norm = &mut scratch.norm[..batch_size * h];
            rmsnorm_batch(out_hidden, &layer.input_norm, h, self.rms_eps, norm);

            let q = &mut scratch.q[..batch_size * q_dim];
            let k = &mut scratch.k[..batch_size * kv_dim];
            let v = &mut scratch.v[..batch_size * kv_dim];
            layer.q_proj.matmul(backend, pool, arena, batch_size, norm, q);
            layer.k_proj.matmul(backend, pool, arena, batch_size, norm, k);
            layer.v_proj.matmul(backend, pool, arena, batch_size, norm, v);

            let attn_out = &mut scratch.attn_out[..batch_size * q_dim];
            for (a, &lane) in active_lanes.iter().enumerate() {
                let pos = kv_caches[lane].len;
                let cur_len = pos + 1;
                let q_row = &mut q[a * q_dim..(a + 1) * q_dim];
                let k_row = &mut k[a * kv_dim..(a + 1) * kv_dim];
                let v_row = &v[a * kv_dim..(a + 1) * kv_dim];

                if self.use_rope {
                    rope.apply_inplace(q_row, self.num_heads, pos);
                    rope.apply_inplace(k_row, self.num_kv_heads, pos);
                }

                let (k_cache, v_cache) = kv_caches[lane].layer_mut(layer_idx);
                k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(k_row);
                v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(v_row);

                let o_row = &mut attn_out[a * q_dim..(a + 1) * q_dim];
                gqa_attend_single(
                    q_row,
                    k_cache,
                    v_cache,
                    cur_len,
                    self.num_heads,
                    group_size,
                    self.head_dim,
                    kv_dim,
                    scale,
                    &mut scratch.scores[..cur_len],
                    o_row,
                );
            }

            let proj_out = &mut scratch.proj_out[..batch_size * h];
            layer
                .o_proj
                .matmul(backend, pool, arena, batch_size, attn_out, proj_out);
            for i in 0..batch_size * h {
                out_hidden[i] += proj_out[i] * res_scale;
            }

            rmsnorm_batch(out_hidden, &layer.post_attn_norm, h, self.rms_eps, norm);
            let gate = &mut scratch.gate[..batch_size * inter];
            let up = &mut scratch.up[..batch_size * inter];
            layer
                .gate_proj
                .matmul(backend, pool, arena, batch_size, norm, gate);
            layer
                .up_proj
                .matmul(backend, pool, arena, batch_size, norm, up);
            let act = &mut scratch.act[..batch_size * inter];
            silu_mul(gate, up, act);
            layer
                .down_proj
                .matmul(backend, pool, arena, batch_size, act, proj_out);
            for i in 0..batch_size * h {
                out_hidden[i] += proj_out[i] * res_scale;
            }
        }

        let norm = &mut scratch.norm[..batch_size * h];
        rmsnorm_batch(out_hidden, &self.final_norm, h, self.rms_eps, norm);
        out_hidden.copy_from_slice(norm);
        for &lane in active_lanes {
            kv_caches[lane].len += 1;
        }
        Ok(())
    }

    /// Batched bidirectional forward pass (`is_causal = false`) for `feat_encoder` (`B=1, S=5`, `m=5`)
    /// and `LocDiT` with CFG=2 (`B=2, S=9`, **`m=18`** — saturates Arm KleidiAI `i8mm SMMLA`!).
    ///
    /// Operates in-place on `hidden` of shape `[B * S, H]` (batch-major: `[b, s, h]`).
    #[allow(clippy::too_many_arguments)]
    fn forward_bidirectional(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        hidden: &mut [f32],
        batch: usize,
        seq_len: usize,
        scratch: &mut MiniCpmScratch,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let m = batch * seq_len;
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let group_size = self.num_heads / self.num_kv_heads;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let res_scale = self.residual_scale;

        debug_assert_eq!(hidden.len(), m * h);
        scratch.ensure(m, h, q_dim, kv_dim, inter);
        if scratch.scores.len() < seq_len {
            scratch.scores.resize(seq_len, 0.0);
        }

        for layer in &self.layers {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }

            let norm = &mut scratch.norm[..m * h];
            rmsnorm_batch(hidden, &layer.input_norm, h, self.rms_eps, norm);

            let q = &mut scratch.q[..m * q_dim];
            let k = &mut scratch.k[..m * kv_dim];
            let v = &mut scratch.v[..m * kv_dim];
            layer.q_proj.matmul(backend, pool, arena, m, norm, q);
            layer.k_proj.matmul(backend, pool, arena, m, norm, k);
            layer.v_proj.matmul(backend, pool, arena, m, norm, v);

            // Apply LongRoPE at positions 0..seq_len independently for each batch item
            if self.use_rope {
                for b in 0..batch {
                    for s in 0..seq_len {
                        let row = b * seq_len + s;
                        rope.apply_inplace(&mut q[row * q_dim..(row + 1) * q_dim], self.num_heads, s);
                        rope.apply_inplace(
                            &mut k[row * kv_dim..(row + 1) * kv_dim],
                            self.num_kv_heads,
                            s,
                        );
                    }
                }
            }

            // Bidirectional GQA per batch item (seq_len <= 9 -> L1-resident!)
            let attn_out = &mut scratch.attn_out[..m * q_dim];
            for b in 0..batch {
                let k_b = &k[b * seq_len * kv_dim..(b + 1) * seq_len * kv_dim];
                let v_b = &v[b * seq_len * kv_dim..(b + 1) * seq_len * kv_dim];
                for s in 0..seq_len {
                    let row = b * seq_len + s;
                    let q_tok = &q[row * q_dim..(row + 1) * q_dim];
                    let o_tok = &mut attn_out[row * q_dim..(row + 1) * q_dim];
                    gqa_attend_single(
                        q_tok,
                        k_b,
                        v_b,
                        seq_len,
                        self.num_heads,
                        group_size,
                        self.head_dim,
                        kv_dim,
                        scale,
                        &mut scratch.scores[..seq_len],
                        o_tok,
                    );
                }
            }

            let proj_out = &mut scratch.proj_out[..m * h];
            layer
                .o_proj
                .matmul(backend, pool, arena, m, attn_out, proj_out);
            for i in 0..m * h {
                hidden[i] += proj_out[i] * res_scale;
            }

            rmsnorm_batch(hidden, &layer.post_attn_norm, h, self.rms_eps, norm);
            let gate = &mut scratch.gate[..m * inter];
            let up = &mut scratch.up[..m * inter];
            layer.gate_proj.matmul(backend, pool, arena, m, norm, gate);
            layer.up_proj.matmul(backend, pool, arena, m, norm, up);
            let act = &mut scratch.act[..m * inter];
            silu_mul(gate, up, act);
            layer
                .down_proj
                .matmul(backend, pool, arena, m, act, proj_out);
            for i in 0..m * h {
                hidden[i] += proj_out[i] * res_scale;
            }
        }

        let norm = &mut scratch.norm[..m * h];
        rmsnorm_batch(hidden, &self.final_norm, h, self.rms_eps, norm);
        hidden.copy_from_slice(norm);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gqa_attend_single(
    q_tok: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    kv_len: usize,
    num_heads: usize,
    group_size: usize,
    head_dim: usize,
    kv_dim: usize,
    scale: f32,
    scores: &mut [f32],
    o_tok: &mut [f32],
) {
    for head in 0..num_heads {
        let kv_h = head / group_size;
        let q_h = &q_tok[head * head_dim..(head + 1) * head_dim];
        let o_h = &mut o_tok[head * head_dim..(head + 1) * head_dim];

        let mut max_s = f32::NEG_INFINITY;
        for t in 0..kv_len {
            let k_h = &k_seq[t * kv_dim + kv_h * head_dim..][..head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_h[d];
            }
            let sc = dot * scale;
            scores[t] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores[..kv_len] {
            let e = (*s - max_s).exp();
            *s = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp;

        o_h.fill(0.0);
        for t in 0..kv_len {
            let w = scores[t] * inv_sum;
            let v_h = &v_seq[t * kv_dim + kv_h * head_dim..][..head_dim];
            for d in 0..head_dim {
                o_h[d] += w * v_h[d];
            }
        }
    }
}

struct BackboneKvCache {
    num_layers: usize,
    kv_dim: usize,
    cap: usize,
    len: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl BackboneKvCache {
    fn new(num_layers: usize, kv_dim: usize, initial_cap: usize) -> Self {
        let cap = initial_cap.max(64);
        let k = (0..num_layers).map(|_| vec![0.0f32; cap * kv_dim]).collect();
        let v = (0..num_layers).map(|_| vec![0.0f32; cap * kv_dim]).collect();
        Self {
            num_layers,
            kv_dim,
            cap,
            len: 0,
            k,
            v,
        }
    }

    fn ensure_capacity(&mut self, needed: usize) {
        if needed <= self.cap {
            return;
        }
        let new_cap = (self.cap * 2).max(needed);
        for l in 0..self.num_layers {
            self.k[l].resize(new_cap * self.kv_dim, 0.0);
            self.v[l].resize(new_cap * self.kv_dim, 0.0);
        }
        self.cap = new_cap;
    }

    #[inline]
    fn layer_mut(&mut self, layer: usize) -> (&mut [f32], &mut [f32]) {
        (&mut self.k[layer], &mut self.v[layer])
    }
}

#[derive(Default)]
struct MiniCpmScratch {
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    scores: Vec<f32>,
}

impl MiniCpmScratch {
    fn ensure(&mut self, m: usize, h: usize, q_dim: usize, kv_dim: usize, inter: usize) {
        if self.norm.len() < m * h {
            self.norm.resize(m * h, 0.0);
        }
        if self.q.len() < m * q_dim {
            self.q.resize(m * q_dim, 0.0);
        }
        if self.k.len() < m * kv_dim {
            self.k.resize(m * kv_dim, 0.0);
        }
        if self.v.len() < m * kv_dim {
            self.v.resize(m * kv_dim, 0.0);
        }
        if self.attn_out.len() < m * q_dim {
            self.attn_out.resize(m * q_dim, 0.0);
        }
        if self.proj_out.len() < m * h {
            self.proj_out.resize(m * h, 0.0);
        }
        if self.gate.len() < m * inter {
            self.gate.resize(m * inter, 0.0);
        }
        if self.up.len() < m * inter {
            self.up.resize(m * inter, 0.0);
        }
        if self.act.len() < m * inter {
            self.act.resize(m * inter, 0.0);
        }
    }
}

// ============================================================================
// 5. Submodules: FSQ, Stop Predictor, LocEnc, LocDiT + CFG-Zero* Euler CFM
// ============================================================================

/// Finite Scalar Quantization (`ScalarQuantizationLayer`):
/// `out_proj(round_ties_even(tanh(in_proj(x)) * scale) / scale)`.
pub fn fsq_quantize_inplace(vec: &mut [f32], scale: f32) {
    let inv_scale = 1.0f32 / scale;
    for v in vec.iter_mut() {
        let t = v.tanh();
        *v = (t * scale).round_ties_even() * inv_scale;
    }
}

struct FsqLayer<'a> {
    in_proj: BiasedLinear<'a>,
    out_proj: BiasedLinear<'a>,
    scale: f32,
}

impl<'a> FsqLayer<'a> {
    fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        scale: f32,
    ) -> Result<Self, TtsError> {
        Ok(Self {
            in_proj: BiasedLinear::load(container, repack, "fsq_layer.in_proj")?,
            out_proj: BiasedLinear::load(container, repack, "fsq_layer.out_proj")?,
            scale,
        })
    }

    fn forward_one(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        input: &[f32],
        latent_buf: &mut [f32],
        out: &mut [f32],
    ) {
        self.forward_batch(backend, pool, arena, 1, input, latent_buf, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        input: &[f32],
        latent_buf: &mut [f32],
        out: &mut [f32],
    ) {
        let ld = self.in_proj.weight.n();
        let h = self.out_proj.weight.n();
        self.in_proj
            .forward(backend, pool, arena, m, input, &mut latent_buf[..m * ld]);
        fsq_quantize_inplace(&mut latent_buf[..m * ld], self.scale);
        self.out_proj
            .forward(backend, pool, arena, m, &latent_buf[..m * ld], &mut out[..m * h]);
    }
}

struct StopPredictor<'a> {
    stop_proj: BiasedLinear<'a>,
    stop_head: LinearWeight<'a>, // [2, H], no bias
}

impl<'a> StopPredictor<'a> {
    fn load(container: &'a QttsContainer, repack: &'a RepackCache) -> Result<Self, TtsError> {
        Ok(Self {
            stop_proj: BiasedLinear::load(container, repack, "stop_proj")?,
            stop_head: LinearWeight::load(container, repack, "stop_head.weight")?,
        })
    }

    fn should_stop(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        lm_hidden: &[f32],
        tmp: &mut [f32],
    ) -> bool {
        let mut flags = [false; 1];
        self.should_stop_batch(backend, pool, arena, 1, lm_hidden, tmp, &mut flags);
        flags[0]
    }

    #[allow(clippy::too_many_arguments)]
    fn should_stop_batch(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        lm_hidden: &[f32],
        tmp: &mut [f32],
        out_flags: &mut [bool],
    ) {
        let h = self.stop_proj.weight.n();
        let tmp_slice = &mut tmp[..m * h];
        self.stop_proj
            .forward(backend, pool, arena, m, lm_hidden, tmp_slice);
        for v in tmp_slice.iter_mut() {
            let x = *v;
            *v = x / (1.0f32 + (-x).exp());
        }
        let mut logits = [0.0f32; 8]; // supports m <= 4
        debug_assert!(m <= 4 && out_flags.len() >= m);
        self.stop_head
            .matmul(backend, pool, arena, m, tmp_slice, &mut logits[..m * 2]);
        for a in 0..m {
            out_flags[a] = logits[a * 2 + 1] > logits[a * 2];
        }
    }
}

struct VoxCpmLocEnc<'a> {
    special_token: Vec<f32>, // [H]
    in_proj: BiasedLinear<'a>,
    encoder: MiniCpmBackbone<'a>,
    enc_to_lm_proj: BiasedLinear<'a>,
    patch_size: usize,
    feat_dim: usize,
}

impl<'a> VoxCpmLocEnc<'a> {
    fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        dims: &VoxCpm15Dims,
    ) -> Result<Self, TtsError> {
        let special_token = container.tensor_f32_vec("feat_encoder.special_token")?;
        if special_token.len() != dims.enc_hidden_size {
            return Err(TtsError::InvalidModel(format!(
                "feat_encoder.special_token len {} != {}",
                special_token.len(),
                dims.enc_hidden_size
            )));
        }
        Ok(Self {
            special_token,
            in_proj: BiasedLinear::load(container, repack, "feat_encoder.in_proj")?,
            encoder: MiniCpmBackbone::load(
                container,
                repack,
                "feat_encoder.encoder",
                dims.encoder_layers,
                dims.enc_hidden_size,
                dims.enc_intermediate_size,
                dims.enc_num_heads,
                dims.num_kv_heads,
                dims.enc_head_dim,
                true,
                dims,
            )?,
            enc_to_lm_proj: BiasedLinear::load(container, repack, "enc_to_lm_proj")?,
            patch_size: dims.patch_size,
            feat_dim: dims.feat_dim,
        })
    }

    /// Encode one patch `[P, D]` -> `curr_embed [H]`.
    #[allow(clippy::too_many_arguments)]
    fn encode_patch(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        patch: &[f32],
        seq_buf: &mut [f32],
        scratch: &mut MiniCpmScratch,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = self.encoder.hidden_size;
        let p = self.patch_size;
        let seq_len = 1 + p;
        debug_assert_eq!(patch.len(), p * self.feat_dim);
        debug_assert_eq!(seq_buf.len(), seq_len * h);

        seq_buf[..h].copy_from_slice(&self.special_token);
        self.in_proj
            .forward(backend, pool, arena, p, patch, &mut seq_buf[h..]);

        self.encoder.forward_bidirectional(
            backend, pool, arena, rope, seq_buf, 1, seq_len, scratch, cancel,
        )?;

        // CLS token at position 0 -> enc_to_lm_proj
        self.enc_to_lm_proj
            .forward(backend, pool, arena, 1, &seq_buf[..h], out);
        Ok(())
    }

    /// Encode `batch_size` patches `[B, P, D]` -> `curr_embeds [B, H_lm]` in one batched
    /// bidirectional pass (`m = B * (1 + P)`, e.g. `m = 20` for `B = 4`!).
    #[allow(clippy::too_many_arguments)]
    fn encode_patches_batch(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        batch_size: usize,
        patches: &[f32],
        seq_buf: &mut [f32],
        cls_buf: &mut [f32],
        scratch: &mut MiniCpmScratch,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = self.encoder.hidden_size;
        let lm_h = self.enc_to_lm_proj.weight.n();
        let p = self.patch_size;
        let pd = p * self.feat_dim;
        let seq_len = 1 + p;
        if batch_size == 0
            || patches.len() != batch_size * pd
            || seq_buf.len() < batch_size * seq_len * h
            || cls_buf.len() < batch_size * h
            || out.len() != batch_size * lm_h
        {
            return Err(TtsError::InvalidArgument(
                "VoxCpmLocEnc::encode_patches_batch shape mismatch".into(),
            ));
        }
        let seq_active = &mut seq_buf[..batch_size * seq_len * h];
        for b in 0..batch_size {
            let base = b * seq_len * h;
            seq_active[base..base + h].copy_from_slice(&self.special_token);
            self.in_proj.forward(
                backend,
                pool,
                arena,
                p,
                &patches[b * pd..(b + 1) * pd],
                &mut seq_active[base + h..base + seq_len * h],
            );
        }
        self.encoder.forward_bidirectional(
            backend,
            pool,
            arena,
            rope,
            seq_active,
            batch_size,
            seq_len,
            scratch,
            cancel,
        )?;
        let cls_active = &mut cls_buf[..batch_size * h];
        for b in 0..batch_size {
            let base = b * seq_len * h;
            cls_active[b * h..(b + 1) * h].copy_from_slice(&seq_active[base..base + h]);
        }
        self.enc_to_lm_proj
            .forward(backend, pool, arena, batch_size, cls_active, out);
        Ok(())
    }
}

/// Official `SinusoidalPosEmb(dim=1024, scale=1000.0)` matching `local_dit.py`.
pub fn sinusoidal_pos_emb(t: f32, dim: usize, scale: f32, out: &mut [f32]) {
    let half = dim / 2;
    debug_assert_eq!(out.len(), dim);
    debug_assert!(dim % 2 == 0 && half >= 2);
    let step = (10_000.0f64).ln() / ((half - 1) as f64);
    let st = (scale as f64) * (t as f64);
    for i in 0..half {
        let arg = st * (-(i as f64) * step).exp();
        out[i] = arg.sin() as f32;
        out[half + i] = arg.cos() as f32;
    }
}

/// Official sway time schedule (`sway_sampling_coef = 1.0`):
/// `u[k] = 1 - k / n`, `t[k] = u[k] + coef * (cos(pi/2 * u[k]) - 1 + u[k])`.
pub fn cfm_sway_t_span(n_timesteps: usize, sway_coef: f32) -> Vec<f32> {
    let n = n_timesteps.max(1);
    (0..=n)
        .map(|k| {
            let u = 1.0f32 - (k as f32) / (n as f32);
            u + sway_coef * ((PI * 0.5 * u).cos() - 1.0 + u)
        })
        .collect()
}

/// Official CFG-Zero* optimized scale `st_star = dot(pos, neg) / (dot(neg, neg) + 1e-8)`.
#[inline]
pub fn cfg_zero_star_scale(pos: &[f32], neg: &[f32]) -> f32 {
    debug_assert_eq!(pos.len(), neg.len());
    let mut dot = 0.0f64;
    let mut norm2 = 0.0f64;
    for (&p, &n) in pos.iter().zip(neg.iter()) {
        dot += (p as f64) * (n as f64);
        norm2 += (n as f64) * (n as f64);
    }
    (dot / (norm2 + 1e-8)) as f32
}

struct TimestepMlp<'a> {
    linear_1: BiasedLinear<'a>,
    linear_2: BiasedLinear<'a>,
}

impl<'a> TimestepMlp<'a> {
    fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        prefix: &str,
    ) -> Result<Self, TtsError> {
        Ok(Self {
            linear_1: BiasedLinear::load(container, repack, &format!("{prefix}.linear_1"))?,
            linear_2: BiasedLinear::load(container, repack, &format!("{prefix}.linear_2"))?,
        })
    }

    fn forward_one(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        input: &[f32],
        tmp: &mut [f32],
        out: &mut [f32],
    ) {
        self.linear_1.forward(backend, pool, arena, 1, input, tmp);
        for v in tmp.iter_mut() {
            let x = *v;
            *v = x / (1.0f32 + (-x).exp());
        }
        self.linear_2.forward(backend, pool, arena, 1, tmp, out);
    }
}

struct VoxCpmLocDiT<'a> {
    in_proj: BiasedLinear<'a>,
    cond_proj: BiasedLinear<'a>,
    out_proj: BiasedLinear<'a>,
    time_mlp: TimestepMlp<'a>,
    delta_time_mlp: TimestepMlp<'a>,
    decoder: MiniCpmBackbone<'a>,
    dt0_emb: Vec<f32>, // Precomputed `delta_time_mlp(sin_emb(0.0))` (non-zero!)
    patch_size: usize,
    feat_dim: usize,
    dit_mean_mode: bool,
    is_v2: bool,
}

impl<'a> VoxCpmLocDiT<'a> {
    fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        dims: &VoxCpm15Dims,
        backend: &KleidiCpuBackend,
    ) -> Result<Self, TtsError> {
        let p = "feat_decoder.estimator";
        let in_proj = BiasedLinear::load(container, repack, &format!("{p}.in_proj"))?;
        let cond_proj = BiasedLinear::load(container, repack, &format!("{p}.cond_proj"))?;
        let out_proj = BiasedLinear::load(container, repack, &format!("{p}.out_proj"))?;
        let time_mlp = TimestepMlp::load(container, repack, &format!("{p}.time_mlp"))?;
        let delta_time_mlp = TimestepMlp::load(container, repack, &format!("{p}.delta_time_mlp"))?;
        let decoder = MiniCpmBackbone::load(
            container,
            repack,
            &format!("{p}.decoder"),
            dims.dit_layers,
            dims.dit_hidden_size,
            dims.dit_intermediate_size,
            dims.dit_num_heads,
            dims.num_kv_heads,
            dims.dit_head_dim,
            true,
            dims,
        )?;

        // Precompute `delta_time_mlp(sinusoidal_pos_emb(0.0))` on a 1-thread dummy call
        let h = dims.dit_hidden_size;
        if !in_proj.weight.matches(h, dims.feat_dim)
            || !cond_proj.weight.matches(h, dims.feat_dim)
            || !out_proj.weight.matches(dims.feat_dim, h)
            || [&time_mlp, &delta_time_mlp]
                .iter()
                .any(|mlp| !mlp.linear_1.weight.matches(h, h) || !mlp.linear_2.weight.matches(h, h))
        {
            return Err(TtsError::InvalidModel(
                "invalid LocDiT projection or timestep MLP".into(),
            ));
        }
        let mut sin0 = vec![0.0f32; h];
        sinusoidal_pos_emb(0.0, h, 1000.0, &mut sin0);
        let mut tmp = vec![0.0f32; h];
        let mut dt0_emb = vec![0.0f32; h];
        let single_pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let arena = StaticArena::new(1024 * 1024);
        delta_time_mlp.forward_one(backend, &single_pool, &arena, &sin0, &mut tmp, &mut dt0_emb);

        Ok(Self {
            in_proj,
            cond_proj,
            out_proj,
            time_mlp,
            delta_time_mlp,
            decoder,
            dt0_emb,
            patch_size: dims.patch_size,
            feat_dim: dims.feat_dim,
            dit_mean_mode: dims.dit_mean_mode,
            is_v2: dims.is_v2,
        })
    }

    /// Solve one patch `[P, D]` using Euler CFG-Zero* with batched `CFG=2`
    /// (`m = 18` for VoxCPM 1.5, `m = 22` for VoxCPM2), starting from deterministic host `init_noise`.
    #[allow(clippy::too_many_arguments)]
    fn sample_patch_with_noise(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        mu: &[f32],
        prefix_cond: &[f32], // [P, D]
        init_noise: &[f32],  // [P, D]
        n_timesteps: usize,
        cfg_value: f32,
        use_cfg_zero_star: bool,
        dit_bufs: &mut LocDiTBuffers,
        scratch: &mut MiniCpmScratch,
        out_patch: &mut [f32], // [P, D]
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = self.decoder.hidden_size;
        let p = self.patch_size;
        let d = self.feat_dim;
        let pd = p * d;
        let prefix_tokens = if self.is_v2 { 3 } else { 1 }; // v2: [mu_lm, mu_res, t]; v1.5: [mu + t]
        let seq_len = prefix_tokens + p + p; // 11 (v2) or 9 (v1.5)
        let expected_mu = if self.is_v2 { 2 * h } else { h };
        if mu.len() != expected_mu || prefix_cond.len() != pd || init_noise.len() != pd || out_patch.len() != pd {
            return Err(TtsError::InvalidArgument(
                "VoxCPM LocDiT input/output shape mismatch".into(),
            ));
        }

        // 1. Copy deterministic host-generated initial Gaussian noise into `out_patch`
        out_patch.copy_from_slice(init_noise);

        // 2. Precompute `cond_emb = cond_proj(prefix_cond)` ONCE for all Euler steps!
        self.cond_proj
            .forward(backend, pool, arena, p, prefix_cond, &mut dit_bufs.cond_emb);

        // 3. Sway time schedule
        let t_span = cfm_sway_t_span(n_timesteps, 1.0);
        let zero_init_steps = (((t_span.len() as f32) * 0.04) as usize).max(1);

        let mut t = t_span[0];
        let mut dt = t_span[0] - t_span[1];

        for step in 1..t_span.len() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }

            if !(use_cfg_zero_star && step <= zero_init_steps) {
                // Time embedding `t_e = time_mlp(sin(t)) + delta_time_mlp(sin(dt_in))`
                sinusoidal_pos_emb(t, h, 1000.0, &mut dit_bufs.sin_buf);
                self.time_mlp.forward_one(
                    backend,
                    pool,
                    arena,
                    &dit_bufs.sin_buf,
                    &mut dit_bufs.time_tmp,
                    &mut dit_bufs.t_emb,
                );
                if self.dit_mean_mode {
                    sinusoidal_pos_emb(dt, h, 1000.0, &mut dit_bufs.sin_buf);
                    self.delta_time_mlp.forward_one(
                        backend,
                        pool,
                        arena,
                        &dit_bufs.sin_buf,
                        &mut dit_bufs.time_tmp,
                        &mut dit_bufs.dt_emb,
                    );
                    for i in 0..h {
                        dit_bufs.t_emb[i] += dit_bufs.dt_emb[i];
                    }
                } else {
                    for i in 0..h {
                        dit_bufs.t_emb[i] += self.dt0_emb[i];
                    }
                }

                // Project noisy patch ONCE (shared across cond & uncond branches!)
                self.in_proj
                    .forward(backend, pool, arena, p, out_patch, &mut dit_bufs.x_emb);

                let b0 = 0;
                let b1 = seq_len * h;
                if self.is_v2 {
                    // VoxCPM2 local_dit_v2.py:
                    // Branch 0 (cond):   [mu_0(H), mu_1(H), t_e(H), cond_emb(P*H), x_emb(P*H)]
                    // Branch 1 (uncond): [0(2*H),           t_e(H), cond_emb(P*H), x_emb(P*H)]
                    dit_bufs.seq[b0..b0 + 2 * h].copy_from_slice(&mu[..2 * h]);
                    dit_bufs.seq[b0 + 2 * h..b0 + 3 * h].copy_from_slice(&dit_bufs.t_emb);
                    dit_bufs.seq[b1..b1 + 2 * h].fill(0.0);
                    dit_bufs.seq[b1 + 2 * h..b1 + 3 * h].copy_from_slice(&dit_bufs.t_emb);
                } else {
                    // VoxCPM 1.5:
                    // Branch 0 (cond):   [mu + t_e, cond_emb(4), x_emb(4)]
                    // Branch 1 (uncond): [0  + t_e, cond_emb(4), x_emb(4)]
                    for i in 0..h {
                        dit_bufs.seq[b0 + i] = mu[i] + dit_bufs.t_emb[i];
                        dit_bufs.seq[b1 + i] = dit_bufs.t_emb[i];
                    }
                }
                let cond_off = prefix_tokens * h;
                let x_off = (prefix_tokens + p) * h;
                dit_bufs.seq[b0 + cond_off..b0 + x_off].copy_from_slice(&dit_bufs.cond_emb);
                dit_bufs.seq[b0 + x_off..b0 + seq_len * h].copy_from_slice(&dit_bufs.x_emb);
                dit_bufs.seq[b1 + cond_off..b1 + x_off].copy_from_slice(&dit_bufs.cond_emb);
                dit_bufs.seq[b1 + x_off..b1 + seq_len * h].copy_from_slice(&dit_bufs.x_emb);

                // Run bidirectional MiniCPM-4 DiT with m = 2 * seq_len (18 or 22)!
                self.decoder.forward_bidirectional(
                    backend,
                    pool,
                    arena,
                    rope,
                    &mut dit_bufs.seq,
                    2,
                    seq_len,
                    scratch,
                    cancel,
                )?;

                let tail_off = x_off;
                dit_bufs.tail_hidden[..p * h]
                    .copy_from_slice(&dit_bufs.seq[b0 + tail_off..b0 + seq_len * h]);
                dit_bufs.tail_hidden[p * h..2 * p * h]
                    .copy_from_slice(&dit_bufs.seq[b1 + tail_off..b1 + seq_len * h]);

                self.out_proj.forward(
                    backend,
                    pool,
                    arena,
                    2 * p,
                    &dit_bufs.tail_hidden,
                    &mut dit_bufs.vel,
                );

                let pos = &dit_bufs.vel[..pd];
                let neg = &dit_bufs.vel[pd..2 * pd];
                let st_star = if use_cfg_zero_star {
                    cfg_zero_star_scale(pos, neg)
                } else {
                    1.0f32
                };

                for j in 0..pd {
                    let neg_s = neg[j] * st_star;
                    let dphi = neg_s + cfg_value * (pos[j] - neg_s);
                    out_patch[j] -= dt * dphi;
                }
            }

            t -= dt;
            if step < t_span.len() - 1 {
                dt = t - t_span[step + 1];
            }
        }

        Ok(())
    }
}

struct LocDiTBuffers {
    sin_buf: Vec<f32>,
    time_tmp: Vec<f32>,
    t_emb: Vec<f32>,
    dt_emb: Vec<f32>,
    cond_emb: Vec<f32>,
    x_emb: Vec<f32>,
    seq: Vec<f32>,
    tail_hidden: Vec<f32>,
    vel: Vec<f32>,
}

impl LocDiTBuffers {
    fn new(h: usize, p: usize, d: usize, is_v2: bool) -> Self {
        let seq_len = (if is_v2 { 3 } else { 1 }) + p + p;
        Self {
            sin_buf: vec![0.0f32; h],
            time_tmp: vec![0.0f32; h],
            t_emb: vec![0.0f32; h],
            dt_emb: vec![0.0f32; h],
            cond_emb: vec![0.0f32; p * h],
            x_emb: vec![0.0f32; p * h],
            seq: vec![0.0f32; 2 * seq_len * h],
            tail_hidden: vec![0.0f32; 2 * p * h],
            vel: vec![0.0f32; 2 * p * d],
        }
    }
}

/// Fill `out` with deterministic SplitMix64 + Box-Muller Gaussian samples `N(0, scale^2)`.
pub fn fill_deterministic_gaussian(seed: u64, scale: f32, out: &mut [f32]) {
    let mut rng = RngState::new(seed);
    for v in out.iter_mut() {
        *v = rng.next_normal() * scale;
    }
}

/// Deterministic SplitMix64 + Box-Muller Gaussian PRNG (reproducible per seed).
struct RngState {
    state: u64,
    spare: Option<f32>,
}

impl RngState {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_uniform_open(&mut self) -> f64 {
        // Uniform in (0, 1) with 53-bit precision
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    #[inline]
    fn next_normal(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_uniform_open();
        let u2 = self.next_uniform_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }
}

// ============================================================================
// 6. 44.1 kHz Causal `AudioVAE` Decoder (NEON FP16 GEMM + Snake1d + Stateful)
// ============================================================================

#[derive(Clone, Copy)]
struct FloatWeightView<'a> {
    dtype: QuantDType,
    bytes: &'a [u8],
    shape: [usize; 4],
    ndim: usize,
}

impl<'a> FloatWeightView<'a> {
    fn from_qtts(container: &'a QttsContainer, name: &str) -> Result<Self, TtsError> {
        let (entry, bytes) = container
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing AudioVAE tensor: {name}")))?;
        match entry.dtype {
            QuantDType::F16 | QuantDType::F32 | QuantDType::Bf16 => {}
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "AudioVAE tensor {name} expected F16/F32/BF16, got {other:?}"
                )));
            }
        }
        let view = Self {
            dtype: entry.dtype,
            bytes,
            shape: [
                entry.shape[0] as usize,
                entry.shape[1] as usize,
                entry.shape[2] as usize,
                entry.shape[3] as usize,
            ],
            ndim: entry.ndim as usize,
        };
        let width = if view.dtype == QuantDType::F32 { 4 } else { 2 };
        if view.checked_elements(width).is_none() {
            return Err(TtsError::InvalidModel(format!(
                "invalid float tensor extent for {name}"
            )));
        }
        Ok(view)
    }

    fn checked_elements(&self, width: usize) -> Option<usize> {
        let n = self
            .shape
            .get(..self.ndim)?
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))?;
        let bytes = n.checked_mul(width)?;
        (self.ndim > 0 && n != 0 && bytes <= isize::MAX as usize && bytes <= self.bytes.len())
            .then_some(n)
    }

    #[inline]
    fn num_elems(&self) -> usize {
        let mut n = 1usize;
        for d in 0..self.ndim.min(4) {
            n *= self.shape[d];
        }
        n
    }

    #[inline]
    fn get_f32(&self, idx: usize) -> f32 {
        match self.dtype {
            QuantDType::F16 => {
                let off = idx * 2;
                f16_to_f32(u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]]))
            }
            QuantDType::F32 => {
                let off = idx * 4;
                f32::from_le_bytes([
                    self.bytes[off],
                    self.bytes[off + 1],
                    self.bytes[off + 2],
                    self.bytes[off + 3],
                ])
            }
            QuantDType::Bf16 => {
                let off = idx * 2;
                bf16_to_f32(u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]]))
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    fn as_f16_slice(&self) -> Option<&'a [u16]> {
        if self.dtype != QuantDType::F16 {
            return None;
        }
        let n = self.checked_elements(2)?;
        if (self.bytes.as_ptr() as usize) % 2 != 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(self.bytes.as_ptr() as *const u16, n) })
    }

    #[inline]
    fn as_f32_slice(&self) -> Option<&'a [f32]> {
        if self.dtype != QuantDType::F32 {
            return None;
        }
        let n = self.checked_elements(4)?;
        if (self.bytes.as_ptr() as usize) % 4 != 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(self.bytes.as_ptr() as *const f32, n) })
    }

    fn decode_all_into(&self, dst: &mut Vec<f32>) {
        let n = self.num_elems();
        dst.resize(n, 0.0);
        for i in 0..n {
            dst[i] = self.get_f32(i);
        }
    }
}

/// Precomputed `Snake1d` parameters (`y = x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)`),
/// directly reusing `voice_hal::ops::snake_beta_time_major` NEON kernel!
#[derive(Debug, Clone)]
pub struct Snake1dParams {
    pub alpha: Vec<f32>,
    pub inv_alpha: Vec<f32>,
}

impl Snake1dParams {
    pub fn from_alpha(alpha: Vec<f32>) -> Self {
        let inv_alpha = alpha.iter().map(|&a| 1.0f32 / (a + SNAKE1D_EPS)).collect();
        Self { alpha, inv_alpha }
    }

    fn load(container: &QttsContainer, name: &str) -> Result<Self, TtsError> {
        let alpha = container.tensor_f32_vec(name)?;
        Ok(Self::from_alpha(alpha))
    }

    #[inline]
    pub fn apply_inplace(&self, pool: &ClusterThreadPool, data: &mut [f32], frames: usize) {
        snake_beta_inplace_time_major(pool, data, frames, &self.alpha, &self.inv_alpha);
    }

    #[inline]
    pub fn apply_into(
        &self,
        pool: &ClusterThreadPool,
        src: &[f32],
        dst: &mut [f32],
        frames: usize,
    ) {
        snake_beta_time_major(pool, src, dst, frames, &self.alpha, &self.inv_alpha);
    }
}

/// Depthwise Causal Conv1d (`groups == C`, unpacked `[kernel, C]` for contiguous SIMD).
struct DepthwiseConv1d {
    weight_kc: Vec<f32>, // [kernel, C]
    bias: Vec<f32>,      // [C]
    channels: usize,
    kernel: usize,
    dilation: usize,
}

impl DepthwiseConv1d {
    fn load(
        container: &QttsContainer,
        prefix: &str,
        dilation: usize,
    ) -> Result<Self, TtsError> {
        let w = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if w.ndim != 3 || w.shape[1] != 1 || w.shape[0] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid depthwise conv at {prefix}: shape={:?} bias={}",
                w.shape,
                bias.len()
            )));
        }
        let channels = w.shape[0];
        let kernel = w.shape[2];
        let mut weight_kc = vec![0.0f32; kernel * channels];
        for c in 0..channels {
            for k in 0..kernel {
                weight_kc[k * channels + c] = w.get_f32(c * kernel + k);
            }
        }
        Ok(Self {
            weight_kc,
            bias,
            channels,
            kernel,
            dilation,
        })
    }

    fn left_pad(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// Stateful depthwise causal conv1d in time-major `[T, C]` layout.
    /// `hist` has shape `[left_pad, C]` holding the last `left_pad` input frames (zero-initialized).
    fn forward_stateful(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        hist: &mut [f32],
        out: &mut [f32],
    ) {
        let c = self.channels;
        let k_size = self.kernel;
        let dil = self.dilation;
        let pad = self.left_pad();
        debug_assert_eq!(input.len(), t_len * c);
        debug_assert_eq!(out.len(), t_len * c);
        debug_assert_eq!(hist.len(), pad * c);
        if t_len == 0 {
            return;
        }

        let in_addr = input.as_ptr() as usize;
        let hist_addr = hist.as_ptr() as usize;
        let w_addr = self.weight_kc.as_ptr() as usize;
        let b_addr = self.bias.as_ptr() as usize;
        let out_addr = out.as_mut_ptr() as usize;

        let grain = (4096 / c.max(1)).clamp(4, 256);
        pool.parallel_for(t_len, grain, |t_start, t_end| {
            let inp = unsafe { std::slice::from_raw_parts(in_addr as *const f32, t_len * c) };
            let hst = unsafe { std::slice::from_raw_parts(hist_addr as *const f32, pad * c) };
            let w_kc = unsafe { std::slice::from_raw_parts(w_addr as *const f32, k_size * c) };
            let bias = unsafe { std::slice::from_raw_parts(b_addr as *const f32, c) };
            for t in t_start..t_end {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut f32).add(t * c), c)
                };
                dst.copy_from_slice(bias);
                for k in 0..k_size {
                    let tap = (k_size - 1 - k) * dil;
                    let src_row = if t >= tap {
                        &inp[(t - tap) * c..(t - tap + 1) * c]
                    } else {
                        let h_idx = pad - (tap - t);
                        &hst[h_idx * c..(h_idx + 1) * c]
                    };
                    let w_row = &w_kc[k * c..(k + 1) * c];
                    for ch in 0..c {
                        dst[ch] += src_row[ch] * w_row[ch];
                    }
                }
            }
        });

        // Update causal left history with last `pad` frames of `(old_hist ++ input)`
        if pad > 0 {
            if t_len >= pad {
                hist.copy_from_slice(&input[(t_len - pad) * c..t_len * c]);
            } else {
                let keep = pad - t_len;
                hist.copy_within(t_len * c..pad * c, 0);
                hist[keep * c..pad * c].copy_from_slice(input);
            }
        }
    }
}

fn pack_f16_matrix_to_i8_smmla(w_f16: &[u16], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut b_i8 = vec![0i8; n * k];
    let mut b_sc = vec![0.0f32; n];
    for oc in 0..n {
        let src = &w_f16[oc * k..(oc + 1) * k];
        let mut max_abs = 0.0f32;
        for &bits in src {
            let a = f16_to_f32(bits).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let dst = &mut b_i8[oc * k..(oc + 1) * k];
        if max_abs > 1e-12 && max_abs.is_finite() {
            b_sc[oc] = max_abs / 127.0;
            let inv = 127.0 / max_abs;
            for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                *d = (f16_to_f32(bits) * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    let mut packed = vec![0i8; n * k];
    pack_b_w8_smmla(n, k, &b_i8, &mut packed);
    (packed, b_sc)
}

/// Pointwise 1×1 Conv1d (`[C_out, C_in, 1]` FP16 zero-copy -> W8A8 i8mm SMMLA or FP16 NEON).
struct PointwiseConv1d<'a> {
    weight: FloatWeightView<'a>,
    packed_i8: Option<(Vec<i8>, Vec<f32>)>,
    bias: Vec<f32>,
    c_out: usize,
    c_in: usize,
}

impl<'a> PointwiseConv1d<'a> {
    fn load(container: &'a QttsContainer, prefix: &str) -> Result<Self, TtsError> {
        let weight = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if weight.ndim != 3 || weight.shape[2] != 1 || weight.shape[0] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid pointwise conv at {prefix}: shape={:?} bias={}",
                weight.shape,
                bias.len()
            )));
        }
        let c_out = weight.shape[0];
        let c_in = weight.shape[1];
        let packed_i8 = if vae_int8_enabled() && c_out >= 32 && c_out % 8 == 0 && c_in % 16 == 0 {
            weight
                .as_f16_slice()
                .map(|w_f16| pack_f16_matrix_to_i8_smmla(w_f16, c_out, c_in))
        } else {
            None
        };
        Ok(Self {
            c_out,
            c_in,
            weight,
            packed_i8,
            bias,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        w_scratch: &mut Vec<f32>,
        a_q8_buf: &mut Vec<i8>,
        a_sc_buf: &mut Vec<f32>,
        out: &mut [f32],
        add_to_out: bool,
    ) {
        if t_len == 0 {
            return;
        }
        let beta = if add_to_out { 1.0f32 } else { 0.0f32 };
        if let Some((b_i8, b_sc)) = self.packed_i8.as_ref() {
            a_q8_buf.resize(t_len * self.c_in, 0);
            a_sc_buf.resize(t_len, 0.0);
            quantize_rows_i8(pool, t_len, self.c_in, input, a_q8_buf, a_sc_buf);
            sgemm_nt_w8a8(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                a_q8_buf,
                a_sc_buf,
                b_i8,
                b_sc,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
            return;
        }
        if let Some(w_f16) = self.weight.as_f16_slice() {
            sgemm_nt_f32_f16(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_f16,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        } else if let Some(w_f32) = self.weight.as_f32_slice() {
            sgemm_nt_f32_f32(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_f32,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        } else {
            self.weight.decode_all_into(w_scratch);
            sgemm_nt_f32_f32(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_scratch,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        }
    }
}

/// Polyphase Causal Transposed 1D Convolution (`k = 2 * stride`, W8A8 i8mm SMMLA or FP16).
struct CausalTransConv1d<'a> {
    weight: Option<FloatWeightView<'a>>, // legacy [C_in, C_out, 2*stride]
    /// Zero-copy `mmap` view of offline pre-transposed `[2*stride, C_out, C_in]` FP16 taps
    /// (preferred: 0 ms bind time, 0 extra heap RAM!).
    taps_mmap_f16: Option<&'a [u16]>,
    /// Fallback heap pre-transposed taps when loading older `.qtts` without `.weight_taps`.
    taps_f16: Option<Vec<u16>>,
    /// Pre-packed W8A8 SMMLA INT8 taps (`[kernel, C_out * C_in]`) + per-channel scales (`[kernel, C_out]`).
    taps_i8: Option<(Vec<i8>, Vec<f32>)>,
    bias: Vec<f32>, // [C_out]
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
}

impl<'a> CausalTransConv1d<'a> {
    fn pack_taps_i8_if_enabled(
        taps_f16: &[u16],
        kernel: usize,
        c_out: usize,
        c_in: usize,
    ) -> Option<(Vec<i8>, Vec<f32>)> {
        if !vae_int8_enabled() || c_out < 32 || c_out % 8 != 0 || c_in % 16 != 0 {
            return None;
        }
        let tap_elems = c_out * c_in;
        let mut all_b = Vec::with_capacity(kernel * tap_elems);
        let mut all_sc = Vec::with_capacity(kernel * c_out);
        for k in 0..kernel {
            let (b_p, sc) = pack_f16_matrix_to_i8_smmla(
                &taps_f16[k * tap_elems..(k + 1) * tap_elems],
                c_out,
                c_in,
            );
            all_b.extend_from_slice(&b_p);
            all_sc.extend_from_slice(&sc);
        }
        Some((all_b, all_sc))
    }

    fn load(container: &'a QttsContainer, prefix: &str, stride: usize) -> Result<Self, TtsError> {
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        let taps_name = format!("{prefix}.weight_taps");
        if container.tensor_bytes(&taps_name).is_some() {
            let taps_view = FloatWeightView::from_qtts(container, &taps_name)?;
            if taps_view.ndim != 3
                || taps_view.shape[0] != 2 * stride
                || taps_view.shape[1] != bias.len()
            {
                return Err(TtsError::InvalidModel(format!(
                    "invalid pre-transposed CausalTransConv1d at {taps_name}: shape={:?} stride={stride} bias={}",
                    taps_view.shape,
                    bias.len()
                )));
            }
            let kernel = taps_view.shape[0];
            let c_out = taps_view.shape[1];
            let c_in = taps_view.shape[2];
            let Some(mmap_f16) = taps_view.as_f16_slice() else {
                return Err(TtsError::InvalidModel(format!(
                    "expected F16 dtype for pre-transposed {taps_name}, got {:?}",
                    taps_view.dtype
                )));
            };
            let taps_i8 = Self::pack_taps_i8_if_enabled(mmap_f16, kernel, c_out, c_in);
            return Ok(Self {
                weight: None,
                taps_mmap_f16: Some(mmap_f16),
                taps_f16: None,
                taps_i8,
                bias,
                c_in,
                c_out,
                kernel,
                stride,
            });
        }

        let weight = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        if weight.ndim != 3 || weight.shape[1] != bias.len() || weight.shape[2] != 2 * stride {
            return Err(TtsError::InvalidModel(format!(
                "invalid CausalTransConv1d at {prefix}: shape={:?} stride={stride} bias={}",
                weight.shape,
                bias.len()
            )));
        }
        let c_in = weight.shape[0];
        let c_out = weight.shape[1];
        let kernel = weight.shape[2];
        let taps_f16 = weight.as_f16_slice().map(|w_all| {
            let mut taps = vec![0u16; kernel * c_out * c_in];
            for ic in 0..c_in {
                for oc in 0..c_out {
                    let src_base = (ic * c_out + oc) * kernel;
                    for k in 0..kernel {
                        taps[(k * c_out + oc) * c_in + ic] = w_all[src_base + k];
                    }
                }
            }
            taps
        });
        let taps_i8 = taps_f16
            .as_deref()
            .and_then(|t| Self::pack_taps_i8_if_enabled(t, kernel, c_out, c_in));
        Ok(Self {
            c_in,
            c_out,
            kernel,
            stride,
            weight: Some(weight),
            taps_mmap_f16: None,
            taps_f16,
            taps_i8,
            bias,
        })
    }

    /// Stateful polyphase causal transposed conv (`[T_in, C_in] -> [T_in * stride, C_out]`).
    /// `prev_frame` holds the single previous input frame `[C_in]` (zero-initialized on chunk 0,
    /// matching unpadded `ConvTranspose1d` trimmed by `stride` on the right).
    #[allow(clippy::too_many_arguments)]
    fn forward_stateful(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_in: usize,
        prev_frame: &mut [f32],
        has_prev: &mut bool,
        w_f16_buf: &mut Vec<u16>,
        w_f32_buf: &mut Vec<f32>,
        a_q8_buf: &mut Vec<i8>,
        a_sc_buf: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let c_in = self.c_in;
        let c_out = self.c_out;
        let k_size = self.kernel;
        let stride = self.stride;
        let ldc = stride * c_out;
        debug_assert_eq!(input.len(), t_in * c_in);
        debug_assert_eq!(out.len(), t_in * stride * c_out);
        debug_assert_eq!(prev_frame.len(), c_in);
        if t_in == 0 {
            return;
        }

        if let Some((taps_b, taps_sc)) = self.taps_i8.as_ref() {
            // Quantize `prev_frame` (if any) + `input` ONCE and reuse across all 2*stride taps!
            let total_rows = t_in + usize::from(*has_prev);
            a_q8_buf.resize(total_rows * c_in, 0);
            a_sc_buf.resize(total_rows, 0.0);
            if *has_prev {
                quantize_rows_i8(
                    pool,
                    1,
                    c_in,
                    prev_frame,
                    &mut a_q8_buf[..c_in],
                    &mut a_sc_buf[..1],
                );
                quantize_rows_i8(
                    pool,
                    t_in,
                    c_in,
                    input,
                    &mut a_q8_buf[c_in..],
                    &mut a_sc_buf[1..],
                );
            } else {
                quantize_rows_i8(pool, t_in, c_in, input, a_q8_buf, a_sc_buf);
            }
            let in_off = usize::from(*has_prev);
            let tap_elems = c_out * c_in;
            for phase in 0..stride {
                sgemm_nt_w8a8(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    &a_q8_buf[in_off * c_in..(in_off + t_in) * c_in],
                    &a_sc_buf[in_off..in_off + t_in],
                    &taps_b[phase * tap_elems..(phase + 1) * tap_elems],
                    &taps_sc[phase * c_out..(phase + 1) * c_out],
                    Some(&self.bias),
                    &mut out[phase * c_out..],
                    ldc,
                    0.0,
                );
                let k_lag = stride + phase;
                if *has_prev {
                    sgemm_nt_w8a8(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        &a_q8_buf[..t_in * c_in],
                        &a_sc_buf[..t_in],
                        &taps_b[k_lag * tap_elems..(k_lag + 1) * tap_elems],
                        &taps_sc[k_lag * c_out..(k_lag + 1) * c_out],
                        None,
                        &mut out[phase * c_out..],
                        ldc,
                        1.0,
                    );
                } else if t_in > 1 {
                    let m = t_in - 1;
                    sgemm_nt_w8a8(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &a_q8_buf[..m * c_in],
                        &a_sc_buf[..m],
                        &taps_b[k_lag * tap_elems..(k_lag + 1) * tap_elems],
                        &taps_sc[k_lag * c_out..(k_lag + 1) * c_out],
                        None,
                        &mut out[(stride + phase) * c_out..],
                        ldc,
                        1.0,
                    );
                }
            }
            prev_frame.copy_from_slice(&input[(t_in - 1) * c_in..t_in * c_in]);
            *has_prev = true;
            return;
        }

        if let Some(taps_f16) = self.taps_mmap_f16.or(self.taps_f16.as_deref()) {
            let tap_elems = c_out * c_in;
            for phase in 0..stride {
                // lag = 0 (tap k = phase): out[t*stride + phase] = input[t] @ W[phase]^T + bias
                let w_tap0 = &taps_f16[phase * tap_elems..(phase + 1) * tap_elems];
                sgemm_nt_f32_f16(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    input,
                    c_in,
                    w_tap0,
                    c_in,
                    Some(&self.bias),
                    &mut out[phase * c_out..],
                    ldc,
                    0.0,
                );

                // lag = 1 (tap k = stride + phase)
                let k_lag = stride + phase;
                let w_tap1 = &taps_f16[k_lag * tap_elems..(k_lag + 1) * tap_elems];
                // Contribution from previous chunk's last frame into t = 0
                if *has_prev {
                    sgemm_nt_f32_f16(
                        pool,
                        1,
                        c_out,
                        c_in,
                        prev_frame,
                        c_in,
                        w_tap1,
                        c_in,
                        None,
                        &mut out[phase * c_out..],
                        ldc,
                        1.0,
                    );
                }
                // Contribution from input[0..t_in-1] into t = 1..t_in
                if t_in > 1 {
                    let m = t_in - 1;
                    sgemm_nt_f32_f16(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &input[..m * c_in],
                        c_in,
                        w_tap1,
                        c_in,
                        None,
                        &mut out[(stride + phase) * c_out..],
                        ldc,
                        1.0,
                    );
                }
            }
        } else if let Some(weight) = self.weight.as_ref() {
            if let Some(w_all_f16) = weight.as_f16_slice() {
                w_f16_buf.resize(c_out * c_in, 0);
                for phase in 0..stride {
                    extract_trans_conv1d_tap_f16(pool, w_all_f16, c_in, c_out, k_size, phase, w_f16_buf);
                    sgemm_nt_f32_f16(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        input,
                        c_in,
                        w_f16_buf,
                        c_in,
                        Some(&self.bias),
                        &mut out[phase * c_out..],
                        ldc,
                        0.0,
                    );

                    let k_lag = stride + phase;
                    extract_trans_conv1d_tap_f16(pool, w_all_f16, c_in, c_out, k_size, k_lag, w_f16_buf);
                    if *has_prev {
                        sgemm_nt_f32_f16(
                            pool,
                            1,
                            c_out,
                            c_in,
                            prev_frame,
                            c_in,
                            w_f16_buf,
                            c_in,
                            None,
                            &mut out[phase * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                    if t_in > 1 {
                        let m = t_in - 1;
                        sgemm_nt_f32_f16(
                            pool,
                            m,
                            c_out,
                            c_in,
                            &input[..m * c_in],
                            c_in,
                            w_f16_buf,
                            c_in,
                            None,
                            &mut out[(stride + phase) * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                }
            } else {
                w_f32_buf.resize(c_out * c_in, 0.0);
                for phase in 0..stride {
                    for oc in 0..c_out {
                        let row = &mut w_f32_buf[oc * c_in..(oc + 1) * c_in];
                        for ic in 0..c_in {
                            row[ic] = weight.get_f32((ic * c_out + oc) * k_size + phase);
                        }
                    }
                    sgemm_nt_f32_f32(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        input,
                        c_in,
                        w_f32_buf,
                        c_in,
                        Some(&self.bias),
                        &mut out[phase * c_out..],
                        ldc,
                        0.0,
                    );

                    let k_lag = stride + phase;
                    for oc in 0..c_out {
                        let row = &mut w_f32_buf[oc * c_in..(oc + 1) * c_in];
                        for ic in 0..c_in {
                            row[ic] = weight.get_f32((ic * c_out + oc) * k_size + k_lag);
                        }
                    }
                    if *has_prev {
                        sgemm_nt_f32_f32(
                            pool,
                            1,
                            c_out,
                            c_in,
                            prev_frame,
                            c_in,
                            w_f32_buf,
                            c_in,
                            None,
                            &mut out[phase * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                    if t_in > 1 {
                        let m = t_in - 1;
                        sgemm_nt_f32_f32(
                            pool,
                            m,
                            c_out,
                            c_in,
                            &input[..m * c_in],
                            c_in,
                            w_f32_buf,
                            c_in,
                            None,
                            &mut out[(stride + phase) * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                }
            }
        }

        prev_frame.copy_from_slice(&input[(t_in - 1) * c_in..t_in * c_in]);
        *has_prev = true;
    }
}

/// Cache-tiled parallel transpose of tap `k` from PyTorch ConvTranspose1d `[c_in, c_out, k_size]`
/// FP16 weights into `[c_out, c_in]` raw `u16`.
fn extract_trans_conv1d_tap_f16(
    pool: &ClusterThreadPool,
    w_all: &[u16],
    c_in: usize,
    c_out: usize,
    k_size: usize,
    k: usize,
    dst: &mut [u16],
) {
    const TILE: usize = 32;
    let src_addr = w_all.as_ptr() as usize;
    let dst_addr = dst.as_mut_ptr() as usize;
    let total_src = c_in * c_out * k_size;
    let grain = ((c_out / pool.num_threads().max(1)) / TILE * TILE).max(TILE);

    pool.parallel_for(c_out, grain, |oc_range_start, oc_range_end| {
        let src = unsafe { std::slice::from_raw_parts(src_addr as *const u16, total_src) };
        let mut tile_buf = [0u16; TILE * TILE];

        let mut oc0 = oc_range_start;
        while oc0 < oc_range_end {
            let oc_len = (oc_range_end - oc0).min(TILE);
            let mut ic0 = 0usize;
            while ic0 < c_in {
                let ic_len = (c_in - ic0).min(TILE);
                for di in 0..ic_len {
                    let row_base = ((ic0 + di) * c_out + oc0) * k_size + k;
                    for do_ in 0..oc_len {
                        tile_buf[do_ * TILE + di] = src[row_base + do_ * k_size];
                    }
                }
                for do_ in 0..oc_len {
                    let dst_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_addr as *mut u16).add((oc0 + do_) * c_in + ic0),
                            ic_len,
                        )
                    };
                    dst_row.copy_from_slice(&tile_buf[do_ * TILE..do_ * TILE + ic_len]);
                }
                ic0 += TILE;
            }
            oc0 += TILE;
        }
    });
}

/// Final `CausalConv1d(64 -> 1, k=7, d=1)` unpacked as `[7, 64]` for direct dot product.
struct FinalAudioConv1d {
    weight_kc: Vec<f32>, // [7, 64]
    bias: f32,
    c_in: usize,
    kernel: usize,
}

impl FinalAudioConv1d {
    fn load(container: &QttsContainer, prefix: &str) -> Result<Self, TtsError> {
        let w = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if w.ndim != 3 || w.shape[0] != 1 || bias.len() != 1 {
            return Err(TtsError::InvalidModel(format!(
                "invalid final conv at {prefix}: shape={:?} bias={}",
                w.shape,
                bias.len()
            )));
        }
        let c_in = w.shape[1];
        let kernel = w.shape[2];
        let mut weight_kc = vec![0.0f32; kernel * c_in];
        for ic in 0..c_in {
            for k in 0..kernel {
                weight_kc[k * c_in + ic] = w.get_f32(ic * kernel + k);
            }
        }
        Ok(Self {
            weight_kc,
            bias: bias[0],
            c_in,
            kernel,
        })
    }

    fn left_pad(&self) -> usize {
        self.kernel - 1
    }

    fn forward_stateful_tanh(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        hist: &mut [f32],
        out: &mut [f32],
    ) {
        let c = self.c_in;
        let k_size = self.kernel;
        let pad = self.left_pad();
        debug_assert_eq!(input.len(), t_len * c);
        debug_assert_eq!(out.len(), t_len);
        debug_assert_eq!(hist.len(), pad * c);
        if t_len == 0 {
            return;
        }

        let in_addr = input.as_ptr() as usize;
        let hist_addr = hist.as_ptr() as usize;
        let w_addr = self.weight_kc.as_ptr() as usize;
        let out_addr = out.as_mut_ptr() as usize;
        let bias = self.bias;

        let grain = 256usize;
        pool.parallel_for(t_len, grain, |t_start, t_end| {
            let inp = unsafe { std::slice::from_raw_parts(in_addr as *const f32, t_len * c) };
            let hst = unsafe { std::slice::from_raw_parts(hist_addr as *const f32, pad * c) };
            let w_kc = unsafe { std::slice::from_raw_parts(w_addr as *const f32, k_size * c) };
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_addr as *mut f32).add(t_start),
                    t_end - t_start,
                )
            };
            for t in t_start..t_end {
                let mut acc = bias;
                for k in 0..k_size {
                    let tap = k_size - 1 - k;
                    let src_row = if t >= tap {
                        &inp[(t - tap) * c..(t - tap + 1) * c]
                    } else {
                        let h_idx = pad - (tap - t);
                        &hst[h_idx * c..(h_idx + 1) * c]
                    };
                    let w_row = &w_kc[k * c..(k + 1) * c];
                    for ic in 0..c {
                        acc += src_row[ic] * w_row[ic];
                    }
                }
                dst[t - t_start] = acc.tanh();
            }
        });

        if pad > 0 {
            if t_len >= pad {
                hist.copy_from_slice(&input[(t_len - pad) * c..t_len * c]);
            } else {
                let keep = pad - t_len;
                hist.copy_within(t_len * c..pad * c, 0);
                hist[keep * c..pad * c].copy_from_slice(input);
            }
        }
    }
}

struct VaeResidualUnit<'a> {
    act1: Snake1dParams,
    dw_conv: DepthwiseConv1d,
    act2: Snake1dParams,
    pw_conv: PointwiseConv1d<'a>,
}

struct VaeDecoderBlock<'a> {
    sr_cond: Option<(Vec<f32>, Vec<f32>)>, // optional VoxCPM2 (scale[in_ch], bias[in_ch])
    act: Snake1dParams,
    transconv: CausalTransConv1d<'a>,
    res_units: Vec<VaeResidualUnit<'a>>,
}

/// Stateful causal ring-buffer state for exact, zero-overlap-waste streaming `AudioVAE` decoding.
pub struct AudioVaeStreamState {
    init_dw_hist: Vec<f32>,
    block_prev_frames: Vec<(Vec<f32>, bool)>,
    res_dw_hists: Vec<Vec<Vec<f32>>>,
    final_conv_hist: Vec<f32>,
    // Reusable activation scratch buffers
    buf_x: Vec<f32>,
    buf_y: Vec<f32>,
    buf_tmp1: Vec<f32>,
    buf_tmp2: Vec<f32>,
    w_f16_buf: Vec<u16>,
    w_f32_buf: Vec<f32>,
    a_q8_buf: Vec<i8>,
    a_sc_buf: Vec<f32>,
}

/// Zero-copy `VoxCPM 1.5` 44.1 kHz Causal `AudioVAE` Decoder (`[7, 7, 6, 3, 2]` = `1764×`).
pub struct AudioVaeDecoder<'a> {
    pub sample_rate: u32,
    pub latent_dim: usize,
    pub hop_length: usize,
    pub decoder_rates: Vec<usize>,
    init_dw: DepthwiseConv1d,
    init_pw: PointwiseConv1d<'a>,
    blocks: Vec<VaeDecoderBlock<'a>>,
    final_act: Snake1dParams,
    final_conv: FinalAudioConv1d,
}

impl<'a> AudioVaeDecoder<'a> {
    pub fn load(container: &'a QttsContainer, dims: &VoxCpm15Dims) -> Result<Self, TtsError> {
        let root = "audio_vae.decoder.model";
        let init_dw = DepthwiseConv1d::load(container, &format!("{root}.0"), 1)?;
        let init_pw = PointwiseConv1d::load(container, &format!("{root}.1"))?;

        if init_dw.channels != dims.feat_dim
            || init_pw.c_in != init_dw.channels
            || init_pw.c_out != dims.decoder_dim
        {
            return Err(TtsError::InvalidModel(
                "AudioVAE input channel mismatch".into(),
            ));
        }
        let mut channels = init_pw.c_out;
        let sr_bucket = dims
            .sr_bin_boundaries
            .iter()
            .filter(|&&b| dims.sample_rate > b)
            .count();
        let mut blocks = Vec::with_capacity(dims.decoder_rates.len());
        for (i, &stride) in dims.decoder_rates.iter().enumerate() {
            let block_idx = 2 + i;
            let bp = format!("{root}.{block_idx}.block");
            let sr_scale_name =
                format!("audio_vae.decoder.sr_cond_model.{block_idx}.scale_embed.weight");
            let sr_bias_name =
                format!("audio_vae.decoder.sr_cond_model.{block_idx}.bias_embed.weight");
            let sr_cond = if container.tensor_bytes(&sr_scale_name).is_some()
                && container.tensor_bytes(&sr_bias_name).is_some()
            {
                let sc_all = container.tensor_f32_vec(&sr_scale_name)?;
                let bi_all = container.tensor_f32_vec(&sr_bias_name)?;
                let buckets = sc_all.len() / channels.max(1);
                if buckets == 0
                    || sc_all.len() != buckets * channels
                    || bi_all.len() != buckets * channels
                {
                    return Err(TtsError::InvalidModel(format!(
                        "invalid AudioVAE sr_cond_model.{block_idx} shape"
                    )));
                }
                let idx = sr_bucket.min(buckets - 1);
                Some((
                    sc_all[idx * channels..(idx + 1) * channels].to_vec(),
                    bi_all[idx * channels..(idx + 1) * channels].to_vec(),
                ))
            } else {
                None
            };
            let act = Snake1dParams::load(container, &format!("{bp}.0.alpha"))?;
            let transconv = CausalTransConv1d::load(container, &format!("{bp}.1"), stride)?;
            let mut res_units = Vec::with_capacity(RESUNIT_DILATIONS.len());
            for (r_idx, &dil) in RESUNIT_DILATIONS.iter().enumerate() {
                let rp = format!("{bp}.{}.block", 2 + r_idx);
                res_units.push(VaeResidualUnit {
                    act1: Snake1dParams::load(container, &format!("{rp}.0.alpha"))?,
                    dw_conv: DepthwiseConv1d::load(container, &format!("{rp}.1"), dil)?,
                    act2: Snake1dParams::load(container, &format!("{rp}.2.alpha"))?,
                    pw_conv: PointwiseConv1d::load(container, &format!("{rp}.3"))?,
                });
            }
            let out = transconv.c_out;
            if act.alpha.len() != channels
                || transconv.c_in != channels
                || res_units.iter().any(|r| {
                    r.act1.alpha.len() != out
                        || r.act2.alpha.len() != out
                        || r.dw_conv.channels != out
                        || r.pw_conv.c_in != out
                        || r.pw_conv.c_out != out
                })
            {
                return Err(TtsError::InvalidModel(format!(
                    "inconsistent AudioVAE block {bp}"
                )));
            }
            channels = out;
            blocks.push(VaeDecoderBlock {
                sr_cond,
                act,
                transconv,
                res_units,
            });
        }

        let final_idx = 2 + dims.decoder_rates.len();
        let final_act = Snake1dParams::load(container, &format!("{root}.{final_idx}.alpha"))?;
        let final_conv = FinalAudioConv1d::load(container, &format!("{root}.{}", final_idx + 1))?;

        if final_act.alpha.len() != channels || final_conv.c_in != channels {
            return Err(TtsError::InvalidModel(
                "AudioVAE output channel mismatch".into(),
            ));
        }
        Ok(Self {
            sample_rate: dims.sample_rate,
            latent_dim: init_dw.channels,
            hop_length: dims.hop_length,
            decoder_rates: dims.decoder_rates.clone(),
            init_dw,
            init_pw,
            blocks,
            final_act,
            final_conv,
        })
    }

    pub fn new_stream_state(&self) -> AudioVaeStreamState {
        let init_dw_hist = vec![0.0f32; self.init_dw.left_pad() * self.init_dw.channels];
        let mut block_prev_frames = Vec::with_capacity(self.blocks.len());
        let mut res_dw_hists = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            block_prev_frames.push((vec![0.0f32; blk.transconv.c_in], false));
            let mut u_hists = Vec::with_capacity(blk.res_units.len());
            for ru in &blk.res_units {
                u_hists.push(vec![0.0f32; ru.dw_conv.left_pad() * ru.dw_conv.channels]);
            }
            res_dw_hists.push(u_hists);
        }
        let final_conv_hist = vec![0.0f32; self.final_conv.left_pad() * self.final_conv.c_in];
        AudioVaeStreamState {
            init_dw_hist,
            block_prev_frames,
            res_dw_hists,
            final_conv_hist,
            buf_x: Vec::new(),
            buf_y: Vec::new(),
            buf_tmp1: Vec::new(),
            buf_tmp2: Vec::new(),
            w_f16_buf: Vec::new(),
            w_f32_buf: Vec::new(),
            a_q8_buf: Vec::new(),
            a_sc_buf: Vec::new(),
        }
    }

    /// Decode `t_frames` time-major latents (`[t_frames, 64]`) into `t_frames * hop_length`
    /// `44.1 kHz` mono `f32` samples using stateful causal buffers (mathematically identical
    /// to full-sequence `decode_full` when called chunk-by-chunk!).
    pub fn decode_chunk_stateful(
        &self,
        pool: &ClusterThreadPool,
        state: &mut AudioVaeStreamState,
        latents_tm: &[f32],
        t_frames: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        // Release-mode runtime bounds & state layout validation (closes P0-3):
        // Never allow mismatched slices or foreign AudioVaeStreamState to enter unsafe kernels.
        let expected_latents = t_frames
            .checked_mul(self.latent_dim)
            .ok_or_else(|| TtsError::InvalidArgument("AudioVAE latent size overflow".into()))?;
        if latents_tm.len() != expected_latents {
            return Err(TtsError::InvalidArgument(format!(
                "AudioVAE latents length mismatch: got {}, expected {} ({}x{})",
                latents_tm.len(),
                expected_latents,
                t_frames,
                self.latent_dim
            )));
        }
        let expected_init_hist = self
            .init_dw
            .left_pad()
            .checked_mul(self.init_dw.channels)
            .ok_or_else(|| TtsError::InvalidModel("AudioVAE init_dw history overflow".into()))?;
        if state.init_dw_hist.len() != expected_init_hist
            || state.block_prev_frames.len() != self.blocks.len()
            || state.res_dw_hists.len() != self.blocks.len()
            || state.final_conv_hist.len()
                != self
                    .final_conv
                    .left_pad()
                    .saturating_mul(self.final_conv.c_in)
        {
            return Err(TtsError::InvalidArgument(
                "AudioVAE stream state layout does not match decoder".into(),
            ));
        }
        for (bi, blk) in self.blocks.iter().enumerate() {
            if state.block_prev_frames[bi].0.len() != blk.transconv.c_in
                || state.res_dw_hists[bi].len() != blk.res_units.len()
            {
                return Err(TtsError::InvalidArgument(format!(
                    "AudioVAE stream state block {bi} layout mismatch"
                )));
            }
            for (ui, ru) in blk.res_units.iter().enumerate() {
                let exp_ru = ru
                    .dw_conv
                    .left_pad()
                    .saturating_mul(ru.dw_conv.channels);
                if state.res_dw_hists[bi][ui].len() != exp_ru {
                    return Err(TtsError::InvalidArgument(format!(
                        "AudioVAE stream state block {bi} res_unit {ui} history mismatch"
                    )));
                }
            }
        }
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // Verify total upsampled frame count won't overflow intermediate buffers
        let mut check_t = t_frames;
        for blk in &self.blocks {
            check_t = check_t
                .checked_mul(blk.transconv.stride)
                .ok_or_else(|| TtsError::InvalidArgument("AudioVAE upsampled length overflow".into()))?;
            if check_t
                .checked_mul(blk.transconv.c_out)
                .is_none_or(|elems| elems > isize::MAX as usize / std::mem::size_of::<f32>())
            {
                return Err(TtsError::InvalidArgument(
                    "AudioVAE activation buffer size overflow".into(),
                ));
            }
        }

        // model.0: depthwise CausalConv1d(64 -> 64, k=7)
        let init_tmp_len = t_frames
            .checked_mul(self.init_dw.channels)
            .ok_or_else(|| TtsError::InvalidArgument("AudioVAE init_dw buffer overflow".into()))?;
        state.buf_tmp1.resize(init_tmp_len, 0.0);
        self.init_dw.forward_stateful(
            pool,
            latents_tm,
            t_frames,
            &mut state.init_dw_hist,
            &mut state.buf_tmp1,
        );

        // model.1: pointwise CausalConv1d(64 -> decoder_dim, k=1)
        let mut cur_t = t_frames;
        let mut cur_c = self.init_pw.c_out;
        state.buf_x.resize(cur_t * cur_c, 0.0);
        self.init_pw.forward(
            pool,
            &state.buf_tmp1,
            cur_t,
            &mut state.w_f32_buf,
            &mut state.a_q8_buf,
            &mut state.a_sc_buf,
            &mut state.buf_x,
            false,
        );

        // model.2..: 5 (v1.5) or 6 (v2) CausalDecoderBlocks
        for (bi, blk) in self.blocks.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            // Optional VoxCPM2 SampleRateConditionLayer: x = x * scale + bias
            if let Some((sr_scale, sr_bias)) = blk.sr_cond.as_ref() {
                for t in 0..cur_t {
                    let row = &mut state.buf_x[t * cur_c..(t + 1) * cur_c];
                    for c in 0..cur_c {
                        row[c] = row[c] * sr_scale[c] + sr_bias[c];
                    }
                }
            }
            // block.0: Snake1d(in_ch) in-place on buf_x
            blk.act.apply_inplace(pool, &mut state.buf_x, cur_t);

            // block.1: polyphase CausalTransposeConv1d(in_ch -> out_ch, stride=s)
            let next_t = cur_t * blk.transconv.stride;
            let next_c = blk.transconv.c_out;
            state.buf_y.resize(next_t * next_c, 0.0);
            let (prev_frame, has_prev) = &mut state.block_prev_frames[bi];
            blk.transconv.forward_stateful(
                pool,
                &state.buf_x,
                cur_t,
                prev_frame,
                has_prev,
                &mut state.w_f16_buf,
                &mut state.w_f32_buf,
                &mut state.a_q8_buf,
                &mut state.a_sc_buf,
                &mut state.buf_y,
            );
            std::mem::swap(&mut state.buf_x, &mut state.buf_y);
            cur_t = next_t;
            cur_c = next_c;

            // block.2..4: 3 CausalResidualUnits (d = 1, 3, 9)
            state.buf_tmp1.resize(cur_t * cur_c, 0.0);
            state.buf_tmp2.resize(cur_t * cur_c, 0.0);
            for (ri, ru) in blk.res_units.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                // Snake1d out-of-place: buf_x -> buf_tmp1 (preserving residual in buf_x)
                ru.act1
                    .apply_into(pool, &state.buf_x, &mut state.buf_tmp1, cur_t);
                // Depthwise CausalConv1d: buf_tmp1 -> buf_tmp2
                ru.dw_conv.forward_stateful(
                    pool,
                    &state.buf_tmp1,
                    cur_t,
                    &mut state.res_dw_hists[bi][ri],
                    &mut state.buf_tmp2,
                );
                // Snake1d in-place on buf_tmp2
                ru.act2.apply_inplace(pool, &mut state.buf_tmp2, cur_t);
                // Pointwise 1×1 Conv1d fused with residual add directly into buf_x!
                ru.pw_conv.forward(
                    pool,
                    &state.buf_tmp2,
                    cur_t,
                    &mut state.w_f32_buf,
                    &mut state.a_q8_buf,
                    &mut state.a_sc_buf,
                    &mut state.buf_x,
                    true,
                );
            }
        }

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // model.7: Snake1d(64)
        self.final_act.apply_inplace(pool, &mut state.buf_x, cur_t);

        // model.8 + model.9: CausalConv1d(64 -> 1, k=7) + tanh
        let mut audio = vec![0.0f32; cur_t];
        self.final_conv.forward_stateful_tanh(
            pool,
            &state.buf_x,
            cur_t,
            &mut state.final_conv_hist,
            &mut audio,
        );
        Ok(audio)
    }

    /// Decode an entire sequence of time-major latents (`[t_frames, 64]`) at once.
    pub fn decode_full(
        &self,
        pool: &ClusterThreadPool,
        latents_tm: &[f32],
        t_frames: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let mut state = self.new_stream_state();
        self.decode_chunk_stateful(pool, &mut state, latents_tm, t_frames, cancel)
    }
}

// ============================================================================
// 7. Stateful Windowed-Sinc 44.1 kHz -> 24 kHz Resampler (for frozen C-ABI)
// ============================================================================

/// High-quality, click-free stateful streaming resampler from `44,100 Hz` -> `24,000 Hz`
/// (ratio `147 / 80 = 1.8375`) using a 17-tap Hann-windowed low-pass sinc kernel.
pub struct StreamingResampler {
    in_rate: f64,
    out_rate: f64,
    step: f64,
    cutoff: f64,
    half_taps: usize,
    pos: f64,
    history: Vec<f32>,
}

impl StreamingResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let in_f = in_rate as f64;
        let out_f = out_rate as f64;
        let step = in_f / out_f;
        // Cutoff slightly below Nyquist of output rate to suppress aliasing
        let cutoff = if out_f < in_f {
            0.46 * (out_f / in_f)
        } else {
            0.46
        };
        Self {
            in_rate: in_f,
            out_rate: out_f,
            step,
            cutoff,
            half_taps: 8,
            pos: 0.0,
            history: Vec::new(),
        }
    }

    /// Push a chunk of input samples and emit resampled output samples.
    pub fn push(&mut self, input: &[f32], is_final: bool) -> Vec<f32> {
        if (self.in_rate - self.out_rate).abs() < 1e-6 {
            return input.to_vec();
        }
        self.history.extend_from_slice(input);
        let len = self.history.len();
        if len == 0 {
            return Vec::new();
        }

        let safe_end = if is_final {
            len as f64
        } else {
            len.saturating_sub(self.half_taps + 2) as f64
        };
        if safe_end <= self.pos {
            return Vec::new();
        }

        let est = ((safe_end - self.pos) / self.step).ceil() as usize + 1;
        let mut out = Vec::with_capacity(est);
        let ht = self.half_taps as isize;
        let win_radius = (self.half_taps as f64) + 1.0;

        while self.pos < safe_end {
            let center = self.pos.floor() as isize;
            let mut acc = 0.0f64;
            let mut w_sum = 0.0f64;
            for k in -ht..=ht {
                let idx = center + k;
                let sample = if idx < 0 {
                    0.0
                } else if (idx as usize) < len {
                    self.history[idx as usize] as f64
                } else {
                    0.0
                };
                let dx = (idx as f64) - self.pos;
                if dx.abs() < win_radius {
                    let sinc = if dx.abs() < 1e-9 {
                        2.0 * self.cutoff
                    } else {
                        let a = 2.0 * std::f64::consts::PI * self.cutoff * dx;
                        a.sin() / (std::f64::consts::PI * dx)
                    };
                    let w_hann = 0.5
                        * (1.0 + (std::f64::consts::PI * dx / win_radius).cos());
                    let w = sinc * w_hann;
                    acc += sample * w;
                    w_sum += w;
                }
            }
            let val = if w_sum.abs() > 1e-9 {
                (acc / w_sum) as f32
            } else {
                0.0
            };
            out.push(val.clamp(-1.0, 1.0));
            self.pos += self.step;
        }

        // Trim consumed prefix while keeping `half_taps + 1` left context
        let drop_n = (self.pos.floor() as usize).saturating_sub(self.half_taps + 1);
        if drop_n > 0 && drop_n <= self.history.len() {
            self.history.drain(0..drop_n);
            self.pos -= drop_n as f64;
        }
        if is_final {
            self.history.clear();
            self.pos = 0.0;
        }
        out
    }
}

// ============================================================================
// 8. End-to-End `VoxCpm15Engine` & `VoxCpm15Pipeline` (`VoicePipeline`)
// ============================================================================

/// Acoustic voice-locking prompt (`prompt_text` + exact aligned latent patches `[P_ref][patch_size * feat_dim]`).
/// Conditioned via `feat_encoder` (`LocEnc`) — requires ZERO AudioVAE encoder weights and locks
/// VoxCPM 1.5's speaker timbre 100% consistently across every sentence and session!
#[derive(Debug, Clone)]
pub struct VoxCpmVoicePrompt {
    pub prompt_text: String,
    pub prompt_patches: Vec<Vec<f32>>,
    /// Optional cached `feat_encoder` embeddings `[P_ref * hidden_size]` so subsequent sentences
    /// skip redundant `LocEnc` forward passes completely!
    pub cached_feat_embeds: Option<Vec<f32>>,
}

/// Persistent process-wide VoxCPM state shared across `VoxCpm15Pipeline::synthesize_stream` calls
/// so 73K-vocab Llama BPE tokenizer parsing (~95 ms) happens ONCE and speaker voice locking
/// persists across every sentence and utterance!
pub struct VoxCpmSharedCache {
    pub tokenizer: Arc<VoxCpmTokenizer>,
    prompts: Mutex<HashMap<String, VoxCpmVoicePrompt>>,
}

impl VoxCpmSharedCache {
    fn publish_prompt(&self, voice_id: &str, candidate: VoxCpmVoicePrompt) -> VoxCpmVoicePrompt {
        let mut prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        prompts
            .entry(voice_id.to_owned())
            .or_insert(candidate)
            .clone()
    }

    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        Ok(Self {
            tokenizer: Arc::new(VoxCpmTokenizer::from_qtts(container)?),
            prompts: Mutex::new(HashMap::new()),
        })
    }
}

#[derive(Debug, Clone)]
pub struct VoxCpmGenerateConfig {
    pub text: String,
    pub min_len: usize,
    pub max_len: usize,
    pub inference_timesteps: usize,
    pub cfg_value: f32,
    pub temperature: f32,
    pub use_cfg_zero_star: bool,
    pub retry_badcase: bool,
    pub retry_badcase_max_times: usize,
    pub retry_badcase_ratio_threshold: f32,
    pub seed: u64,
    /// Performance hint forwarded to heterogeneous LocDiT accelerators (e.g. QNN HTP).
    pub perf_hint: PerfHint,
    /// Optional acoustic prompt for zero-shot voice locking across sentences/utterances.
    pub prompt: Option<VoxCpmVoicePrompt>,
}

impl Default for VoxCpmGenerateConfig {
    fn default() -> Self {
        Self {
            text: String::new(),
            min_len: 2,
            max_len: 2000,
            inference_timesteps: 6,
            cfg_value: 2.0,
            temperature: 1.0,
            use_cfg_zero_star: true,
            retry_badcase: true,
            retry_badcase_max_times: 2,
            retry_badcase_ratio_threshold: 8.5,
            seed: 42,
            perf_hint: PerfHint::Sustained,
            prompt: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmStageBreakdown {
    pub prefill_ms: f64,
    pub ar_dit_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmSynthStats {
    pub text_tokens: usize,
    pub patches_generated: usize,
    pub stopped_by_head: bool,
    pub prefill_ms: f64,
    pub ar_dit_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
    pub vae_ms: f64,
    pub ttfa_ms: f64,
    pub wall_ms: f64,
    pub audio_sec: f64,
    pub rtf: f64,
    pub ar_threads: usize,
    pub vocoder_threads: usize,
    pub loc_enc_backend: String,
    pub cpu_loc_enc_loaded: bool,
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmBatchStats {
    pub sentences: usize,
    pub batch_size: usize,
    pub total_patches: usize,
    pub audio_sec: f64,
    pub prefill_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
    pub vae_ms: f64,
    pub ttfa_ms: f64,
    pub wall_ms: f64,
    pub rtf: f64,
    pub peak_rss_mb: f64,
    pub execution_profile: String,
    pub loc_dit_backend: String,
    pub loc_enc_backend: String,
    pub cpu_loc_dit_loaded: bool,
    pub cpu_loc_enc_loaded: bool,
    pub loc_dit_b4_active: bool,
    pub loc_enc_b4_active: bool,
    pub per_sentence_patches: Vec<usize>,
}

fn read_peak_rss_mb_proc() -> f64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
    }
    0.0
}

/// Zero-copy `VoxCPM 1.5` / `VoxCPM2` inference engine borrowing weights from `QttsContainer` & `RepackCache`.
pub struct VoxCpm15Engine<'a> {
    thermal_status: Option<Arc<AtomicU8>>,
    execution_profile: ExecutionProfile,
    pub dims: VoxCpm15Dims,
    pub tokenizer: Arc<VoxCpmTokenizer>,
    backend: KleidiCpuBackend,
    rope: LongRopeTable,
    embed_tokens: F16Embedding<'a>,
    base_lm: MiniCpmBackbone<'a>,
    residual_lm: MiniCpmBackbone<'a>,
    /// CPU `LocEnc` weights (`feat_encoder.*` + `enc_to_lm_proj`): `None` when `external_loc_enc_b1`
    /// is active (single-owner residency, saving ~115 MB RSS!).
    feat_encoder: Option<VoxCpmLocEnc<'a>>,
    /// CPU `LocDiT` weights: `None` when `external_loc_dit` is active (single-owner residency!).
    feat_decoder: Option<VoxCpmLocDiT<'a>>,
    /// Optional external B=1 `PatchDiffusionSolver` (e.g. QNN HTP plugin).
    external_loc_dit: Option<Arc<dyn PatchDiffusionSolver>>,
    /// Optional external B=4 `PatchDiffusionSolver` (e.g. QNN HTP plugin).
    external_loc_dit_b4: Option<Arc<dyn PatchDiffusionSolver>>,
    /// Optional external B=1 `PatchEncoder` (e.g. QNN HTP `LocEnc` plugin).
    external_loc_enc_b1: Option<Arc<dyn PatchEncoder>>,
    /// Optional external B=4 `PatchEncoder` (e.g. QNN HTP `LocEnc` plugin).
    external_loc_enc_b4: Option<Arc<dyn PatchEncoder>>,
    fsq_layer: FsqLayer<'a>,
    lm_to_dit_proj: BiasedLinear<'a>,
    res_to_dit_proj: BiasedLinear<'a>,
    fusion_concat_proj: Option<BiasedLinear<'a>>,
    stop_predictor: StopPredictor<'a>,
    pub audio_vae: AudioVaeDecoder<'a>,
}

impl<'a> VoxCpm15Engine<'a> {
    pub fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
    ) -> Result<Self, TtsError> {
        let shared = VoxCpmSharedCache::from_qtts(container)?;
        Self::load_with_bundle(container, repack, isa, &shared, &VoxCpmHtpBundle::cpu_only())
    }

    pub fn load_with_shared(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
    ) -> Result<Self, TtsError> {
        Self::load_with_bundle(container, repack, isa, shared, &VoxCpmHtpBundle::cpu_only())
    }

    /// Load `VoxCpm15Engine` with an optional external `PatchDiffusionSolver`.
    /// When `external_loc_dit` is `Some`, CPU `feat_decoder` (`VoxCpmLocDiT::load`) is
    /// skipped completely so `feat_decoder.*` pages are never faulted or allocated on CPU.
    pub fn load_with_solver(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
        external_loc_dit: Option<Arc<dyn PatchDiffusionSolver>>,
    ) -> Result<Self, TtsError> {
        let bundle = VoxCpmHtpBundle {
            profile: ExecutionProfile::CpuOnly,
            loc_dit_b1: external_loc_dit,
            loc_dit_b4: None,
            loc_enc_b1: None,
            loc_enc_b4: None,
        };
        Self::load_with_bundle(container, repack, isa, shared, &bundle)
    }

    /// Load `VoxCpm15Engine` with a resolved `VoxCpmHtpBundle` (`LocDiT` B=1/B=4 + optional `LocEnc` B=1/B=4).
    ///
    /// Enforces single-owner weight residency:
    /// - When `bundle.loc_dit_b1.is_some()`, skips loading CPU `feat_decoder.*`.
    /// - When `bundle.loc_enc_b1.is_some()`, skips loading CPU `feat_encoder.*` & `enc_to_lm_proj`.
    pub fn load_with_bundle(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
        bundle: &VoxCpmHtpBundle,
    ) -> Result<Self, TtsError> {
        let dims = VoxCpm15Dims::from_qtts(container)?;
        let tokenizer = Arc::clone(&shared.tokenizer);
        let backend = KleidiCpuBackend::new(isa);

        let rope_len = dims.max_length.min(4096).max(512);
        let rope = LongRopeTable::new(
            dims.head_dim,
            rope_len,
            dims.rope_theta,
            dims.max_position_embeddings,
            dims.original_max_position_embeddings,
            &dims.short_factor,
        );

        let embed_tokens = F16Embedding::load(container, "base_lm.embed_tokens.weight")?;
        let base_lm = MiniCpmBackbone::load(
            container,
            repack,
            "base_lm",
            dims.base_lm_layers,
            dims.hidden_size,
            dims.intermediate_size,
            dims.num_heads,
            dims.num_kv_heads,
            dims.head_dim,
            true,
            &dims,
        )?;
        let residual_lm = MiniCpmBackbone::load(
            container,
            repack,
            "residual_lm",
            dims.residual_lm_layers,
            dims.hidden_size,
            dims.intermediate_size,
            dims.num_heads,
            dims.num_kv_heads,
            dims.head_dim,
            !dims.residual_lm_no_rope,
            &dims,
        )?;
        // Single-owner weight residency: skip CPU LocEnc whenever external LocEnc B=1 is active!
        let feat_encoder = if bundle.loc_enc_b1.is_some() {
            None
        } else {
            Some(VoxCpmLocEnc::load(container, repack, &dims)?)
        };
        // Single-owner weight residency: skip CPU LocDiT binding whenever external solver is active!
        let feat_decoder = if bundle.loc_dit_b1.is_some() {
            None
        } else {
            Some(VoxCpmLocDiT::load(container, repack, &dims, &backend)?)
        };
        let fsq_layer = FsqLayer::load(container, repack, dims.fsq_scale)?;
        let lm_to_dit_proj = BiasedLinear::load(container, repack, "lm_to_dit_proj")?;
        let res_to_dit_proj = BiasedLinear::load(container, repack, "res_to_dit_proj")?;
        let fusion_concat_proj = if dims.is_v2 {
            Some(BiasedLinear::load(container, repack, "fusion_concat_proj")?)
        } else {
            None
        };
        let stop_predictor = StopPredictor::load(container, repack)?;
        let h = dims.hidden_size;
        let enc_h = dims.enc_hidden_size;
        let dit_h = dims.dit_hidden_size;
        if let Some(enc) = feat_encoder.as_ref() {
            if !enc.in_proj.weight.matches(enc_h, dims.feat_dim)
                || !enc.enc_to_lm_proj.weight.matches(h, enc_h)
            {
                return Err(TtsError::InvalidModel(
                    "inconsistent VoxCPM feat_encoder projection".into(),
                ));
            }
        }
        if !fsq_layer.in_proj.weight.matches(dims.fsq_latent_dim, h)
            || !fsq_layer.out_proj.weight.matches(h, dims.fsq_latent_dim)
            || !lm_to_dit_proj.weight.matches(dit_h, h)
            || !res_to_dit_proj.weight.matches(dit_h, h)
            || fusion_concat_proj
                .as_ref()
                .is_some_and(|p| !p.weight.matches(h, 2 * h))
            || !stop_predictor.stop_proj.weight.matches(h, h)
            || !stop_predictor.stop_head.matches(2, h)
        {
            return Err(TtsError::InvalidModel(
                "inconsistent VoxCPM feature, FSQ or stop projection".into(),
            ));
        }
        let audio_vae = AudioVaeDecoder::load(container, &dims)?;

        Ok(Self {
            thermal_status: None,
            execution_profile: bundle.profile,
            dims,
            tokenizer,
            backend,
            rope,
            embed_tokens,
            base_lm,
            residual_lm,
            feat_encoder,
            feat_decoder,
            external_loc_dit: bundle.loc_dit_b1.clone(),
            external_loc_dit_b4: bundle.loc_dit_b4.clone(),
            external_loc_enc_b1: bundle.loc_enc_b1.clone(),
            external_loc_enc_b4: bundle.loc_enc_b4.clone(),
            fsq_layer,
            lm_to_dit_proj,
            res_to_dit_proj,
            fusion_concat_proj,
            stop_predictor,
            audio_vae,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    pub fn execution_profile(&self) -> ExecutionProfile {
        self.execution_profile
    }

    /// Name of the active `LocDiT` diffusion backend (`"cpu"` or plugin backend name e.g. `"qnn-htp-v69"`).
    pub fn loc_dit_backend_name(&self) -> &str {
        self.external_loc_dit
            .as_ref()
            .map(|s| s.backend_name())
            .unwrap_or("cpu")
    }

    /// Name of the active `LocEnc` backend (`"cpu"` or plugin backend name e.g. `"qnn-htp-v69"`).
    pub fn loc_enc_backend_name(&self) -> &str {
        self.external_loc_enc_b1
            .as_ref()
            .map(|e| e.backend_name())
            .unwrap_or("cpu")
    }

    /// Returns true if CPU `feat_decoder` weights are bound (`false` under single-owner NPU offload).
    pub fn has_cpu_loc_dit(&self) -> bool {
        self.feat_decoder.is_some()
    }

    /// Returns true if CPU `feat_encoder` weights are bound (`false` under single-owner NPU offload).
    pub fn has_cpu_loc_enc(&self) -> bool {
        self.feat_encoder.is_some()
    }

    pub fn has_loc_dit_b4(&self) -> bool {
        self.external_loc_dit_b4.is_some()
    }

    pub fn has_loc_enc_b4(&self) -> bool {
        self.external_loc_enc_b4.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_single_patch(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        patch: &[f32],
        perf_hint: PerfHint,
        enc_seq: &mut [f32],
        scratch: &mut MiniCpmScratch,
        out_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if let Some(ext_enc) = self.external_loc_enc_b1.as_ref() {
            let enc_in = PatchEncodeInput {
                batch_size: 1,
                patch_size: self.dims.patch_size,
                feat_dim: self.dims.feat_dim,
                patch_feat: patch,
                perf_hint,
            };
            encode_patches_checked(ext_enc.as_ref(), &enc_in, out_embed, cancel)
        } else if let Some(cpu_enc) = self.feat_encoder.as_ref() {
            cpu_enc.encode_patch(
                &self.backend,
                pool,
                arena,
                &self.rope,
                patch,
                enc_seq,
                scratch,
                out_embed,
                cancel,
            )
        } else {
            Err(TtsError::Internal(
                "VoxCPM engine has neither CPU nor external LocEnc encoder".into(),
            ))
        }
    }

    /// Solve a single deterministic `PatchSolveInput` through the active LocDiT backend
    /// (CPU `VoxCpmLocDiT` or external `PatchDiffusionSolver`), for isolated stage benchmarking.
    pub fn solve_loc_dit_patch(
        &self,
        pool: &ClusterThreadPool,
        input: &PatchSolveInput<'_>,
        out_patch: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if let Some(solver) = self.external_loc_dit.as_ref() {
            return solve_patches_checked(solver.as_ref(), input, out_patch, pool, cancel);
        }
        let Some(cpu_dit) = self.feat_decoder.as_ref() else {
            return Err(TtsError::Internal(
                "VoxCPM engine has neither CPU nor external LocDiT solver".into(),
            ));
        };
        if input.batch_size != 1 {
            return Err(TtsError::InvalidArgument(format!(
                "CPU LocDiT solver currently supports batch_size=1, got {}",
                input.batch_size
            )));
        }
        let mu = input.mu.as_host_f32()?;
        let arena = StaticArena::new(4 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut dit_bufs = LocDiTBuffers::new(
            self.dims.dit_hidden_size,
            self.dims.patch_size,
            self.dims.feat_dim,
            self.dims.is_v2,
        );
        cpu_dit.sample_patch_with_noise(
            &self.backend,
            pool,
            &arena,
            &self.rope,
            mu,
            input.prefix_cond,
            input.init_noise,
            input.steps,
            input.cfg_scale,
            input.use_cfg_zero_star,
            &mut dit_bufs,
            &mut scratch,
            out_patch,
            cancel,
        )?;
        if !out_patch.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal(
                "CPU LocDiT produced non-finite output".into(),
            ));
        }
        Ok(())
    }

    /// Pre-encode acoustic prompt patches via `feat_encoder` (`LocEnc` -> `enc_to_lm_proj`) ONCE
    /// so every subsequent voice-locked sentence skips `LocEnc` prefill work completely!
    pub fn preencode_prompt_patches(
        &self,
        pool: &ClusterThreadPool,
        patches: &[Vec<f32>],
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let h = self.dims.hidden_size;
        let enc_h = self.dims.enc_hidden_size;
        let p = self.dims.patch_size;
        let pd = p * self.dims.feat_dim;
        let arena = StaticArena::new(4 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut enc_seq = vec![0.0f32; (1 + p) * enc_h];
        let mut out = vec![0.0f32; patches.len() * h];
        for (a, patch) in patches.iter().enumerate() {
            if patch.len() != pd {
                return Err(TtsError::InvalidArgument(format!(
                    "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                    patch.len()
                )));
            }
            self.encode_single_patch(
                pool,
                &arena,
                patch,
                PerfHint::Sustained,
                &mut enc_seq,
                &mut scratch,
                &mut out[a * h..(a + 1) * h],
                cancel,
            )?;
        }
        Ok(out)
    }

    /// Generate acoustic latent patches (`[num_patches * patch_size, feat_dim]`), invoking
    /// `on_patch(patch_idx, &[patch_size * feat_dim])` after every AR+LocDiT step for true
    /// patch-by-patch streaming!
    pub fn generate_latents_streaming<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, f64, f64), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        let (latents, stopped, tok_n, brk) =
            self.generate_latents_streaming_detailed(pool, cfg, cancel, on_patch)?;
        Ok((latents, stopped, tok_n, brk.prefill_ms, brk.ar_dit_ms))
    }

    /// Same as `generate_latents_streaming`, returning exact per-stage timing breakdown
    /// (`prefill_ms`, `lm_ms`, `locdit_ms`, `locenc_ms`, `ar_dit_ms`).
    pub fn generate_latents_streaming_detailed<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        mut on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, VoxCpmStageBreakdown), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        let h = self.dims.hidden_size;
        let p = self.dims.patch_size;
        let d = self.dims.feat_dim;
        let pd = p * d;
        let kv_dim = self.dims.num_kv_heads * self.dims.head_dim;

        let active_prompt = cfg
            .prompt
            .as_ref()
            .filter(|pr| !pr.prompt_patches.is_empty() && !pr.prompt_text.trim().is_empty());

        let (prompt_tokens, target_text_len) = if let Some(pr) = active_prompt {
            let mut combined = String::with_capacity(pr.prompt_text.len() + cfg.text.len());
            combined.push_str(&pr.prompt_text);
            combined.push_str(&cfg.text);
            let (full_tokens, _) = self.tokenizer.encode_tts_prompt(&combined);
            let (_, tgt_len) = self.tokenizer.encode_tts_prompt(&cfg.text);
            (full_tokens, tgt_len)
        } else {
            self.tokenizer.encode_tts_prompt(&cfg.text)
        };
        let text_prefill_len = prompt_tokens.len();
        let audio_prompt_len = active_prompt.map_or(0, |pr| pr.prompt_patches.len());
        let prefill_len = text_prefill_len + audio_prompt_len;
        if text_prefill_len == 0 {
            return Ok((Vec::new(), true, 0, VoxCpmStageBreakdown::default()));
        }

        let effective_max_len = {
            let cap = ((target_text_len.max(1) as f32) * cfg.retry_badcase_ratio_threshold + 10.0)
                as usize;
            cap.min(cfg.max_len).max(cfg.min_len + 1)
        };
        let total_max_seq = (prefill_len + effective_max_len + 2).min(self.rope.max_seq);

        // Arena sized for up to PREFILL_CHUNK=32 (H=2048) or LocDiT m=22 KleidiAI LHS packing
        let enc_h = self.dims.enc_hidden_size;
        let dit_h = self.dims.dit_hidden_size;
        let arena = StaticArena::new(8 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut dit_bufs = if self.feat_decoder.is_some() {
            Some(LocDiTBuffers::new(dit_h, p, d, self.dims.is_v2))
        } else {
            None
        };
        let mut base_kv = BackboneKvCache::new(self.dims.base_lm_layers, kv_dim, total_max_seq);
        let mut res_kv = BackboneKvCache::new(self.dims.residual_lm_layers, kv_dim, total_max_seq);

        let mut enc_seq = vec![0.0f32; (1 + p) * enc_h];
        let mut fsq_latent = vec![0.0f32; self.dims.fsq_latent_dim];

        // Prefill: [prompt_text + target_text + <|audio_start|>, feat_encoder(prompt_patches)]
        // Matches official `OpenBMB/VoxCPM` `_inference` (lines 790-832) verbatim!
        let t_prefill = Instant::now();
        let scale_emb = if self.dims.use_mup {
            self.dims.scale_emb
        } else {
            1.0f32
        };
        let mut hidden = vec![0.0f32; prefill_len * h];
        for (idx, &tok) in prompt_tokens.iter().enumerate() {
            self.embed_tokens
                .lookup_scaled(tok as usize, scale_emb, &mut hidden[idx * h..(idx + 1) * h]);
        }

        let mut prompt_feat_embeds = vec![0.0f32; audio_prompt_len * h];
        if let Some(pr) = active_prompt {
            if let Some(cached) = pr.cached_feat_embeds.as_ref().filter(|c| c.len() == audio_prompt_len * h) {
                prompt_feat_embeds.copy_from_slice(cached);
                hidden[text_prefill_len * h..prefill_len * h].copy_from_slice(cached);
            } else {
                for (a, patch) in pr.prompt_patches.iter().enumerate() {
                    if patch.len() != pd {
                        return Err(TtsError::InvalidArgument(format!(
                            "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                            patch.len()
                        )));
                    }
                    let feat_dst = &mut prompt_feat_embeds[a * h..(a + 1) * h];
                    self.encode_single_patch(
                        pool,
                        &arena,
                        patch,
                        cfg.perf_hint,
                        &mut enc_seq,
                        &mut scratch,
                        feat_dst,
                        cancel,
                    )?;
                    let pos_idx = text_prefill_len + a;
                    hidden[pos_idx * h..(pos_idx + 1) * h].copy_from_slice(feat_dst);
                }
            }
        }

        self.base_lm.forward_prefill_causal(
            &self.backend,
            pool,
            &arena,
            &self.rope,
            &mut hidden,
            prefill_len,
            &mut base_kv,
            &mut scratch,
            cancel,
        )?;

        // Apply FSQ ONLY on audio prompt positions (`text_prefill_len..prefill_len`), matching:
        // `enc_outputs = fsq_layer(enc_outputs) * feat_mask + enc_outputs * text_mask`
        if audio_prompt_len > 0 {
            let mut fsq_out = vec![0.0f32; h];
            for a in 0..audio_prompt_len {
                let pos_idx = text_prefill_len + a;
                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                self.fsq_layer.forward_one(
                    &self.backend,
                    pool,
                    &arena,
                    row,
                    &mut fsq_latent,
                    &mut fsq_out,
                );
                row.copy_from_slice(&fsq_out);
            }
        }
        let mut lm_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();

        // Residual LM prefill:
        // - VoxCPM2: `fusion_concat_proj(cat(enc_outputs, feat_mask * feat_embed))`
        // - VoxCPM 1.5: `enc_outputs + feat_mask * feat_embed`
        if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
            let mut cat_buf = vec![0.0f32; prefill_len * 2 * h];
            for pos_idx in 0..prefill_len {
                let dst = &mut cat_buf[pos_idx * 2 * h..(pos_idx + 1) * 2 * h];
                dst[..h].copy_from_slice(&hidden[pos_idx * h..(pos_idx + 1) * h]);
                if pos_idx >= text_prefill_len {
                    let a = pos_idx - text_prefill_len;
                    dst[h..2 * h].copy_from_slice(&prompt_feat_embeds[a * h..(a + 1) * h]);
                }
            }
            fusion_proj.forward(&self.backend, pool, &arena, prefill_len, &cat_buf, &mut hidden);
        } else if audio_prompt_len > 0 {
            for a in 0..audio_prompt_len {
                let pos_idx = text_prefill_len + a;
                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                let feat = &prompt_feat_embeds[a * h..(a + 1) * h];
                for j in 0..h {
                    row[j] += feat[j];
                }
            }
        }
        self.residual_lm.forward_prefill_causal(
            &self.backend,
            pool,
            &arena,
            &self.rope,
            &mut hidden,
            prefill_len,
            &mut res_kv,
            &mut scratch,
            cancel,
        )?;
        let mut res_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // Decode loop: `prefix_cond` starts from the last prompt audio patch (or zeros if unprompted)
        let locdit_label = if self.external_loc_dit.is_some() {
            "plugin"
        } else {
            "cpu"
        };
        let mut locdit = StageTimer::new(Stage::LocDit, locdit_label);
        let t_ar = Instant::now();
        let mut rng = RngState::new(cfg.seed);
        let mut prefix_cond = vec![0.0f32; pd];
        if let Some(pr) = active_prompt {
            if let Some(last_p) = pr.prompt_patches.last() {
                prefix_cond.copy_from_slice(last_p);
            }
        }
        let mut init_noise = vec![0.0f32; pd];
        let mut pred_patch = vec![0.0f32; pd];
        let mut dit_h1 = vec![0.0f32; dit_h];
        let mut dit_h2 = vec![0.0f32; dit_h];
        let mut dit_mu = vec![0.0f32; if self.dims.is_v2 { 2 * dit_h } else { dit_h }];
        let mut curr_embed = vec![0.0f32; h];
        let mut stop_tmp = vec![0.0f32; h];
        let mut next_lm_raw = vec![0.0f32; h];
        let mut res_cat = vec![0.0f32; 2 * h];
        let mut res_in = vec![0.0f32; h];
        let mut next_res = vec![0.0f32; h];

        let mut all_latents = Vec::with_capacity(effective_max_len.min(128) * pd);
        let mut stopped_by_head = false;
        let mut lm_ms = 0.0f64;
        let mut locdit_ms = 0.0f64;
        let mut locenc_ms = 0.0f64;

        let mut limited = None;
        for step in 0..effective_max_len {
            let pool =
                crate::runtime::thermal::frame_pool(pool, &mut limited, self.thermal_status.as_deref());
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let pos = prefill_len + step;
            if pos >= self.rope.max_seq {
                break;
            }

            // 1. VoxCPM2: cat(lm_to_dit_proj(lm_hidden), res_to_dit_proj(res_hidden)) [2 * dit_h]
            //    VoxCPM1.5: lm_to_dit_proj(lm_hidden) + res_to_dit_proj(res_hidden) [dit_h]
            let t_proj = Instant::now();
            self.lm_to_dit_proj
                .forward(&self.backend, pool, &arena, 1, &lm_hidden, &mut dit_h1);
            self.res_to_dit_proj
                .forward(&self.backend, pool, &arena, 1, &res_hidden, &mut dit_h2);
            if self.dims.is_v2 {
                dit_mu[..dit_h].copy_from_slice(&dit_h1);
                dit_mu[dit_h..2 * dit_h].copy_from_slice(&dit_h2);
            } else {
                for i in 0..dit_h {
                    dit_mu[i] = dit_h1[i] + dit_h2[i];
                }
            }
            lm_ms += t_proj.elapsed().as_secs_f64() * 1000.0;

            // 2. Deterministic host noise + LocDiT CFG-Zero* Euler CFM -> pred_patch [P, D]
            let t_dit = Instant::now();
            for v in init_noise.iter_mut() {
                *v = rng.next_normal() * cfg.temperature;
            }
            let active_perf_hint = match self
                .thermal_status
                .as_deref()
                .map(|s| ThermalLevel::from(s.load(Ordering::Acquire)))
            {
                Some(t) if t >= ThermalLevel::Moderate => PerfHint::Eco,
                _ => cfg.perf_hint,
            };
            locdit.measure(|| {
                if let Some(solver) = self.external_loc_dit.as_ref() {
                    let solve_in = PatchSolveInput {
                        batch_size: 1,
                        patch_size: p,
                        feat_dim: d,
                        mu: TensorView::HostF32(&dit_mu),
                        prefix_cond: &prefix_cond,
                        init_noise: &init_noise,
                        steps: cfg.inference_timesteps,
                        cfg_scale: cfg.cfg_value,
                        use_cfg_zero_star: cfg.use_cfg_zero_star,
                        perf_hint: active_perf_hint,
                    };
                    solve_patches_checked(solver.as_ref(), &solve_in, &mut pred_patch, pool, cancel)
                } else if let (Some(cpu_dit), Some(bufs)) =
                    (self.feat_decoder.as_ref(), dit_bufs.as_mut())
                {
                    cpu_dit.sample_patch_with_noise(
                        &self.backend,
                        pool,
                        &arena,
                        &self.rope,
                        &dit_mu,
                        &prefix_cond,
                        &init_noise,
                        cfg.inference_timesteps,
                        cfg.cfg_value,
                        cfg.use_cfg_zero_star,
                        bufs,
                        &mut scratch,
                        &mut pred_patch,
                        cancel,
                    )
                } else {
                    Err(TtsError::Internal(
                        "VoxCPM engine has neither CPU nor external LocDiT solver".into(),
                    ))
                }
            })?;
            locdit_ms += t_dit.elapsed().as_secs_f64() * 1000.0;

            // 3. Emit patch immediately to streaming callback
            all_latents.extend_from_slice(&pred_patch);
            prefix_cond.copy_from_slice(&pred_patch);
            on_patch(step, &pred_patch)?;

            // 4. Stop check uses CURRENT `lm_hidden` BEFORE advancing LMs!
            let t_stop = Instant::now();
            let stop_flag = self.stop_predictor.should_stop(
                &self.backend,
                pool,
                &arena,
                &lm_hidden,
                &mut stop_tmp,
            );
            lm_ms += t_stop.elapsed().as_secs_f64() * 1000.0;
            if step > cfg.min_len && stop_flag {
                stopped_by_head = true;
                break;
            }

            // 5. Encode predicted patch via LocEnc -> enc_to_lm_proj (HTP or CPU)
            let t_enc = Instant::now();
            self.encode_single_patch(
                pool,
                &arena,
                &pred_patch,
                active_perf_hint,
                &mut enc_seq,
                &mut scratch,
                &mut curr_embed,
                cancel,
            )?;
            locenc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;

            // 6. Advance base_lm -> FSQ -> residual_lm
            let t_lm = Instant::now();
            self.base_lm.forward_step_causal(
                &self.backend,
                pool,
                &arena,
                &self.rope,
                &curr_embed,
                pos,
                &mut base_kv,
                &mut scratch,
                &mut next_lm_raw,
                cancel,
            )?;
            self.fsq_layer.forward_one(
                &self.backend,
                pool,
                &arena,
                &next_lm_raw,
                &mut fsq_latent,
                &mut lm_hidden,
            );

            if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                res_cat[..h].copy_from_slice(&lm_hidden);
                res_cat[h..2 * h].copy_from_slice(&curr_embed);
                fusion_proj.forward(&self.backend, pool, &arena, 1, &res_cat, &mut res_in);
            } else {
                for i in 0..h {
                    res_in[i] = lm_hidden[i] + curr_embed[i];
                }
            }
            self.residual_lm.forward_step_causal(
                &self.backend,
                pool,
                &arena,
                &self.rope,
                &res_in,
                pos,
                &mut res_kv,
                &mut scratch,
                &mut next_res,
                cancel,
            )?;
            res_hidden.copy_from_slice(&next_res);
            lm_ms += t_lm.elapsed().as_secs_f64() * 1000.0;
        }

        let ar_dit_ms = t_ar.elapsed().as_secs_f64() * 1000.0;
        crate::diagnostics::log(|| {
            format!(
                "stage=vox_ar prefill_ms={prefill_ms:.2} lm_ms={lm_ms:.2} locdit_ms={locdit_ms:.2} locenc_ms={locenc_ms:.2} ar_inclusive_ms={ar_dit_ms:.2}"
            )
        });
        Ok((
            all_latents,
            stopped_by_head,
            target_text_len,
            VoxCpmStageBreakdown {
                prefill_ms,
                ar_dit_ms,
                lm_ms,
                locdit_ms,
                locenc_ms,
            },
        ))
    }

    /// Synthesize native `44.1 kHz` mono `f32` audio using dual-cluster async streaming
    /// (Perf cores run AR+LocDiT while Prime cores run stateful causal `AudioVAE` patch-by-patch!).
    pub fn synthesize_native_44k(
        &self,
        profile: &DeviceProfile,
        cfg: &VoxCpmGenerateConfig,
        ar_threads_override: Option<usize>,
        voc_threads_override: Option<usize>,
        cancel: &CancelToken,
    ) -> Result<(Vec<f32>, VoxCpmSynthStats), TtsError> {
        let ar_threads = ar_threads_override
            .unwrap_or_else(|| profile.ar_worker_cores().len().clamp(1, 6));
        let voc_threads = voc_threads_override
            .unwrap_or_else(|| profile.vocoder_worker_cores().len().clamp(1, 4));
        let ar_pool = ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(ar_threads));
        let voc_pool =
            ClusterThreadPool::for_role(profile, ClusterRole::VocoderAsync, Some(voc_threads));

        let max_attempts = if cfg.retry_badcase {
            cfg.retry_badcase_max_times.max(1)
        } else {
            1
        };
        let mut attempt_cfg = cfg.clone();

        for attempt in 0..max_attempts {
            let t_wall = Instant::now();
            let (patch_tx, patch_rx) = mpsc::sync_channel::<Vec<f32>>(VOCODER_JOB_QUEUE_CAPACITY);
            let p_frames = self.dims.patch_size;
            let ar_done_flag = AtomicBool::new(false);
            let can_takeover = voc_threads_override.is_none()
                && profile.all_non_little_cores().len() > voc_pool.num_threads();

            let (pcm_result, vae_ms, ttfa_ms) = std::thread::scope(|s| {
                let audio_vae = &self.audio_vae;
                let voc_pool_ref = &voc_pool;
                let ar_done_ref = &ar_done_flag;
                let voc_handle = s.spawn(move || -> Result<(Vec<f32>, f64, f64), TtsError> {
                    let mut state = audio_vae.new_stream_state();
                    let mut pcm = Vec::new();
                    let mut vae_total_ms = 0.0f64;
                    let mut first_audio_ms = 0.0f64;
                    let mut all_cores_pool: Option<ClusterThreadPool> = None;
                    let mut batch_buf: Vec<f32> = Vec::new();
                    while let Ok(patch) = patch_rx.recv() {
                        if cancel.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        batch_buf.clear();
                        batch_buf.extend_from_slice(&patch);
                        let mut batched_patches = 1usize;
                        // After emitting first patch for <500ms TTFA, coalesce any immediately
                        // queued patches (up to 4) so AudioVAE runs larger M tiles (8..16) on vfmaq_f16!
                        if first_audio_ms > 0.0 {
                            while batched_patches < 4 {
                                match patch_rx.try_recv() {
                                    Ok(next_p) => {
                                        batch_buf.extend_from_slice(&next_p);
                                        batched_patches += 1;
                                    }
                                    Err(_) => break,
                                }
                            }
                        }
                        if can_takeover
                            && all_cores_pool.is_none()
                            && ar_done_ref.load(Ordering::Acquire)
                        {
                            // Eco cool tail: expand onto high-efficiency Perf cluster (6xPerf)
                            // instead of spiking 4.32 GHz Prime cores!
                            let tail_role = if profile.ar_worker_cores().len() > voc_pool_ref.num_threads() {
                                ClusterRole::PerfSteady
                            } else {
                                ClusterRole::AllNonLittle
                            };
                            all_cores_pool = Some(ClusterThreadPool::for_role(
                                profile,
                                tail_role,
                                None,
                            ));
                        }
                        let active_pool = all_cores_pool.as_ref().unwrap_or(voc_pool_ref);

                        let tv = Instant::now();
                        let chunk = audio_vae.decode_chunk_stateful(
                            active_pool,
                            &mut state,
                            &batch_buf,
                            batched_patches * p_frames,
                            cancel,
                        )?;
                        vae_total_ms += tv.elapsed().as_secs_f64() * 1000.0;
                        if first_audio_ms == 0.0 && !chunk.is_empty() {
                            first_audio_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                        }
                        pcm.extend_from_slice(&chunk);
                    }
                    Ok((pcm, vae_total_ms, first_audio_ms))
                });

                let ar_res = self.generate_latents_streaming_detailed(
                    &ar_pool,
                    &attempt_cfg,
                    cancel,
                    |_idx, patch| {
                        let _ = patch_tx.send(patch.to_vec());
                        Ok(())
                    },
                );
                // Signal AudioVAE that AR+LocDiT is done so tail patches can expand onto all big cores.
                ar_done_ref.store(true, Ordering::Release);
                drop(patch_tx);

                let voc_res = voc_handle
                    .join()
                    .map_err(|_| TtsError::Internal("AudioVAE worker thread panicked".into()))?;
                let (latents, stopped_by_head, text_tokens, brk) = ar_res?;
                let (pcm, vae_ms, ttfa_ms) = voc_res?;
                Ok::<_, TtsError>((
                    (pcm, latents, stopped_by_head, text_tokens, brk),
                    vae_ms,
                    ttfa_ms,
                ))
            })?;

            let (pcm, latents, stopped_by_head, text_tokens, brk) = pcm_result;
            let patches = latents.len() / (self.dims.patch_size * self.dims.feat_dim).max(1);

            let is_badcase = cfg.retry_badcase
                && text_tokens > 0
                && !stopped_by_head
                && (patches as f32) >= (text_tokens as f32) * cfg.retry_badcase_ratio_threshold;
            if is_badcase && attempt + 1 < max_attempts {
                attempt_cfg.seed = attempt_cfg.seed.wrapping_add(1);
                continue;
            }

            let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            let audio_sec = (pcm.len() as f64) / (self.dims.sample_rate as f64);
            let rtf = if audio_sec > 1e-6 {
                wall_ms / (audio_sec * 1000.0)
            } else {
                0.0
            };

            return Ok((
                pcm,
                VoxCpmSynthStats {
                    text_tokens,
                    patches_generated: patches,
                    stopped_by_head,
                    prefill_ms: brk.prefill_ms,
                    ar_dit_ms: brk.ar_dit_ms,
                    lm_ms: brk.lm_ms,
                    locdit_ms: brk.locdit_ms,
                    locenc_ms: brk.locenc_ms,
                    vae_ms,
                    ttfa_ms,
                    wall_ms,
                    audio_sec,
                    rtf,
                    ar_threads,
                    vocoder_threads: voc_threads,
                    loc_enc_backend: self.loc_enc_backend_name().to_string(),
                    cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                },
            ));
        }

        Err(TtsError::Internal("VoxCPM synthesis attempts exhausted".into()))
    }

    /// Synthesize multiple sentences in waves of up to `batch_size` (`1..=4`) using batched
    /// `MiniCpmBackbone::decode_step_batch` (amortizing 28L base_lm + 8L residual_lm bandwidth across
    /// active lanes with active-lane compaction) and batched HTP `LocDiT` / `LocEnc` (when available),
    /// while streaming lane-0 live and flushing subsequent lanes in strict sentence order onto the
    /// dedicated `AudioVAE` thread with 180 ms inter-sentence pauses!
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_sentences_batch(
        &self,
        sentences: &[String],
        batch_size: usize,
        cfg: &VoxCpmGenerateConfig,
        profile: &DeviceProfile,
        ar_threads_override: Option<usize>,
        voc_threads_override: Option<usize>,
        cancel: &CancelToken,
    ) -> Result<(Vec<f32>, VoxCpmBatchStats), TtsError> {
        let batch_size = batch_size.clamp(1, 4);
        if sentences.is_empty() {
            return Ok((
                Vec::new(),
                VoxCpmBatchStats {
                    batch_size,
                    execution_profile: self.execution_profile.to_string(),
                    loc_dit_backend: self.loc_dit_backend_name().to_string(),
                    loc_enc_backend: self.loc_enc_backend_name().to_string(),
                    cpu_loc_dit_loaded: self.has_cpu_loc_dit(),
                    cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                    loc_dit_b4_active: self.has_loc_dit_b4(),
                    loc_enc_b4_active: self.has_loc_enc_b4(),
                    peak_rss_mb: read_peak_rss_mb_proc(),
                    ..Default::default()
                },
            ));
        }

        let ar_threads = ar_threads_override
            .unwrap_or_else(|| profile.ar_worker_cores_for_batch(batch_size).len().clamp(1, 6));
        let voc_threads = voc_threads_override
            .unwrap_or_else(|| profile.vocoder_worker_cores().len().clamp(1, 4));
        let ar_pool = ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(ar_threads));
        let voc_pool =
            ClusterThreadPool::for_role(profile, ClusterRole::VocoderAsync, Some(voc_threads));

        let t_wall = Instant::now();
        let h = self.dims.hidden_size;
        let enc_h = self.dims.enc_hidden_size;
        let dit_h = self.dims.dit_hidden_size;
        let mu_dim = if self.dims.is_v2 { 2 * dit_h } else { dit_h };
        let p = self.dims.patch_size;
        let d = self.dims.feat_dim;
        let pd = p * d;
        let kv_dim = self.dims.num_kv_heads * self.dims.head_dim;
        let fsq_dim = self.dims.fsq_latent_dim;
        let native_sr = self.dims.sample_rate;
        let pause_samples = (native_sr as usize * INTER_SENTENCE_PAUSE_MS) / 1000;

        enum BatchVocMsg {
            Patch(Vec<f32>),
            SentenceBreak,
        }

        let (patch_tx, patch_rx) = mpsc::sync_channel::<BatchVocMsg>(VOCODER_JOB_QUEUE_CAPACITY * 2);
        let ar_done_flag = AtomicBool::new(false);
        let ar_failed = AtomicBool::new(false);
        let can_takeover = voc_threads_override.is_none()
            && profile.all_non_little_cores().len() > voc_pool.num_threads();

        let (gen_stats, pcm, vae_ms, ttfa_ms) = std::thread::scope(|s| {
            let audio_vae = &self.audio_vae;
            let voc_pool_ref = &voc_pool;
            let ar_done_ref = &ar_done_flag;
            let ar_failed_ref = &ar_failed;
            let voc_handle = s.spawn(move || -> Result<(Vec<f32>, f64, f64), TtsError> {
                let mut state = audio_vae.new_stream_state();
                let mut pcm = Vec::new();
                let mut vae_total_ms = 0.0f64;
                let mut first_audio_ms = 0.0f64;
                let mut all_cores_pool: Option<ClusterThreadPool> = None;
                let mut batch_buf: Vec<f32> = Vec::new();

                while let Ok(msg) = patch_rx.recv() {
                    if cancel.is_cancelled() || ar_failed_ref.load(Ordering::Acquire) {
                        return Err(TtsError::Cancelled);
                    }
                    match msg {
                        BatchVocMsg::SentenceBreak => {
                            if pause_samples > 0 {
                                pcm.resize(pcm.len() + pause_samples, 0.0);
                            }
                            state = audio_vae.new_stream_state();
                        }
                        BatchVocMsg::Patch(patch) => {
                            batch_buf.clear();
                            batch_buf.extend_from_slice(&patch);
                            let mut batched_patches = 1usize;
                            let mut hit_break = false;
                            if first_audio_ms > 0.0 {
                                while batched_patches < 4 {
                                    match patch_rx.try_recv() {
                                        Ok(BatchVocMsg::Patch(next_p)) => {
                                            batch_buf.extend_from_slice(&next_p);
                                            batched_patches += 1;
                                        }
                                        Ok(BatchVocMsg::SentenceBreak) => {
                                            hit_break = true;
                                            break;
                                        }
                                        Err(_) => break,
                                    }
                                }
                            }
                            if can_takeover
                                && all_cores_pool.is_none()
                                && ar_done_ref.load(Ordering::Acquire)
                            {
                                let tail_role =
                                    if profile.ar_worker_cores().len() > voc_pool_ref.num_threads() {
                                        ClusterRole::PerfSteady
                                    } else {
                                        ClusterRole::AllNonLittle
                                    };
                                all_cores_pool =
                                    Some(ClusterThreadPool::for_role(profile, tail_role, None));
                            }
                            let active_pool = all_cores_pool.as_ref().unwrap_or(voc_pool_ref);
                            let tv = Instant::now();
                            let chunk = audio_vae.decode_chunk_stateful(
                                active_pool,
                                &mut state,
                                &batch_buf,
                                batched_patches * p,
                                cancel,
                            )?;
                            vae_total_ms += tv.elapsed().as_secs_f64() * 1000.0;
                            if first_audio_ms == 0.0 && !chunk.is_empty() {
                                first_audio_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                            }
                            pcm.extend_from_slice(&chunk);

                            if hit_break {
                                if pause_samples > 0 {
                                    pcm.resize(pcm.len() + pause_samples, 0.0);
                                }
                                state = audio_vae.new_stream_state();
                            }
                        }
                    }
                }
                Ok((pcm, vae_total_ms, first_audio_ms))
            });

            // Generation thread (main scoped body)
            let gen_res: Result<(f64, f64, f64, f64, Vec<usize>), TtsError> = (|| {
                let arena = StaticArena::new(8 * 1024 * 1024);
                let mut scratch = MiniCpmScratch::default();
                let mut dit_bufs = if self.feat_decoder.is_some() {
                    Some(LocDiTBuffers::new(dit_h, p, d, self.dims.is_v2))
                } else {
                    None
                };

                let active_prompt = cfg
                    .prompt
                    .as_ref()
                    .filter(|pr| !pr.prompt_patches.is_empty() && !pr.prompt_text.trim().is_empty());
                let scale_emb = if self.dims.use_mup {
                    self.dims.scale_emb
                } else {
                    1.0f32
                };

                // Reusable per-step batched scratch buffers (sized for max wave width = 4)
                let mut lm_hiddens_act = vec![0.0f32; 4 * h];
                let mut res_hiddens_act = vec![0.0f32; 4 * h];
                let mut dit_h1_act = vec![0.0f32; 4 * dit_h];
                let mut dit_h2_act = vec![0.0f32; 4 * dit_h];
                let mut mu_batch = vec![0.0f32; 4 * mu_dim];
                let mut prefix_batch = vec![0.0f32; 4 * pd];
                let mut noise_batch = vec![0.0f32; 4 * pd];
                let mut pred_patches = vec![0.0f32; 4 * pd];
                let mut pred_patches_next = vec![0.0f32; 4 * pd];
                let mut stop_tmp = vec![0.0f32; 4 * h];
                let mut enc_seq_batch = vec![0.0f32; 4 * (1 + p) * enc_h];
                let mut enc_cls_batch = vec![0.0f32; 4 * enc_h];
                let mut curr_embeds = vec![0.0f32; 4 * h];
                let mut next_lm_raw = vec![0.0f32; 4 * h];
                let mut fsq_latent_batch = vec![0.0f32; 4 * fsq_dim];
                let mut next_lm_hidden = vec![0.0f32; 4 * h];
                let mut res_cat_batch = vec![0.0f32; 4 * 2 * h];
                let mut res_in_batch = vec![0.0f32; 4 * h];
                let mut next_res_hidden = vec![0.0f32; 4 * h];
                let mut fsq_single = vec![0.0f32; fsq_dim];
                let mut enc_seq_single = vec![0.0f32; (1 + p) * enc_h];

                let mut prefill_ms = 0.0f64;
                let mut lm_ms = 0.0f64;
                let mut locdit_ms = 0.0f64;
                let mut locenc_ms = 0.0f64;
                let mut per_sentence_patches = vec![0usize; sentences.len()];
                let mut limited = None;

                let mut wave_start = 0usize;
                while wave_start < sentences.len() {
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    let wave_end = (wave_start + batch_size).min(sentences.len());
                    let w = wave_end - wave_start;

                    let mut base_kvs: Vec<BackboneKvCache> = Vec::with_capacity(w);
                    let mut res_kvs: Vec<BackboneKvCache> = Vec::with_capacity(w);
                    let mut lane_lm_hidden: Vec<Vec<f32>> = vec![vec![0.0f32; h]; w];
                    let mut lane_res_hidden: Vec<Vec<f32>> = vec![vec![0.0f32; h]; w];
                    let mut lane_prefix_cond: Vec<Vec<f32>> = vec![vec![0.0f32; pd]; w];
                    let mut lane_latents: Vec<Vec<f32>> = vec![Vec::new(); w];
                    let mut lane_rngs: Vec<RngState> = Vec::with_capacity(w);
                    let mut lane_max_len: Vec<usize> = vec![0usize; w];
                    let mut lane_finished: Vec<bool> = vec![false; w];
                    let mut lane_patches_sent: Vec<usize> = vec![0usize; w];
                    let mut active: Vec<usize> = Vec::with_capacity(w);

                    // Stage 1: Per-sentence Prefill into independent (base_kv[b], res_kv[b])
                    let t_pre = Instant::now();
                    for b in 0..w {
                        let global_idx = wave_start + b;
                        let sentence = &sentences[global_idx];
                        lane_rngs.push(RngState::new(cfg.seed.wrapping_add(global_idx as u64)));

                        let (prompt_tokens, target_text_len) = if let Some(pr) = active_prompt {
                            let mut combined =
                                String::with_capacity(pr.prompt_text.len() + sentence.len());
                            combined.push_str(&pr.prompt_text);
                            combined.push_str(sentence);
                            let (full_tokens, _) = self.tokenizer.encode_tts_prompt(&combined);
                            let (_, tgt_len) = self.tokenizer.encode_tts_prompt(sentence);
                            (full_tokens, tgt_len)
                        } else {
                            self.tokenizer.encode_tts_prompt(sentence)
                        };

                        let text_prefill_len = prompt_tokens.len();
                        let audio_prompt_len =
                            active_prompt.map_or(0, |pr| pr.prompt_patches.len());
                        let prefill_len = text_prefill_len + audio_prompt_len;

                        if text_prefill_len == 0 {
                            base_kvs.push(BackboneKvCache::new(self.dims.base_lm_layers, kv_dim, 64));
                            res_kvs.push(BackboneKvCache::new(
                                self.dims.residual_lm_layers,
                                kv_dim,
                                64,
                            ));
                            lane_finished[b] = true;
                            continue;
                        }

                        let eff_max = {
                            let cap = ((target_text_len.max(1) as f32)
                                * cfg.retry_badcase_ratio_threshold
                                + 10.0) as usize;
                            cap.min(cfg.max_len).max(cfg.min_len + 1)
                        };
                        lane_max_len[b] = eff_max;
                        let total_max_seq = (prefill_len + eff_max + 2).min(self.rope.max_seq);

                        let mut b_kv = BackboneKvCache::new(
                            self.dims.base_lm_layers,
                            kv_dim,
                            total_max_seq,
                        );
                        let mut r_kv = BackboneKvCache::new(
                            self.dims.residual_lm_layers,
                            kv_dim,
                            total_max_seq,
                        );

                        let mut hidden = vec![0.0f32; prefill_len * h];
                        for (idx, &tok) in prompt_tokens.iter().enumerate() {
                            self.embed_tokens.lookup_scaled(
                                tok as usize,
                                scale_emb,
                                &mut hidden[idx * h..(idx + 1) * h],
                            );
                        }

                        let mut prompt_feat_embeds = vec![0.0f32; audio_prompt_len * h];
                        if let Some(pr) = active_prompt {
                            if let Some(cached) = pr
                                .cached_feat_embeds
                                .as_ref()
                                .filter(|c| c.len() == audio_prompt_len * h)
                            {
                                prompt_feat_embeds.copy_from_slice(cached);
                                hidden[text_prefill_len * h..prefill_len * h]
                                    .copy_from_slice(cached);
                            } else {
                                for (a, patch) in pr.prompt_patches.iter().enumerate() {
                                    if patch.len() != pd {
                                        return Err(TtsError::InvalidArgument(format!(
                                            "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                                            patch.len()
                                        )));
                                    }
                                    let feat_dst = &mut prompt_feat_embeds[a * h..(a + 1) * h];
                                    self.encode_single_patch(
                                        &ar_pool,
                                        &arena,
                                        patch,
                                        cfg.perf_hint,
                                        &mut enc_seq_single,
                                        &mut scratch,
                                        feat_dst,
                                        cancel,
                                    )?;
                                    let pos_idx = text_prefill_len + a;
                                    hidden[pos_idx * h..(pos_idx + 1) * h]
                                        .copy_from_slice(feat_dst);
                                }
                            }
                            if let Some(last_p) = pr.prompt_patches.last() {
                                lane_prefix_cond[b].copy_from_slice(last_p);
                            }
                        }

                        self.base_lm.forward_prefill_causal(
                            &self.backend,
                            &ar_pool,
                            &arena,
                            &self.rope,
                            &mut hidden,
                            prefill_len,
                            &mut b_kv,
                            &mut scratch,
                            cancel,
                        )?;

                        if audio_prompt_len > 0 {
                            let mut fsq_out = vec![0.0f32; h];
                            for a in 0..audio_prompt_len {
                                let pos_idx = text_prefill_len + a;
                                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                                self.fsq_layer.forward_one(
                                    &self.backend,
                                    &ar_pool,
                                    &arena,
                                    row,
                                    &mut fsq_single,
                                    &mut fsq_out,
                                );
                                row.copy_from_slice(&fsq_out);
                            }
                        }
                        lane_lm_hidden[b]
                            .copy_from_slice(&hidden[(prefill_len - 1) * h..prefill_len * h]);

                        if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                            let mut cat_buf = vec![0.0f32; prefill_len * 2 * h];
                            for pos_idx in 0..prefill_len {
                                let dst = &mut cat_buf[pos_idx * 2 * h..(pos_idx + 1) * 2 * h];
                                dst[..h]
                                    .copy_from_slice(&hidden[pos_idx * h..(pos_idx + 1) * h]);
                                if pos_idx >= text_prefill_len {
                                    let a = pos_idx - text_prefill_len;
                                    dst[h..2 * h].copy_from_slice(
                                        &prompt_feat_embeds[a * h..(a + 1) * h],
                                    );
                                }
                            }
                            fusion_proj.forward(
                                &self.backend,
                                &ar_pool,
                                &arena,
                                prefill_len,
                                &cat_buf,
                                &mut hidden,
                            );
                        } else if audio_prompt_len > 0 {
                            for a in 0..audio_prompt_len {
                                let pos_idx = text_prefill_len + a;
                                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                                let feat = &prompt_feat_embeds[a * h..(a + 1) * h];
                                for j in 0..h {
                                    row[j] += feat[j];
                                }
                            }
                        }

                        self.residual_lm.forward_prefill_causal(
                            &self.backend,
                            &ar_pool,
                            &arena,
                            &self.rope,
                            &mut hidden,
                            prefill_len,
                            &mut r_kv,
                            &mut scratch,
                            cancel,
                        )?;
                        lane_res_hidden[b]
                            .copy_from_slice(&hidden[(prefill_len - 1) * h..prefill_len * h]);

                        if b_kv.len < self.rope.max_seq && eff_max > 0 {
                            active.push(b);
                        } else {
                            lane_finished[b] = true;
                        }
                        base_kvs.push(b_kv);
                        res_kvs.push(r_kv);
                    }
                    prefill_ms += t_pre.elapsed().as_secs_f64() * 1000.0;

                    let mut current_stream_lane = 0usize;
                    let flush_stream = |current_stream_lane: &mut usize,
                                        lane_latents: &[Vec<f32>],
                                        lane_patches_sent: &mut [usize],
                                        lane_finished: &[bool]|
                     -> Result<(), TtsError> {
                        while *current_stream_lane < w {
                            let b = *current_stream_lane;
                            let ready = lane_latents[b].len() / pd;
                            while lane_patches_sent[b] < ready {
                                let idx = lane_patches_sent[b];
                                let slice = &lane_latents[b][idx * pd..(idx + 1) * pd];
                                if patch_tx.send(BatchVocMsg::Patch(slice.to_vec())).is_err() {
                                    return Err(TtsError::Cancelled);
                                }
                                lane_patches_sent[b] += 1;
                            }
                            if lane_finished[b] {
                                let global_idx = wave_start + b;
                                if global_idx + 1 < sentences.len()
                                    && patch_tx.send(BatchVocMsg::SentenceBreak).is_err()
                                {
                                    return Err(TtsError::Cancelled);
                                }
                                *current_stream_lane += 1;
                            } else {
                                break;
                            }
                        }
                        Ok(())
                    };

                    // Flush any empty leading sentences immediately
                    flush_stream(
                        &mut current_stream_lane,
                        &lane_latents,
                        &mut lane_patches_sent,
                        &lane_finished,
                    )?;

                    // Stage 2: Batched Patch Loop with Active-Lane Compaction
                    let wave_max_steps = lane_max_len.iter().copied().max().unwrap_or(0);
                    for step in 0..wave_max_steps {
                        if active.is_empty() {
                            break;
                        }
                        if cancel.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        let pool = crate::runtime::thermal::frame_pool(
                            &ar_pool,
                            &mut limited,
                            self.thermal_status.as_deref(),
                        );
                        let active_perf_hint = match self
                            .thermal_status
                            .as_deref()
                            .map(|st| ThermalLevel::from(st.load(Ordering::Acquire)))
                        {
                            Some(t) if t >= ThermalLevel::Moderate => PerfHint::Eco,
                            _ => cfg.perf_hint,
                        };
                        let n_act = active.len();

                        // 1. Batched mu_batch [n_act, mu_dim] via lm_to_dit_proj & res_to_dit_proj
                        let t_proj = Instant::now();
                        for (a, &b) in active.iter().enumerate() {
                            lm_hiddens_act[a * h..(a + 1) * h]
                                .copy_from_slice(&lane_lm_hidden[b]);
                            res_hiddens_act[a * h..(a + 1) * h]
                                .copy_from_slice(&lane_res_hidden[b]);
                            prefix_batch[a * pd..(a + 1) * pd]
                                .copy_from_slice(&lane_prefix_cond[b]);
                        }
                        self.lm_to_dit_proj.forward(
                            &self.backend,
                            pool,
                            &arena,
                            n_act,
                            &lm_hiddens_act[..n_act * h],
                            &mut dit_h1_act[..n_act * dit_h],
                        );
                        self.res_to_dit_proj.forward(
                            &self.backend,
                            pool,
                            &arena,
                            n_act,
                            &res_hiddens_act[..n_act * h],
                            &mut dit_h2_act[..n_act * dit_h],
                        );
                        for a in 0..n_act {
                            let h1 = &dit_h1_act[a * dit_h..(a + 1) * dit_h];
                            let h2 = &dit_h2_act[a * dit_h..(a + 1) * dit_h];
                            let dst = &mut mu_batch[a * mu_dim..(a + 1) * mu_dim];
                            if self.dims.is_v2 {
                                dst[..dit_h].copy_from_slice(h1);
                                dst[dit_h..2 * dit_h].copy_from_slice(h2);
                            } else {
                                for i in 0..dit_h {
                                    dst[i] = h1[i] + h2[i];
                                }
                            }
                        }
                        lm_ms += t_proj.elapsed().as_secs_f64() * 1000.0;

                        // 2. Per-lane deterministic noise + LocDiT (HTP B=4 -> HTP B=1 -> CPU)
                        let t_dit = Instant::now();
                        for (a, &b) in active.iter().enumerate() {
                            for v in noise_batch[a * pd..(a + 1) * pd].iter_mut() {
                                *v = lane_rngs[b].next_normal() * cfg.temperature;
                            }
                        }
                        if n_act > 1 {
                            if let Some(solver_b4) = self.external_loc_dit_b4.as_ref() {
                                let solve_in = PatchSolveInput {
                                    batch_size: n_act,
                                    patch_size: p,
                                    feat_dim: d,
                                    mu: TensorView::HostF32(&mu_batch[..n_act * mu_dim]),
                                    prefix_cond: &prefix_batch[..n_act * pd],
                                    init_noise: &noise_batch[..n_act * pd],
                                    steps: cfg.inference_timesteps,
                                    cfg_scale: cfg.cfg_value,
                                    use_cfg_zero_star: cfg.use_cfg_zero_star,
                                    perf_hint: active_perf_hint,
                                };
                                solve_patches_checked(
                                    solver_b4.as_ref(),
                                    &solve_in,
                                    &mut pred_patches[..n_act * pd],
                                    pool,
                                    cancel,
                                )?;
                            } else if let Some(solver_b1) = self.external_loc_dit.as_ref() {
                                for a in 0..n_act {
                                    let solve_in = PatchSolveInput {
                                        batch_size: 1,
                                        patch_size: p,
                                        feat_dim: d,
                                        mu: TensorView::HostF32(
                                            &mu_batch[a * mu_dim..(a + 1) * mu_dim],
                                        ),
                                        prefix_cond: &prefix_batch[a * pd..(a + 1) * pd],
                                        init_noise: &noise_batch[a * pd..(a + 1) * pd],
                                        steps: cfg.inference_timesteps,
                                        cfg_scale: cfg.cfg_value,
                                        use_cfg_zero_star: cfg.use_cfg_zero_star,
                                        perf_hint: active_perf_hint,
                                    };
                                    solve_patches_checked(
                                        solver_b1.as_ref(),
                                        &solve_in,
                                        &mut pred_patches[a * pd..(a + 1) * pd],
                                        pool,
                                        cancel,
                                    )?;
                                }
                            } else if let (Some(cpu_dit), Some(bufs)) =
                                (self.feat_decoder.as_ref(), dit_bufs.as_mut())
                            {
                                for a in 0..n_act {
                                    cpu_dit.sample_patch_with_noise(
                                        &self.backend,
                                        pool,
                                        &arena,
                                        &self.rope,
                                        &mu_batch[a * mu_dim..(a + 1) * mu_dim],
                                        &prefix_batch[a * pd..(a + 1) * pd],
                                        &noise_batch[a * pd..(a + 1) * pd],
                                        cfg.inference_timesteps,
                                        cfg.cfg_value,
                                        cfg.use_cfg_zero_star,
                                        bufs,
                                        &mut scratch,
                                        &mut pred_patches[a * pd..(a + 1) * pd],
                                        cancel,
                                    )?;
                                }
                            } else {
                                return Err(TtsError::Internal(
                                    "VoxCPM engine has neither CPU nor external LocDiT solver"
                                        .into(),
                                ));
                            }
                        } else if let Some(solver_b1) = self.external_loc_dit.as_ref() {
                            let solve_in = PatchSolveInput {
                                batch_size: 1,
                                patch_size: p,
                                feat_dim: d,
                                mu: TensorView::HostF32(&mu_batch[..mu_dim]),
                                prefix_cond: &prefix_batch[..pd],
                                init_noise: &noise_batch[..pd],
                                steps: cfg.inference_timesteps,
                                cfg_scale: cfg.cfg_value,
                                use_cfg_zero_star: cfg.use_cfg_zero_star,
                                perf_hint: active_perf_hint,
                            };
                            solve_patches_checked(
                                solver_b1.as_ref(),
                                &solve_in,
                                &mut pred_patches[..pd],
                                pool,
                                cancel,
                            )?;
                        } else if let (Some(cpu_dit), Some(bufs)) =
                            (self.feat_decoder.as_ref(), dit_bufs.as_mut())
                        {
                            cpu_dit.sample_patch_with_noise(
                                &self.backend,
                                pool,
                                &arena,
                                &self.rope,
                                &mu_batch[..mu_dim],
                                &prefix_batch[..pd],
                                &noise_batch[..pd],
                                cfg.inference_timesteps,
                                cfg.cfg_value,
                                cfg.use_cfg_zero_star,
                                bufs,
                                &mut scratch,
                                &mut pred_patches[..pd],
                                cancel,
                            )?;
                        } else {
                            return Err(TtsError::Internal(
                                "VoxCPM engine has neither CPU nor external LocDiT solver".into(),
                            ));
                        }
                        locdit_ms += t_dit.elapsed().as_secs_f64() * 1000.0;

                        // 3. Store patches and evaluate StopPredictor BEFORE advancing LMs!
                        for (a, &b) in active.iter().enumerate() {
                            let patch_slice = &pred_patches[a * pd..(a + 1) * pd];
                            lane_latents[b].extend_from_slice(patch_slice);
                            lane_prefix_cond[b].copy_from_slice(patch_slice);
                        }

                        let t_stop = Instant::now();
                        let mut stop_flags = [false; 4];
                        self.stop_predictor.should_stop_batch(
                            &self.backend,
                            pool,
                            &arena,
                            n_act,
                            &lm_hiddens_act[..n_act * h],
                            &mut stop_tmp,
                            &mut stop_flags,
                        );
                        lm_ms += t_stop.elapsed().as_secs_f64() * 1000.0;

                        // Active-lane compaction
                        let mut next_active_pairs: Vec<(usize, usize)> = Vec::with_capacity(n_act);
                        let mut next_active: Vec<usize> = Vec::with_capacity(n_act);
                        for (a, &b) in active.iter().enumerate() {
                            let hit_stop = step > cfg.min_len && stop_flags[a];
                            let hit_cap = step + 1 >= lane_max_len[b]
                                || base_kvs[b].len + 1 >= self.rope.max_seq;
                            if hit_stop || hit_cap {
                                lane_finished[b] = true;
                            } else {
                                next_active_pairs.push((a, b));
                                next_active.push(b);
                            }
                        }

                        // Stream newly produced patches & flush completed lanes to AudioVAE!
                        flush_stream(
                            &mut current_stream_lane,
                            &lane_latents,
                            &mut lane_patches_sent,
                            &lane_finished,
                        )?;

                        if next_active.is_empty() {
                            active.clear();
                            break;
                        }
                        let n_next = next_active.len();

                        // 4. Batched LocEnc (HTP B=4 -> HTP B=1 -> CPU batched)
                        let t_enc = Instant::now();
                        for (j, &(old_a, _)) in next_active_pairs.iter().enumerate() {
                            pred_patches_next[j * pd..(j + 1) * pd]
                                .copy_from_slice(&pred_patches[old_a * pd..(old_a + 1) * pd]);
                        }
                        if n_next > 1 {
                            if let Some(enc_b4) = self.external_loc_enc_b4.as_ref() {
                                let enc_in = PatchEncodeInput {
                                    batch_size: n_next,
                                    patch_size: p,
                                    feat_dim: d,
                                    patch_feat: &pred_patches_next[..n_next * pd],
                                    perf_hint: active_perf_hint,
                                };
                                encode_patches_checked(
                                    enc_b4.as_ref(),
                                    &enc_in,
                                    &mut curr_embeds[..n_next * h],
                                    cancel,
                                )?;
                            } else if let Some(enc_b1) = self.external_loc_enc_b1.as_ref() {
                                for j in 0..n_next {
                                    let enc_in = PatchEncodeInput {
                                        batch_size: 1,
                                        patch_size: p,
                                        feat_dim: d,
                                        patch_feat: &pred_patches_next[j * pd..(j + 1) * pd],
                                        perf_hint: active_perf_hint,
                                    };
                                    encode_patches_checked(
                                        enc_b1.as_ref(),
                                        &enc_in,
                                        &mut curr_embeds[j * h..(j + 1) * h],
                                        cancel,
                                    )?;
                                }
                            } else if let Some(cpu_enc) = self.feat_encoder.as_ref() {
                                cpu_enc.encode_patches_batch(
                                    &self.backend,
                                    pool,
                                    &arena,
                                    &self.rope,
                                    n_next,
                                    &pred_patches_next[..n_next * pd],
                                    &mut enc_seq_batch,
                                    &mut enc_cls_batch,
                                    &mut scratch,
                                    &mut curr_embeds[..n_next * h],
                                    cancel,
                                )?;
                            } else {
                                return Err(TtsError::Internal(
                                    "VoxCPM engine has neither CPU nor external LocEnc encoder"
                                        .into(),
                                ));
                            }
                        } else {
                            self.encode_single_patch(
                                pool,
                                &arena,
                                &pred_patches_next[..pd],
                                active_perf_hint,
                                &mut enc_seq_single,
                                &mut scratch,
                                &mut curr_embeds[..h],
                                cancel,
                            )?;
                        }
                        locenc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;

                        // 5. Batched LM step: base_lm -> FSQ -> fusion -> residual_lm
                        let t_lm = Instant::now();
                        self.base_lm.decode_step_batch(
                            &self.backend,
                            pool,
                            &arena,
                            &self.rope,
                            &next_active,
                            &curr_embeds[..n_next * h],
                            &mut base_kvs,
                            &mut scratch,
                            &mut next_lm_raw[..n_next * h],
                            cancel,
                        )?;
                        self.fsq_layer.forward_batch(
                            &self.backend,
                            pool,
                            &arena,
                            n_next,
                            &next_lm_raw[..n_next * h],
                            &mut fsq_latent_batch,
                            &mut next_lm_hidden[..n_next * h],
                        );
                        if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                            for j in 0..n_next {
                                let dst = &mut res_cat_batch[j * 2 * h..(j + 1) * 2 * h];
                                dst[..h]
                                    .copy_from_slice(&next_lm_hidden[j * h..(j + 1) * h]);
                                dst[h..2 * h]
                                    .copy_from_slice(&curr_embeds[j * h..(j + 1) * h]);
                            }
                            fusion_proj.forward(
                                &self.backend,
                                pool,
                                &arena,
                                n_next,
                                &res_cat_batch[..n_next * 2 * h],
                                &mut res_in_batch[..n_next * h],
                            );
                        } else {
                            for i in 0..n_next * h {
                                res_in_batch[i] = next_lm_hidden[i] + curr_embeds[i];
                            }
                        }
                        self.residual_lm.decode_step_batch(
                            &self.backend,
                            pool,
                            &arena,
                            &self.rope,
                            &next_active,
                            &res_in_batch[..n_next * h],
                            &mut res_kvs,
                            &mut scratch,
                            &mut next_res_hidden[..n_next * h],
                            cancel,
                        )?;
                        for (j, &b) in next_active.iter().enumerate() {
                            lane_lm_hidden[b]
                                .copy_from_slice(&next_lm_hidden[j * h..(j + 1) * h]);
                            lane_res_hidden[b]
                                .copy_from_slice(&next_res_hidden[j * h..(j + 1) * h]);
                        }
                        lm_ms += t_lm.elapsed().as_secs_f64() * 1000.0;

                        active = next_active;
                    }

                    // Mark any remaining lanes finished (e.g. if wave_max_steps reached) & flush all
                    for f in lane_finished.iter_mut() {
                        *f = true;
                    }
                    flush_stream(
                        &mut current_stream_lane,
                        &lane_latents,
                        &mut lane_patches_sent,
                        &lane_finished,
                    )?;

                    for b in 0..w {
                        per_sentence_patches[wave_start + b] = lane_latents[b].len() / pd;
                    }
                    wave_start = wave_end;
                }

                Ok((prefill_ms, lm_ms, locdit_ms, locenc_ms, per_sentence_patches))
            })();

            if gen_res.is_err() {
                ar_failed_ref.store(true, Ordering::Release);
            }
            ar_done_ref.store(true, Ordering::Release);
            drop(patch_tx);

            let voc_res = voc_handle
                .join()
                .map_err(|_| TtsError::Internal("AudioVAE worker thread panicked".into()))?;
            let gen = gen_res?;
            let (pcm, vae_ms, ttfa_ms) = voc_res?;
            Ok::<_, TtsError>((gen, pcm, vae_ms, ttfa_ms))
        })?;

        let (prefill_ms, lm_ms, locdit_ms, locenc_ms, per_sentence_patches) = gen_stats;
        let total_patches: usize = per_sentence_patches.iter().sum();
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let audio_sec = (pcm.len() as f64) / (native_sr as f64);
        let rtf = if audio_sec > 1e-6 {
            wall_ms / (audio_sec * 1000.0)
        } else {
            0.0
        };

        Ok((
            pcm,
            VoxCpmBatchStats {
                sentences: sentences.len(),
                batch_size,
                total_patches,
                audio_sec,
                prefill_ms,
                lm_ms,
                locdit_ms,
                locenc_ms,
                vae_ms,
                ttfa_ms,
                wall_ms,
                rtf,
                peak_rss_mb: read_peak_rss_mb_proc(),
                execution_profile: self.execution_profile.to_string(),
                loc_dit_backend: self.loc_dit_backend_name().to_string(),
                loc_enc_backend: self.loc_enc_backend_name().to_string(),
                cpu_loc_dit_loaded: self.has_cpu_loc_dit(),
                cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                loc_dit_b4_active: self.has_loc_dit_b4() && batch_size > 1,
                loc_enc_b4_active: self.has_loc_enc_b4() && batch_size > 1,
                per_sentence_patches,
            },
        ))
    }
}

mod pipeline;
pub use pipeline::{VoxCpm15Pipeline, VoxCpmLoadStats};

#[cfg(test)]
mod tests;
