//! Zero-copy `.qtts` (`QTTS0001` v1) canonical model container parser & `RepackCache` bridge.
//!
//! Matches `docs/QTTS_FORMAT.md` and `tools/qtts-packer` byte-for-byte.
//! Supports both `ModelSource::FilePath` and `ModelSource::MemoryMappedFd` (Android APK zero-copy).

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};
use serde::Deserialize;
use voice_contract::{ModelSource, TtsError, VoiceInfo};
use voice_hal::{
    quant::{bf16_to_f32, f16_to_f32},
    CanonicalQ4Source, CanonicalQ8G32View, IsaTier, QuantDType, RepackCache,
};

pub const QTTS_MAGIC: &[u8; 8] = b"QTTS0001";
pub const QTTS_VERSION: u32 = 1;
pub const QTTS_HEADER_LEN: usize = 128;

pub const QTTS_FLAG_ENCODER_STRIPPED: u32 = 1 << 0;
pub const QTTS_FLAG_VOCAB_PRUNED: u32 = 1 << 1;
pub const QTTS_FLAG_HAS_PREFIX_KV: u32 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum TensorModule {
    TextEmbedding = 0,
    Talker = 1,
    CodePredictor = 2,
    Code2Wav = 3,
    Other = 4,
}

impl TensorModule {
    pub fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::TextEmbedding,
            1 => Self::Talker,
            2 => Self::CodePredictor,
            3 => Self::Code2Wav,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct QttsVoiceMeta {
    pub voice_id: String,
    pub display_name: String,
    pub language_tag: String,
    pub preview_text: String,
}

impl From<QttsVoiceMeta> for VoiceInfo {
    fn from(v: QttsVoiceMeta) -> Self {
        Self {
            voice_id: v.voice_id,
            display_name: v.display_name,
            language_tag: v.language_tag,
            preview_text: v.preview_text,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelArch {
    Qwen3Tts,
    VoxCpm15,
    Unknown(String),
}

impl ModelArch {
    pub fn from_arch_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "qwen3_tts" | "qwen3-tts" => Self::Qwen3Tts,
            "voxcpm15" | "voxcpm1.5" | "voxcpm-1.5" | "voxcpm" => Self::VoxCpm15,
            other => Self::Unknown(other.to_owned()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Qwen3Tts => "qwen3_tts",
            Self::VoxCpm15 => "voxcpm15",
            Self::Unknown(s) => s.as_str(),
        }
    }
}

impl std::fmt::Display for ModelArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

fn default_model_arch() -> String {
    "qwen3_tts".to_owned()
}

#[derive(Debug, Clone, Deserialize)]
pub struct QttsMetadata {
    #[serde(default = "default_model_arch")]
    pub model_arch: String,
    pub model_id: String,
    pub preset: String,
    pub sample_rate: u32,
    pub frame_rate_hz: f32,
    #[serde(default)]
    pub num_codebooks: usize,
    #[serde(default)]
    pub model_config: serde_json::Value,
    #[serde(default)]
    pub voices: Vec<QttsVoiceMeta>,
    #[serde(default)]
    pub speaker_ids: HashMap<String, u32>,
    #[serde(default)]
    pub language_ids: HashMap<String, u32>,
}

impl QttsMetadata {
    /// Detect the typed model architecture family (`qwen3_tts` vs `voxcpm15`).
    pub fn arch(&self) -> ModelArch {
        ModelArch::from_arch_str(&self.model_arch)
    }
}

#[derive(Debug, Clone)]
pub struct QttsVocabSummary {
    pub vocab_count: u32,
    pub orig_vocab_size: u32,
    pub remap_offset: usize,
    pub tokenizer_json_offset: usize,
    pub tokenizer_json_len: usize,
}

#[derive(Debug, Clone)]
pub struct PrefixKvEntry {
    pub voice_id: String,
    pub num_layers: u32,
    pub prefix_len: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub kv_dtype: QuantDType,
    pub k_offset: usize,
    pub k_len: usize,
    pub v_offset: usize,
    pub v_len: usize,
}

#[derive(Debug, Clone)]
pub struct QttsTensorEntry {
    pub name: String,
    pub module: TensorModule,
    pub dtype: QuantDType,
    pub group_size: u16,
    pub ndim: u16,
    pub shape: [u64; 4],
    pub data_offset: usize,
    pub data_len: usize,
}

/// Memory-mapped `.qtts` container supporting zero-copy inspection & online ISA repack.
pub struct QttsContainer {
    mmap: Mmap,
    pub version: u32,
    pub flags: u32,
    pub model_fingerprint: [u8; 16],
    pub metadata: QttsMetadata,
    pub vocab: Option<QttsVocabSummary>,
    pub prefix_kv: HashMap<String, PrefixKvEntry>,
    pub tensors: Vec<QttsTensorEntry>,
    tensor_by_name: HashMap<String, usize>,
}

impl QttsContainer {
    /// Open a `.qtts` container from a cross-platform `ModelSource`.
    pub fn open(source: &ModelSource) -> Result<Self, TtsError> {
        let mmap = match source {
            ModelSource::FilePath(path) => {
                let file = File::open(path)
                    .map_err(|e| TtsError::InvalidModel(format!("cannot open {path}: {e}")))?;
                // Safety: `.qtts` asset files are immutable read-only model bundles.
                unsafe {
                    Mmap::map(&file)
                        .map_err(|e| TtsError::InvalidModel(format!("mmap failed for {path}: {e}")))?
                }
            }
            ModelSource::MemoryMappedFd { fd, offset, len } => {
                #[cfg(unix)]
                {
                    use std::os::unix::io::FromRawFd;
                    // Duplicate fd so caller retains ownership of its Android AssetFileDescriptor
                    let dup_fd = unsafe { libc_dup(*fd) };
                    if dup_fd < 0 {
                        return Err(TtsError::InvalidModel(format!("dup(fd={fd}) failed")));
                    }
                    let file = unsafe { File::from_raw_fd(dup_fd) };
                    let mut opts = MmapOptions::new();
                    opts.offset(*offset);
                    if *len > 0 {
                        opts.len(*len as usize);
                    }
                    unsafe {
                        opts.map(&file).map_err(|e| {
                            TtsError::InvalidModel(format!("mmap fd={fd} offset={offset} failed: {e}"))
                        })?
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = (fd, offset, len);
                    return Err(TtsError::InvalidModel(
                        "MemoryMappedFd is only supported on Unix/Android targets".into(),
                    ));
                }
            }
        };

        Self::from_mmap(mmap)
    }

    fn from_mmap(mmap: Mmap) -> Result<Self, TtsError> {
        if mmap.len() < QTTS_HEADER_LEN {
            return Err(TtsError::InvalidModel("file smaller than 128B QTTS header".into()));
        }
        if &mmap[0..8] != QTTS_MAGIC {
            return Err(TtsError::InvalidModel("invalid QTTS magic (expected QTTS0001)".into()));
        }
        let version = read_u32_le(&mmap, 8);
        if version != QTTS_VERSION {
            return Err(TtsError::InvalidModel(format!(
                "unsupported QTTS version {version} (expected {QTTS_VERSION})"
            )));
        }
        let flags = read_u32_le(&mmap, 12);
        let mut model_fingerprint = [0u8; 16];
        model_fingerprint.copy_from_slice(&mmap[16..32]);

        let metadata_offset = read_u64_le(&mmap, 32) as usize;
        let metadata_len = read_u64_le(&mmap, 40) as usize;
        let vocab_offset = read_u64_le(&mmap, 48) as usize;
        let vocab_len = read_u64_le(&mmap, 56) as usize;
        let prefix_kv_offset = read_u64_le(&mmap, 64) as usize;
        let prefix_kv_len = read_u64_le(&mmap, 72) as usize;
        let tensor_index_offset = read_u64_le(&mmap, 80) as usize;
        let tensor_index_len = read_u64_le(&mmap, 88) as usize;
        let tensor_count = read_u32_le(&mmap, 96) as usize;
        let expected_crc = read_u32_le(&mmap, 100);
        let actual_crc = crc32_ieee(&mmap[0..100]);
        if actual_crc != expected_crc {
            return Err(TtsError::InvalidModel(format!(
                "QTTS header CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )));
        }

        // Section 1: Metadata JSON
        let meta_slice = checked_slice(&mmap, metadata_offset, metadata_len, "metadata")?;
        let metadata: QttsMetadata = serde_json::from_slice(meta_slice)
            .map_err(|e| TtsError::InvalidModel(format!("invalid metadata JSON: {e}")))?;

        // Section 2: Pruned Vocabulary & Token Remap Table
        let vocab = if vocab_len >= 16 {
            let v_slice = checked_slice(&mmap, vocab_offset, vocab_len, "vocab")?;
            let vocab_count = read_u32_le(v_slice, 0);
            let orig_vocab_size = read_u32_le(v_slice, 4);
            let tokenizer_json_len = read_u32_le(v_slice, 8) as usize;
            let remap_bytes = (vocab_count as usize) * 4;
            if 16 + remap_bytes + tokenizer_json_len > vocab_len {
                return Err(TtsError::InvalidModel("vocab section truncated".into()));
            }
            Some(QttsVocabSummary {
                vocab_count,
                orig_vocab_size,
                remap_offset: vocab_offset + 16,
                tokenizer_json_offset: vocab_offset + 16 + remap_bytes,
                tokenizer_json_len,
            })
        } else {
            None
        };

        // Section 3: Pre-baked Prefix KV Index
        let mut prefix_kv = HashMap::new();
        if prefix_kv_len >= 8 {
            let p_slice = checked_slice(&mmap, prefix_kv_offset, prefix_kv_len, "prefix_kv")?;
            let voice_count = read_u32_le(p_slice, 0) as usize;
            let mut pos = 8usize;
            for _ in 0..voice_count {
                if pos + 4 > p_slice.len() {
                    return Err(TtsError::InvalidModel("prefix_kv voice_id_len truncated".into()));
                }
                let id_len = read_u32_le(p_slice, pos) as usize;
                pos += 4;
                if pos + id_len + 52 > p_slice.len() {
                    return Err(TtsError::InvalidModel("prefix_kv entry truncated".into()));
                }
                let voice_id = std::str::from_utf8(&p_slice[pos..pos + id_len])
                    .map_err(|_| TtsError::InvalidModel("invalid utf8 voice_id".into()))?
                    .to_owned();
                pos += id_len;

                let num_layers = read_u32_le(p_slice, pos);
                let prefix_len = read_u32_le(p_slice, pos + 4);
                let num_kv_heads = read_u32_le(p_slice, pos + 8);
                let head_dim = read_u32_le(p_slice, pos + 12);
                let kv_dtype_raw = read_u16_le(p_slice, pos + 16);
                let kv_dtype = QuantDType::from_u16(kv_dtype_raw).ok_or_else(|| {
                    TtsError::InvalidModel(format!("unknown prefix_kv dtype {kv_dtype_raw}"))
                })?;
                let k_offset = read_u64_le(p_slice, pos + 20) as usize;
                let k_len = read_u64_le(p_slice, pos + 28) as usize;
                let v_offset = read_u64_le(p_slice, pos + 36) as usize;
                let v_len = read_u64_le(p_slice, pos + 44) as usize;
                pos += 52;

                checked_slice(&mmap, k_offset, k_len, "prefix_kv.k")?;
                checked_slice(&mmap, v_offset, v_len, "prefix_kv.v")?;
                prefix_kv.insert(
                    voice_id.clone(),
                    PrefixKvEntry {
                        voice_id,
                        num_layers,
                        prefix_len,
                        num_kv_heads,
                        head_dim,
                        kv_dtype,
                        k_offset,
                        k_len,
                        v_offset,
                        v_len,
                    },
                );
            }
        }

        // Section 4: Tensor Index
        let idx_slice = checked_slice(&mmap, tensor_index_offset, tensor_index_len, "tensor_index")?;
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut tensor_by_name = HashMap::with_capacity(tensor_count);
        let mut pos = 0usize;
        for i in 0..tensor_count {
            if pos + 4 > idx_slice.len() {
                return Err(TtsError::InvalidModel("tensor_index name_len truncated".into()));
            }
            let name_len = read_u32_le(idx_slice, pos) as usize;
            pos += 4;
            if pos + name_len + 56 > idx_slice.len() {
                return Err(TtsError::InvalidModel("tensor_index entry truncated".into()));
            }
            let name = std::str::from_utf8(&idx_slice[pos..pos + name_len])
                .map_err(|_| TtsError::InvalidModel("invalid utf8 tensor name".into()))?
                .to_owned();
            pos += name_len;

            let module = TensorModule::from_u16(read_u16_le(idx_slice, pos));
            let dtype_raw = read_u16_le(idx_slice, pos + 2);
            let dtype = QuantDType::from_u16(dtype_raw).ok_or_else(|| {
                TtsError::InvalidModel(format!("unknown tensor dtype {dtype_raw} for {name}"))
            })?;
            let group_size = read_u16_le(idx_slice, pos + 4);
            let ndim = read_u16_le(idx_slice, pos + 6);
            let shape = [
                read_u64_le(idx_slice, pos + 8),
                read_u64_le(idx_slice, pos + 16),
                read_u64_le(idx_slice, pos + 24),
                read_u64_le(idx_slice, pos + 32),
            ];
            let data_offset = read_u64_le(idx_slice, pos + 40) as usize;
            let data_len = read_u64_le(idx_slice, pos + 48) as usize;
            pos += 56;

            if data_offset % 64 != 0 {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} offset 0x{data_offset:x} is not 64-byte aligned"
                )));
            }
            checked_slice(&mmap, data_offset, data_len, &name)?;
            tensor_by_name.insert(name.clone(), i);
            tensors.push(QttsTensorEntry {
                name,
                module,
                dtype,
                group_size,
                ndim,
                shape,
                data_offset,
                data_len,
            });
        }

        Ok(Self {
            mmap,
            version,
            flags,
            model_fingerprint,
            metadata,
            vocab,
            prefix_kv,
            tensors,
            tensor_by_name,
        })
    }

    pub fn arch(&self) -> ModelArch {
        self.metadata.arch()
    }

    pub fn file_size_bytes(&self) -> usize {
        self.mmap.len()
    }

    pub fn voices(&self) -> Vec<VoiceInfo> {
        self.metadata
            .voices
            .iter()
            .cloned()
            .map(VoiceInfo::from)
            .collect()
    }

    /// Borrow a tensor's raw canonical payload bytes directly from `mmap` (zero-copy).
    pub fn tensor_bytes(&self, name: &str) -> Option<(&QttsTensorEntry, &[u8])> {
        let &idx = self.tensor_by_name.get(name)?;
        let entry = &self.tensors[idx];
        let bytes = &self.mmap[entry.data_offset..entry.data_offset + entry.data_len];
        Some((entry, bytes))
    }

    /// Borrow a 2D `Q8_0_G32` tensor directly from `mmap` with zero copies.
    pub fn tensor_q8_view(&self, name: &str) -> Result<CanonicalQ8G32View<'_>, TtsError> {
        let (entry, bytes) = self
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing tensor: {name}")))?;
        if entry.dtype != QuantDType::Q8_0G32 || entry.ndim != 2 {
            return Err(TtsError::InvalidModel(format!(
                "tensor {name} expected 2D Q8_0G32, got {:?} ndim={}",
                entry.dtype, entry.ndim
            )));
        }
        let n = entry.shape[0] as usize;
        let k = entry.shape[1] as usize;
        let gs = entry.group_size as usize;
        CanonicalQ8G32View::from_payload(bytes, n, k, gs).ok_or_else(|| {
            TtsError::InvalidModel(format!(
                "invalid Q8_0G32 payload for {name} (shape=[{n}, {k}], gs={gs}, bytes={})",
                bytes.len()
            ))
        })
    }

    /// Read a small `F32`, `F16`, or `BF16` tensor (e.g. norms & biases) into an owned `Vec<f32>`.
    pub fn tensor_f32_vec(&self, name: &str) -> Result<Vec<f32>, TtsError> {
        let (entry, bytes) = self
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing tensor: {name}")))?;
        let mut elems = 1usize;
        for d in 0..(entry.ndim as usize).min(4) {
            elems = elems.saturating_mul(entry.shape[d] as usize);
        }
        match entry.dtype {
            QuantDType::F32 => {
                if bytes.len() < elems * 4 {
                    return Err(TtsError::InvalidModel(format!("truncated F32 tensor {name}")));
                }
                let mut out = Vec::with_capacity(elems);
                for chunk in bytes[..elems * 4].chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(out)
            }
            QuantDType::F16 => {
                if bytes.len() < elems * 2 {
                    return Err(TtsError::InvalidModel(format!("truncated F16 tensor {name}")));
                }
                let mut out = Vec::with_capacity(elems);
                for chunk in bytes[..elems * 2].chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
                Ok(out)
            }
            QuantDType::Bf16 => {
                if bytes.len() < elems * 2 {
                    return Err(TtsError::InvalidModel(format!("truncated BF16 tensor {name}")));
                }
                let mut out = Vec::with_capacity(elems);
                for chunk in bytes[..elems * 2].chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
                Ok(out)
            }
            other => Err(TtsError::InvalidModel(format!(
                "tensor {name} has quantized dtype {other:?}, cannot decode as raw float vec"
            ))),
        }
    }

    /// Read the `pruned_id -> orig_id` vocabulary remap table from section 2.
    pub fn vocab_remap_ids(&self) -> Option<Vec<u32>> {
        let v = self.vocab.as_ref()?;
        let count = v.vocab_count as usize;
        let bytes = self.mmap.get(v.remap_offset..v.remap_offset + count * 4)?;
        let mut out = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Some(out)
    }

    /// Borrow the pruned tokenizer JSON bytes directly from section 2 of `mmap`.
    pub fn tokenizer_json_bytes(&self) -> Option<&[u8]> {
        let v = self.vocab.as_ref()?;
        self.mmap
            .get(v.tokenizer_json_offset..v.tokenizer_json_offset + v.tokenizer_json_len)
    }

    /// Borrow pre-baked `(K_bytes, V_bytes)` for a curated voice directly from `mmap`.
    pub fn voice_prefix_kv_bytes(&self, voice_id: &str) -> Option<(&PrefixKvEntry, &[u8], &[u8])> {
        let entry = self.prefix_kv.get(voice_id)?;
        let k = &self.mmap[entry.k_offset..entry.k_offset + entry.k_len];
        let v = &self.mmap[entry.v_offset..entry.v_offset + entry.v_len];
        Some((entry, k, v))
    }

    /// Build or zero-copy open the device-specific `.repack` cache for all `Q4_0G32` tensors
    /// in this `.qtts` container!
    pub fn open_or_build_repack_cache(
        &self,
        cache_dir: &Path,
        isa: IsaTier,
    ) -> Result<RepackCache, TtsError> {
        let mut sources = Vec::new();
        for t in &self.tensors {
            if t.dtype == QuantDType::Q4_0G32 && t.ndim == 2 {
                let payload = &self.mmap[t.data_offset..t.data_offset + t.data_len];
                sources.push(CanonicalQ4Source {
                    name: &t.name,
                    n: t.shape[0] as usize,
                    k: t.shape[1] as usize,
                    group_size: t.group_size as usize,
                    canonical_payload: payload,
                    bias_opt: None,
                });
            }
        }
        RepackCache::open_or_build(cache_dir, self.model_fingerprint, isa, &sources)
            .map_err(|e| TtsError::Internal(format!("repack cache error: {e}")))
    }
}

#[cfg(unix)]
unsafe fn libc_dup(fd: i32) -> i32 {
    extern "C" {
        fn dup(oldfd: i32) -> i32;
    }
    dup(fd)
}

fn checked_slice<'a>(
    buf: &'a [u8],
    offset: usize,
    len: usize,
    label: &str,
) -> Result<&'a [u8], TtsError> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| TtsError::InvalidModel(format!("overflow in section {label}")))?;
    if end > buf.len() {
        return Err(TtsError::InvalidModel(format!(
            "section {label} [{offset}..{end}] exceeds file length {}",
            buf.len()
        )));
    }
    Ok(&buf[offset..end])
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Standard IEEE 802.3 CRC32 (matches Python `zlib.crc32(...) & 0xFFFFFFFF`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_backward_compat_defaults_to_qwen3_tts() {
        let legacy_json = r#"{
            "model_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "preset": "qwen3-tts-12hz-1.7b",
            "sample_rate": 24000,
            "frame_rate_hz": 12.5,
            "num_codebooks": 16
        }"#;
        let meta: QttsMetadata = serde_json::from_str(legacy_json).expect("parse legacy meta");
        assert_eq!(meta.arch(), ModelArch::Qwen3Tts);
        assert_eq!(meta.model_arch, "qwen3_tts");
        assert!(meta.model_config.is_null());
    }

    #[test]
    fn metadata_parses_voxcpm15_with_embedded_config() {
        let vox_json = r#"{
            "model_arch": "voxcpm15",
            "model_id": "openbmb/VoxCPM1.5",
            "preset": "voxcpm-1.5",
            "sample_rate": 44100,
            "frame_rate_hz": 6.25,
            "num_codebooks": 0,
            "model_config": { "architecture": "voxcpm", "patch_size": 4 }
        }"#;
        let meta: QttsMetadata = serde_json::from_str(vox_json).expect("parse voxcpm meta");
        assert_eq!(meta.arch(), ModelArch::VoxCpm15);
        assert_eq!(meta.sample_rate, 44100);
        assert_eq!(meta.model_config["patch_size"], 4);
    }
}
