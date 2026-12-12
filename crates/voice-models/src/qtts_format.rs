//! Zero-copy `.qtts` (`QTTS0001` v1) canonical model container parser & `RepackCache` bridge.
//!
//! Matches `docs/QTTS_FORMAT.md` and `tools/qtts-packer` byte-for-byte.
//! Supports both `ModelSource::FilePath` and `ModelSource::MemoryMappedFd` (Android APK zero-copy).

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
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
const MAX_TENSORS: usize = 65_536;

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
            "voxcpm15" | "voxcpm1.5" | "voxcpm-1.5" | "voxcpm" | "voxcpm2" | "voxcpm2.0"
            | "voxcpm-2" => Self::VoxCpm15,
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

impl QttsTensorEntry {
    /// Check the exact canonical payload size before exposing any typed view.
    fn validate_layout(&self) -> Result<(), TtsError> {
        let invalid = || {
            TtsError::InvalidModel(format!(
                "invalid {:?} layout for {} (ndim={}, shape={:?}, group_size={}, bytes={})",
                self.dtype, self.name, self.ndim, self.shape, self.group_size, self.data_len
            ))
        };
        if !(1..=4).contains(&self.ndim) {
            return Err(invalid());
        }
        let mut elements = 1usize;
        for &dim in &self.shape[..usize::from(self.ndim)] {
            if dim == 0 {
                return Err(invalid());
            }
            elements = elements
                .checked_mul(checked_size(dim)?)
                .ok_or_else(size_error)?;
        }
        isize::try_from(elements).map_err(|_| size_error())?;
        let expected = match self.dtype {
            QuantDType::F32 | QuantDType::F16 | QuantDType::Bf16 => {
                if self.group_size != 0 {
                    return Err(invalid());
                }
                let width = if self.dtype == QuantDType::F32 { 4 } else { 2 };
                elements.checked_mul(width).ok_or_else(size_error)?
            }
            QuantDType::Q4_0G32 | QuantDType::Q8_0G32 => {
                if self.ndim != 2 || self.group_size != 32 || self.shape[1] % 32 != 0 {
                    return Err(invalid());
                }
                // BF16 scales, zero padding to 64 bytes, then packed quants.
                let scales = (elements / 32).checked_mul(2).ok_or_else(size_error)?;
                let quants_offset = scales.checked_add(63).ok_or_else(size_error)? & !63;
                let quants = if self.dtype == QuantDType::Q4_0G32 {
                    elements / 2
                } else {
                    elements
                };
                quants_offset.checked_add(quants).ok_or_else(size_error)?
            }
        };
        if expected != self.data_len {
            return Err(invalid());
        }
        Ok(())
    }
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
                map_asset(&file, 0, None)?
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
                    map_asset(&file, *offset, Some(*len))?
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
            return Err(TtsError::InvalidModel(
                "file smaller than 128B QTTS header".into(),
            ));
        }
        if &mmap[0..8] != QTTS_MAGIC {
            return Err(TtsError::InvalidModel(
                "invalid QTTS magic (expected QTTS0001)".into(),
            ));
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

        let expected_crc = read_u32_le(&mmap, 100);
        let actual_crc = crc32_ieee(&mmap[0..100]);
        if actual_crc != expected_crc {
            return Err(TtsError::InvalidModel(format!(
                "QTTS header CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )));
        }

        // All four index sections precede the aligned payload area. Empty optional
        // sections have zero offsets in existing v1 containers.
        let mut end = QTTS_HEADER_LEN;
        let mut section = |field, label| {
            let range = read_region(&mmap, &mmap, field, end, label)?;
            if !range.is_empty() {
                end = range.end;
            }
            Ok::<_, TtsError>(range)
        };
        let meta = section(32, "metadata")?;
        let vocab_range = section(48, "vocab")?;
        let prefix = section(64, "prefix_kv")?;
        let index = section(80, "tensor_index")?;
        let tensor_count = checked_size(read_u32_le(&mmap, 96).into())?;
        // Every index record requires a u32 name length and 56 fixed bytes.
        if tensor_count > MAX_TENSORS || tensor_count > index.len() / 60 {
            return Err(TtsError::InvalidModel(format!(
                "invalid tensor_count {tensor_count}"
            )));
        }

        let metadata: QttsMetadata = serde_json::from_slice(&mmap[meta])
            .map_err(|e| TtsError::InvalidModel(format!("invalid metadata JSON: {e}")))?;

        let vocab = if vocab_range.is_empty() {
            None
        } else {
            let mut bytes = &mmap[vocab_range.clone()];
            let header = take(&mut bytes, 16, "vocab header")?;
            let vocab_count = read_u32_le(header, 0);
            let orig_vocab_size = read_u32_le(header, 4);
            let tokenizer_json_len = checked_size(read_u32_le(header, 8).into())?;
            let remap_bytes = checked_size(vocab_count.into())?
                .checked_mul(4)
                .ok_or_else(size_error)?;
            take(&mut bytes, remap_bytes, "vocab remap")?;
            take(&mut bytes, tokenizer_json_len, "tokenizer JSON")?;
            let remap_offset = vocab_range.start.checked_add(16).ok_or_else(size_error)?;
            Some(QttsVocabSummary {
                vocab_count,
                orig_vocab_size,
                remap_offset,
                tokenizer_json_offset: remap_offset
                    .checked_add(remap_bytes)
                    .ok_or_else(size_error)?,
                tokenizer_json_len,
            })
        };

        let mut payloads = Vec::with_capacity(tensor_count);
        let mut prefix_kv = HashMap::new();
        if !prefix.is_empty() {
            let mut bytes = &mmap[prefix];
            let voice_count = read_u32_le(take(&mut bytes, 8, "prefix_kv header")?, 0);
            for _ in 0..voice_count {
                let voice_id = read_name(&mut bytes, "voice_id")?;
                let entry = take(&mut bytes, 52, "prefix_kv entry")?;
                let kv_dtype_raw = read_u16_le(entry, 16);
                let kv_dtype = QuantDType::from_u16(kv_dtype_raw).ok_or_else(|| {
                    TtsError::InvalidModel(format!("unknown prefix_kv dtype {kv_dtype_raw}"))
                })?;
                let k = read_region(&mmap, entry, 20, end, "prefix_kv.k")?;
                let v = read_region(&mmap, entry, 36, end, "prefix_kv.v")?;
                if k.is_empty() || v.is_empty() || prefix_kv.contains_key(&voice_id) {
                    return Err(TtsError::InvalidModel(format!(
                        "invalid prefix_kv for {voice_id}"
                    )));
                }
                prefix_kv.insert(
                    voice_id.clone(),
                    PrefixKvEntry {
                        voice_id,
                        num_layers: read_u32_le(entry, 0),
                        prefix_len: read_u32_le(entry, 4),
                        num_kv_heads: read_u32_le(entry, 8),
                        head_dim: read_u32_le(entry, 12),
                        kv_dtype,
                        k_offset: k.start,
                        k_len: k.len(),
                        v_offset: v.start,
                        v_len: v.len(),
                    },
                );
                payloads.extend([k, v]);
            }
        }

        let mut bytes = &mmap[index];
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut tensor_by_name = HashMap::with_capacity(tensor_count);
        for i in 0..tensor_count {
            let name = read_name(&mut bytes, "tensor name")?;
            if tensor_by_name.insert(name.clone(), i).is_some() {
                return Err(TtsError::InvalidModel(format!("duplicate tensor {name}")));
            }
            let entry = take(&mut bytes, 56, "tensor_index entry")?;
            let dtype_raw = read_u16_le(entry, 2);
            let dtype = QuantDType::from_u16(dtype_raw).ok_or_else(|| {
                TtsError::InvalidModel(format!("unknown tensor dtype {dtype_raw} for {name}"))
            })?;
            let data = read_region(&mmap, entry, 40, end, &name)?;
            let tensor = QttsTensorEntry {
                name,
                module: TensorModule::from_u16(read_u16_le(entry, 0)),
                dtype,
                group_size: read_u16_le(entry, 4),
                ndim: read_u16_le(entry, 6),
                shape: [
                    read_u64_le(entry, 8),
                    read_u64_le(entry, 16),
                    read_u64_le(entry, 24),
                    read_u64_le(entry, 32),
                ],
                data_offset: data.start,
                data_len: data.len(),
            };
            tensor.validate_layout()?;
            payloads.push(data);
            tensors.push(tensor);
        }
        if !bytes.is_empty() {
            return Err(TtsError::InvalidModel("trailing tensor index data".into()));
        }
        payloads.sort_unstable_by_key(|range| range.start);
        if payloads.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(TtsError::InvalidModel("overlapping QTTS payloads".into()));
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
        let entry = self.tensors.get(idx)?;
        let bytes = self
            .mmap
            .get(entry.data_offset..entry.data_offset.checked_add(entry.data_len)?)?;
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
        let n = checked_size(entry.shape[0])?;
        let k = checked_size(entry.shape[1])?;
        let gs = usize::from(entry.group_size);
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
        entry.validate_layout()?;
        let width = match entry.dtype {
            QuantDType::F32 => 4,
            QuantDType::F16 | QuantDType::Bf16 => 2,
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} has quantized dtype {other:?}, cannot decode as raw float vec"
                )))
            }
        };
        let mut out = Vec::new();
        out.try_reserve_exact(bytes.len() / width)
            .map_err(|_| size_error())?;
        for chunk in bytes.chunks_exact(width) {
            out.push(if width == 4 {
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
            } else {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if entry.dtype == QuantDType::F16 {
                    f16_to_f32(bits)
                } else {
                    bf16_to_f32(bits)
                }
            });
        }
        Ok(out)
    }

    /// Read the `pruned_id -> orig_id` vocabulary remap table from section 2.
    pub fn vocab_remap_ids(&self) -> Option<Vec<u32>> {
        let v = self.vocab.as_ref()?;
        let count = usize::try_from(v.vocab_count).ok()?;
        let bytes = self
            .mmap
            .get(v.remap_offset..v.remap_offset.checked_add(count.checked_mul(4)?)?)?;
        let mut out = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Some(out)
    }

    /// Borrow the pruned tokenizer JSON bytes directly from section 2 of `mmap`.
    pub fn tokenizer_json_bytes(&self) -> Option<&[u8]> {
        let v = self.vocab.as_ref()?;
        self.mmap.get(
            v.tokenizer_json_offset..v.tokenizer_json_offset.checked_add(v.tokenizer_json_len)?,
        )
    }

    /// Borrow pre-baked `(K_bytes, V_bytes)` for a curated voice directly from `mmap`.
    pub fn voice_prefix_kv_bytes(&self, voice_id: &str) -> Option<(&PrefixKvEntry, &[u8], &[u8])> {
        let entry = self.prefix_kv.get(voice_id)?;
        let k = self
            .mmap
            .get(entry.k_offset..entry.k_offset.checked_add(entry.k_len)?)?;
        let v = self
            .mmap
            .get(entry.v_offset..entry.v_offset.checked_add(entry.v_len)?)?;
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
                t.validate_layout()?;
                let end = t
                    .data_offset
                    .checked_add(t.data_len)
                    .ok_or_else(size_error)?;
                let payload = self.mmap.get(t.data_offset..end).ok_or_else(size_error)?;
                sources.push(CanonicalQ4Source {
                    name: &t.name,
                    n: checked_size(t.shape[0])?,
                    k: checked_size(t.shape[1])?,
                    group_size: usize::from(t.group_size),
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

fn map_asset(file: &File, offset: u64, requested_len: Option<u64>) -> Result<Mmap, TtsError> {
    // File::metadata is the standard library's descriptor-based fstat wrapper on Unix.
    // Query the owned (duplicated) descriptor so a path replacement cannot change the file.
    let file_size = file
        .metadata()
        .map_err(|e| TtsError::InvalidModel(format!("cannot stat model file: {e}")))?
        .len();
    let len = requested_len.unwrap_or(file_size);
    let end = offset.checked_add(len).ok_or_else(size_error)?;
    if len == 0 || end > file_size {
        return Err(TtsError::InvalidModel(format!(
            "invalid QTTS mapping [{offset}..{end}] for file size {file_size}"
        )));
    }
    let len = checked_size(len)?;
    // Safety: the requested extent exists and model assets must remain immutable
    // for the lifetime of the mapping. The packer publishes by atomic replacement.
    unsafe { MmapOptions::new().offset(offset).len(len).map(file) }
        .map_err(|e| TtsError::InvalidModel(format!("mmap failed at offset {offset}: {e}")))
}

fn size_error() -> TtsError {
    TtsError::InvalidModel("QTTS size or offset overflow".into())
}

fn checked_size(value: u64) -> Result<usize, TtsError> {
    let size = usize::try_from(value).map_err(|_| size_error())?;
    isize::try_from(size).map_err(|_| size_error())?;
    Ok(size)
}

/// Read an offset/length pair from a fixed-size record already checked by the caller.
fn read_region(
    mmap: &[u8],
    record: &[u8],
    field: usize,
    minimum: usize,
    label: &str,
) -> Result<Range<usize>, TtsError> {
    let offset = checked_size(read_u64_le(record, field))?;
    let len = checked_size(read_u64_le(record, field + 8))?;
    let end = offset.checked_add(len).ok_or_else(size_error)?;
    if offset % 64 != 0 || (len != 0 && offset < minimum) || end > mmap.len() {
        return Err(TtsError::InvalidModel(format!(
            "invalid {label} range [{offset}..{end}]"
        )));
    }
    Ok(offset..end)
}

/// Advance only after confirming that the complete field fits in this section.
fn take<'a>(bytes: &mut &'a [u8], len: usize, label: &str) -> Result<&'a [u8], TtsError> {
    let (field, rest) = bytes
        .split_at_checked(len)
        .ok_or_else(|| TtsError::InvalidModel(format!("truncated {label}")))?;
    *bytes = rest;
    Ok(field)
}

fn read_name(bytes: &mut &[u8], label: &str) -> Result<String, TtsError> {
    let len = checked_size(read_u32_le(take(bytes, 4, label)?, 0).into())?;
    let name = take(bytes, len, label)?;
    std::str::from_utf8(name)
        .map(str::to_owned)
        .map_err(|_| TtsError::InvalidModel(format!("invalid UTF-8 {label}")))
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

    const INDEX: usize = 256;
    const FIRST: usize = INDEX + 8; // u32 length + four-byte name

    fn seal_header(bytes: &mut [u8]) {
        let crc = crc32_ieee(&bytes[..100]);
        bytes[100..104].copy_from_slice(&crc.to_le_bytes());
    }

    fn fixture() -> Vec<u8> {
        let mut bytes = vec![0; 608];
        let meta =
            br#"{"model_id":"tiny","preset":"test","sample_rate":24000,"frame_rate_hz":12.5}"#;
        bytes[..8].copy_from_slice(QTTS_MAGIC);
        bytes[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
        bytes[16..32].fill(42); // v1 fingerprints are opaque to the reader.
        bytes[32..40].copy_from_slice(&128u64.to_le_bytes());
        bytes[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        bytes[80..88].copy_from_slice(&(INDEX as u64).to_le_bytes());
        bytes[88..96].copy_from_slice(&128u64.to_le_bytes());
        bytes[96..100].copy_from_slice(&2u32.to_le_bytes());
        bytes[128..128 + meta.len()].copy_from_slice(meta);
        for (off, name, dtype, start, len) in [
            (INDEX, b"proj", 4u16, 384u64, 80u64),
            (INDEX + 64, b"head", 3, 512, 96),
        ] {
            let entry = &mut bytes[off..off + 64];
            entry[..4].copy_from_slice(&4u32.to_le_bytes());
            entry[4..8].copy_from_slice(name);
            entry[10..12].copy_from_slice(&dtype.to_le_bytes());
            entry[12..14].copy_from_slice(&32u16.to_le_bytes());
            entry[14..16].copy_from_slice(&2u16.to_le_bytes());
            entry[16..24].copy_from_slice(&1u64.to_le_bytes());
            entry[24..32].copy_from_slice(&32u64.to_le_bytes());
            entry[48..56].copy_from_slice(&start.to_le_bytes());
            entry[56..64].copy_from_slice(&len.to_le_bytes());
        }
        seal_header(&mut bytes);
        bytes
    }

    fn parse(bytes: &[u8]) -> Result<QttsContainer, TtsError> {
        let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        map.copy_from_slice(bytes);
        QttsContainer::from_mmap(map.make_read_only().unwrap())
    }

    fn reject(bytes: &[u8]) {
        assert!(matches!(parse(bytes), Err(TtsError::InvalidModel(_))));
    }

    #[test]
    fn legacy_v1_quantized_payloads_are_readable() {
        let model = parse(&fixture()).unwrap();
        assert_eq!(model.model_fingerprint, [42; 16]);
        assert_eq!(model.tensor_bytes("proj").unwrap().1.len(), 80);
        assert!(model.tensor_q8_view("head").is_ok());
    }

    #[test]
    fn rejects_corrupt_header_and_truncation() {
        let mut bytes = fixture();
        for len in [1, 127, 128, INDEX, 607] {
            reject(&bytes[..len]);
        }
        bytes[16] ^= 1;
        reject(&bytes);
        bytes[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
        seal_header(&mut bytes);
        reject(&bytes);
    }

    #[test]
    fn rejects_excessive_tensor_count_before_allocation() {
        let mut bytes = fixture();
        for count in [3u32, 65_537, u32::MAX] {
            bytes[96..100].copy_from_slice(&count.to_le_bytes());
            seal_header(&mut bytes);
            reject(&bytes);
        }
    }

    #[test]
    fn rejects_duplicate_and_truncated_names() {
        let mut bytes = fixture();
        bytes[INDEX + 68..INDEX + 72].copy_from_slice(b"proj");
        reject(&bytes);
        bytes[INDEX..INDEX + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        reject(&bytes);
    }

    #[test]
    fn rejects_overflowing_dimensions_and_byte_lengths() {
        for (rows, cols) in [(u64::MAX, 32u64), (1 << 60, 32), (0, 32), (1, 33)] {
            let mut bytes = fixture();
            bytes[FIRST + 8..FIRST + 16].copy_from_slice(&rows.to_le_bytes());
            bytes[FIRST + 16..FIRST + 24].copy_from_slice(&cols.to_le_bytes());
            reject(&bytes);
        }
        let mut bytes = fixture();
        bytes[FIRST + 2..FIRST + 6].fill(0); // F32, no groups
        bytes[FIRST + 8..FIRST + 16].copy_from_slice(&(1u64 << 57).to_le_bytes());
        reject(&bytes); // 2^62 elements times four bytes
    }

    #[test]
    fn rejects_invalid_rank_group_and_payload_ranges() {
        for (field, value) in [(6, 0u16), (6, 5), (4, 0), (4, 16), (4, 64)] {
            let mut bytes = fixture();
            bytes[FIRST + field..FIRST + field + 2].copy_from_slice(&value.to_le_bytes());
            reject(&bytes);
        }
        for (field, value) in [
            (40, 128u64),
            (40, 385),
            (40, 448),
            (40, 576),
            (40, u64::MAX),
            (48, 79),
            (48, 81),
            (48, u64::MAX),
            (64 + 48, 95),
        ] {
            let mut bytes = fixture();
            bytes[FIRST + field..FIRST + field + 8].copy_from_slice(&value.to_le_bytes());
            reject(&bytes);
        }
    }

    #[cfg(unix)]
    #[test]
    fn fd_extent_checked_before_mapping_and_original_fd_preserved() {
        use std::io::Write;
        use std::os::fd::AsRawFd;

        let path = std::env::temp_dir().join(format!("qtts-fd-{}", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        let bytes = fixture();
        let len = bytes.len() as u64;
        file.write_all(&[0; 12]).unwrap(); // non-page-aligned APK asset
        file.write_all(&bytes).unwrap();
        let open = |offset, len| {
            QttsContainer::open(&ModelSource::MemoryMappedFd {
                fd: file.as_raw_fd(),
                offset,
                len,
            })
        };
        for (offset, size) in [(12, 0), (12, len + 1), (u64::MAX, len), (12, u64::MAX)] {
            assert!(matches!(open(offset, size), Err(TtsError::InvalidModel(_))));
        }
        assert_eq!(open(12, len).unwrap().tensors.len(), 2);
        file.set_len(12 + len - 1).unwrap();
        assert!(matches!(open(12, len), Err(TtsError::InvalidModel(_))));
        assert_eq!(file.metadata().unwrap().len(), 12 + len - 1);
    }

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
