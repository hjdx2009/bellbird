//! Code2Wav convolution weights. Both formats use the original v1 file layout.
use super::packed::PackedTaps;
use super::{FloatWeightView, QttsContainer, QuantDType, TtsError, RESUNIT_DILATIONS};
use crate::qtts_format::crc32_ieee;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use voice_hal::ops::{has_arm_i8mm_w8a8, pack_b_w8_smmla};
use voice_hal::quant::f16_to_f32;

const HEADER: usize = 64;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// Precision requested at model load. A decoder never changes precision mid-stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Code2WavPrecision {
    /// Use the original floating-point path on every device.
    #[default]
    Fp16,
    /// Use W8A8 for eligible layers on i8mm devices with a working optional cache.
    Auto,
}

impl Code2WavPrecision {
    fn parse(value: &str) -> Self {
        match value.trim() {
            "1" | "true" | "on" | "auto" => Self::Auto,
            _ => Self::Fp16,
        }
    }

    pub(crate) fn from_env() -> Self {
        static SETTING: std::sync::OnceLock<Code2WavPrecision> = std::sync::OnceLock::new();
        *SETTING.get_or_init(|| Self::parse(&std::env::var("VOICE_C2W_INT8").unwrap_or_default()))
    }

    fn use_int8(self, available: bool) -> bool {
        self == Self::Auto && available
    }
}

/// FP16 is always available. Only map the additional file if Auto selected INT8.
pub struct Code2WavTapCache {
    fp16: TapFile,
    int8: Option<TapFile>,
}

impl Code2WavTapCache {
    /// Reports the original FP16 cache hit, independently of optional INT8 packing.
    pub fn was_cache_hit(&self) -> bool {
        self.fp16.hit
    }

    pub fn path(&self) -> &Path {
        &self.fp16.path
    }

    /// Number of eligible weight tensors present in the optional cache.
    pub fn int8_tensor_count(&self) -> usize {
        self.int8.as_ref().map_or(0, |f| f.index.len())
    }

    /// Use the process setting when no explicit policy was supplied.
    pub fn open_or_build(c: &QttsContainer, dir: &Path) -> Result<Self, TtsError> {
        Self::open_with_precision(c, dir, Code2WavPrecision::from_env())
    }

    /// Explicit per-model selection overrides the process environment.
    pub fn open_with_precision(
        c: &QttsContainer,
        dir: &Path,
        policy: Code2WavPrecision,
    ) -> Result<Self, TtsError> {
        Self::open(c, dir, policy, has_arm_i8mm_w8a8())
    }

    fn open(
        c: &QttsContainer,
        dir: &Path,
        policy: Code2WavPrecision,
        available: bool,
    ) -> Result<Self, TtsError> {
        fs::create_dir_all(dir).map_err(cache_error)?;
        let specs = collect_taps(c)?;
        let fp16 = TapFile::load(dir, c.model_fingerprint, &specs, Format::Fp16)?;
        let int8 = if policy.use_int8(available) && specs.iter().any(|s| s.supports(Format::Int8)) {
            match TapFile::load(dir, c.model_fingerprint, &specs, Format::Int8) {
                Ok(file) => Some(file),
                Err(_) => {
                    crate::diagnostics::log(|| {
                        "stage=code2wav i8_cache_error=1 fallback=fp16".to_string()
                    });
                    None
                }
            }
        } else {
            None
        };
        Ok(Self { fp16, int8 })
    }

    /// Return a validated, pre-transposed FP16 tensor in tap-major order.
    pub fn get_f16(&self, name: &str, expected: usize) -> Option<&[u16]> {
        let e = self.fp16.index.get(name)?;
        if e.elements != expected {
            return None;
        }
        let bytes = self.fp16.mmap.get(e.start..e.end)?;
        // SAFETY: u16 accepts all bit patterns. Reject misalignment or a partial word.
        let (head, data, tail) = unsafe { bytes.align_to::<u16>() };
        (head.is_empty() && tail.is_empty() && data.len() == expected).then_some(data)
    }

    pub(super) fn bind(
        &self,
        name: &str,
        cin: usize,
        cout: usize,
        kernel: usize,
    ) -> Option<PackedTaps<'_>> {
        let scales = cout.checked_mul(kernel)?;
        let elements = scales.checked_mul(cin)?;
        if let Some(taps) = self
            .int8
            .as_ref()
            .and_then(|f| f.get_int8(name, elements, scales))
        {
            return Some(taps);
        }
        self.get_f16(name, elements).map(PackedTaps::Fp16)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Fp16,
    Int8,
}

struct TapSpec<'a> {
    name: String,
    src: &'a [u16],
    cin: usize,
    cout: usize,
    kernel: usize,
    // Keep the v1 sets and tensor order stable across releases.
    kind: Kind,
}

impl TapSpec<'_> {
    fn supports(&self, format: Format) -> bool {
        match format {
            Format::Fp16 => !matches!(self.kind, Kind::Pointwise) && self.kernel > 1,
            Format::Int8 => {
                !matches!(self.kind, Kind::Final)
                    && self.cout >= 32
                    && self.cout % 8 == 0
                    && self.cin % 16 == 0
                    && self.cin <= i32::MAX as usize / (128 * 128)
            }
        }
    }

    fn signature(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(self.name.as_bytes());
        for n in [self.cout, self.cin, self.kernel] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        for i in [0, self.src.len() / 2, self.src.len() - 1] {
            out.extend_from_slice(&self.src[i].to_le_bytes());
        }
    }

    fn source_row(&self, oc: usize, ic: usize) -> usize {
        if matches!(self.kind, Kind::Transposed) {
            ic * self.cout + oc
        } else {
            oc * self.cin + ic
        }
    }
}

fn collect_taps(c: &QttsContainer) -> Result<Vec<TapSpec<'_>>, TtsError> {
    let root = "speech_tokenizer.decoder";
    let mut specs = Vec::new();
    let mut add = |name: String, kind: Kind| -> Result<(), TtsError> {
        let Some((entry, _)) = c.tensor_bytes(&name) else {
            return Ok(());
        };
        if entry.dtype != QuantDType::F16 || entry.ndim != 3 {
            return Ok(());
        }
        let view = FloatWeightView::from_qtts(c, &name)?;
        let Some(src) = view.as_f16_slice() else {
            return Ok(());
        };
        let transposed = matches!(kind, Kind::Transposed);
        let (cout, cin) = if transposed {
            (view.shape[1], view.shape[0])
        } else {
            (view.shape[0], view.shape[1])
        };
        let kernel = view.shape[2];
        if cin > 0 && cout > 0 && kernel > 0 {
            specs.push(TapSpec {
                name,
                src,
                cin,
                cout,
                kernel,
                kind,
            });
        }
        Ok(())
    };
    add(format!("{root}.pre_conv.conv.weight"), Kind::Regular)?;
    for u in 0..8 {
        let name = format!("{root}.upsample.{u}.0.conv.weight");
        if c.tensor_bytes(&name).is_none() {
            break;
        }
        add(name, Kind::Transposed)?;
    }
    add(format!("{root}.decoder.0.conv.weight"), Kind::Regular)?;
    let mut idx = 1;
    loop {
        let bp = format!("{root}.decoder.{idx}.block");
        let name = format!("{bp}.1.conv.weight");
        if c.tensor_bytes(&name).is_none() {
            break;
        }
        add(name, Kind::Transposed)?;
        for r in 2..2 + RESUNIT_DILATIONS.len() {
            add(format!("{bp}.{r}.conv1.conv.weight"), Kind::Regular)?;
            add(format!("{bp}.{r}.conv2.conv.weight"), Kind::Pointwise)?;
        }
        idx += 1;
    }
    add(
        format!("{root}.decoder.{}.conv.weight", idx + 1),
        Kind::Final,
    )?;
    Ok(specs)
}

enum Kind {
    Regular,
    Transposed,
    Pointwise,
    Final,
}

struct Entry {
    start: usize,
    end: usize,
    elements: usize,
    scales: std::ops::Range<usize>,
}

struct TapFile {
    path: PathBuf,
    mmap: Mmap,
    index: HashMap<String, Entry>,
    hit: bool,
}

fn cache_error(error: io::Error) -> TtsError {
    TtsError::Internal(format!("Code2Wav tap cache: {error}"))
}

fn overflow() -> TtsError {
    TtsError::InvalidModel("Code2Wav tap cache size overflow".into())
}

fn align(offset: usize) -> Result<usize, TtsError> {
    offset.checked_add(63).map(|n| n & !63).ok_or_else(overflow)
}

impl TapFile {
    fn get_int8(&self, name: &str, elements: usize, scales: usize) -> Option<PackedTaps<'_>> {
        let e = self.index.get(name)?;
        if e.elements != elements {
            return None;
        }
        let w = self.mmap.get(e.start..e.end)?;
        let sc = self.mmap.get(e.scales.clone())?;
        // SAFETY: all bit patterns are valid i8/f32. Both slices borrow this immutable mapping.
        let (_, weights, _) = unsafe { w.align_to::<i8>() };
        let (head, values, tail) = unsafe { sc.align_to::<f32>() };
        if !head.is_empty()
            || !tail.is_empty()
            || values.len() != scales
            || weights.len() != elements
        {
            return None;
        }
        Some(PackedTaps::Int8 {
            weights,
            scales: values,
        })
    }

    fn load(
        dir: &Path,
        fp: [u8; 16],
        specs: &[TapSpec<'_>],
        format: Format,
    ) -> Result<Self, TtsError> {
        let (key, magic, bytes) = match format {
            Format::Fp16 => ("taps", b"C2WTAP01", 2usize),
            Format::Int8 => ("i8p", b"C2WI8P01", 1usize),
        };
        let mut index = HashMap::new();
        let mut digest = Vec::new();
        let mut cursor = HEADER;
        let eligible = || specs.iter().filter(|s| s.supports(format));
        for spec in eligible() {
            spec.signature(&mut digest);
            let elements = spec.src.len();
            let start = align(cursor)?;
            let end = start
                .checked_add(elements.checked_mul(bytes).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
            let scales = if format == Format::Int8 {
                let pos = align(end)?;
                let size = (elements / spec.cin).checked_mul(4).ok_or_else(overflow)?;
                pos..pos.checked_add(size).ok_or_else(overflow)?
            } else {
                end..end
            };
            cursor = scales.end;
            index.insert(
                spec.name.clone(),
                Entry {
                    start,
                    end,
                    elements,
                    scales,
                },
            );
        }
        let total = align(cursor)?;
        let mut header = [0u8; HEADER];
        header[..8].copy_from_slice(magic);
        header[8..12].copy_from_slice(&1u32.to_le_bytes());
        header[12..16].copy_from_slice(&(index.len() as u32).to_le_bytes());
        header[16..32].copy_from_slice(&fp);
        header[32..40].copy_from_slice(&(total as u64).to_le_bytes());
        header[40..44].copy_from_slice(&crc32_ieee(&digest).to_le_bytes());
        let crc = crc32_ieee(&header[..60]);
        header[60..].copy_from_slice(&crc.to_le_bytes());
        let hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();
        let path = dir.join(format!("{hex}_c2w_{key}_v1.bin"));
        let (mmap, hit) = open_or_publish(&path, &header, total, |file| {
            let mut scratch = PackScratch::default();
            for spec in eligible() {
                let entry = &index[&spec.name];
                file.seek(SeekFrom::Start(entry.start as u64))?;
                match format {
                    Format::Fp16 => scratch.write_fp16(file, spec)?,
                    Format::Int8 => scratch.write_int8(file, spec, entry)?,
                }
            }
            Ok(())
        })
        .map_err(cache_error)?;
        Ok(Self {
            path,
            mmap,
            index,
            hit,
        })
    }
}

// Readers see either a complete old file or a complete new file, never an in-place rewrite.
fn open_or_publish(
    path: &Path,
    header: &[u8; HEADER],
    total: usize,
    write: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<(Mmap, bool)> {
    let try_open = || -> Option<Mmap> {
        let file = File::open(path).ok()?;
        if file.metadata().ok()?.len() != total as u64 {
            return None;
        }
        // SAFETY: writers in this cache only replace immutable files by rename.
        let map = unsafe { Mmap::map(&file).ok()? };
        (map.len() == total && map.get(..HEADER) == Some(header.as_slice())).then_some(map)
    };
    if let Some(map) = try_open() {
        return Ok((map, true));
    }
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.with_extension("lock"))?;
    lock.lock()?;
    if let Some(map) = try_open() {
        return Ok((map, true));
    }
    let seq = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    let mut file = File::options().create_new(true).write(true).open(&tmp)?;
    let result = (|| {
        file.write_all(header)?;
        write(&mut file)?;
        // The gaps between aligned payloads and final padding read as zero.
        file.set_len(total as u64)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if let Err(e) = result {
        let _ = fs::remove_file(tmp);
        return Err(e);
    }
    let map = try_open().ok_or_else(|| io::Error::other("cannot map new tap cache"))?;
    Ok((map, false))
}

#[derive(Default)]
struct PackScratch {
    fp16: Vec<u16>,
    row: Vec<f32>,
    tap: Vec<i8>,
    packed: Vec<i8>,
    scales: Vec<f32>,
}
impl PackScratch {
    fn write_fp16(&mut self, file: &mut File, s: &TapSpec<'_>) -> io::Result<()> {
        self.fp16.resize(s.src.len(), 0);
        let stride = s.cout * s.cin;
        for oc in 0..s.cout {
            for ic in 0..s.cin {
                let start = s.source_row(oc, ic) * s.kernel;
                for k in 0..s.kernel {
                    self.fp16[k * stride + oc * s.cin + ic] = s.src[start + k];
                }
            }
        }
        // SAFETY: initialized u16 words have no padding, and u8 has alignment one.
        file.write_all(unsafe { self.fp16.align_to::<u8>() }.1)
    }

    fn write_int8(&mut self, file: &mut File, s: &TapSpec<'_>, entry: &Entry) -> io::Result<()> {
        let stride = s.cout * s.cin;
        self.row.resize(s.cin, 0.);
        self.tap.resize(stride, 0);
        self.packed.resize(stride, 0);
        self.scales.resize(s.kernel * s.cout, 0.);
        for k in 0..s.kernel {
            for oc in 0..s.cout {
                let mut peak = 0f32;
                for (ic, v) in self.row.iter_mut().enumerate() {
                    *v = f16_to_f32(s.src[s.source_row(oc, ic) * s.kernel + k]);
                    peak = peak.max(v.abs());
                }
                let dst = &mut self.tap[oc * s.cin..(oc + 1) * s.cin];
                let scale = &mut self.scales[k * s.cout + oc];
                if peak > 1e-12 && peak.is_finite() {
                    *scale = peak / 127.;
                    let inv = 127. / peak;
                    for (q, &v) in dst.iter_mut().zip(&self.row) {
                        *q = (v * inv).round().clamp(-127., 127.) as i8;
                    }
                } else {
                    *scale = 0.;
                    dst.fill(0);
                }
            }
            pack_b_w8_smmla(s.cout, s.cin, &self.tap, &mut self.packed);
            // SAFETY: i8 and u8 have identical size and alignment.
            file.write_all(unsafe { self.packed.align_to::<u8>() }.1)?;
        }
        file.seek(SeekFrom::Start(entry.scales.start as u64))?;
        // SAFETY: initialized f32 values have no padding, and u8 has alignment one.
        file.write_all(unsafe { self.scales.align_to::<u8>() }.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn precision_is_explicit_and_hardware_gated() {
        for v in ["1", "on", "true", "auto"] {
            assert!(Code2WavPrecision::parse(v).use_int8(true));
            assert!(!Code2WavPrecision::parse(v).use_int8(false));
        }
        for v in ["", "off", "0", "unknown", "false"] {
            assert!(!Code2WavPrecision::parse(v).use_int8(true));
        }
    }
    #[test]
    fn failed_write_is_not_published_and_next_load_can_recover() {
        let dir = std::env::temp_dir().join(format!("bellbird-tap-write-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("probe.bin");
        let header = [42; HEADER];
        fs::write(&path, [7; 128]).unwrap();
        assert!(open_or_publish(&path, &header, 128, |_| Err(io::Error::other("test"))).is_err());
        assert_eq!(fs::read(&path).unwrap(), [7; 128]);
        let (m, hit) = open_or_publish(&path, &header, 128, |f| f.write_all(&[9; 32])).unwrap();
        assert!(!hit);
        assert_eq!(m[64..96], [9; 32]);
        assert_eq!(m[96..], [0; 32]);
        let (_, hit) =
            open_or_publish(&path, &header, 128, |_| panic!("unexpected rebuild")).unwrap();
        assert!(hit);
        drop(m);
        fs::remove_dir_all(dir).unwrap();
    }
}

// Exercise both policies in the same process without changing process-wide environment.
#[cfg(test)]
pub(super) fn check_policies(c: &QttsContainer, base: &Path) -> [Code2WavTapCache; 2] {
    let dir = base.join("explicit");
    let load = |policy, available| Code2WavTapCache::open(c, &dir, policy, available).unwrap();
    let fp = load(Code2WavPrecision::Fp16, true);
    assert!(!fp.was_cache_hit() && !fp.fp16.index.is_empty());
    let auto = load(Code2WavPrecision::Auto, false);
    assert!(auto.was_cache_hit() && auto.int8.is_none());
    let i8_path = fp.path().with_file_name(
        fp.path()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .replace("_taps_", "_i8p_"),
    );
    let lock = i8_path.with_extension("lock");
    assert!(!i8_path.exists() && !lock.exists());
    fs::create_dir(&lock).unwrap();
    let fallback = load(Code2WavPrecision::Auto, true);
    assert!(fallback.int8.is_none() && fallback.was_cache_hit());
    fs::remove_dir(&lock).unwrap();
    let fast = load(Code2WavPrecision::Auto, true);
    assert!(fast.int8_tensor_count() > 0 && i8_path.is_file());
    assert_eq!(load(Code2WavPrecision::Fp16, true).int8_tensor_count(), 0);
    assert!(load(Code2WavPrecision::Auto, true).int8.unwrap().hit);
    assert_eq!(fp.int8_tensor_count(), 0);
    [fp, fast]
}
