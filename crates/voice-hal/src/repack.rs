//! On-device ISA-specific `.repack` cache for device-independent `.qtts` weights.
//!
//! Architecture:
//! - `.qtts` ships ONE canonical device-independent weight layout (`Q4_0_G32`).
//! - On first launch on a device (e.g. Xiaomi 15 SM8750 `arm_i8mm` or SM8850 `arm_sme2`),
//!   `RepackCache::open_or_build` checks `<cache_dir>/<fingerprint>_<isa>.repack`.
//! - Cache hit: validates `QRPK0001` header + fingerprint + ISA tag and `mmap`s zero-copy (< 5ms).
//! - Cache miss: repacks all `Q4_0_G32` tensors using the device's optimal KleidiAI packer
//!   into a `.repack.tmp` file, syncs, atomically renames to `.repack`, and `mmap`s it.

use std::collections::HashMap;
use std::fs::{self, File};
#[cfg(not(unix))]
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(unix)]
use std::sync::Mutex;

use memmap2::Mmap;

use crate::arena::align_up;
use crate::kleidiai::{query_q4_layout, repack_q4_g32_into, KaiLayoutInfo, RepackedQ4View};
use crate::quant::CanonicalQ4G32;
use crate::topology::IsaTier;

pub const REPACK_MAGIC: &[u8; 8] = b"QRPK0001";
pub const REPACK_SCHEMA_VERSION: u32 = 1;
const REPACK_HEADER_BYTES: usize = 64;

/// Descriptor of a canonical `Q4_0_G32` tensor to be repacked into `.repack`.
pub struct CanonicalQ4Source<'a> {
    pub name: &'a str,
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    /// Raw `.qtts` canonical payload (`[scales_bf16 | pad64 | quants_qsu4]`).
    pub canonical_payload: &'a [u8],
    pub bias_opt: Option<&'a [f32]>,
}

#[derive(Debug, Clone)]
struct RepackTensorEntry {
    n: usize,
    k: usize,
    bl: usize,
    layout: KaiLayoutInfo,
    data_offset: usize,
    data_len: usize,
}

/// Zero-copy `mmap`-backed `.repack` cache ready for inference.
pub struct RepackCache {
    path: PathBuf,
    isa: IsaTier,
    model_fingerprint: [u8; 16],
    was_cache_hit: bool,
    mmap: Mmap,
    entries: HashMap<String, RepackTensorEntry>,
}

impl RepackCache {
    pub fn cache_file_path(
        cache_dir: &Path,
        model_fingerprint: &[u8; 16],
        isa: IsaTier,
    ) -> PathBuf {
        let hex = hex_16(model_fingerprint);
        cache_dir.join(format!("{hex}_{}_v{REPACK_SCHEMA_VERSION}.repack", isa.cache_tag()))
    }

    /// Open an existing validated `.repack` cache or build it atomically from canonical `.qtts` tensors.
    pub fn open_or_build<'a>(
        cache_dir: &Path,
        model_fingerprint: [u8; 16],
        isa: IsaTier,
        sources: &[CanonicalQ4Source<'a>],
    ) -> Result<Self, String> {
        fs::create_dir_all(cache_dir)
            .map_err(|e| format!("failed to create repack cache_dir {}: {e}", cache_dir.display()))?;
        let final_path = Self::cache_file_path(cache_dir, &model_fingerprint, isa);

        if final_path.exists() {
            if let Ok(opened) = Self::try_open_existing(&final_path, &model_fingerprint, isa, sources.len()) {
                return Ok(opened);
            }
            // Corrupt or stale cache: remove and rebuild cleanly.
            let _ = fs::remove_file(&final_path);
        }

        Self::build_and_open(&final_path, model_fingerprint, isa, sources)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn isa(&self) -> IsaTier {
        self.isa
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fingerprint
    }

    pub fn was_cache_hit(&self) -> bool {
        self.was_cache_hit
    }

    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    /// Zero-copy borrow of a repacked tensor directly from the `mmap`'d `.repack` file.
    pub fn get(&self, name: &str) -> Option<RepackedQ4View<'_>> {
        let e = self.entries.get(name)?;
        let slice = self.mmap.get(e.data_offset..e.data_offset + e.data_len)?;
        Some(RepackedQ4View {
            isa: self.isa,
            n: e.n,
            k: e.k,
            bl: e.bl,
            layout: e.layout,
            data: slice,
        })
    }

    fn try_open_existing(
        path: &Path,
        expected_fp: &[u8; 16],
        expected_isa: IsaTier,
        expected_count: usize,
    ) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        // Safety: `.repack` files are written atomically via temp+rename and never mutated in place.
        let mmap = unsafe { Mmap::map(&file).map_err(|e| e.to_string())? };
        if mmap.len() < REPACK_HEADER_BYTES {
            return Err("repack file too small".into());
        }
        if &mmap[0..8] != REPACK_MAGIC {
            return Err("repack magic mismatch".into());
        }
        let schema = read_u32_le(&mmap, 8);
        let isa_u32 = read_u32_le(&mmap, 12);
        let tensor_count = read_u32_le(&mmap, 16) as usize;
        let index_offset = read_u64_le(&mmap, 24) as usize;
        let index_len = read_u64_le(&mmap, 32) as usize;
        let expected_hash = read_u64_le(&mmap, 40);
        let mut fp = [0u8; 16];
        fp.copy_from_slice(&mmap[48..64]);

        if schema != REPACK_SCHEMA_VERSION
            || isa_u32 != expected_isa as u32
            || &fp != expected_fp
            || tensor_count != expected_count
        {
            return Err("repack header mismatch".into());
        }
        if index_offset + index_len > mmap.len() {
            return Err("repack index out of bounds".into());
        }
        let actual_hash = fnv1a_64(&mmap[index_offset..index_offset + index_len]);
        if actual_hash != expected_hash {
            return Err("repack index checksum mismatch".into());
        }

        let entries = parse_index(&mmap[index_offset..index_offset + index_len], tensor_count, mmap.len())?;
        Ok(Self {
            path: path.to_path_buf(),
            isa: expected_isa,
            model_fingerprint: fp,
            was_cache_hit: true,
            mmap,
            entries,
        })
    }

    fn build_and_open<'a>(
        final_path: &Path,
        model_fingerprint: [u8; 16],
        isa: IsaTier,
        sources: &[CanonicalQ4Source<'a>],
    ) -> Result<Self, String> {
        let mut index_buf = Vec::new();
        let mut entries_meta = Vec::with_capacity(sources.len());

        // Compute deterministic 64-byte aligned offsets for all repacked tensors
        let mut cursor = align_up(REPACK_HEADER_BYTES, 64);
        for src in sources {
            let layout = query_q4_layout(isa, src.n, src.k, src.group_size)?;
            let data_offset = cursor;
            let data_len = layout.packed_bytes;
            cursor = align_up(data_offset + data_len, 64);
            entries_meta.push((src, layout, data_offset, data_len));
        }
        let index_offset = cursor;

        for (src, layout, data_offset, data_len) in &entries_meta {
            let name_bytes = src.name.as_bytes();
            index_buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
            index_buf.extend_from_slice(name_bytes);
            index_buf.extend_from_slice(&(src.n as u64).to_le_bytes());
            index_buf.extend_from_slice(&(src.k as u64).to_le_bytes());
            index_buf.extend_from_slice(&(src.group_size as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.nr as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.kr as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.sr as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.n_step as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.rhs_packed_stride as u64).to_le_bytes());
            index_buf.extend_from_slice(&(*data_offset as u64).to_le_bytes());
            index_buf.extend_from_slice(&(*data_len as u64).to_le_bytes());
        }

        let index_hash = fnv1a_64(&index_buf);
        let tmp_path = final_path.with_extension("repack.tmp");
        let total_file_len = index_offset + index_buf.len();

        // Build 64-byte header
        let mut hdr = [0u8; REPACK_HEADER_BYTES];
        hdr[0..8].copy_from_slice(REPACK_MAGIC);
        hdr[8..12].copy_from_slice(&REPACK_SCHEMA_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&(isa as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&(sources.len() as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&(index_offset as u64).to_le_bytes());
        hdr[32..40].copy_from_slice(&(index_buf.len() as u64).to_le_bytes());
        hdr[40..48].copy_from_slice(&index_hash.to_le_bytes());
        hdr[48..64].copy_from_slice(&model_fingerprint);

        let write_result = Self::write_repack_file(
            &tmp_path,
            total_file_len,
            &hdr,
            isa,
            &entries_meta,
            index_offset,
            &index_buf,
        );
        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        fs::rename(&tmp_path, final_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            e.to_string()
        })?;

        let mut opened = Self::try_open_existing(final_path, &model_fingerprint, isa, sources.len())?;
        opened.was_cache_hit = false;
        Ok(opened)
    }

    #[cfg(unix)]
    fn write_repack_file<'a>(
        tmp_path: &Path,
        total_file_len: usize,
        hdr: &[u8; REPACK_HEADER_BYTES],
        isa: IsaTier,
        entries_meta: &[(&CanonicalQ4Source<'a>, KaiLayoutInfo, usize, usize)],
        index_offset: usize,
        index_buf: &[u8],
    ) -> Result<(), String> {
        let file = File::create(tmp_path)
            .map_err(|e| format!("failed to create {}: {e}", tmp_path.display()))?;
        // Pre-allocate exact file length so all 64-byte alignment padding gaps are zero-filled
        // and concurrent `pwrite` calls land at strictly disjoint deterministic offsets.
        file.set_len(total_file_len as u64)
            .map_err(|e| format!("failed to pre-allocate {}: {e}", tmp_path.display()))?;
        file.write_all_at(hdr, 0).map_err(|e| e.to_string())?;

        if !entries_meta.is_empty() {
            // Schedule largest tensors first (LPT) across available cores while writing each
            // tensor to its precomputed deterministic `data_offset`.
            let mut work_order: Vec<usize> = (0..entries_meta.len()).collect();
            work_order.sort_unstable_by(|&a, &b| entries_meta[b].3.cmp(&entries_meta[a].3));

            let num_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8)
                .min(entries_meta.len());

            let next_slot = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let first_err: Mutex<Option<String>> = Mutex::new(None);

            let run_worker = || {
                let mut scratch: Vec<u8> = Vec::new();
                let mut scales_tmp: Vec<u16> = Vec::new();
                loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let slot = next_slot.fetch_add(1, Ordering::Relaxed);
                    if slot >= work_order.len() {
                        break;
                    }
                    let (src, layout, data_offset, data_len) = entries_meta[work_order[slot]];
                    let res: Result<(), String> = (|| {
                        let (sc_bytes, q_bytes) = CanonicalQ4G32::split_payload(
                            src.canonical_payload,
                            src.n,
                            src.k,
                            src.group_size,
                        )
                        .ok_or_else(|| format!("canonical Q4 payload truncated for {}", src.name))?;

                        let num_scales = sc_bytes.len() / 2;
                        scales_tmp.clear();
                        scales_tmp.reserve(num_scales);
                        for chunk in sc_bytes.chunks_exact(2) {
                            scales_tmp.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                        }

                        if scratch.len() < data_len {
                            scratch.resize(data_len, 0);
                        }
                        repack_q4_g32_into(
                            isa,
                            src.n,
                            src.k,
                            src.group_size,
                            q_bytes,
                            &scales_tmp,
                            src.bias_opt,
                            &mut scratch[..data_len],
                        )?;
                        debug_assert_eq!(layout.packed_bytes, data_len);
                        file.write_all_at(&scratch[..data_len], data_offset as u64)
                            .map_err(|e| e.to_string())?;
                        Ok(())
                    })();

                    if let Err(err) = res {
                        failed.store(true, Ordering::Relaxed);
                        let mut guard = first_err.lock().expect("repack error lock");
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                        break;
                    }
                }
            };

            if num_workers <= 1 {
                run_worker();
            } else {
                std::thread::scope(|s| {
                    for _ in 0..num_workers {
                        s.spawn(run_worker);
                    }
                });
            }

            if let Some(err) = first_err.into_inner().expect("repack error unwrap") {
                return Err(err);
            }
        }

        file.write_all_at(index_buf, index_offset as u64)
            .map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    }

    #[cfg(not(unix))]
    fn write_repack_file<'a>(
        tmp_path: &Path,
        _total_file_len: usize,
        hdr: &[u8; REPACK_HEADER_BYTES],
        isa: IsaTier,
        entries_meta: &[(&CanonicalQ4Source<'a>, KaiLayoutInfo, usize, usize)],
        index_offset: usize,
        index_buf: &[u8],
    ) -> Result<(), String> {
        let mut file = File::create(tmp_path)
            .map_err(|e| format!("failed to create {}: {e}", tmp_path.display()))?;
        file.write_all(hdr).map_err(|e| e.to_string())?;

        let mut written = REPACK_HEADER_BYTES;
        let mut scratch = Vec::new();
        let mut scales_tmp: Vec<u16> = Vec::new();
        let zero_pad = [0u8; 64];

        for (src, layout, data_offset, data_len) in entries_meta {
            if written < *data_offset {
                let pad = *data_offset - written;
                file.write_all(&zero_pad[..pad]).map_err(|e| e.to_string())?;
                written += pad;
            }
            let (sc_bytes, q_bytes) =
                CanonicalQ4G32::split_payload(src.canonical_payload, src.n, src.k, src.group_size)
                    .ok_or_else(|| format!("canonical Q4 payload truncated for {}", src.name))?;

            let num_scales = sc_bytes.len() / 2;
            scales_tmp.clear();
            scales_tmp.reserve(num_scales);
            for chunk in sc_bytes.chunks_exact(2) {
                scales_tmp.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }

            if scratch.len() < *data_len {
                scratch.resize(*data_len, 0);
            }
            repack_q4_g32_into(
                isa,
                src.n,
                src.k,
                src.group_size,
                q_bytes,
                &scales_tmp,
                src.bias_opt,
                &mut scratch[..*data_len],
            )?;
            file.write_all(&scratch[..*data_len]).map_err(|e| e.to_string())?;
            written += *data_len;
            debug_assert_eq!(layout.packed_bytes, *data_len);
        }

        if written < index_offset {
            let pad = index_offset - written;
            file.write_all(&zero_pad[..pad]).map_err(|e| e.to_string())?;
        }
        file.write_all(index_buf).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn parse_index(
    buf: &[u8],
    expected_count: usize,
    file_len: usize,
) -> Result<HashMap<String, RepackTensorEntry>, String> {
    let mut entries = HashMap::with_capacity(expected_count);
    let mut pos = 0usize;
    for _ in 0..expected_count {
        if pos + 4 > buf.len() {
            return Err("truncated repack index name_len".into());
        }
        let name_len = read_u32_le(buf, pos) as usize;
        pos += 4;
        if pos + name_len + 80 > buf.len() {
            return Err("truncated repack index entry".into());
        }
        let name = std::str::from_utf8(&buf[pos..pos + name_len])
            .map_err(|_| "invalid utf8 in repack index")?
            .to_owned();
        pos += name_len;

        let n = read_u64_le(buf, pos) as usize;
        let k = read_u64_le(buf, pos + 8) as usize;
        let bl = read_u64_le(buf, pos + 16) as usize;
        let nr = read_u64_le(buf, pos + 24) as usize;
        let kr = read_u64_le(buf, pos + 32) as usize;
        let sr = read_u64_le(buf, pos + 40) as usize;
        let n_step = read_u64_le(buf, pos + 48) as usize;
        let rhs_packed_stride = read_u64_le(buf, pos + 56) as usize;
        let data_offset = read_u64_le(buf, pos + 64) as usize;
        let data_len = read_u64_le(buf, pos + 72) as usize;
        pos += 80;

        if data_offset + data_len > file_len {
            return Err(format!("repack tensor {name} out of bounds"));
        }

        entries.insert(
            name,
            RepackTensorEntry {
                n,
                k,
                bl,
                layout: KaiLayoutInfo {
                    packed_bytes: data_len,
                    nr,
                    kr,
                    sr,
                    n_step,
                    rhs_packed_stride,
                },
                data_offset,
                data_len,
            },
        );
    }
    Ok(entries)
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

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hex_16(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::StaticArena;
    use crate::kleidiai::KleidiCpuBackend;
    use crate::thread_pool::{ClusterRole, ClusterThreadPool};
    use crate::topology::DeviceProfile;

    #[test]
    fn online_repack_cache_miss_then_zero_copy_mmap_hit() {
        let profile = DeviceProfile::probe();
        let n = 64;
        let k = 128;
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32 * 0.07).sin()) * 0.5)
            .collect();
        let canonical = CanonicalQ4G32::quantize_from_f32(&weights, n, k, 32);
        let payload = canonical.to_payload_bytes();

        let tmp_dir = std::env::temp_dir().join(format!(
            "voice_hal_repack_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let fp = [0xABu8; 16];
        let sources = [CanonicalQ4Source {
            name: "cp.layer0.q_proj",
            n,
            k,
            group_size: 32,
            canonical_payload: &payload,
            bias_opt: None,
        }];

        // First open: cache miss -> builds `.repack`
        let cache1 = RepackCache::open_or_build(&tmp_dir, fp, profile.isa_tier, &sources)
            .expect("build repack cache");
        assert!(!cache1.was_cache_hit());
        assert_eq!(cache1.tensor_count(), 1);
        let view1 = cache1.get("cp.layer0.q_proj").expect("tensor present");

        // Run matmul directly on `mmap`'d repacked tensor
        let backend = KleidiCpuBackend::new(profile.isa_tier);
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
        let arena = StaticArena::new(64 * 1024);
        let lhs = vec![0.25f32; k];
        let mut out1 = vec![0.0f32; n];
        backend.matmul_q4_g32(&pool, &arena, 1, &lhs, view1, &mut out1);

        // Second open: instant cache hit!
        let cache2 = RepackCache::open_or_build(&tmp_dir, fp, profile.isa_tier, &sources)
            .expect("hit repack cache");
        assert!(cache2.was_cache_hit());
        let view2 = cache2.get("cp.layer0.q_proj").expect("tensor present on hit");
        let mut out2 = vec![0.0f32; n];
        backend.matmul_q4_g32(&pool, &arena, 1, &lhs, view2, &mut out2);
        assert_eq!(out1, out2);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn parallel_repack_multi_tensor_is_byte_deterministic_and_exact() {
        let profile = DeviceProfile::probe();
        // Mix varied tensor shapes (small and large) to exercise LPT work stealing across threads.
        let specs: Vec<(String, usize, usize)> = (0..16usize)
            .map(|idx| {
                let n = if idx % 3 == 0 { 128 } else { 48 };
                let k = if idx % 2 == 0 { 256 } else { 96 };
                (format!("layer{idx}.proj"), n, k)
            })
            .collect();

        let payloads: Vec<Vec<u8>> = specs
            .iter()
            .enumerate()
            .map(|(idx, (_, n, k))| {
                let weights: Vec<f32> = (0..n * k)
                    .map(|i| (((i + idx * 13) as f32 * 0.09).cos()) * 0.6)
                    .collect();
                CanonicalQ4G32::quantize_from_f32(&weights, *n, *k, 32).to_payload_bytes()
            })
            .collect();

        let sources: Vec<CanonicalQ4Source<'_>> = specs
            .iter()
            .zip(payloads.iter())
            .map(|((name, n, k), payload)| CanonicalQ4Source {
                name: name.as_str(),
                n: *n,
                k: *k,
                group_size: 32,
                canonical_payload: payload.as_slice(),
                bias_opt: None,
            })
            .collect();

        let tmp_dir1 = std::env::temp_dir().join(format!(
            "voice_hal_repack_par1_{}",
            std::process::id()
        ));
        let tmp_dir2 = std::env::temp_dir().join(format!(
            "voice_hal_repack_par2_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir1);
        let _ = fs::remove_dir_all(&tmp_dir2);
        let fp = [0x5Cu8; 16];

        let cache1 = RepackCache::open_or_build(&tmp_dir1, fp, profile.isa_tier, &sources)
            .expect("parallel repack build 1");
        let cache2 = RepackCache::open_or_build(&tmp_dir2, fp, profile.isa_tier, &sources)
            .expect("parallel repack build 2");

        assert_eq!(cache1.tensor_count(), specs.len());
        assert_eq!(cache2.tensor_count(), specs.len());

        // Entire `.repack` file bytes must be 100% deterministic across parallel runs!
        let bytes1 = fs::read(cache1.path()).expect("read repack 1");
        let bytes2 = fs::read(cache2.path()).expect("read repack 2");
        assert_eq!(bytes1, bytes2, "parallel repack output must be byte-for-byte deterministic");

        // Verify every tensor is readable and executes cleanly.
        let backend = KleidiCpuBackend::new(profile.isa_tier);
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));
        let arena = StaticArena::new(128 * 1024);
        for (name, n, k) in &specs {
            let v1 = cache1.get(name).expect("tensor in cache1");
            let v2 = cache2.get(name).expect("tensor in cache2");
            assert_eq!(v1.data, v2.data);
            let lhs = vec![0.15f32; *k];
            let mut out = vec![0.0f32; *n];
            backend.matmul_q4_g32(&pool, &arena, 1, &lhs, v1, &mut out);
            assert!(out.iter().all(|v| v.is_finite()));
        }

        let _ = fs::remove_dir_all(&tmp_dir1);
        let _ = fs::remove_dir_all(&tmp_dir2);
    }
}
