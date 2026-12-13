//! Directed audiobook demo renderer (`voice-cli render-demo`).
//!
//! Exercises the exact production VoxCPM2 2.0B (Full-NPU / KleidiAI) + System 1 Q8
//! Prosody Director pipeline to synthesize synchronized multi-line listening demos,
//! outputting 24 kHz WAV audio plus ground-truth per-line timestamps, waveform peaks,
//! and actual `ProsodyDecision` logs for `site/player.js`.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{json, Value};
use voice_contract::{
    CancelToken, ModelSource, ProsodyControlIntent, ProsodyDecision, ProsodyDecisionSource,
    ProsodyIntensity, ProsodyMode, ProsodyRequest, ProsodyResolver, SynthesisRequest, ThermalLevel,
    AUDIO_BYTES_PER_SAMPLE, AUDIO_SAMPLE_RATE,
};
use voice_engine::prosody as svc_prosody;
use voice_hal::DeviceProfile;
use voice_models::runtime::subgraph::{HtpOffloadConfig, PerfHint};
use voice_models::runtime::{ModelLoadConfig, VocoderPrecision};
use voice_models::voxcpm15::VoxCpm15Pipeline;
use voice_models::VoicePipeline;

struct TrackSpec {
    id: String,
    lang: String,
    voice_design: Option<String>,
    anchor_text: Option<String>,
    rate: Option<f32>,
    lines: Vec<String>,
    line_controls: Vec<Option<String>>,
}

fn parse_tracks_manifest(text: &str) -> Vec<TrackSpec> {
    let val: Value = serde_json::from_str(text).expect("parse manifest json");
    val.as_array()
        .expect("manifest must be a JSON array")
        .iter()
        .map(|item| {
            let lines: Vec<String> = item["lines"]
                .as_array()
                .expect("track.lines")
                .iter()
                .map(|s| s.as_str().expect("line string").to_string())
                .collect();
            let line_controls: Vec<Option<String>> = item["line_controls"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_else(|| vec![None; lines.len()]);
            TrackSpec {
                id: item["id"].as_str().expect("track.id").to_string(),
                lang: item["lang"].as_str().expect("track.lang").to_string(),
                voice_design: item["voice_design"].as_str().map(str::to_string),
                anchor_text: item["anchor_text"].as_str().map(str::to_string),
                rate: item["rate"].as_f64().map(|v| v as f32),
                lines,
                line_controls,
            }
        })
        .collect()
}

struct RecordingResolver {
    inner: Arc<dyn ProsodyResolver>,
    last: Arc<Mutex<Option<ProsodyDecision>>>,
}

impl ProsodyResolver for RecordingResolver {
    fn resolve(&self, req: &ProsodyRequest<'_>) -> Option<ProsodyDecision> {
        let dec = self.inner.resolve(req);
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = dec.clone();
        dec
    }

    fn prefetch(&self, req: &ProsodyRequest<'_>) {
        self.inner.prefetch(req);
    }
}

fn flag_str(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn collect_stream_pcm_i16(mut stream: Box<dyn voice_models::PcmStream>) -> Vec<i16> {
    let mut out = Vec::new();
    let mut buf = vec![0u8; 9600];
    while let Some(meta) = stream.read_pcm_into(&mut buf).expect("read_pcm_into") {
        let n = meta.bytes_written as usize;
        for &pair in buf[..n].as_chunks::<2>().0 {
            out.push(i16::from_le_bytes(pair));
        }
        if meta.is_final {
            break;
        }
    }
    out
}

fn trim_edge_silence(pcm: &[i16], pad_samples: usize) -> &[i16] {
    let thresh: i16 = 180;
    let first = pcm.iter().position(|&s| s.saturating_abs() > thresh);
    let last = pcm.iter().rposition(|&s| s.saturating_abs() > thresh);
    match (first, last) {
        (Some(a), Some(b)) if b >= a => {
            let start = a.saturating_sub(pad_samples);
            let end = (b + 1 + pad_samples).min(pcm.len());
            &pcm[start..end]
        }
        _ => pcm,
    }
}

fn compute_peaks_126(pcm: &[i16]) -> Vec<u32> {
    const BARS: usize = 126;
    if pcm.is_empty() {
        return vec![10; BARS];
    }
    let mut raw = Vec::with_capacity(BARS);
    let mut max_rms = 1e-6f64;
    for i in 0..BARS {
        let start = i * pcm.len() / BARS;
        let end = ((i + 1) * pcm.len() / BARS).max(start + 1).min(pcm.len());
        let mut sum_sq = 0.0f64;
        for &s in &pcm[start..end] {
            let v = s as f64 / 32768.0;
            sum_sq += v * v;
        }
        let rms = (sum_sq / (end - start) as f64).sqrt();
        if rms > max_rms {
            max_rms = rms;
        }
        raw.push(rms);
    }
    raw.into_iter()
        .map(|r| {
            let norm = (r / max_rms).powf(0.75);
            (10.0 + norm * 75.0).round().clamp(10.0, 85.0) as u32
        })
        .collect()
}

fn write_wav_i16(path: &Path, pcm: &[i16], sample_rate: u32) -> std::io::Result<()> {
    let data_bytes = (pcm.len() * AUDIO_BYTES_PER_SAMPLE) as u32;
    let mut f = File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_bytes).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    let mut raw = Vec::with_capacity(pcm.len() * 2);
    for &s in pcm {
        raw.extend_from_slice(&s.to_le_bytes());
    }
    f.write_all(&raw)?;
    Ok(())
}

fn source_label(src: ProsodyDecisionSource) -> &'static str {
    match src {
        ProsodyDecisionSource::AutoModel => "model",
        ProsodyDecisionSource::Rules => "rule",
        ProsodyDecisionSource::Fallback => "fallback",
        ProsodyDecisionSource::ManualOverride => "manual",
    }
}

pub fn run(args: &[String]) {
    let qtts_path = flag_str(args, "--qtts").expect("--qtts required");
    let repack_dir = flag_str(args, "--repack-dir").expect("--repack-dir required");
    let manifest_path = flag_str(args, "--manifest").expect("--manifest required");
    let out_dir = PathBuf::from(flag_str(args, "--out-dir").expect("--out-dir required"));
    let plugin_dir = flag_str(args, "--plugin-dir").map(PathBuf::from);
    let prosody_qtts = flag_str(args, "--prosody-qtts");
    let intensity = match flag_str(args, "--prosody-intensity")
        .unwrap_or_else(|| "dramatic".to_string())
        .as_str()
    {
        "subtle" => ProsodyIntensity::Subtle,
        "standard" => ProsodyIntensity::Standard,
        _ => ProsodyIntensity::Dramatic,
    };

    std::fs::create_dir_all(&out_dir).expect("create out_dir");
    let tracks = parse_tracks_manifest(
        &std::fs::read_to_string(&manifest_path).expect("read manifest json"),
    );

    let profile = DeviceProfile::probe();
    let mut load_cfg = ModelLoadConfig {
        vocoder_precision: Some(VocoderPrecision::Auto),
        htp: HtpOffloadConfig {
            plugin_dir,
            initial_perf_hint: PerfHint::Sustained,
            enable_locenc: true,
            enable_lm: true,
            enable_batch4: Some(false),
            ..HtpOffloadConfig::default()
        },
    };
    if load_cfg.htp.plugin_dir.is_none() {
        load_cfg.htp.enable_lm = false;
        load_cfg.htp.enable_locenc = false;
    }

    let t0 = Instant::now();
    let pipeline = VoxCpm15Pipeline::load_with_config(
        &ModelSource::FilePath(qtts_path.clone()),
        Path::new(&repack_dir),
        profile.clone(),
        &load_cfg,
    )
    .expect("load VoxCpm15Pipeline");
    println!(
        "[render-demo] loaded VoxCPM2 in {:.1}ms | htp_active={}",
        t0.elapsed().as_secs_f64() * 1000.0,
        pipeline.is_htp_active()
    );

    let last_decision = Arc::new(Mutex::new(None::<ProsodyDecision>));
    let resolver: Option<Arc<dyn ProsodyResolver>> = if let Some(pq) = prosody_qtts {
        let mgr = svc_prosody::global_prosody();
        mgr.set_config(ProsodyMode::AutoModel, intensity);
        let t_p = Instant::now();
        mgr.load_from_source(
            ModelSource::FilePath(pq.clone()),
            Some(pq.clone()),
            profile.clone(),
        )
        .expect("load prosody director");
        println!(
            "[render-demo] loaded Prosody Director ({pq}) in {:.1}ms | intensity={intensity:?}",
            t_p.elapsed().as_secs_f64() * 1000.0
        );
        Some(Arc::new(RecordingResolver {
            inner: svc_prosody::service_resolver(),
            last: Arc::clone(&last_decision),
        }))
    } else {
        None
    };

    let default_voice_id = pipeline
        .list_voices()
        .first()
        .map(|v| v.voice_id.clone())
        .unwrap_or_else(|| "voxcpm_default".into());

    for track in &tracks {
        println!("\n=== Rendering track `{}` ({}) ===", track.id, track.lang);
        let rate = track.rate.unwrap_or(1.0);
        let voice_id = if let (Some(desc), Some(anchor_text)) =
            (track.voice_design.as_deref(), track.anchor_text.as_deref())
        {
            let t_a = Instant::now();
            let anchor_stream = pipeline
                .synthesize_stream_with_intent(
                    SynthesisRequest {
                        text: anchor_text.to_string(),
                        voice_id: default_voice_id.clone(),
                        speech_rate: 1.0,
                    },
                    ProsodyControlIntent::ManualOverride(Some(desc.to_string())),
                    None,
                    CancelToken::new(),
                    ThermalLevel::None,
                )
                .expect("anchor synthesize");
            let raw_anchor = collect_stream_pcm_i16(anchor_stream);
            let trimmed_anchor = trim_edge_silence(&raw_anchor, 1200);
            let anchor_cancel = CancelToken::new();
            let meta = pipeline
                .create_voice_from_pcm(
                    &format!("demo_{}", track.id),
                    trimmed_anchor,
                    AUDIO_SAMPLE_RATE,
                    Some(&track.lang),
                    &anchor_cancel,
                )
                .expect("create_voice_from_pcm anchor");
            println!(
                "  [anchor] voice_id={} ({:.2}s PCM in {:.1}ms) desc=\"{desc}\"",
                meta.voice_id,
                trimmed_anchor.len() as f64 / AUDIO_SAMPLE_RATE as f64,
                t_a.elapsed().as_secs_f64() * 1000.0
            );
            meta.voice_id
        } else {
            default_voice_id.clone()
        };

        let mut track_pcm: Vec<i16> = Vec::new();
        let mut times: Vec<f64> = Vec::with_capacity(track.lines.len() + 1);
        let mut decisions: Vec<Value> = Vec::with_capacity(track.lines.len());

        for (j, line) in track.lines.iter().enumerate() {
            *last_decision.lock().unwrap_or_else(|e| e.into_inner()) = None;
            let start_sec = track_pcm.len() as f64 / AUDIO_SAMPLE_RATE as f64;
            times.push((start_sec * 100.0).round() / 100.0);

            let t_l = Instant::now();
            let manual_ctrl = track.line_controls.get(j).and_then(|c| c.clone());
            let intent = if resolver.is_some() {
                ProsodyControlIntent::FollowSettings {
                    fallback_control: None,
                }
            } else {
                ProsodyControlIntent::ManualOverride(manual_ctrl.clone())
            };
            let stream = pipeline
                .synthesize_stream_with_intent(
                    SynthesisRequest {
                        text: line.clone(),
                        voice_id: voice_id.clone(),
                        speech_rate: rate,
                    },
                    intent,
                    resolver.clone(),
                    CancelToken::new(),
                    ThermalLevel::None,
                )
                .expect("synthesize line");
            let raw = collect_stream_pcm_i16(stream);
            let trimmed = trim_edge_silence(&raw, 1440); // 60ms natural breath padding
            track_pcm.extend_from_slice(trimmed);

            let dec = last_decision
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let (ctrl, pause_ms, gain_db, src) = match dec {
                Some(d) => (
                    d.control_prompt,
                    d.pause_after_ms.clamp(180, 440),
                    d.gain_db,
                    source_label(d.source),
                ),
                None => (manual_ctrl, 280, 0.0, "manual"),
            };

            let gap_ms = if j + 1 < track.lines.len() {
                pause_ms
            } else {
                260
            };
            let gap_samples = (gap_ms as usize * AUDIO_SAMPLE_RATE as usize) / 1000;
            track_pcm.resize(track_pcm.len() + gap_samples, 0);

            let end_sec = track_pcm.len() as f64 / AUDIO_SAMPLE_RATE as f64;
            println!(
                "  [line {:02}] {:.2}s..{:.2}s ({:.1}ms wall) src={:<8} pause={}ms gain={:+.1}dB ctrl={:?} | {}",
                j + 1,
                start_sec,
                end_sec,
                t_l.elapsed().as_secs_f64() * 1000.0,
                src,
                pause_ms,
                gain_db,
                ctrl.as_deref().unwrap_or("平静"),
                line
            );
            decisions.push(json!({
                "line": line,
                "start_sec": (start_sec * 100.0).round() / 100.0,
                "end_sec": (end_sec * 100.0).round() / 100.0,
                "control_prompt": ctrl,
                "pause_after_ms": pause_ms,
                "gain_db": gain_db,
                "source": src,
            }));
        }

        let duration_sec = (track_pcm.len() as f64 / AUDIO_SAMPLE_RATE as f64 * 100.0).round() / 100.0;
        times.push(duration_sec);
        let peaks = compute_peaks_126(&track_pcm);

        let wav_path = out_dir.join(format!("{}.wav", track.id));
        write_wav_i16(&wav_path, &track_pcm, AUDIO_SAMPLE_RATE).expect("write wav");
        let meta = json!({
            "id": track.id,
            "duration_sec": duration_sec,
            "times": times,
            "peaks": peaks,
            "decisions": decisions,
        });
        let meta_path = out_dir.join(format!("{}.meta.json", track.id));
        std::fs::write(
            &meta_path,
            serde_json::to_string_pretty(&meta).expect("serialize meta"),
        )
        .expect("write meta json");
        println!(
            "  -> wrote {} ({:.2}s) + {}",
            wav_path.display(),
            duration_sec,
            meta_path.display()
        );
    }

    svc_prosody::global_prosody().unload();
}
