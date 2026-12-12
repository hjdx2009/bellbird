<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — On-Device Neural Voice Engine & Offline Android System TTS" width="100%">
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Core-Rust_%2B_KleidiAI-1E242B.svg?style=flat-square" alt="Rust + KleidiAI">
  <img src="https://img.shields.io/badge/Runtime-1.2_MB_.so-9A6357.svg?style=flat-square" alt="1.2 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_Ready-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB Ready">
</p>

---

# Bellbird

> **Studio-grade neural TTS, right on your phone — 100% offline.**
> *雏凤清于老凤声 — "The young phoenix sings clearer than the old."*

**Bellbird** is a tiny (**`1.2 MB`**) on-device neural voice engine written in Rust, paired with a quiet, Braun-inspired **Android System TTS app**. Install it once, select **Bellbird** as your system speech engine, and turn **Legado**, **Moon+ Reader**, **WeRead**, or any Android reader into an offline audiobook studio — no cloud APIs, no network permissions, no manual voice packs.

---

## Why Bellbird

- **One Tiny Engine, Multiple Flagship Models** — A single `1.2 MB` Rust library behind a frozen 6-API C-ABI dynamically runs both **Qwen3-TTS-12Hz-1.7B** (multi-voice audiobooks) and **OpenBMB VoxCPM 1.5** (44.1 kHz lightweight studio voice) from compact, device-independent `.qtts` packages.
- **Built for Long-Form Audiobooks** — Synthesizes **faster than real-time** on mobile (`1.88×` on Qwen3-TTS 1.7B, `2.23×` on VoxCPM 1.5), stays cool over long chapters (`50°C` sustained), resumes in `< 1 ms`, and runs background playback through a **216-line native Kotlin `TextToSpeechService`** without ever waking the UI engine.
- **Zero-Friction & Private by Design** — Weights bundle directly inside the APK via zero-copy `mmap`, with zero `INTERNET` permission and native Android 15+ 16KB page alignment.

---

## Performance

Measured on a retail **Xiaomi 15** (Snapdragon 8 Elite `SM8750`):

| Model | Package Size | Speed (E2E RTF ↓) | First-Audio Latency (TTFA) | Peak Memory (RSS) | Warm Start |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VoxCPM 1.5** *(44.1 kHz, 6-step)* | **722 MB** | **`2.23×`** *(RTF `0.448`)* | **`274 ms`** | **`624 MB`** | **`0.60 ms`** |
| **VoxCPM 1.5** *(44.1 kHz, 10-step)* | **722 MB** | **`1.49×`** *(RTF `0.672`)* | **`315 ms`** | **`624 MB`** | **`0.60 ms`** |
| **Qwen3-TTS 1.7B** *(Audiobook `B=4`)* | **1.47 GiB** | **`1.88×`** *(RTF `0.533`)* | **`637 ms`** *(cached prefix)* | **`1.55 GB`** | **`0.55 ms`** |
| **Qwen3-TTS 1.7B** *(Single `B=1`)* | **1.47 GiB** | **`1.36×`** *(RTF `0.738`)* | **`637 ms`** *(cached prefix)* | **`1.40 GB`** | **`0.55 ms`** |

*Sustained 30-sentence audiobook verification: `50.0°C` SoC envelope, zero memory leak (`600 MB` steady on VoxCPM 1.5; `~1%` battery over 45 sentences on 1.7B).*

---

## Architecture

```text
app/  (Braun-inspired Flutter UI  +  216-LOC Native Kotlin TextToSpeechService)
  │
  ▼  Frozen 6-API C-ABI (crates/voice-contract/include/voice_engine.h)
libvoice_engine.so  (1.2 MB arm64-v8a · Android 15+ 16KB Aligned)
  ├── voice-service   Lifecycle, thermal throttle hook, C-ABI FFI
  ├── voice-models    Unified .qtts loader + Qwen3-TTS 1.7B & VoxCPM 1.5 pipelines
  └── voice-hal       Arm KleidiAI (SME2/i8mm/DotProd), FP16/Q8 kernels,
                      cluster-aware lock-free pool, on-device .repack cache
```

| Directory | Role |
| :--- | :--- |
| `crates/` | Rust workspace (`voice-contract`, `voice-hal`, `voice-models`, `voice-service`, `voice-cli`) |
| `tools/qtts-packer/` | Packs official HuggingFace checkpoints into compact `.qtts` files |
| `app/` | Single-page Flutter UI, native Android `TextToSpeechService`, and C-JNI zero-copy bridge |
| `design/` | Final vector icons (`design/icons/`) and golden Flutter render snapshots |
| `docs/` | Full architecture spec ([SPEC.md](docs/SPEC.md)) and binary format ([QTTS_FORMAT.md](docs/QTTS_FORMAT.md)) |

---

## Quick Start

```bash
# 1. Verify tests + Android arm64-v8a cross-build & 16KB page alignment
./scripts/verify-all.sh

# 2. Pack official weights into .qtts (choose Qwen3-TTS 1.7B or VoxCPM 1.5)
python3 -m qtts_packer pack \
  --model-dir /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --output app/android/app/src/main/assets/qwen3_1.7b_customvoice.qtts

# 3. Compile 1.2 MB native engine and build Android Release APK
./app/scripts/build_native.sh
cd app && flutter build apk --release --target-platform android-arm64
```

Install the APK, tap **One-Tap Enable** to set **Bellbird** as your Android System TTS engine, and listen offline in any reading app.

---

## Acknowledgments & License

Built on top of open research and libraries: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [OpenBMB VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM), and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

Licensed under the [Apache License 2.0](LICENSE).
