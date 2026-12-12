<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — On-Device Neural Voice Engine & Offline Android System TTS" width="100%">
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/?lang=en"><strong>Live Listening Demo ↗</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://keanji-x.github.io/bellbird/?lang=en"><img src="https://img.shields.io/badge/Audio_Demo-Listen_Online-E7C29A.svg?style=flat-square&labelColor=1E242B" alt="Live Audio Demo"></a>
  <img src="https://img.shields.io/badge/Core-Rust_%2B_KleidiAI-1E242B.svg?style=flat-square" alt="Rust + KleidiAI">
  <img src="https://img.shields.io/badge/Runtime-1.3_MB_.so-9A6357.svg?style=flat-square" alt="1.3 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_Ready-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB Ready">
</p>

---

# Bellbird

> **Open speech LLMs, right on your phone — 100% offline.**
> *雏凤清于老凤声 — "The young phoenix sings clearer than the old."*

**Bellbird** (`io.bellbird.tts`) is a **`1.3 MB`** on-device Rust TTS engine paired with a quiet, distraction-free **Android System TTS app**. Install it once, choose **Bellbird** as your phone's preferred speech engine, and listen completely offline in **Legado**, **Moon+ Reader**, **WeRead**, or any Android reader — no cloud APIs, no `INTERNET` permission, no manual voice packs.

🎧 **Hear real on-device samples right in your browser:** [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/?lang=en)

---

## Why Bellbird

- **One Tiny Engine, Multiple Speech LLMs** — Behind a frozen 6-API C-ABI, a single `1.3 MB` Rust library runs both **Qwen3-TTS-12Hz-1.7B** (primary multi-voice audiobook flagship) and **OpenBMB VoxCPM 1.5** (lightweight 44.1 kHz pipeline) from compact, device-independent `.qtts` packages.
- **Built for Real Phones & Long-Form Listening** — Runs faster than real-time on flagship Android devices (**`1.88×`** on Qwen3-TTS 1.7B, **`2.23×`** on VoxCPM 1.5), adapts automatically to older tri-cluster phones like **Redmi K60** (Snapdragon 8+ Gen 1), verifies zero word-clipping via our automated **SenseVoice blind benchmark (`DEL = 0/76`)**, and runs background synthesis through a pure native Kotlin `BellbirdTtsService` without ever waking Flutter.
- **Private & Zero-Friction by Design** — Weights bundle directly inside the APK via zero-copy `mmap`, zero `INTERNET` permission, Android 15+ 16KB page aligned, and formally signed for seamless upgrades.

---

## Performance

Measured on retail Android devices (offline on-device execution):

| Model & Device | Package Size | Speed (E2E RTF ↓) | First-Audio (TTFA) | Peak Memory (RSS) | Blind Deletion Audit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-TTS 1.7B** · Xiaomi 15 (`B=4` audiobook) | **1.47 GiB** | **`1.88×`** *(RTF `0.533`)* | **`637 ms`** *(cached prefix)* | **`1.55 GB`** | **`0 / 76` (`0.0%`)** |
| **Qwen3-TTS 1.7B** · Xiaomi 15 (`B=1` single) | **1.47 GiB** | **`1.36×`** *(RTF `0.738`)* | **`637 ms`** *(cached prefix)* | **`1.40 GB`** | **`0 / 76` (`0.0%`)** |
| **VoxCPM 1.5** · Xiaomi 15 *(44.1 kHz, 6 / 10-step)* | **722 MB** | **`2.23×` / `1.49×`** *(RTF `0.448` / `0.672`)* | **`274` / `315 ms`** | **`624 MB`** | **`0 / 76` (`0.0%`)** |
| **Multi-Device** · Redmi K60 *(Snapdragon 8+ Gen 1, Doze)* | **1.47 GiB / 722 MB** | `5L CP B=4`: **`9.70 ms/frame`** | **`543 ms`** *(VoxCPM)* | **`609 MB`** *(VoxCPM)* | **`0 / 76` (`0.0%`)** |

*Sustained audiobook testing: `50.0°C` SoC thermal envelope over 30 sentences (`~35°C` battery peak in 1-hour soak), zero memory leak, and `< 33 ms` warm init via on-device `.repack` + `Code2WavTapCache`.*

---

## Architecture

```text
app/  (Quiet Flutter UI  +  Native Kotlin BellbirdTtsService · Zero Flutter wakeup in background)
  │
  ▼  Frozen 6-API C-ABI (crates/voice-contract/include/voice_engine.h)
libvoice_engine.so  (1.3 MB arm64-v8a · Android 15+ 16KB Aligned)
  ├── voice-service   Resident lifecycle, thermal hook, cancellation safety, C-ABI FFI
  ├── voice-models    Unified .qtts loader, stateful streaming Code2Wav / AudioVAE & Sonic WSOLA
  └── voice-hal       Arm KleidiAI (SME2/i8mm/DotProd), FP16/Q8 kernels, unified big-core pool,
                      core_ctl / ADPF adaptation, on-device .repack cache
```

| Directory | Role |
| :--- | :--- |
| `crates/` | Rust workspace (`voice-contract`, `voice-hal`, `voice-models`, `voice-service`, `voice-cli`) |
| `tools/qtts-packer/` | Packs official HuggingFace checkpoints into compact, device-independent `.qtts` files |
| `tools/eval-bench/` | Five-layer blind SenseVoice deletion & live Android playback benchmark |
| `app/` | Single-page Flutter UI, native Android `BellbirdTtsService` (`io.bellbird.tts`), and C-JNI bridge |
| `site/` | Live bilingual listening demo published at [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/?lang=en) |
| `docs/` | Architecture spec ([SPEC.md](docs/SPEC.md)), format ([QTTS_FORMAT.md](docs/QTTS_FORMAT.md)), and evals ([M10_EVALUATION.md](docs/M10_EVALUATION.md)) |

---

## Quick Start

```bash
# 1. Run tests + Android arm64-v8a cross-build & 16KB page-alignment verification
./scripts/verify-all.sh

# 2. Pack official weights into .qtts (Qwen3-TTS 1.7B or VoxCPM 1.5)
python3 -m qtts_packer pack \
  --model-dir /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --output target/models/qwen3_tts_1.7b_customvoice.qtts

# 3. Build 16KB-aligned, signed Release APKs (qwen3 | voxcpm15 | shell | all)
./scripts/release.sh --version v1.0.0-beta.1 --target qwen3
```

Install the APK, tap **Set as phone speech engine** to select **Bellbird** in Android's TTS settings, and listen offline in any reading app.

---

## Acknowledgments & License

Built on top of open research and libraries: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [OpenBMB VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM), and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

Licensed under the [Apache License 2.0](LICENSE).
