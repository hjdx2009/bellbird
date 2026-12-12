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
- **Native background reading and stage benchmarks** — The Kotlin TTS service handles requests without starting Flutter. [Seven replay benchmarks](docs/STAGE_RUNTIME.md) isolate generation, decoding and audio processing.
- **Private & Zero-Friction by Design** — Weights bundle directly inside the APK via zero-copy `mmap`, zero `INTERNET` permission, Android 15+ 16KB page aligned, and formally signed for seamless upgrades.

---

## Performance

These historical Xiaomi 15 runs measure offline synthesis. Real-time factor (RTF) is synthesis time divided by audio duration. Lower is faster.

| Model | Workload | Offline RTF | Speed vs. real time |
|---|---|---:|---:|
| Qwen3-TTS 1.7B | Five sentences, batched body (B4) | 0.533 | 1.88× |
| Qwen3-TTS 1.7B | Single sentence (B1) | 0.738 | 1.36× |
| VoxCPM 1.5 | 6 steps / 10 steps | 0.448 / 0.672 | 2.23× / 1.49× |

**Screen-off playback can still stall.** In two Xiaomi 15 runs at 1.25×, the simulated consumer recorded 17 underruns with M10. SenseVoice detected no deletions in either saved WAV (0/76 characters each). See the [test conditions and per-run data](docs/M10_EVALUATION.md).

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
| [`docs/`](docs/README.md) | Developer guide, [stage interfaces](docs/STAGE_RUNTIME.md), [model format](docs/QTTS_FORMAT.md), and [measurements](docs/M10_EVALUATION.md) |

---

## Quick Start

For Rust checks and benchmarks without model weights, start with the [developer guide](docs/README.md). The verification script requires Rust, the Android NDK and Python 3.11+ with NumPy, pytest and PyTorch. Signed APK builds also require Flutter, the Android SDK and signing credentials.

```bash
# 1. Run packer and Rust tests and build the Android inference backend
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. Pack official weights into .qtts (Qwen3-TTS 1.7B or VoxCPM 1.5)
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --output target/models/qwen3_tts_1.7b_customvoice.qtts

# 3. Build 16KB-aligned, signed Release APKs (qwen3 | voxcpm15 | shell | all)
./scripts/release.sh --version v1.0.0-beta.1 --target qwen3
```

Install the APK, tap **Set as phone speech engine** to select **Bellbird** in Android's TTS settings, and listen offline in any reading app.

---

## Acknowledgments & License

Built on top of open research and libraries: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [OpenBMB VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM), and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

Licensed under the [Apache License 2.0](LICENSE).
