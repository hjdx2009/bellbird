<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — On-Device Neural Voice Engine & Offline Android System TTS" width="100%">
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://keanji-x.github.io/bellbird/en.html"><img src="https://img.shields.io/badge/Audio_Demo-Listen_Online-E7C29A.svg?style=flat-square&labelColor=1E242B" alt="Live Audio Demo"></a>
  <img src="https://img.shields.io/badge/Core-Rust_%2B_KleidiAI-1E242B.svg?style=flat-square" alt="Rust + KleidiAI">
  <img src="https://img.shields.io/badge/Runtime-1.3_MB_.so-9A6357.svg?style=flat-square" alt="1.3 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_Ready-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB Ready">
</p>

---

# Bellbird

> **Give every book a voice.**

Bellbird is an open-source text-to-speech engine for Android. It works offline with reading apps that support system TTS. Speech is generated on the phone. The app does not request the Android `INTERNET` permission.

**[Listen to three English samples](https://keanji-x.github.io/bellbird/en.html)** · [中文试听](https://keanji-x.github.io/bellbird/) · **[🗺️ Device Support Map](#device-support-map)** · **[⬇️ Download Bellbird-Detect.apk (v0.2.0)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**

The web player uses prerecorded Bellbird output. The Android app is in development. The first public APK is pending, and work on uninterrupted screen-off playback is ongoing.

---

## Why Bellbird

- **Two models, one native runtime.** The 1.3 MB Rust library supports Qwen3-TTS 1.7B and VoxCPM 1.5. This size excludes model weights and the Android app. VoxCPM generates 44.1 kHz audio internally. Both pipelines deliver 24 kHz PCM to Android.
- **Native background reading and stage benchmarks** — The Kotlin TTS service handles requests without starting Flutter. [Seven replay benchmarks](docs/STAGE_RUNTIME.md) isolate generation, decoding and audio processing.
- **Bundled models.** Full builds include the weights as uncompressed assets. The engine maps them directly from the APK.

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
| `plugins/` | Optional standalone ABI v3 NPU plugins (`voice-plugin-qnn/`, `voice-plugin-template/`) |
| `tools/detect-app/` | Zero-permission `Bellbird-Detect.apk` (`io.bellbird.detect`) for zero-PC device hardware profiling |
| `tools/qtts-packer/` | Packs official HuggingFace checkpoints into compact, device-independent `.qtts` files |
| `tools/eval-bench/` | Five-layer blind SenseVoice deletion & live Android playback benchmark |
| `app/` | Single-page Flutter UI, native Android `BellbirdTtsService` (`io.bellbird.tts`), and C-JNI bridge |
| `site/` | Live bilingual listening demo published at [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/en.html) |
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

Install the APK, tap **Set as phone speech engine** to select **Bellbird** in Android's TTS settings, and listen offline in a reader that supports Android system TTS.

---

## Device Support Map

> **All 64-bit (`arm64-v8a`) Android phones already support offline CPU synthesis via Arm KleidiAI.**
> The map below tracks **NPU hardware acceleration** status by chipset (matched by SoC, not phone brand; source of truth: [`soc_registry.toml`](crates/voice-hal/soc_registry.toml)):

**Legend:** 🟢 `Verified` (tested on real silicon) · 🟡 `Compat` (**help light it up on real hardware**) · 🔍 `Detect Only` (recognized, safe CPU fallback until verified) · ⚪ `Open / Welcome` (CPU works, welcoming profiles & standalone plugins)

| Chipset Family / Model | SoC Token | Target | Status | Tested Devices / Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Snapdragon 8 Elite** | `SM8750` | `qnn:v79` | 🟢 Verified | Xiaomi 15 (full HTP + Detect), Samsung Galaxy S25+ (Detect sandbox) |
| **Snapdragon 8+ Gen 1** | `SM8475` | `qnn:v69` | 🟢 Verified | Redmi K60 (Detect sandbox + CLI verified) |
| **Snapdragon 8 Elite Gen 5** | `SM8850` | `qnn:v81` | 🟡 Compat | Preset ready — waiting for first real-device report |
| **Snapdragon 8 Gen 3** | `SM8650` | `qnn:v75` | 🟡 Compat | Preset ready — waiting for first real-device report |
| **Snapdragon 8 Gen 2** | `SM8550` | `qnn:v73` | 🟡 Compat | Preset ready — waiting for first real-device report |
| **Snapdragon 8 Gen 1** | `SM8450` | `qnn:v69` | 🟡 Compat | Preset ready — waiting for first real-device report |
| **Snapdragon 8s Gen 4 / 8s Gen 3** | `SM8735` / `SM8635` | `qnn:v73` | 🔍 Detect Only | Offline CPU ready; awaiting community reports & `soc_id` |
| **Snapdragon 7+ Gen 3 / 7+ Gen 2** | `SM7675` / `SM7475` | `qnn:v73` / `v69` | 🔍 Detect Only | Offline CPU ready; awaiting community reports & `soc_id` |
| **Snapdragon 7 Gen 3 / 7s Gen 3 / 7 Gen 1** | `SM7550` / `SM7635` / `SM7450` | `qnn:v69` | 🔍 Detect Only | Offline CPU ready; awaiting community reports & `soc_id` |
| **MediaTek Dimensity / Helio** | `MT*` | Plugin slot | ⚪ Welcome | Detect tested on Redmi Note 11 Pro (`MT6781`) & Galaxy A12; CPU ready, ABI v3 plugin slot open |
| **Exynos / Google Tensor / Kirin** | — | Plugin slot | ⚪ Welcome | Offline CPU ready; welcoming `Bellbird-Detect` profiles & standalone ABI v3 plugins |
| **Older Snapdragon (e.g. 865)** | `SM8250`, etc. | CPU fallback | ⚪ CPU Ready | Detect tested on Xiaomi Mi 10; safe fallback to Arm KleidiAI CPU |

> **Is your chip 🟡 / 🔍 / ⚪ — or a different brand with a 🟢 chip (OnePlus, OPPO, vivo, Honor, Samsung, Pixel)?**
> Help light up the map in 1 minute below!

---

## Adapt Your Phone

No coding and no PC required! Help us check your phone's chipset with a **0-permission, offline, zero-PII** hardware report:

### Option 1: Easiest — Let Any AI Walk You Through It

Paste this prompt into any AI (**ChatGPT, Claude, Gemini, DeepSeek, Cursor, Claude Code, Codex, Antigravity**, etc.):

```text
Please read this Bellbird AI Onboarding Playbook and help me detect and onboard my Android phone step by step:
https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.md
```

> If your AI can't open the link, open [`docs/AI_ONBOARDING.md`](docs/AI_ONBOARDING.md), click **Copy raw file**, and paste/attach it to your AI.

### Option 2: Phone-Only in 1 Minute (No PC, No ADB)

1. Download and install **[`Bellbird-Detect.apk` (v0.2.0 direct download, ~2.6 MB)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** ([Release notes & SHA-256](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0) — standalone 0-permission app, never overwrites Bellbird).
2. Tap **Run Hardware Detect** (~2 seconds; seeing `denied` or `not_found` in the output is completely normal, not an error).
3. Tap **Copy MD** (copies Markdown + collapsible JSON) and paste it into a **[Device Hardware Report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)**.

<details>
<summary><strong>For Developers</strong>: Add a new SoC (12-line PR), verify NPU on silicon, or build an ABI v3 plugin</summary>

- Full contributor & plugin guide: [`docs/CONTRIBUTING_NPU.md`](docs/CONTRIBUTING_NPU.md) ([简体中文](docs/CONTRIBUTING_NPU.zh-CN.md))
- Single source of truth SoC registry: [`crates/voice-hal/soc_registry.toml`](crates/voice-hal/soc_registry.toml)
- Repository AI agent instructions: [`AGENTS.md`](AGENTS.md)

</details>

---

## Acknowledgments & License

Built on top of open research and libraries: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [OpenBMB VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM), and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

Licensed under the [Apache License 2.0](LICENSE).
