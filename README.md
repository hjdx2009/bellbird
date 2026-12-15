<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — On-Device Neural Voice Engine & Offline Android System TTS" width="100%">
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://keanji-x.github.io/bellbird/en.html"><img src="https://img.shields.io/badge/Audio_Demo-Listen_Online-E7C29A.svg?style=flat-square&labelColor=1E242B" alt="Live Audio Demo"></a>
  <img src="https://img.shields.io/badge/Model-VoxCPM2_2.0B_(48kHz)-1E242B.svg?style=flat-square" alt="VoxCPM2 2.0B (48 kHz)">
  <img src="https://img.shields.io/badge/Core-Rust_%2B_KleidiAI_%2B_NPU_ABI_v3-1E242B.svg?style=flat-square" alt="Rust + KleidiAI + NPU ABI v3">
  <img src="https://img.shields.io/badge/Runtime-~1.8_MB_.so-9A6357.svg?style=flat-square" alt="~1.8 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_Ready-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB Ready">
</p>

---

# Bellbird

> **Give every book a voice.**

Bellbird is an open-source, 100% offline Android AI reading engine built around **2.0B [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (native 48 kHz)** with on-device NPU acceleration. It requires **zero `INTERNET` permission** and integrates directly as an Android system TTS engine for Moon+ Reader, ReadEra, Librera, Legado, and any reader app.

**[🎧 Listen Online](https://keanji-x.github.io/bellbird/en.html)** · **[⬇️ Download Guide (`v0.2.2`)](https://keanji-x.github.io/bellbird/download.html?lang=en)** · **[📦 Releases (`v0.2.2` · `model-v1`)](https://github.com/keanji-x/bellbird/releases/tag/v0.2.2)** · **[🔍 Check Your Phone (`Bellbird-Detect.apk`)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** · **[🗺️ Device Map](#device-support-map)**

---

## Real-Device Audio Samples (Click to Play)

> Synthesized **100% offline on a real Xiaomi 15** running **VoxCPM2 2.0B (native 48 kHz Full-NPU)** — no cloud, no downsampling, and no dynamic compression:

| Sample | Voice Persona | Character & Acoustic Notes | Listen |
| :--- | :--- | :--- | :--- |
| **Harbor Dawn** (30s, EN) | Warm Male Studio | Rich 48 kHz air, effortless audiobook pacing | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-harbor.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) |
| **Autumn Letters** (35s, EN) | Gentle Female Memoir | Crisp close-mic intimacy, natural warmth | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-autumn.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=1#listen) |
| **Midnight Call** (27s, EN) | Deep Male Noir | Measured documentary tone, clean studio detail | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-midnight.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=2#listen) |
| **《秋风旧信》 Autumn Letter** (38s, ZH) | Warm Female Audiobook | Close-mic warmth, steady timbre, natural nuance | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/autumn_letter.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=0#listen) |
| **《夜色青石街》 Rainy Alley** (37s, ZH) | Deep Male Suspense | Grounded baritone, rock-steady tone, zero drift | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/rainy_alley.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=1#listen) |
| **《云海剑鸣》 Cloud Sword** (45s, ZH) | Crisp Young Wuxia | Clean diction, lively cadence, vivid storytelling | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/cloud_sword.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=2#listen) |

---

## Why Bellbird

- **Studio-grade native 48 kHz voices.** A `2.0B` speech language model renders crisp, expressive 48 kHz narration directly on your phone with steady timbre and natural breathing pauses for hours of effortless listening.
- **Zero-shot voice cloning & voice design.** Drop in a few seconds of audio to clone any voice locally, or describe a new character voice with plain text and save it to your personal voice library.
- **Rock-solid background reading, 100% offline.** Pure native Kotlin Android TTS service runs silently with the screen off, drops straight back to `0.15 W` when paused (zero background leak), and requests **zero `INTERNET` permission**.

---

## Real-Device Performance (Xiaomi 15 · Default APK `B=1` Full-NPU)

| Metric | Unplugged Real-Device Result |
| :--- | :--- |
| **Speed & First Audio** | **`1.60×` real-time** (`RTF 0.625`) · **`232 ms`** TTFA |
| **Peak Memory** | **`717 MB` Peak RSS** for the complete 2.0B model (Slim W4 + in-place KV prefix cache) |
| **Speech Quality** | **`0.00%` CER / `0.00%` SER** (SenseVoice blind ASR, `DEL=0`, 48 kHz, 0 underruns) |
| **Reading Power** | **`3.6–4.4 W`** in continuous screen-off Legado `1.2×` reading (`~21%/h`) · **`0.15 W`** idle (zero leak) |

> **Note:** Experimental `B=4` batch burst-sleep reaches **`2.67×` RT / `2.50 W`** (shown in the banner card), and ongoing 2-step MeanFlow distillation targets bringing everyday `B=1` reading down to `1.5–2.0 W`. Full tables including Redmi K60 (`v69`) and community devices live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

---

## Download & Install

Not sure which files match your phone? Open the **[Chipset Download Guide ↗](https://keanji-x.github.io/bellbird/download.html?lang=en)**.

Bellbird uses a two-part install so future app updates stay tiny (`42.4 MiB`) without re-downloading 1.5 GiB model weights:

1. **Install the Qualcomm Core App (`42.4 MiB`)**: **[`bellbird-v0.2.2-qcom-arm64.apk`](https://github.com/keanji-x/bellbird/releases/tag/v0.2.2)** (covers all Hexagon `v69–v81` generations, 0 `INTERNET` permission).
2. **Install your chipset's zero-code Model Pack ([`model-v1`](https://github.com/keanji-x/bellbird/releases/tag/model-v1))** *(no launcher icon by design — open Bellbird and it auto-detects the pack)*:
   - **Snapdragon 8 Elite (`SM8750` · `qnn:v79`)** *(Xiaomi 15, OnePlus 13, iQOO 13, S25, etc.)*: [`bellbird-model-v1-sd8elite-v79.apk`](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8elite-v79.apk) (`1.57 GiB` · Verified)
   - **Snapdragon 8 Gen 3 / Tablet (`SM8650` / `SM8650Q` · `qnn:v75`)** *(Xiaomi 14, OnePlus 12, Lenovo TB710FU, etc.)*: [`bellbird-model-v1-sd8gen3-v75.apk`](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8gen3-v75.apk) (`1.50 GiB` · Community Test)
3. Open **Bellbird** and tap **Set as phone speech engine** to enable it in your reader app.
- **Other Android phones:** help us verify your chipset in 1 minute using the 2.56 MiB zero-permission [`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0) below!

---

## Device Support Map

> **How to read this table:** Match your phone by **Chipset** (first column) — brands don't matter. Install the shared **42.4 MiB Core App** + your chipset's **Model Pack** (or use the **[Chipset Download Guide ↗](https://keanji-x.github.io/bellbird/download.html?lang=en)**).
> *Note: `v79 / v75 / v73 / v69` are Qualcomm's internal Hexagon NPU architecture generations — just match by your Snapdragon marketing name.*

**Legend:** 🟢 `Ready (Verified)` · 🟡 `Ready (Community Test)` · ⏳ `No Model Pack Yet` (submit a 1-min Detect report to help unlock)

| Chipset | SoC Code (NPU Gen) | Status | What to Download / Next Step |
| :--- | :--- | :---: | :--- |
| **Snapdragon 8 Elite** | `SM8750` (`v79`) | 🟢 Verified | **[Core APK (`42.4 MiB`)](https://github.com/keanji-x/bellbird/releases/download/v0.2.2/bellbird-v0.2.2-qcom-arm64.apk)** + **[8 Elite Model Pack (`1.57 GiB`)](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8elite-v79.apk)** *(Verified on Xiaomi 15)* |
| **Snapdragon 8 Gen 3 / Tablet** | `SM8650` / `SM8650Q` (`v75`) | 🟡 Community Test | **[Core APK (`42.4 MiB`)](https://github.com/keanji-x/bellbird/releases/download/v0.2.2/bellbird-v0.2.2-qcom-arm64.apk)** + **[8 Gen 3 Model Pack (`1.50 GiB`)](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8gen3-v75.apk)** *(Community running on Lenovo TB710FU #17)* |
| **Snapdragon 8+ Gen 1** | `SM8475` (`v69`) | 🟢 Verified | Hybrid NPU verified on Redmi K60 · Standalone Model Pack coming soon |
| **Snapdragon 8 Elite Gen 5** | `SM8850` (`v81`) | ⏳ No Pack Yet | No Model Pack yet — run **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** & [submit report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) to unlock |
| **Snapdragon 8 Gen 2** | `SM8550` (`v73`) | ⏳ No Pack Yet | No Model Pack yet — run **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** & [submit report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) to unlock |
| **Snapdragon 8 Gen 1** | `SM8450` (`v69`) | ⏳ No Pack Yet | No Model Pack yet — run **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** & [submit report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) to unlock |
| **Snapdragon 8s / 7-Series** | `SM8735` / `SM8635` / `SM7*` | ⏳ No Pack Yet | Run **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** & [submit report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) to help prioritize NPU support |
| **MediaTek / Exynos / Tensor / Kirin** | `MT*` / Other ARM64 | ⏳ No Pack Yet | Run **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** & [submit report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) · ABI v3 NPU plugin slot open |
| **Older Snapdragon (e.g. 865)** | `SM8250`, etc. | ⏳ CPU Only | Safe offline CPU fallback planned in future `-cpu-arm64` track |

*(Source of truth for SoC matching: [`soc_registry.toml`](crates/voice-hal/soc_registry.toml).)*

### Adapt Your Phone in 1 Minute (No Coding, No PC)

- **Option 1 — Let Any AI Guide You:** Paste this into ChatGPT, Claude, Gemini, DeepSeek, Cursor, Claude Code, Codex, or Antigravity:
  ```text
  Please read this Bellbird AI Onboarding Playbook and help me detect and onboard my Android phone step by step:
  https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.md
  ```
  *(If your AI can't fetch the URL, open [`docs/AI_ONBOARDING.md`](docs/AI_ONBOARDING.md), click **Copy raw file**, and paste it directly.)*
- **Option 2 — Phone-Only (1 Minute):**
  1. Download and install **[`Bellbird-Detect.apk` (v0.2.0, ~2.6 MB)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** ([Release & SHA-256](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0) — 0 permissions, standalone app, never overwrites Bellbird).
  2. Tap **Run Hardware Detect** (~2 seconds; `denied` or `not_found` in output is normal).
  3. Tap **Copy MD** and paste into a **[Device Hardware Report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)**.

---

## Architecture & Build from Source

```text
app/  (Quiet Flutter UI  +  Native Kotlin BellbirdTtsService · Zero Flutter wakeup in background)
  │
  ▼  Frozen 6-API C-ABI (crates/voice-contract/include/voice_engine.h)
libvoice_engine.so  (~1.8 MB arm64-v8a · Bionic-only · Android 15+ 16KB Aligned)
  ├── voice-service   Resident lifecycle, thermal hook, cancellation safety, C-ABI FFI
  ├── voice-models    VoxCPM2 2.0B .qtts loader, 48 kHz AudioVAE, Rust CFM/Euler diffusion,
  │                   in-place KV prefix cache, zero-shot voice cloning & style presets
  └── voice-hal       soc_registry.toml, Arm KleidiAI (SME2/i8mm/DotProd), ADPF/core_ctl,
                      ABI v3 multi-plugin discovery (libvoice_plugin_<backend>.so)
```

| Directory | Role |
| :--- | :--- |
| `crates/` | Rust workspace (`voice-contract`, `voice-hal`, `voice-models`, `voice-service`, `voice-cli`) |
| `plugins/` | Optional standalone ABI v3 NPU plugins (`voice-plugin-qnn/`, `voice-plugin-template/`) |
| `tools/detect-app/` | Zero-permission `Bellbird-Detect.apk` (`io.bellbird.detect`) for zero-PC hardware profiling |
| `tools/qtts-packer/` | Packs official VoxCPM2 HuggingFace checkpoints into compact `.qtts` files |
| `tools/qnn-locdit-export/` | Exports & offline-compiles VoxCPM2 NPU subgraphs (`accel_bundle_manifest.json` SHA-256 bound) |
| `tools/eval-bench/` | Five-layer blind SenseVoice ASR & live Android playback benchmark |
| `app/` | Single-page Flutter UI, native Android `BellbirdTtsService` (`io.bellbird.tts`), and C-JNI bridge |
| `site/` | Live bilingual listening demo published at [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/en.html) |
| [`docs/`](docs/README.md) | [Benchmarks](docs/BENCHMARKS.md), [APK build guide](docs/BUILD_APK.md), [Config architecture](docs/CONFIG_ARCHITECTURE.md), [NPU contributor guide](docs/CONTRIBUTING_NPU.md), [Heterogeneous runtime](docs/HETEROGENEOUS_ARCHITECTURE.md), [QTTS format](docs/QTTS_FORMAT.md) |

```bash
# 1. Run packer & Rust tests and cross-compile libvoice_engine.so (arm64-v8a, KleidiAI)
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. Pack official VoxCPM2 (2.0B) weights into a canonical .qtts container
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/VoxCPM2 \
  --output target/models/voxcpm2.qtts

# 3. Check environment & build config-driven Full-NPU Slim APK (see docs/BUILD_APK.md)
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --doctor
python3 scripts/build-apk.py --profile voxcpm2-npu-v79

# 4. Build zero-permission Bellbird-Detect.apk or verify a standalone ABI v3 NPU plugin
./tools/detect-app/build.sh
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute
```

<details>
<summary><strong>For Developers & AI Agents</strong>: NPU contribution workflow, SoC registry, and repo rules</summary>

- Full contributor & plugin guide: [`docs/CONTRIBUTING_NPU.md`](docs/CONTRIBUTING_NPU.md) ([简体中文](docs/CONTRIBUTING_NPU.zh-CN.md))
- Single source of truth SoC registry: [`crates/voice-hal/soc_registry.toml`](crates/voice-hal/soc_registry.toml)
- Repository AI agent instructions: [`AGENTS.md`](AGENTS.md)

</details>

---

## Acknowledgments & License

Built on top of open research and libraries: [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

Licensed under the [Apache License 2.0](LICENSE).
