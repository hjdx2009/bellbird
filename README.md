<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — On-Device Neural Voice Engine & Offline Android System TTS" width="100%">
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://keanji-x.github.io/bellbird/en.html"><img src="https://img.shields.io/badge/Audio_Demo-Listen_Online-E7C29A.svg?style=flat-square&labelColor=1E242B" alt="Live Audio Demo"></a>
  <img src="https://img.shields.io/badge/Model_Focus-VoxCPM2_2.0B_(48kHz)-1E242B.svg?style=flat-square" alt="VoxCPM2 2.0B (48 kHz)">
  <img src="https://img.shields.io/badge/Core-Rust_%2B_KleidiAI_%2B_NPU_ABI_v3-1E242B.svg?style=flat-square" alt="Rust + KleidiAI + NPU ABI v3">
  <img src="https://img.shields.io/badge/Runtime-~1.8_MB_.so-9A6357.svg?style=flat-square" alt="~1.8 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_Ready-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB Ready">
</p>

---

# Bellbird

> **Give every book a voice.**

Bellbird is an open-source, fully offline Android text-to-speech engine **focused exclusively on on-device NPU optimization for the 2.0B [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (48 kHz) speech model** (no multi-model sprawl). It works with reading apps that support Android system TTS, requires **zero `INTERNET` permission**, and keeps its `~1.8 MB` core engine strictly free of vendor NPU SDKs.

**[Listen to online samples](https://keanji-x.github.io/bellbird/en.html)** · [中文试听](https://keanji-x.github.io/bellbird/) · **[🗺️ Device Support Map](#device-support-map)** · **[⬇️ Download Bellbird-Detect.apk (v0.2.0)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**

`Bellbird-Detect.apk` (zero-permission hardware profiler) is publicly released now; the main VoxCPM2 2.0B NPU Android TTS app is in active beta testing on real Snapdragon devices.

---

## Why Bellbird

- **Deep single-model NPU focus on VoxCPM2 2.0B (48 kHz).** Instead of spreading across multiple TTS families, Bellbird puts all quantization, graph, and kernel optimization into VoxCPM2 2.0B: Slim W4A16 LM/LocEnc quantization, in-place 36-layer HTP LM KV prefix cache, native zero-shot voice cloning (`.bbvoice`), and preset style/pace control without WSOLA stacking.
- **Zero-SDK-pollution plugin architecture (ABI v3).** Core `libvoice_engine.so` (`~1.8 MB`, 16 KB page-aligned, Bionic-only `DT_NEEDED`) lazily loads optional standalone vendor NPU plugins (`libvoice_plugin_<backend>.so`) via ABI v3 and fails closed cleanly to Arm KleidiAI CPU.
- **Native background reading.** Pure Kotlin `BellbirdTtsService` handles Android system TTS & audiobook requests without waking Flutter.

---

## Real-Device Speech Quality & NPU Performance (VoxCPM2 2.0B · 48 kHz)

All measurements below are from **unplugged real phones** using battery coulomb-counter power accounting and **blind SenseVoice-Small ASR** deletion/CER checks (lower RTF is faster; `< 1.0` is faster than real time):

| Device & VoxCPM2 2.0B Profile | Latency / Speed | Peak RSS | Unplugged Power & Speech Quality |
| :--- | :--- | :---: | :--- |
| **Xiaomi 15** (`SM8750` / `v79` Full-NPU `B=1`, `balanced`, KV prefix cache + Slim W4) | Prefill **`112 ms`** · TTFA **`232 ms`** · **`RTF 0.625` (`1.60×`)** | **`717 MB`** *(NPU `1.22 GB`)* | **`4.41 W`** (`14.36 mAh/min`), **`DEL=0`, `0.00%` CER / `0.00%` SER**, studio-clean 48 kHz |
| **Xiaomi 15** (`SM8750` / `v79` Full-NPU `B=1`, `sustained`, `1.50×` stream) | **`0` underruns (`0.0 ms` stalls)** · CPU time **`-5.4×`** | `1,732 MB` *(W8 baseline)* | `0.42` avg CPU core, **`DEL=0`, `0.00%` CER / `0.00%` SER**, 0 clipping / 0 pops |
| **Xiaomi 15** (`SM8750` / `v79` Hybrid `B=4` burst-sleep, 4-sentence batch) | **`RTF 0.375` (`2.67×`)** | `2,245 MB` | **`2.50 W` (`-40%`)**, **`8.27 mAh/min`**, battery cools **`-0.3°C`** while playing |
| **Redmi K60** (`SM8475` / `v69` Hybrid `B=4` `burst`, screen-off Dozing) | **`RTF 1.37`** (`3.18×` vs CPU `4.34`) · `LocEnc` `8.2–15.9×` | `2,267 MB` | `110/110` chars **`DEL=0`, `0.00%` CER**, `+0.0°C` steady in `balanced` |

> **Honest physical boundaries:** On Snapdragon 8 Elite (`v79`), Full-NPU `B=1` fits the entire 2.0B model into **`717 MB` Peak RSS** at `1.60×` real-time (`232 ms` TTFA) with `0.00%` blind ASR error, while `Hybrid B=4` burst-sleep pushes power down to **`2.50 W`** (`2.67×` real-time). On 2022 Hexagon `v69` (Redmi K60), 6-step W8A16 hits the hardware compute floor around `1.37 RTF` (`3.18×` faster than CPU); pushing older `v69` chips below `1.0 RTF` requires 2-step MeanFlow distillation.

---

## Architecture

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
| `tools/detect-app/` | Zero-permission `Bellbird-Detect.apk` (`io.bellbird.detect`) for zero-PC device hardware profiling |
| `tools/qtts-packer/` | Packs official VoxCPM2 HuggingFace checkpoints into compact, device-independent `.qtts` files |
| `tools/qnn-locdit-export/` | Exports & offline-compiles VoxCPM2 NPU subgraphs (`accel_bundle_manifest.json` SHA-256 bound) |
| `tools/eval-bench/` | Five-layer blind SenseVoice deletion & live Android playback benchmark |
| `app/` | Single-page Flutter UI, native Android `BellbirdTtsService` (`io.bellbird.tts`), and C-JNI bridge |
| `site/` | Live bilingual listening demo published at [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/en.html) |
| [`docs/`](docs/README.md) | Developer guide, [NPU contribution guide](docs/CONTRIBUTING_NPU.md), [heterogeneous architecture](docs/HETEROGENEOUS_ARCHITECTURE.md), and [model format](docs/QTTS_FORMAT.md) |

---

## Quick Start

For Rust checks and plugin verification without model weights, start with the [developer guide](docs/README.md). Full Android builds require Rust, Android NDK r29, Android SDK, and Python 3.11+ (`numpy`, `pytest`).

```bash
# 1. Run packer & Rust tests and cross-compile libvoice_engine.so (arm64-v8a, KleidiAI)
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. Pack official VoxCPM2 (2.0B) weights into a canonical .qtts container
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/VoxCPM2 \
  --output target/models/voxcpm2.qtts

# 3. Build zero-permission Bellbird-Detect.apk or verify a standalone ABI v3 NPU plugin
./tools/detect-app/build.sh
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute
```

Install the APK, tap **Set as phone speech engine** to select **Bellbird** in Android's TTS settings, and listen offline in a reader that supports Android system TTS.

---

## Device Support Map

> **All 64-bit (`arm64-v8a`) Android phones already support offline CPU synthesis via Arm KleidiAI.**
> The map below tracks **NPU hardware acceleration** status by chipset (matched by SoC, not phone brand; source of truth: [`soc_registry.toml`](crates/voice-hal/soc_registry.toml)):

**Legend:** 🟢 `Verified` (tested on real silicon) · 🟡 `Compat` (**help light it up on real hardware**) · 🔍 `Detect Only` (recognized, safe CPU fallback until verified) · ⚪ `Open / Welcome` (CPU works, welcoming profiles & standalone plugins)

| Chipset Family / Model | SoC Token | Target | Status | Tested Devices / Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Snapdragon 8 Elite** | `SM8750` | `qnn:v79` | 🟢 Verified | Xiaomi 15 (Full-NPU VoxCPM2 2.0B + Detect) |
| **Snapdragon 8+ Gen 1** | `SM8475` | `qnn:v69` | 🟢 Verified | Redmi K60 (Hybrid HTP VoxCPM2 2.0B + Detect sandbox) |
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

Built on top of open research and libraries: [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

Licensed under the [Apache License 2.0](LICENSE).
