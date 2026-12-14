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

<details>
<summary><strong>简体中文</strong></summary>

<br>

<p align="center">
  <img src="docs/assets/bellbird_hero_zh.png" alt="Bellbird — 端侧神经语音引擎与极简离线安卓系统 TTS" width="100%">
</p>

# Bellbird · 雏凤清于老凤声

> **让每一本书，都娓娓道来。**

Bellbird 是免费开源的安卓离线 AI 听书引擎，聚焦 **2.0B [VoxCPM2](https://github.com/OpenBMB/VoxCPM)（原生 48 kHz）** 手机端侧 NPU 极致优化。无需联网、零 `INTERNET` 权限，直接接入阅读（Legado）、静读天下、微信读书等支持系统朗读的阅读器。

**[先听《秋风旧信》（48 kHz 原声）](https://keanji-x.github.io/bellbird/?track=0#listen)** · **[🗺️ 设备与芯片支持地图](#设备与芯片支持地图)** · **[⬇️ 下载主应用 Beta (`v1.0.0-beta.12`)](https://github.com/keanji-x/bellbird/releases/tag/v1.0.0-beta.12)** · **[🔍 Bellbird-Detect.apk (`v0.2.0`)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**

VoxCPM2 2.0B Full-NPU 主应用首版测试包 [`v1.0.0-beta.12`](https://github.com/keanji-x/bellbird/releases/tag/v1.0.0-beta.12)（`1.59 GiB`，骁龙 8 Elite / Hexagon `v79`）与零权限硬件检测工具 `Bellbird-Detect.apk` 均已发布至 GitHub Releases。

---

## 核心亮点

- **极致自然的 48 kHz 广播级人声。** 告别机械电子音——`2.0B` 语音大模型原生理解语境，端侧直出 48 kHz 高解析度人声，音色稳如磐石、气口停顿自然，听长篇小说久听不累。
- **随心克隆与创建角色。** 导入几秒钟参考音频即可在手机本地克隆任意声音，也可以直接用文字描述“捏”出新声线并保存到专属角色库，给不同的书配上最贴合的播讲声音。
- **后台稳播、零泄漏、100% 离线。** 纯原生 Kotlin 服务在后台静默接管安卓系统朗读（阅读/Legado、静读天下等），息屏连听 2 小时零卡顿，停播即回落至 `0.15 W` 零后台耗电；全程 **100% 离线、零 `INTERNET` 权限**（当前正在持续推进 2-step 蒸馏与 `B=4` 批量深睡进一步降功耗）。

## 关键真机数据（小米 15 · VoxCPM2 2.0B · 48 kHz）

| 指标 | 拔电真机实测结果 |
| :--- | :--- |
| **速度与首包** | Full-NPU `B=1` **`1.60×` 实时**（**`232 ms`** 首包）· `B=4` 合批 **`2.67×` 实时** |
| **内存占用** | 完整 2.0B 模型峰值仅 **`717 MB` RSS**（Slim W4 + 原地 KV 前缀缓存） |
| **语音质量** | SenseVoice 盲测 **`0.00%` CER / `0.00%` 拼音 SER**（0 吞字、0 欠载、48 kHz） |
| **整机功耗** | 阅读（Legado）`1.2×` 熄屏实测 **`3.6–4.4 W`**（停播 **`0.15 W`** 零泄漏）· 批量 `B=4` 深睡 **`2.50 W`**（`-40%`） |

> 完整各机型测试明细（含红米 K60 `v69` 与社区机型实测表）已独立维护于 **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**，欢迎社区提交自己的设备数据！

## 整体架构与快速构建

```text
app/  （极简深色莫兰迪 Flutter UI  +  纯原生 Kotlin BellbirdTtsService · 后台零唤醒 Flutter）
  │
  ▼  冻结 6-API C-ABI（crates/voice-contract/include/voice_engine.h）
libvoice_engine.so  （~1.8 MB arm64-v8a · 仅依赖 Bionic · Android 15+ 16KB 页对齐）
  ├── voice-service   常驻生命周期、系统温控联动、并发取消保护、C-ABI 导出
  ├── voice-models    VoxCPM2 2.0B .qtts 加载器、48 kHz AudioVAE、纯 Rust 扩散调度、
  │                   原地 KV 前缀缓存、零样本音色克隆与预置风格控制
  └── voice-hal       soc_registry.toml 单源注册表、Arm KleidiAI（SME2/i8mm/DotProd）、
                      ADPF / core_ctl 调度、ABI v3 多插件发现（libvoice_plugin_<backend>.so）
```

```bash
# 1. 运行打包器和 Rust 测试，并交叉编译 arm64 libvoice_engine.so（KleidiAI）
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. 打包官方 VoxCPM2 (2.0B) 权重为标准 .qtts 文件
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/VoxCPM2 \
  --output target/models/voxcpm2.qtts

# 3. 配置化一键打包 Full-NPU 精简 APK（详见 docs/BUILD_APK.zh-CN.md）
python3 scripts/build-apk.py --doctor
python3 scripts/build-apk.py --profile voxcpm2-npu-v79

# 4. 编译零权限 Bellbird-Detect.apk 或验收独立 ABI v3 NPU 插件
./tools/detect-app/build.sh
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute
```

## 设备与芯片支持地图

> **所有 64 位（`arm64-v8a`）安卓手机均已支持离线 CPU 朗读（Arm KleidiAI 加速）。**
> 下表记录各芯片的 **NPU 硬件加速** 适配与社区点亮进度（真源同步自 [`soc_registry.toml`](crates/voice-hal/soc_registry.toml)）：

**图例**：🟢 `已实机验证` · 🟡 `已内置兼容（急需真机点亮）` · 🔍 `仅识别（待实测解锁）` · ⚪ `欢迎点亮`

| 芯片阵营 / 型号 | 芯片代号 | 加速目标 | 当前状态 | 实测机型 / 点亮进度 |
| :--- | :--- | :--- | :---: | :--- |
| **高通 骁龙 8 至尊版** | `SM8750` | `qnn:v79` | 🟢 已验证 | 小米 15（VoxCPM2 2.0B Full-NPU + Detect） |
| **高通 骁龙 8+ Gen 1** | `SM8475` | `qnn:v69` | 🟢 已验证 | 红米 K60（VoxCPM2 2.0B Hybrid HTP + Detect 沙箱） |
| **高通 骁龙 8 Elite Gen 5** | `SM8850` | `qnn:v81` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 3** | `SM8650` | `qnn:v75` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 2** | `SM8550` | `qnn:v73` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 1** | `SM8450` | `qnn:v69` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8s Gen 4 / 8s Gen 3** | `SM8735` / `SM8635` | `qnn:v73` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **高通 骁龙 7+ Gen 3 / 7+ Gen 2** | `SM7675` / `SM7475` | `qnn:v73` / `v69` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **高通 骁龙 7 Gen 3 / 7s Gen 3 / 7 Gen 1** | `SM7550` / `SM7635` / `SM7450` | `qnn:v69` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **联发科 天玑 / Helio** | `MT*` | 独立插件通道 | ⚪ 欢迎点亮 | 已测 Detect：Redmi Note 11 Pro (`MT6781`)、三星 Galaxy A12；开放跨厂商插件 |
| **三星 Exynos / Google Tensor / 华为麒麟** | — | 独立插件通道 | ⚪ 欢迎点亮 | CPU 离线可用；欢迎提交 `Bellbird-Detect` 硬件档案与跨厂商插件 |
| **旧款骁龙（如 骁龙 865 等）** | `SM8250` 等 | CPU 回退 | ⚪ CPU 可用 | 已测 Detect：小米 10；自动安全回退 CPU 离线朗读 |

## 帮我们适配你的手机（1 分钟 / 扔给 AI 自动搞定）

- **方式一（扔给 AI 自动搞定）：** 把下面这句话发给任意 AI（豆包 / DeepSeek / ChatGPT / Claude / Cursor / Claude Code / Codex / Antigravity 等）：
  ```text
  请阅读这份 Bellbird AI 领航手册并一步步帮我完成我手机的硬件检测与适配：
  https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.zh-CN.md
  ```
- **方式二（纯手机 1 分钟手动完成）：** 直接下载安装 **[`Bellbird-Detect.apk` (v0.2.0)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**（[SHA-256 校验](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0)）→ 点 **运行硬件检测** → 点 **复制报告** → 粘贴到 **[设备硬件报告表单](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)**。
- **开发者通道：** [NPU 贡献与插件指南](docs/CONTRIBUTING_NPU.zh-CN.md) · [单一芯片注册表](crates/voice-hal/soc_registry.toml) · [开发导航](docs/README.md) · [AI Agent 规范](AGENTS.md)

</details>

---

# Bellbird

> **Give every book a voice.**

Bellbird is an open-source, fully offline Android AI reading engine focused on **2.0B [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (native 48 kHz)** on-device NPU acceleration. It requires **zero `INTERNET` permission** and works seamlessly with Moon+ Reader, ReadEra, Librera, and any app that supports Android system TTS.

**[Listen to 48 kHz samples](https://keanji-x.github.io/bellbird/en.html)** · [中文 48 kHz 原声试听](https://keanji-x.github.io/bellbird/?track=0#listen) · **[🗺️ Device Support Map](#device-support-map)** · **[⬇️ Download App Beta (`v1.0.0-beta.12` · Snapdragon 8 Elite)](https://github.com/keanji-x/bellbird/releases/tag/v1.0.0-beta.12)** · **[🔍 Bellbird-Detect.apk (`v0.2.0`)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**

The first VoxCPM2 2.0B Full-NPU beta APK [`v1.0.0-beta.12`](https://github.com/keanji-x/bellbird/releases/tag/v1.0.0-beta.12) (`1.59 GiB`, Snapdragon 8 Elite / Hexagon `v79`) and zero-permission `Bellbird-Detect.apk` are both available on GitHub Releases.

---

## Real-Device Audio Samples (Xiaomi 15 Native 48 kHz Full-NPU · Click to Play)

> Every sample below was synthesized **100% offline on a real Xiaomi 15** running **VoxCPM2 2.0B (native 48 kHz Full-NPU)** — no cloud, no downsampling, and no dynamic compression:

| Sample | Voice Persona | Character & Acoustic Notes | Click to Listen |
| :--- | :--- | :--- | :--- |
| **《秋风旧信》 Autumn Letter** (38s, ZH) | Warm Female Audiobook | Close-mic warmth, steady timbre, natural nuance | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/autumn_letter.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=0#listen) |
| **《夜色青石街》 Rainy Alley** (37s, ZH) | Deep Male Suspense | Grounded baritone, rock-steady tone, zero drift | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/rainy_alley.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=1#listen) |
| **《云海剑鸣》 Cloud Sword** (45s, ZH) | Crisp Young Wuxia | Clean diction, lively cadence, vivid storytelling | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/cloud_sword.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=2#listen) |
| **Harbor Dawn** (30s, EN) | Warm Male Studio | Rich 48 kHz air, effortless audiobook pacing | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-harbor.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) |
| **Autumn Letters** (35s, EN) | Gentle Female Memoir | Crisp close-mic intimacy, natural warmth | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-autumn.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=1#listen) |
| **Midnight Call** (27s, EN) | Deep Male Noir | Measured documentary tone, clean studio detail | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-midnight.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=2#listen) |

---

## Why Bellbird

- **Studio-grade native 48 kHz voices.** Leave robotic TTS behind — a `2.0B` speech language model renders crisp, expressive 48 kHz narration directly on your phone with rock-steady timbre and natural breathing pauses for hours of effortless listening.
- **Clone & create character voices effortlessly.** Drop in a few seconds of audio to clone a voice locally on-device, or design new character voices with plain text prompts and save them to your own voice library for every book.
- **Rock-solid background reading, 100% offline.** Pure native Kotlin Android TTS service runs silently in the background with screen off (Moon+ Reader, ReadEra, Legado, etc.) — drops straight back to `0.15 W` when paused (zero background leak) with **zero `INTERNET` permission**, while ongoing 2-step distillation and `B=4` batching target even lower active power.

---

## Key Highlights (Xiaomi 15 · VoxCPM2 2.0B · 48 kHz)

| Metric | Real-Device Result (Unplugged) |
| :--- | :--- |
| **Speed & Latency** | **`1.60×` real-time** (`232 ms` TTFA) in Full-NPU `B=1` · **`2.67×`** in `B=4` |
| **Memory** | **`717 MB` Peak RSS** for the complete 2.0B model (Slim W4 + KV prefix cache) |
| **Speech Quality** | **`0.00%` CER / `0.00%` SER** (SenseVoice blind ASR, `DEL=0`, 48 kHz, 0 underruns) |
| **Power** | **`3.6–4.4 W`** in real screen-off Legado `1.2×` `B=1` reading (**`0.15 W`** idle, zero leak) · **`2.50 W`** in `B=4` batch burst-sleep (`-40%`) |

> Detailed per-device benchmarks (including Redmi K60 `v69` & community submissions) live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — PRs for new devices welcome!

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
| [`docs/`](docs/README.md) | [Device benchmarks](docs/BENCHMARKS.md), [NPU contribution guide](docs/CONTRIBUTING_NPU.md), [heterogeneous architecture](docs/HETEROGENEOUS_ARCHITECTURE.md), and [model format](docs/QTTS_FORMAT.md) |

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

# 3. Config-driven Full-NPU Slim APK build (see docs/BUILD_APK.md)
python3 scripts/build-apk.py --doctor
python3 scripts/build-apk.py --profile voxcpm2-npu-v79

# 4. Build zero-permission Bellbird-Detect.apk or verify a standalone ABI v3 NPU plugin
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
