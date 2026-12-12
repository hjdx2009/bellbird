<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — 端侧神经语音引擎与极简离线安卓系统 TTS" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <img src="https://img.shields.io/badge/核心引擎-Rust_%2B_KleidiAI-1E242B.svg?style=flat-square" alt="Rust + KleidiAI">
  <img src="https://img.shields.io/badge/运行时体积-1.2_MB_.so-9A6357.svg?style=flat-square" alt="1.2 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_页对齐-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB 对齐">
</p>

---

# Bellbird · 雏凤清于老凤声

> **把录音室级神经语音大模型装进手机——100% 离线、装完即听。**

**Bellbird** 是一个仅 **`1.2 MB`** 的 Rust 端侧语音推理引擎，搭配一款博朗（Dieter Rams）工业美学风格的**极简 Android 系统级 TTS 应用**。安装后一键设为系统默认语音引擎，即可让 **Legado（开源阅读）/ 微信读书 / 静读天下** 等一切阅读 App 拥有媲美真人的离线有声书听感——零云端费用、零联网权限、无需折腾网盘导包。

---

## 核心亮点

- **一套 `1.2 MB` 极小内核，通吃两大旗舰语音大模型** — 通过冻结的 6-API C-ABI 与统一 `.qtts` 紧凑格式，同一份引擎动态驱动 **Qwen3-TTS-12Hz-1.7B**（多音色长篇有声书）与 **OpenBMB VoxCPM 1.5**（44.1 kHz 轻量超清人声）。
- **专为长篇听书打磨的速度与低温体验** — 旗舰手机端可达 **`1.88× – 2.23×` 实时速度**，连读 30 句结温稳控 **`50°C`**，热启 `< 1 ms`；息屏后台走 **216 行纯原生 Kotlin `TextToSpeechService`**，绝不拉起 UI 引擎。
- **开箱即用，彻底离线无打扰** — 权重零拷贝 `mmap` 内置、零 `INTERNET` 权限、完整兼容 Android 15+ 16KB 页对齐，配以克制安静的单页博朗口袋播音机界面。

---

## 真机实测表现

实测设备：零售版 **小米 15**（骁龙 8 Elite `SM8750`）：

| 模型 | 模型包体积 | 合成速度（端到端 RTF ↓） | 首包出声（TTFA） | 峰值内存（RSS） | 热态冷启 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VoxCPM 1.5** *（44.1 kHz · 6 步）* | **722 MB** | **`2.23×` 实时** *（RTF `0.448`）* | **`274 ms`** | **`624 MB`** | **`0.60 ms`** |
| **VoxCPM 1.5** *（44.1 kHz · 10 步）* | **722 MB** | **`1.49×` 实时** *（RTF `0.672`）* | **`315 ms`** | **`624 MB`** | **`0.60 ms`** |
| **Qwen3-TTS 1.7B** *（有声书 `B=4`）* | **1.47 GiB** | **`1.88×` 实时** *（RTF `0.533`）* | **`637 ms`** *（热缓存）* | **`1.55 GB`** | **`0.55 ms`** |
| **Qwen3-TTS 1.7B** *（单短句 `B=1`）* | **1.47 GiB** | **`1.36×` 实时** *（RTF `0.738`）* | **`637 ms`** *（热缓存）* | **`1.40 GB`** | **`0.55 ms`** |

*长篇烤机验证：连续 30 句 SoC 结温稳控 `50.0°C`、零内存泄漏（VoxCPM 1.5 稳锁 `600 MB`；1.7B 连跑 45 句仅掉电约 `1%`）。*

---

## 整体架构

```text
app/  （博朗极简单页 Flutter UI  +  216 行纯原生 Kotlin TextToSpeechService）
  │
  ▼  冻结 6-API C-ABI（crates/voice-contract/include/voice_engine.h）
libvoice_engine.so  （1.2 MB arm64-v8a · Android 15+ 16KB 页对齐）
  ├── voice-service   生命周期管理、系统温控联动、C-ABI 导出
  ├── voice-models    统一 .qtts 加载器 + Qwen3-TTS 1.7B / VoxCPM 1.5 推理管线
  └── voice-hal       Arm KleidiAI（SME2/i8mm/DotProd）、FP16/Q8 微内核、
                      核簇感知无锁线程池、首次加载本机 .repack 缓存
```

| 目录 | 职责 |
| :--- | :--- |
| `crates/` | Rust 核心工作空间（`voice-contract`、`voice-hal`、`voice-models`、`voice-service`、`voice-cli`） |
| `tools/qtts-packer/` | 将官方 HuggingFace 权重打包为紧凑设备无关的 `.qtts` 文件 |
| `app/` | 博朗极简单页 Flutter UI、纯原生 Android 系统 TTS 壳与 C-JNI 零拷贝桥 |
| `design/` | 终稿矢量品牌图标（`design/icons/`）与 Flutter 真机渲染快照 |
| `docs/` | 架构规格书（[SPEC.md](docs/SPEC.md)）与容器格式规范（[QTTS_FORMAT.md](docs/QTTS_FORMAT.md)） |

---

## 快速构建

```bash
# 1. 运行全量单测与 Android arm64-v8a 16KB 页对齐校验
./scripts/verify-all.sh

# 2. 打包官方权重为 .qtts（支持 Qwen3-TTS 1.7B 或 VoxCPM 1.5）
python3 -m qtts_packer pack \
  --model-dir /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --output app/android/app/src/main/assets/qwen3_1.7b_customvoice.qtts

# 3. 编译 1.2 MB 原生引擎并打包 Android Release APK
./app/scripts/build_native.sh
cd app && flutter build apk --release --target-platform android-arm64
```

安装 APK 后，点击底部 **「一键开启」** 将 **Bellbird** 设为系统默认文字转语音引擎，即可在任意阅读 App 中离线畅听。

---

## 致谢与协议

感谢以下开源模型与底层库：[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)、[OpenBMB VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM)、[Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。

本项目基于 [Apache License 2.0](LICENSE) 开源。
