<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — 端侧神经语音引擎与极简离线安卓系统 TTS" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/"><strong>在线试听体验 ↗</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://keanji-x.github.io/bellbird/"><img src="https://img.shields.io/badge/在线试听-听听真实效果-E7C29A.svg?style=flat-square&labelColor=1E242B" alt="在线试听"></a>
  <img src="https://img.shields.io/badge/核心引擎-Rust_%2B_KleidiAI-1E242B.svg?style=flat-square" alt="Rust + KleidiAI">
  <img src="https://img.shields.io/badge/运行时体积-1.3_MB_.so-9A6357.svg?style=flat-square" alt="1.3 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_页对齐-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB 对齐">
</p>

---

# Bellbird · 雏凤清于老凤声

> **把开源语音大模型装进手机——完全离线，装完即听。**

**Bellbird**（`io.bellbird.tts`）是一个仅 **`1.3 MB`** 的 Rust 端侧语音推理引擎，搭配一款极简安静的 **Android 系统级 TTS 应用**。安装后将 **Bellbird** 设为手机首选语音引擎，即可在 **Legado（开源阅读）/ 微信读书 / 静读天下** 等一切阅读 App 中畅听自然流畅的离线有声书——零云端费用、零 `INTERNET` 权限、无需折腾网盘导包。

🎧 **浏览器里直接试听手机本地合成的真实样音：** [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/)

---

## 核心亮点

- **一套 `1.3 MB` 极小内核，驱动两大旗舰语音大模型** — 通过冻结的 6-API C-ABI 与统一 `.qtts` 紧凑格式，同一份引擎动态驱动 **Qwen3-TTS-12Hz-1.7B**（主力多音色长篇有声书）与 **OpenBMB VoxCPM 1.5**（44.1 kHz 轻量管线）。
- **后台朗读与分阶段诊断** — 原生 Kotlin 服务处理系统 TTS 请求，无需启动 Flutter。用 [七阶段回放](docs/STAGE_RUNTIME.md) 分别测量生成、解码和音频处理开销。
- **开箱即用，彻底离线无打扰** — 权重零拷贝 `mmap` 内置、零 `INTERNET` 权限、完整兼容 Android 15+ 16KB 页对齐，配以克制安静的深色莫兰迪单页界面。

---

## 真机实测表现

以下是小米 15 早期版本的离线合成数据。RTF 为合成耗时除以音频时长，越低越快。

| 模型 | 负载 | 离线 RTF | 相对实时速度 |
|---|---|---:|---:|
| Qwen3-TTS 1.7B | 五句有声书，段内 B4 | 0.533 | 1.88× |
| Qwen3-TTS 1.7B | 单句 B1 | 0.738 | 1.36× |
| VoxCPM 1.5 | 6 步 / 10 步 | 0.448 / 0.672 | 2.23× / 1.49× |

**息屏播放仍有欠载。** 在小米 15 的 1.25× 模拟消费测试中，M10 的两轮《秋风旧信》合计出现 17 次欠载。保存的两份 WAV 经 SenseVoice 检查均未检出漏字（每份 0/76）。详见 [对照条件与逐轮记录](docs/M10_EVALUATION.md)。

---

## 整体架构

```text
app/  （极简深色莫兰迪 Flutter UI  +  纯原生 Kotlin BellbirdTtsService · 后台零唤醒 Flutter）
  │
  ▼  冻结 6-API C-ABI（crates/voice-contract/include/voice_engine.h）
libvoice_engine.so  （1.3 MB arm64-v8a · Android 15+ 16KB 页对齐）
  ├── voice-service   常驻生命周期、系统温控联动、并发取消保护、C-ABI 导出
  ├── voice-models    统一 .qtts 加载器、有状态零重叠流式 Code2Wav / AudioVAE 与 Sonic 变速
  └── voice-hal       Arm KleidiAI（SME2/i8mm/DotProd）、FP16/Q8 微内核、统一大核池、
                      core_ctl / ADPF 自适应调度、首次加载本机 .repack 缓存
```

| 目录 | 职责 |
| :--- | :--- |
| `crates/` | Rust 核心工作空间（`voice-contract`、`voice-hal`、`voice-models`、`voice-service`、`voice-cli`） |
| `tools/qtts-packer/` | 将官方 HuggingFace 权重打包为紧凑设备无关的 `.qtts` 文件 |
| `tools/eval-bench/` | 五层 SenseVoice 盲测吞字与真机播放稳定性评测链 |
| `app/` | 极简单页 Flutter UI、纯原生 Android 系统 TTS 壳（`io.bellbird.tts`）与 C-JNI 零拷贝桥 |
| `site/` | 中英双语在线试听官网，部署于 [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/) |
| [`docs/`](docs/README.md) | 开发导航、[阶段接口](docs/STAGE_RUNTIME.md)、[容器格式](docs/QTTS_FORMAT.md)与[实测数据](docs/M10_EVALUATION.md) |

---

## 快速构建

只需测试 Rust 内核或运行无权重基准，可从[开发导航](docs/README.md)开始。下方完整验证需要 Rust、Android NDK，以及带有 NumPy、pytest 和 PyTorch 的 Python 3.11+ 环境。签名打包另需 Flutter、Android SDK 和签名配置。

```bash
# 1. 运行打包器和 Rust 测试，并交叉编译 Android 真实后端
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. 打包官方权重为 .qtts（支持 Qwen3-TTS 1.7B 或 VoxCPM 1.5）
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --output target/models/qwen3_tts_1.7b_customvoice.qtts

# 3. 一键编译 1.3 MB 引擎并打出 16KB 对齐、正式签名的 Release APK（qwen3 | voxcpm15 | shell | all）
./scripts/release.sh --version v1.0.0-beta.1 --target qwen3
```

安装 APK 后，点击底部 **「设为手机朗读引擎」** 将 **Bellbird** 设为系统首选文字转语音引擎，即可在任意阅读 App 中离线畅听。

---

## 致谢与协议

感谢以下开源模型与底层库：[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)、[OpenBMB VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM)、[Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。

本项目基于 [Apache License 2.0](LICENSE) 开源。
