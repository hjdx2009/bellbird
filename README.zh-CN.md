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

> **让每一本书，都娓娓道来。**

Bellbird 是免费开源的 Android 离线 AI 朗读引擎。它能在手机上把书里的文字读出来，适用于支持系统朗读的阅读器。应用无需申请 `INTERNET` 权限。

**[先听《秋风旧信》](https://keanji-x.github.io/bellbird/)** · [English samples](https://keanji-x.github.io/bellbird/en.html) · **[🗺️ 设备与芯片支持地图](#设备与芯片支持地图)** · **[⬇️ 下载 Bellbird-Detect.apk (v0.2.0)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**

网页播放的是 Bellbird 预先合成的片段。安卓应用仍在开发中，首个公开安装包待发布，息屏连续播放还在优化。

---

## 核心亮点

- **两款模型共用一个引擎。** 1.3 MB 指 Rust 原生库大小，未计入模型和客户端。引擎支持 Qwen3-TTS 1.7B 和 VoxCPM 1.5。VoxCPM 原生生成 44.1 kHz 音频，两条管线均向 Android 输出 24 kHz PCM。
- **后台朗读与分阶段诊断** — 原生 Kotlin 服务处理系统 TTS 请求，无需启动 Flutter。用 [七阶段回放](docs/STAGE_RUNTIME.md) 分别测量生成、解码和音频处理开销。
- **内置模型。** 完整版把模型权重放在 APK 内，引擎直接映射读取，无需另行导入语音包。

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
| `plugins/` | 可选独立 ABI v3 NPU 加速插件（`voice-plugin-qnn/`、`voice-plugin-template/`） |
| `tools/detect-app/` | 零权限独立设备探测应用 `Bellbird-Detect.apk`（`io.bellbird.detect`，无需电脑贡献硬件档案） |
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

安装 APK 后，点击底部 **「设为手机朗读引擎」** 将 **Bellbird** 设为系统首选文字转语音引擎，再到支持系统朗读的阅读器中启用该功能。

---

## 设备与芯片支持地图

> **所有 64 位（`arm64-v8a`）安卓手机均已支持离线 CPU 朗读（Arm KleidiAI 加速）。**
> 下表记录各芯片的 **NPU 硬件加速** 适配与社区点亮进度（Bellbird 按芯片匹配，同一芯片不限手机品牌；真源同步自 [`soc_registry.toml`](crates/voice-hal/soc_registry.toml)）：

**图例**：🟢 `已实机验证`（NPU 加速可用） · 🟡 `已内置兼容`（**急需真机点亮**） · 🔍 `仅识别`（默认走 CPU，待实测解锁） · ⚪ `欢迎点亮`（CPU 可用，待收录 / 跨厂商插件）

| 芯片阵营 / 型号 | 芯片代号 | 加速目标 | 当前状态 | 实测机型 / 点亮进度 |
| :--- | :--- | :--- | :---: | :--- |
| **高通 骁龙 8 至尊版** | `SM8750` | `qnn:v79` | 🟢 已验证 | 小米 15（全管线 HTP + Detect）、三星 Galaxy S25+（Detect 沙箱） |
| **高通 骁龙 8+ Gen 1** | `SM8475` | `qnn:v69` | 🟢 已验证 | 红米 K60（Detect 沙箱 + CLI 实测） |
| **高通 骁龙 8 Elite Gen 5** | `SM8850` | `qnn:v81` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 3** | `SM8650` | `qnn:v75` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 2** | `SM8550` | `qnn:v73` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 1** | `SM8450` | `qnn:v69` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8s Gen 4 / 8s Gen 3** | `SM8735` / `SM8635` | `qnn:v73` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **高通 骁龙 7+ Gen 3 / 7+ Gen 2** | `SM7675` / `SM7475` | `qnn:v73` / `v69` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **高通 骁龙 7 Gen 3 / 7s Gen 3 / 7 Gen 1** | `SM7550` / `SM7635` / `SM7450` | `qnn:v69` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **联发科 天玑 / Helio** | `MT*` | 独立插件通道 | ⚪ 欢迎点亮 | 已测 Detect：Redmi Note 11 Pro (`MT6781`)、三星 Galaxy A12；CPU 可用，开放跨厂商插件 |
| **三星 Exynos / Google Tensor / 华为麒麟** | — | 独立插件通道 | ⚪ 欢迎点亮 | CPU 离线可用；欢迎提交 `Bellbird-Detect` 硬件档案与跨厂商插件 |
| **旧款骁龙（如 骁龙 865 等）** | `SM8250` 等 | CPU 回退 | ⚪ CPU 可用 | 已测 Detect：小米 10；自动安全回退 CPU 离线朗读 |

> **你的芯片还是 🟡 / 🔍 / ⚪，或者同芯片但不同品牌（如一加、OPPO、vivo、iQOO、荣耀、三星）？**
> 只需要 1 分钟就能帮社区点亮它！

---

## 帮我们适配你的手机

不懂代码、没有电脑也能参与！只需要帮我们收集一份**不含任何隐私**的手机芯片报告（0 权限、不连网）：

### 方式一：最省心 — 直接扔给 AI 帮你搞定（有手就行）

把下面这段话复制发给任意 AI（**豆包、DeepSeek、ChatGPT、Claude、Cursor、Claude Code、Codex、Antigravity** 等），AI 会像朋友一样一步步带你操作，有电脑还能直接帮你连手机和提交：

```text
请阅读这份 Bellbird AI 领航手册并一步步帮我完成我手机的硬件检测与适配：
https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.zh-CN.md
```

> 如果你的 AI 回复“打不开链接”，点进 [`docs/AI_ONBOARDING.zh-CN.md`](docs/AI_ONBOARDING.zh-CN.md) 复制全文（或下载文件）直接发给它就行。

### 方式二：纯手机 1 分钟手动完成（不用电脑、不用开 ADB）

1. 在手机上直接下载安装 **[`Bellbird-Detect.apk`（v0.2.0 直链，~2.6 MB）](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**（[发布页与 SHA-256 校验](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0) · 独立小工具，0 权限，不会覆盖主应用）。
2. 打开后点 **运行硬件检测**（英文系统为 `Run Hardware Detect`，约 2 秒完成；结果里看到 `denied` 或 `not_found` 完全正常，不是报错）。
3. 点 **复制报告**（英文为 `Copy MD`，一键复制 Markdown + 折叠 JSON），粘贴提交到 **[设备硬件报告表单](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)** 即可！

<details>
<summary><strong>开发者通道</strong>：新增芯片配置（12 行 PR）、真机 NPU 验收或编写独立加速插件</summary>

- 3 分钟新增芯片配置 / 完整验收与插件开发指南：[`docs/CONTRIBUTING_NPU.zh-CN.md`](docs/CONTRIBUTING_NPU.zh-CN.md)（[English](docs/CONTRIBUTING_NPU.md)）
- 单一芯片注册表：[`crates/voice-hal/soc_registry.toml`](crates/voice-hal/soc_registry.toml)
- 仓库级 AI Agent 规范：[`AGENTS.md`](AGENTS.md)

</details>

---

## 致谢与协议

感谢以下开源模型与底层库：[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)、[OpenBMB VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM)、[Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。

本项目基于 [Apache License 2.0](LICENSE) 开源。
