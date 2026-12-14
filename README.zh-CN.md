<p align="center">
  <img src="docs/assets/bellbird_hero_zh.png" alt="Bellbird — 端侧神经语音引擎与极简离线安卓系统 TTS" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/"><strong>在线试听体验 ↗</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://keanji-x.github.io/bellbird/"><img src="https://img.shields.io/badge/在线试听-听听真实效果-E7C29A.svg?style=flat-square&labelColor=1E242B" alt="在线试听"></a>
  <img src="https://img.shields.io/badge/聚焦模型-VoxCPM2_2.0B_(48kHz)-1E242B.svg?style=flat-square" alt="VoxCPM2 2.0B (48 kHz)">
  <img src="https://img.shields.io/badge/核心引擎-Rust_%2B_KleidiAI_%2B_NPU_ABI_v3-1E242B.svg?style=flat-square" alt="Rust + KleidiAI + NPU ABI v3">
  <img src="https://img.shields.io/badge/运行时体积-~1.8_MB_.so-9A6357.svg?style=flat-square" alt="~1.8 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_页对齐-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB 对齐">
</p>

---

# Bellbird · 雏凤清于老凤声

> **让每一本书，都娓娓道来。**

Bellbird 是免费开源的安卓离线 AI 听书引擎，聚焦 **2.0B [VoxCPM2](https://github.com/OpenBMB/VoxCPM)（原生 48 kHz）** 手机端侧 NPU 极致优化。无需联网、零 `INTERNET` 权限，直接接入阅读（Legado）、静读天下、微信读书等支持系统朗读的阅读器。

**[🎧 在线试听](https://keanji-x.github.io/bellbird/?track=0#listen)** · **[⬇️ 选芯片下载引导 (`v0.2.1`)](https://keanji-x.github.io/bellbird/download.html)** · **[📦 Releases (`v0.2.1` · `model-v1`)](https://github.com/keanji-x/bellbird/releases/tag/v0.2.1)** · **[🔍 检测你的手机 (`Bellbird-Detect.apk`)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** · **[🗺️ 支持地图](#设备与芯片支持地图)**

---

## 真机试听（小米 15 原生 48 kHz Full-NPU 直出 · 点击即听）

> 以下全部试听音频均在 **小米 15（VoxCPM2 2.0B · 原生 48 kHz Full-NPU）** 离线直出，零云端、零降采样、零动态压缩，展现 2.0B 语音大模型原生音色锁定与自然叙事张力：

| 试听片段 | 音色与场景 | 风格与听感特点 | 点击即听 |
| :--- | :--- | :--- | :--- |
| **《秋风旧信》**（38s） | 温润女播音 · 深夜有声书 | 贴耳自然、呼吸松弛、情感细腻连贯 | [▶ 浏览器直听](https://keanji-x.github.io/bellbird/audio/autumn_letter.mp3) · [🎬 同步字幕](https://keanji-x.github.io/bellbird/?track=0#listen) |
| **《夜色青石街》**（37s） | 磁性男旁白 · 悬疑有声剧 | 低沉克制、句间音色零飘移、沉浸感强 | [▶ 浏览器直听](https://keanji-x.github.io/bellbird/audio/rainy_alley.mp3) · [🎬 同步字幕](https://keanji-x.github.io/bellbird/?track=1#listen) |
| **《云海剑鸣》**（45s） | 清朗男播音 · 东方武侠 | 咬字利落、气口明快、画面感十足 | [▶ 浏览器直听](https://keanji-x.github.io/bellbird/audio/cloud_sword.mp3) · [🎬 同步字幕](https://keanji-x.github.io/bellbird/?track=2#listen) |
| **Harbor Dawn / Autumn Letters / Midnight Call** | 英文原声 · 48 kHz Studio | 48 kHz 高频空气感清晰、长句自然 | [▶ Harbor](https://keanji-x.github.io/bellbird/audio/en-harbor.mp3) · [▶ Autumn](https://keanji-x.github.io/bellbird/audio/en-autumn.mp3) · [▶ Midnight](https://keanji-x.github.io/bellbird/audio/en-midnight.mp3) · [🎬 EN](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) |

---

## 核心亮点

- **极致自然的 48 kHz 广播级人声。** 告别机械电子音——`2.0B` 语音大模型原生理解语境，端侧直出 48 kHz 高解析度人声，音色稳如磐石、气口停顿自然，听长篇小说久听不累。
- **随心克隆与创建角色。** 导入几秒钟参考音频即可在手机本地克隆任意声音，也可以直接用文字描述“捏”出新声线并保存到专属角色库，给不同的书配上最贴合的播讲声音。
- **后台稳播、零泄漏、100% 离线。** 纯原生 Kotlin 服务在后台静默接管安卓系统朗读（阅读/Legado、静读天下等），息屏连听 2 小时零卡顿，停播即回落至 `0.15 W` 零后台耗电；全程 **100% 离线、零 `INTERNET` 权限**。

---

## 关键真机数据（小米 15 · 当前主应用默认 `B=1` Full-NPU）

| 指标 | 拔电真机实测结果 |
| :--- | :--- |
| **速度与首包** | **`1.60×` 实时**（`RTF 0.625`）· **`232 ms`** 首包延迟 |
| **内存占用** | 完整 2.0B 模型峰值仅 **`717 MB` RSS**（Slim W4 + 原地 KV 前缀缓存） |
| **语音质量** | SenseVoice 盲测 **`0.00%` CER / `0.00%` 拼音 SER**（0 吞字、0 欠载、48 kHz） |
| **听书功耗** | 阅读（Legado）`1.2×` 熄屏实测 **`3.6–4.4 W`**（约 `21%/h`）· 停播 **`0.15 W`**（零后台泄漏） |

> **说明：** 实验性 `B=4` 批量深睡可进一步压至 **`2.67×` 实时 / `2.50 W`**（头图卡片数据），团队当前正推进 2-step MeanFlow 蒸馏与 `Full-NPU B=4` 以将日常阅读功耗继续压入 `1.5–2.0 W`。各机型详细测试表（含红米 K60 `v69` 与社区机型）见 **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**。

---

## 下载与安装

不确定该下哪个文件？直接打开 **[选芯片下载引导页 ↗](https://keanji-x.github.io/bellbird/download.html)**，3 步直达对应安装包。

Bellbird 采用「轻量主程序 + 零代码芯片模型包」两步安装，后续更新 App 只需下载几十 MB 主程序，无需重复下载 1.5 GiB 大模型：

1. **安装高通全系主程序（`42.3 MiB`）**：**[`bellbird-v0.2.1-qcom-arm64.apk`](https://github.com/keanji-x/bellbird/releases/tag/v0.2.1)**（统一覆盖高通 `v69–v81` 各代 NPU，零 `INTERNET` 权限）。
2. **安装对应芯片的零代码模型包（[`model-v1`](https://github.com/keanji-x/bellbird/releases/tag/model-v1)）** *（纯数据包无桌面图标属正常现象，装完打开 Bellbird 自动识别）*：
   - **骁龙 8 至尊版（`SM8750` · `qnn:v79`）**（小米 15、一加 13、iQOO 13、三星 S25 等）：[`bellbird-model-v1-sd8elite-v79.apk`](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8elite-v79.apk)（`1.57 GiB` · 已验证）
   - **骁龙 8 Gen 3 / 平板（`SM8650` / `SM8650Q` · `qnn:v75`）**（小米 14、一加 12、联想小新 Pad Pro GT TB710FU 等）：[`bellbird-model-v1-sd8gen3-v75.apk`](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8gen3-v75.apk)（`1.50 GiB` · 社区实测包）
3. 打开 **Bellbird** 点击底部 **「设为手机朗读引擎」**，即可在阅读（Legado）、静读天下等软件里离线听书。
- **其他机型**：花 1 分钟运行下方的 2.56 MiB 零权限 [`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0)，帮我们尽快点亮你的芯片！

---

## 设备与芯片支持地图

> **怎么看这张表：** 直接按左侧**手机芯片型号**对号入座（不限手机品牌），依次安装统一的 **42.3 MiB 主程序 APK** + 对应芯片的**模型包**即可（也可以直接用 **[选芯片下载引导页 ↗](https://keanji-x.github.io/bellbird/download.html)**）。
> *注：括号里的 `v79 / v75 / v73 / v69` 是高通各代 NPU 的硬件架构代号（不同代不能混用模型包），普通用户直接看左侧芯片名称即可。*

**图例**：🟢 `已实机验证（可直接下载）` · 🟡 `社区实测中（可直接下载试跑）` · ⏳ `暂未打包模型`（跑 1 分钟检测提交报告即可帮我们优先解锁）

| 手机芯片 | 代号（NPU 架构） | 状态 | 下载什么 / 下一步 |
| :--- | :--- | :---: | :--- |
| **骁龙 8 至尊版** | `SM8750`（`v79`） | 🟢 已验证 | **[主程序 APK（`42.3 MiB`）](https://github.com/keanji-x/bellbird/releases/download/v0.2.1/bellbird-v0.2.1-qcom-arm64.apk)** + **[骁龙 8 至尊版模型包（`1.57 GiB`）](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8elite-v79.apk)** *（小米 15 已验证）* |
| **骁龙 8 Gen 3 / 平板** | `SM8650` / `SM8650Q`（`v75`） | 🟡 实测中 | **[主程序 APK（`42.3 MiB`）](https://github.com/keanji-x/bellbird/releases/download/v0.2.1/bellbird-v0.2.1-qcom-arm64.apk)** + **[骁龙 8 Gen 3 模型包（`1.50 GiB`）](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8gen3-v75.apk)** *（含联想 TB710FU #17，待真机回传）* |
| **骁龙 8+ Gen 1** | `SM8475`（`v69`） | 🟢 已验证 | 红米 K60 已实机验证 Hybrid NPU · 独立模型包即将上架 |
| **骁龙 8 Elite Gen 5** | `SM8850`（`v81`） | ⏳ 暂未打包 | 暂未编模型包 — 先装 **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** 并 [提交报告](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) 解锁 |
| **骁龙 8 Gen 2** | `SM8550`（`v73`） | ⏳ 暂未打包 | 暂未编模型包 — 先装 **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** 并 [提交报告](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) 解锁 |
| **骁龙 8 Gen 1** | `SM8450`（`v69`） | ⏳ 暂未打包 | 暂未编模型包 — 先装 **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** 并 [提交报告](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) 解锁 |
| **骁龙 8s / 7 系** | `SM8735` / `SM8635` / `SM7*` | ⏳ 暂未打包 | 先装 **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** 并 [提交报告](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)，按社区人数优先适配 |
| **联发科天玑 / 三星 / Tensor / 麒麟** | `MT*` / 其他 ARM64 | ⏳ 暂未打包 | 先装 **[`Bellbird-Detect.apk`](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** 并 [提交报告](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) · 开放跨厂商 NPU 插件 |
| **旧款骁龙（如 骁龙 865 等）** | `SM8250` 等 | ⏳ 仅 CPU | 后续将在独立 `-cpu-arm64` 轨道提供纯 CPU 离线朗读包 |

*（芯片匹配真源：[`soc_registry.toml`](crates/voice-hal/soc_registry.toml)）*

### 1 分钟帮我们适配你的手机（不用写代码、不用电脑）

- **方式一：最省心 — 直接扔给 AI 帮你搞定（有手就行）**
  把下面这段话发给任意 AI（**豆包、DeepSeek、ChatGPT、Claude、Cursor、Claude Code、Codex、Antigravity** 等），AI 会一步步带你操作：
  ```text
  请阅读这份 Bellbird AI 领航手册并一步步帮我完成我手机的硬件检测与适配：
  https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.zh-CN.md
  ```
  *（如果 AI 提示打不开链接，点进 [`docs/AI_ONBOARDING.zh-CN.md`](docs/AI_ONBOARDING.zh-CN.md) 复制全文发给它即可。）*

- **方式二：纯手机 1 分钟手动完成**
  1. 下载安装 **[`Bellbird-Detect.apk`（v0.2.0 直链，~2.6 MB）](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**（[发布页与 SHA-256 校验](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0) · 0 权限独立工具，不会覆盖主应用）。
  2. 打开后点 **运行硬件检测**（约 2 秒完成；结果里出现 `denied` 或 `not_found` 属正常现象）。
  3. 点 **复制报告**，粘贴提交到 **[设备硬件报告表单](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)** 即可！

---

## 整体架构与源码构建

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

| 目录 | 职责 |
| :--- | :--- |
| `crates/` | Rust 核心工作空间（`voice-contract`、`voice-hal`、`voice-models`、`voice-service`、`voice-cli`） |
| `plugins/` | 可选独立 ABI v3 NPU 加速插件（`voice-plugin-qnn/`、`voice-plugin-template/`） |
| `tools/detect-app/` | 零权限独立设备探测应用 `Bellbird-Detect.apk`（`io.bellbird.detect`，无需电脑贡献硬件档案） |
| `tools/qtts-packer/` | 将官方 VoxCPM2 HuggingFace 权重打包为紧凑设备无关的 `.qtts` 文件 |
| `tools/qnn-locdit-export/` | 导出并离线编译 VoxCPM2 NPU 子图（绑定 `accel_bundle_manifest.json` SHA-256） |
| `tools/eval-bench/` | 五层 SenseVoice 盲测吞字与真机播放稳定性评测链 |
| `app/` | 极简单页 Flutter UI、纯原生 Android 系统 TTS 壳（`io.bellbird.tts`）与 C-JNI 零拷贝桥 |
| `site/` | 中英双语在线试听官网，部署于 [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/) |
| [`docs/`](docs/README.md) | [机型性能表](docs/BENCHMARKS.md)、[APK 打包指南](docs/BUILD_APK.zh-CN.md)、[配置架构](docs/CONFIG_ARCHITECTURE.md)、[NPU 贡献指南](docs/CONTRIBUTING_NPU.zh-CN.md)、[异构架构](docs/HETEROGENEOUS_ARCHITECTURE.md)、[容器格式](docs/QTTS_FORMAT.md) |

```bash
# 1. 运行打包器和 Rust 测试，并交叉编译 arm64 libvoice_engine.so（KleidiAI）
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. 打包官方 VoxCPM2 (2.0B) 权重为标准 .qtts 文件
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/VoxCPM2 \
  --output target/models/voxcpm2.qtts

# 3. 环境体检并配置化一键打包 Full-NPU 精简 APK（详见 docs/BUILD_APK.zh-CN.md）
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --doctor
python3 scripts/build-apk.py --profile voxcpm2-npu-v79

# 4. 编译零权限 Bellbird-Detect.apk 或验收独立 ABI v3 NPU 插件
./tools/detect-app/build.sh
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute
```

<details>
<summary><strong>开发者与 AI Agent 入口</strong>：新增芯片配置（12 行 PR）、真机 NPU 验收或编写独立加速插件</summary>

- 3 分钟新增芯片配置 / 完整验收与插件开发指南：[`docs/CONTRIBUTING_NPU.zh-CN.md`](docs/CONTRIBUTING_NPU.zh-CN.md)（[English](docs/CONTRIBUTING_NPU.md)）
- 单一芯片注册表：[`crates/voice-hal/soc_registry.toml`](crates/voice-hal/soc_registry.toml)
- 仓库级 AI Agent 规范：[`AGENTS.md`](AGENTS.md)

</details>

---

## 致谢与协议

感谢以下开源模型与底层库：[OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM)、[Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。

本项目基于 [Apache License 2.0](LICENSE) 开源。
