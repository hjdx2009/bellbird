<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — 端侧多设备神经语音推理框架与极简离线安卓系统 TTS" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Rust-80%25_核心_%2B_KleidiAI_汇编-1E242B.svg?style=flat-square" alt="Rust + KleidiAI">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_页对齐合规-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB 对齐">
  <img src="https://img.shields.io/badge/核心引擎-单_1.2_MB_.so-9A6357.svg?style=flat-square" alt="单 1.2 MB .so">
  <img src="https://img.shields.io/badge/推理路径-100%25_纯_CPU-4F6B84.svg?style=flat-square" alt="100% 纯 CPU">
</p>

---

# Bellbird · 雏凤清于老凤声

> **手机纯 CPU 跑神经大模型语音合成——速度正面反杀移动端 GPU。**

**Bellbird** 是一套面向多设备的极致优化**端侧神经语音推理框架**（**Rust 80% 编排 + Arm KleidiAI / 手写 ARM64 汇编微内核 20%**），并附带一款博朗（Dieter Rams）工业美学风格的**极简纯离线 Android 系统级 TTS 引擎**——无需找网盘、无需导语音包、100% 不联网、零隐私风险，开箱即接入 **Legado（开源阅读）/ 微信读书 / 静读天下** 等一切标准听书 App。

在**仅 `1.2 MB` 的单一 `arm64-v8a` 动态库**内（**零 GPU / 零 NPU 驱动依赖**，无 Python / ONNX / PyTorch 巨型运行时），Bellbird 通过一套冻结的 6-API C-ABI 同时承载**两大完全异构的开源旗舰语音大模型**，并在零售版 **小米 15 纯 CPU** 上全面击穿 **1.5× 倍速听书硬标准**：

- **Qwen3-TTS-12Hz-1.7B** *（28 层 Talker + 5 层×15 步 Code Predictor + 24 kHz 因果 ConvNet）*：5 句有声书整段实测 **`RTF = 0.533`（`1.88×` 实时）**。
- **OpenBMB VoxCPM 1.5** *（MiniCPM-4 AR + LocDiT 局部扩散 + 44.1 kHz 因果 AudioVAE）*：6 步 `CFG-Zero*` 默认档 **`RTF = 0.448`（`2.23×` 实时，首包 `274 ms`）**；满血 10 步 **`RTF = 0.672`（首包 `315 ms`）**——**纯 CPU 正面反杀竞品 Adreno OpenCL GPU 路线**！

---

## 小米 15 真机实测成绩（骁龙 8 Elite `SM8750` · 100% 纯 CPU）

<p align="center">
  <img src="docs/assets/bellbird_benchmark.png" alt="Bellbird 手机纯 CPU 真机性能对比 GPU 与大厂官方基准" width="100%">
</p>

以下 Bellbird 全部数据均在零售版 **小米 15（`24129PN74C`，骁龙 8 Elite `SM8750`，2×Prime 4.32GHz + 6×Perf 3.53GHz，24MB L2，LPDDR5X-5300）** 上 **100% 纯 CPU** 实测（零 GPU、零 Hexagon NPU）：

| 方案与模型 | 硬件推理路径 | 模型包体积 | 端到端 RTF ↓ | 实时倍率 ↑ | 首包延迟 TTFA ↓ | 峰值内存 RSS ↓ | 热态冷启 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bellbird · VoxCPM 1.5（6 步 `CFG-Zero*`）** | **纯 CPU** *（KleidiAI + NEON）* | **722 MB** | **`0.448`** | **`2.23×`** | **`274 ms`** | **`624.5 MB`** | **`0.60 ms`** |
| **Bellbird · Qwen3-TTS 1.7B（5 句有声书 `B=4`）** | **纯 CPU** *（Eco Perf-only）* | **1.47 GiB** | **`0.533`** | **`1.88×`** | **`637 ms`** *（热 Prefix KV）* | **`1,555 MB`** | **`0.55 ms`** |
| **Bellbird · VoxCPM 1.5（满血 10 步）** | **纯 CPU** *（KleidiAI + NEON）* | **722 MB** | **`0.672`** | **`1.49×`** | **`315 ms`** | **`624.5 MB`** | **`0.60 ms`** |
| **Bellbird · Qwen3-TTS 1.7B（单短句 `B=1`）** | **纯 CPU** | **1.47 GiB** | **`0.738`** | **`1.36×`** | **`637 ms`** *（热 Prefix KV）* | **`1,400 MB`** | **`0.55 ms`** |
| VoiceBag · VoxCPM 1.5 *（公开基准）* | Adreno OpenCL GPU *（小米 14）* | — | `0.861` | `1.16×` | `1,300 ms` | — | — |
| Google LiteRT-LM · Qwen3-TTS 0.6B *（公开基准）* | 手机 CPU INT8 *（更小的 0.6B）* | ~2.44 GB | `1.290` | `0.78×` *（未实时）* | — | `1,900 MB` | — |
| Arm AI Portal · Qwen3-TTS 0.6B *（官方基准）* | 手机 CPU FP16 + KleidiAI *（0.6B）* | — | `1.390` | `0.72×` *（未实时）* | — | `5,200 MB` | — |

> **长章节烤机与低温低功耗验证（小米 15 纯 CPU）**：
> - **低温 Eco Perf-only 接管（`M6`）**：声码器只扩至 6 颗高能效 Perf 核 + 快速休眠自旋池（`12k` spins），连跑 30 句 1.7B 的 SoC 结温从 `66.7°C` **直降 `16.7°C` 至 `50.0°C`**。
> - **零泄漏 + 秒级绑定**：`VoxCPM 1.5` 离线预转置 `.weight_taps` 使加载 `bind_ms` **快 `6.26×`**（`598.9 ms → 95.7 ms`），30 句连跑 `VmRSS` 稳锁 **`600.4 MB`**；45 句 1.7B 极限烤机电量仅掉 **`1%`**（`VmRSS 1,308 → 1,341 MB`）。

---

## 为什么纯 CPU 能做到这么快，甚至反杀手机 GPU？

桌面端 GPU 吊打 CPU 是因为独立显存带宽高出内存 15 倍；但**手机 SoC 是统一内存架构（UMA）**，Adreno GPU 和 Oryon CPU 抢的是同一根 LPDDR5X 总线（~85 GB/s）。在自回归大模型语音合成下，四个底层硬件真相决定了**深度特化的纯 CPU 才是手机端最优解**：

1. **一刀捅穿 `1 + 15` 步微循环的框架调度税**：`Qwen3-TTS-12Hz` 每生成 80 ms 音频要串行跑 1 步 Talker + 15 步 5 层 Code Predictor（187.5 步/秒）。通用框架与 OpenCL/Vulkan 每步都要派发算子与跨端同步；Bellbird 将其重写为**零动态分配静态微循环（$L \le 16$ 驻留 L1 缓存）+ 无锁原子自旋屏障**，把 5L CP 从社区 ~215 ms/帧压到了 **`9.51 ms/帧`（提速 `22.6×`）**。
2. **榨干 ARM64 硬件指令集与缓存**：
   - 运行时通过 `getauxval(AT_HWCAP/AT_HWCAP2)` 自动路由 **Arm KleidiAI（`SME2 → i8mm SMMLA → sdot`）**；配合**设备无关 `.qtts` 权重包 + 首次加载本机在线重排缓存 `.repack`**（二次冷启仅 **`0.55 ms`**）。
   - 自研 **ARMv8.2 原生 FP16 `vfmaq_laneq_f16` `8×16` 外积微内核**（每 `KC=64` 回刷 FP32 防溢出）与 **ARMv8.6-A `i8mm SMMLA` (`vmmlaq_s32`) `Q8_0_G32`** 微内核。
   - `AudioVAE` 权重预重排，直接消灭每句 **3.6 GB** 的转置卷积跨步拷贝。
3. **有声书段内 `Batch = 4` 范式重构**：阅读软件一次传入整段文本，Bellbird 首句流式先出声，后续句子自动凑 **`Batch = 4`**——从内存读一次 `1.47 GiB` 权重同时生成 4 句语音，把带宽受限的 GEMV 变成喂饱 `i8mm` 矩阵单元的 GEMM（`1.7B` AR 仅 **`0.322 RTF`**），AR 完结后全 8 颗大核动态接管声码器。
4. **息屏后台零杀进程 + 零驱动碎片化**：彻底避开 OpenCL/Vulkan/QNN 在不同安卓 ROM 上的驱动崩溃、不抢占前台 120Hz UI 渲染、息屏后台连播 2 小时稳如磐石；且 `AndroidManifest.xml` **零 `INTERNET` 权限**，100% 物理断网运行。

---

## 系统架构

Bellbird 严格分层解耦：**通用语音算子底座（`voice-hal`）** → **多范式模型插件（`voice-models`）** → **冻结 6-API C-ABI（`voice-contract`）** → **前后台隔离客户端（前台博朗 Flutter 单页 UI，后台 216 行纯原生 Kotlin `TextToSpeechService` 绝不启动 FlutterEngine）**：

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  Android 客户端 (app/)                                                    │
│  ├── 前台单页博朗 Flutter UI（莫兰迪 5 色、右上 19×16 负空间 120fps       │
│  │   真 PCM 声波微孔、右侧竖向玻璃游标尺、Braun ET66 哑光陶釉主钮）       │
│  └── 后台纯原生 Kotlin TextToSpeechService（216 行，息屏零 Flutter VM，   │
│      9.6KB DirectByteBuffer 零拷贝拉流，<20ms 原子取消）                  │
└──────────────────────────────┬───────────────────────────────────────────┘
                               │ 冻结 6-API C-ABI（11 符号，跨模型零改动）
                               ▼ crates/voice-contract/include/voice_engine.h
┌──────────────────────────────────────────────────────────────────────────┐
│  libvoice_engine.so  (1.2 MB arm64-v8a · Android 15+ 16KB 页对齐)        │
│  ├── voice-service   单例生命周期、PowerManager 温控透传、C-ABI FFI      │
│  ├── voice-models    按 .qtts 头部动态派发异构模型插件：                  │
│  │                   • Qwen3TtsPipeline (1.7B B=1/B=4 + 24kHz Code2Wav)  │
│  │                   • VoxCpm15Pipeline (LocDiT + 44.1kHz AudioVAE +     │
│  │                     出口窗函数 Sinc 44.1→24kHz 抗混叠重采样)          │
│  └── voice-hal       Arm KleidiAI、vfmaq_f16、i8mm Q8、无锁自旋线程池、   │
│                      sysfs 核拓扑（自动屏蔽小核）、在线 .repack 缓存      │
└──────────────────────────────────────────────────────────────────────────┘
```

### 目录结构

| 目录 | 说明 |
| :--- | :--- |
| `crates/voice-contract/` | 冻结 6-API Rust Trait 与标准 C 头文件（`include/voice_engine.h`，11 个 `voice_*` 导出符号） |
| `crates/voice-hal/` | 多设备硬件抽象层：KleidiAI 桥接、`vfmaq_f16`/`i8mm` C/ASM 内核、无锁集群线程池、在线 `.repack` |
| `crates/voice-models/` | `.qtts` 零拷贝 mmap 解析器 + `Qwen3-TTS 1.7B` 与 `VoxCPM 1.5` 推理管线 |
| `crates/voice-service/` | 编译产出 `1.2 MB` `libvoice_engine.so`（`cdylib`/`staticlib`） |
| `crates/voice-cli/` | 桌面与 Android 命令行工具（`synth`、`bench-cp`、`bench-paragraph`、`stress` 烤机） |
| `tools/qtts-packer/` | Python 权重打包工具，将 HuggingFace 官方权重转为紧凑设备无关 `.qtts` |
| `app/` | 博朗风极简单页 Flutter UI + 纯原生 Kotlin `TextToSpeechService` + C-JNI 零拷贝桥 |
| `design/icons/` | Bellbird 终稿 **W2-B3（莫兰迪雾蓝 `#4F6B84` × 纯雾白 `#F4F6F8`）** 全套矢量/PNG/自适应/单色图标 |
| `docs/` | 架构规格书（`SPEC.md`）、`.qtts` 容器规范（`QTTS_FORMAT.md`）、VoxCPM 1.5 技术笔记与视觉资产 |

---

## 快速上手

### 1. 一键全量校验（主机单测 + Android `arm64-v8a` 交叉编译与 16KB 对齐校验）

```bash
./scripts/verify-all.sh
```

自动完成 Python `qtts-packer` 单测（5/5）、Rust 全仓单测（42/42）、跨语言 `.qtts` 零拷贝与在线 `.repack` 闭环、5 层 Code Predictor 基准，以及 Android `arm64-v8a` 16KB 页对齐与 11 个冻结 C-ABI 符号检查。

### 2. 打包官方模型为设备无关 `.qtts`

```bash
# 方案 A：打包 Qwen3-TTS-12Hz-1.7B-CustomVoice（4.25 GiB -> 1.47 GiB，含 9 预设音色）
python3 -m qtts_packer pack \
  --model-dir /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --output target/models/qwen3_tts_1.7b_customvoice.qtts

# 方案 B：打包 OpenBMB VoxCPM 1.5（1.86 GiB -> 722 MB，44.1 kHz 超清轻量版）
python3 -m qtts_packer pack-voxcpm15 \
  --model-dir /path/to/VoxCPM1.5 \
  --output target/models/voxcpm_1.5.qtts
```

### 3. 编译 `1.2 MB` 双模型 `.so` 并打包 Android Release APK

```bash
# 1. 交叉编译真实双模型 libvoice_engine.so + libvoice_jni.so（arm64-v8a，16KB 对齐）
./app/scripts/build_native.sh

# 2. 放入打包好的 .qtts 模型（APK 内无压缩存储，支持 AssetFileDescriptor 零拷贝 mmap）
mkdir -p app/android/app/src/main/assets
cp target/models/qwen3_tts_1.7b_customvoice.qtts \
   app/android/app/src/main/assets/qwen3_1.7b_customvoice.qtts

# 3. 构建 16KB 页对齐 Android Release APK
cd app && flutter build apk --release --target-platform android-arm64
```

安装到手机后，点开 Bellbird 底部 **「一键开启」** 将系统首选文字转语音引擎切至 **Bellbird**，即可在 **Legado（开源阅读）/ 微信读书 / 静读天下** 中离线畅听！

---

## 适配设备梯队

| 梯队 | 代表芯片与机型 | 实际体验（`Qwen3-TTS 1.7B` / `VoxCPM 1.5`） |
| :--- | :--- | :--- |
| **T0 旗舰阵地（真机实测）** | 骁龙 8 Elite (`SM8750`)、8 Elite Gen 5 (`SM8850`)、天玑 9400/9500（12GB+ RAM） | 纯 CPU **`1.88× – 2.23×` 实时**，稳撑 `1.5×` 倍速有声书 |
| **T1 上代旗舰** | 骁龙 8 Gen 3 / 8 Gen 2 / 8s Gen 3、天玑 9300（8–12GB RAM） | 流畅实时播放（`voice-hal` 自动屏蔽小核并动态调优批大小） |
| **T2 中端机 / 6–8GB 内存** | 广泛 ARM64 `i8mm`/`sdot` 设备 | 强烈推荐搭配 **VoxCPM 1.5**（`722 MB` 包体、仅 `~628–716 MB` 峰值内存） |

---

## 致谢

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) — 阿里通义千问团队（Apache 2.0）
- [VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM) — OpenBMB 团队
- [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai) — 顶级 ARM64 `i8mm` / `SME2` / `DotProd` 微内核

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 开源。
