# 端侧千问有声书 TTS 引擎（v1.0 极简版）产品与架构规格书

> **版本**：v1.1 Lean Framework Spec（多设备端侧 Voice 框架底座 + 极简系统 TTS 标杆应用）  
> **核心价值（North Star）**：打造**底层极致优化、跨多设备的端侧 Voice 推理框架**；v1.0 以「装完即用、秒杀 MultiTTS 的 Android 系统级离线有声书 TTS」作为第一个杀手级参考落地  
> **主力内置模型**：`Qwen3-TTS-12Hz-1.7B-CustomVoice`（作为框架首个标杆管线；标准设备无关 `.qtts` 权重，APK `assets/` 未压缩 `mmap` 直读 + 首次启动按本机 ISA 自动 Repack 缓存）  
> **黄金基准机型**：小米 15（骁龙 8 Elite / SM8750），架构原生支持自动适配全系骁龙 / 联发科 / Apple Silicon / x86  
> **技术栈**：Rust 三层框架底座（`voice-hal` / `voice-models` / `voice-service`）+ C/ASM（Arm KleidiAI，预留 QNN HTP / Metal / AVX 插件）+ 极简客户端（1 页 Flutter UI + ~180 行 Kotlin 系统 TTS 壳）

---

## 1. v1.0 减法原则：砍掉一切与“秒杀 MultiTTS”无关的东西

为让双人团队把 **100% 火力砸在「1.7B 音质 + 骁龙极致速度与续航」** 上，v1.0 坚持以下激进减法：

| 砍掉的功能 | 为什么砍掉（收益） | v1.0 极简替代方案 |
| :--- | :--- | :--- |
| **模型下载、CDN、断点续传、SHA256 校验** | 省掉整套网络层、下载 UI、磁盘空间异常处理；同时根治 MultiTTS “找网盘导包”最大痛点 | **直接内置模型进安装包**：Gradle `noCompress "qtts"` 打入 `assets/`，运行时通过 `AssetFileDescriptor` 直接 **`mmap` 零拷贝映射**（不解压、不占双倍存储；未来上 Play Store 无痛切 Play Asset Delivery `install-time` 包） |
| **3 秒录音克隆 & 文本捏音色 (VoiceDesign)** | 彻底砍掉麦克风权限、录音 UI、以及整个 **350MB Speech Encoder + ECAPA-TDNN** 推理与加卸载链路，内核复杂度直降 35%+ | 直接内置 **`1.7B-CustomVoice`** 的官方高表现力预设音色（覆盖沉稳男旁白、温柔女声、青年男声、英文播音等），离线预烘焙每个音色的 **Prefix KV** 一起内置，装完秒选秒听 |
| **骁龙跑分面板 & 手动性能档位开关** | 听书用户不需要理解 RTF 或切换 `Eco/Balanced/Turbo` | 引擎内部**全自动黑盒自适应**（短句快轨 / 长段首句秒开 + 后续 Perf 核 `Batch=4` / 响应系统温控自动降频）；跑分仅留给开发期 `adb` CLI |
| **Opus 磁盘缓存 & 复杂多页导航** | 省掉 `libopus` 依赖与磁盘 LRU 维护；Flutter UI 压缩至 **唯一单页** | 内存仅留最近 1 句轻缓存；UI 极简到只有「一键设为系统 TTS + 选音色试听 + 小米防杀引导」 |

---

## 2. Scope 边界定义

### 2.1 In-Scope（v1.0 做到世界级）
1. **Track A（通用 Rust 内核 + C/KleidiAI + 离线打包）**：
   * 离线打包链 `qtts-packer`：`Qwen3-TTS-12Hz-1.7B-CustomVoice` → 词表裁剪（45K）+ 混合精度量化（Talker `Q4_0_4_8` / CP `Q4_K`+`Q8_0` 头 / Vocoder `FP16`）+ KleidiAI 离线 Tile 重排 + 预烘焙预设音色 Prefix KV → 单一 `.qtts` 文件（~1.35 GB）。
   * **Arm KleidiAI 微内核**（SM8750 `i8mm` / SM8850 `SME2` / `sdot` 自动派发）+ 5 层 `Code Predictor` L1/L2 静态微循环。
   * **有声书核心调度**：长段（150~500 字）自动均衡分句 → **首句 `S1` 流式秒开（<350ms）+ 后续 `S2~S5` Perf 核 `Batch=4` 并行（RTF ≤ 0.25）** + 异步整句 `Code2Wav` + 内置 Sonic 无变调倍速 + `<20ms` 原子急停。
   * **Day 1 Mock `.so`**：同签名桩引擎，让 Track B 第一天即在小米 15 上配合 Legado 跑通全流程。
   * **Golden BF16 音质防线 + 小米 15 `adb` 自动化压测 CLI**。
2. **Track B（单页 Flutter UI + ~180 行 Kotlin 系统 TTS 壳）**：
   * **纯原生 Kotlin 壳（~180 行，零业务逻辑）**：实现 Android `TextToSpeechService` + 朗读期 `ForegroundService` 保活 + `9.6KB DirectByteBuffer` 零拷贝接收 PCM + `PowerManager` 温控透传；**后台听书绝不启动 Flutter Engine**。
   * **单页 Flutter UI**：① 状态头（检测是否已设为默认系统 TTS，一键跳系统设置 + 小米电池无限制引导）；② 内置音色卡片列表（选择默认音色 + 一键试听小说经典旁白片段）。

### 2.2 Out-of-Scope（留待 v1.1 / v1.5 / 出海版）
* 模型在线下载管理、3 秒录音克隆、文本捏音色（v1.1 按需加回）
* 书架、EPUB/TXT 阅读器、云端账号、多角色剧本 LLM 解析
* GPU (OpenCL/Vulkan) 与 Hexagon NPU (QNN HTP) 实现（仅在 Rust Trait 层留好 `TalkerBackend` 插槽）
* iOS 端 App 发布（架构 100% 保持跨平台复用，v1.0 先聚焦小米 15 与 Android 听书生态）

---

## 3. 典型使用场景（极简闭环）

1. **装完即听（30 秒上手干掉 MultiTTS）**：安装 APK → 打开单页 UI → 点一下“设为默认系统 TTS” → 试听挑一个最喜欢的播音音色 → 切回 **开源阅读 (Legado) / 静读天下 / 微信读书** 直接锁屏听书。
2. **长时息屏听书（核心护城河）**：阅读 App 每次送入 200~400 字整段 → 纯 Kotlin 壳直连 Rust（零 Flutter 启动）→ 首句 `<350ms` 出声，后续句自动 `Batch=4` 仅绑 6 颗 Perf 核跑完立刻休眠 → 小米 15 连播 2 小时微温不卡、1 小时耗电 ≤ 5.5%。
3. **高频交互（倍速 / 暂停 / 切段 / 短句朗读）**：1.5×/2.0× 倍速经 Rust 出口 Sonic 无变调处理不毁韵律；点暂停/切段 `onStop()` 触发原子急停 `<20ms` 立刻停算；短句（<50 字）自动直走 `Batch=1` 极速播报。

---

## 4. 框架三层内核架构与 6-API 极简契约

### 4.1 面向“多设备 Voice 框架”的 Rust 三层 Crate 解耦（不增加 v1.0 工期，杜绝未来返工）

为避免把底层算子写死成单机型/单模型硬编码插件，Track A 内部按严格三层组织 Cargo Workspace：

1. **`crates/voice-hal`（模型无关的多设备执行底座）**：
   * **动态硬件拓扑探测**：运行时自动扫描 ISA（`SME2/QMX` / `i8mm` / `sdot` / `AVX` / `Metal`）、物理核频簇（自动屏蔽 A520 等小核参与同步 GEMV）、L2 缓存与可用内存，不写死任何单一芯片参数。
   * **存储与执行布局解耦**：磁盘 `.qtts` 永远存**设备无关的标准紧凑量化格式**（一份模型包通吃全设备）；首次在目标设备加载时按本机最佳微内核（如 SM8750 `Q4_0_4_8` vs SM8850 `SME2` Tile）轻量重排并落盘 `.repack` 缓存（或直接内存映射），兼顾跨设备通用性与 100% 硬件压榨。
   * **6 类 Voice 通用算子原语**：`QuantMatMul / TinyGEMM (B=1/B=4)`、`GQA + Static/Prefix KV`（含极短序列 $L \le 16$ 特化核）、`Causal Conv1D/ConvTranspose1D + Snake/SiLU/RMSNorm/RoPE`、静态 Arena 零分配内存池、异构绑核线程池、音频 DSP（Sonic 变速 / 重采样 / 预留 VAD）。
2. **`crates/voice-models/qwen3-tts`（第一个标杆 Voice 管线）**：
   * 仅用 `voice-hal` 原语拼装 `Qwen3-TTS-12Hz-1.7B`（Talker 28L + Code Predictor 5L×15 步 + Code2Wav + 段内 `Batch=4`）。未来新增 CosyVoice / Kokoro / Whisper ASR / 全双工 Speech-to-Speech 时，直接复用 `voice-hal` 零成本获得全设备硬件加速。
3. **`crates/voice-contract` + `crates/voice-service`（跨平台统一契约与编排服务）**：
   * 对外仅冻结 **6 个平台无关的核心 API**，配合 Day 1 Mock `.so` 彻底解耦客户端与内核并行开发。

### 4.2 极简冻结接口契约（仅 6 个核心 API，跨平台通用）

```rust
// ==================== 1. 引擎初始化（跨平台 ModelSource，不绑死 Android fd） ====================
pub enum ModelSource {
    FilePath(String),                                   // iOS / macOS / Linux / Windows / 车载 / B2B 通用
    MemoryMappedFd { fd: i32, offset: u64, len: u64 },  // Android APK assets/ 零拷贝直读
}
/// 自动探测设备拓扑、mmap 标准权重、必要时按本机 ISA 自动 Repack 缓存
pub fn init_engine(source: ModelSource, cache_dir: String) -> Result<(), TtsError>;

// ==================== 2. 音色查询（唯一真相源） ====================
pub struct VoiceInfo {
    pub voice_id: String,          // e.g. "zh_narrator_male"
    pub display_name: String,      // e.g. "沉稳男旁白"
    pub language_tag: String,      // e.g. "zh-CN"
    pub preview_text: String,      // 试听默认小说金句
}
pub fn list_voices() -> Vec<VoiceInfo>;

// ==================== 3. Pull 模式流式合成与即时取消 ====================
pub struct SynthesisRequest {
    pub text: String,              // 支持短句或 150~500 字整段（内部自动分句 + 自适应 Batch）
    pub voice_id: String,
    pub speech_rate: f32,          // 0.5 ~ 2.5（默认 1.0，由 Rust 出口 Sonic 处理）
}
pub struct ChunkMeta {
    pub bytes_written: u32,        // 写入 DirectByteBuffer 的 24kHz PCM i16 字节数
    pub is_final: bool,
}
pub struct CancelToken { /* Arc<AtomicBool> */ }

/// 创建 Pull 流式会话（非阻塞）
pub fn synthesize_stream(
    req: SynthesisRequest,
    cancel: Arc<CancelToken>,
) -> Result<StreamHandle, TtsError>;

/// 零拷贝拉取下一块 24kHz / 16-bit / Mono PCM（自然背压：不拉取即休眠）
pub fn read_pcm_into(
    handle: &StreamHandle,
    out_buf: &mut [u8],
) -> Result<Option<ChunkMeta>, TtsError>;

/// 原子取消（对接 Android onStop()，< 20ms 生效）
pub fn cancel(token: &CancelToken);

// ==================== 4. 系统温控联动（黑盒自适应） ====================
/// 透传系统热状态，引擎内部按设备拓扑自动收缩算力与批大小防过热
pub fn notify_thermal_status(level: u8);
```

### 4.3 内部多设备后端扩展点（v1.5+ 无缝插拔）
* `ComputeBackend`（按设备注册：`KleidiCpuBackend [SME2/i8mm/sdot]` → 未来扩展 `QnnHtpBackend` / `AppleMetalBackend` / `X86AvxBackend`）
* `VoicePipeline`（按模型注册：`Qwen3Tts12HzPipeline` → 未来扩展新 TTS / ASR / VAD / 全双工管线）

---

## 5. 小米 15（骁龙 8 Elite）v1.0 硬核验收线（SLOs）

| 指标项 | v1.0 验收线 | 世界级目标线 |
| :--- | :---: | :---: |
| **APK 内置模型冷启 (`mmap fd`)** | < 300 ms | **< 150 ms** |
| **首包出声延迟 (TTFA)** | < 450 ms | **≤ 350 ms** |
| **短句流式 RTF (`Batch=1`)** | ≤ 0.65 | **≤ 0.50** |
| **长段有声书等效 RTF (段内 `Batch=4`)** | ≤ 0.30 | **≤ 0.25** |
| **暂停打断响应 (`onStop`)** | < 30 ms | **< 20 ms** |
| **稳态峰值内存 (RSS)** | < 1.7 GB | **≤ 1.5 GB** |
| **息屏连播 1 小时耗电（小米 15）** | ≤ 7% | **≤ 5.5%** |
| **连播 2 小时温控与稳定性** | 零断音欠载 | **机身 ≤ 38°C，零降频卡顿** |
| **音质保真（vs PyTorch BF16）** | WER 增量 < 0.25% | **WER 增量 < 0.15%，ABX 近无感** |
