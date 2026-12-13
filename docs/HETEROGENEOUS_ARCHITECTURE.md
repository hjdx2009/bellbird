# Bellbird 端侧异构推理架构设计文档（v1 草案）

> **基线分支**：`main`（`a6ce84d`，已合入可选 INT8 `Code2Wav` 与 FP16 回退，已落地 `runtime/decoder.rs`、`runtime/thermal.rs`、`runtime/stream.rs` 与 `bench-stage`）
> **实证基础**：红米 K60（`SM8475` / Hexagon `v69`）与小米 15（`SM8750`）真机 CPU / Vulkan / QNN HTP 实测（见 Track Report 第 24、32、33、36、38–41 节）
> **设计目标**：在不破坏 `1.2 MB` 极简纯 CPU 核心与冻结 `voice-contract` 6-API 的前提下，以**最小复杂度**打开 **CPU + NPU（5×–10× 速度、超低功耗息屏听书）** 演进空间。

---

## 1. 一句话看懂：为什么这套异构架构「其实不复杂」

很多端侧异构框架（如把 ORT、GGML、MNN、QNN 硬揉进一个壳）之所以失控，是因为试图做**通用图编译器**或**算子级（Op-by-Op）自动切图**。

Bellbird 的业务极其聚焦——离线长听 TTS。我们在 `main` 里其实已经写出了最正确的种子：[runtime/decoder.rs](file:///mnt/data2/kenji/perga-4240/data/workspaces/trk_f349d62d7810469387431e8d3dbf2d40/trk_f349d62d7810469387431e8d3dbf2d40/crates/voice-models/src/runtime/decoder.rs) 的 `StreamingDecoder<I>` 工厂模式。

本设计只是把这一种模式干净地往前推一步，**整个异构底座只有 3 个小构件**（加起来不到 ~400 行核心 Rust）：

1. **两个粗粒度 Stage Trait**：已有的 `StreamingDecoder<I>` + 新增的 `PatchDiffusionSolver`（代表整块扩散求解，而不是单个矩阵乘）；
2. **一个加载前静态决议器 `PlacementPlan`**：在 `Engine::load` 之前决定每个 Stage 跑 CPU 还是 NPU，并让 CPU **跳过**已划归 NPU 的权重加载（消灭双份内存）；
3. **一个 6 函数纯 C-ABI 动态插件接口（`voice_accel_plugin.h` v2）**：通过 `dlopen` 按需加载独立 `.so`（如 `libvoice_plugin_qnn.so`），核心 `libvoice_engine.so` 永远保持 `~1.2 MB`、零厂商 SDK 依赖、100% 纯 CPU 兜底。

---

## 2. 为什么必须走「Stage 级异构」（真实硅片证据）

在红米 K60（2022 年骁龙 8+ Gen 1 / Hexagon `v69`，拔电息屏）与小米 15（骁龙 8 Elite）上，我们用 `VoxCPM2`（2.0B，48 kHz）已经测出了决定架构边界的三条硬物理事实：

| 事实 | 真机实测数据 | 架构推论 |
| :--- | :--- | :--- |
| **1. `LocDiT` 占绝对大头，且 100% 静态无状态** | 小米 15 占生成时间 `80.5%`（`156.4 ms/patch`）；红米 K60 占 `~77%`（`~305 ms/patch`）；输入永远固定 `[m, 1024]`、无动态 KV Cache | 它是 NPU 接管的**第一优先级 Stage**，不需要在 NPU 上折腾变长 KV Cache |
| **2. 粗粒度跨界 I/O 几乎为零，算子级跨界必死** | 整块 5 步求解跨界输入仅 `mu(4KB)+cond(0.5KB)+noise(0.5KB)=5 KB`，输出 `0.5 KB`（合计 **`5.5 KB/patch`**）；单次 FastRPC 延迟 ~0.5–1 ms | 必须把**整块求解（含多步循环）**作为边界，绝不做逐层/逐算子跨界 |
| **3. HTP 跑 `B=1` 受权重带宽墙约束，`B=4` 触发 10× 乘数** | 红米 K60 Hexagon `v69` 严格全 NPU 实测：`12L B=1 (m=22)` 6 步 **`43–49 ms/patch`（`6.2×–7.1×` 于 CPU）**；`12L B=4 (m=88)` 4× 算力仅耗时 `2.44×`，均摊 **`27.6–29.9 ms/patch/句`（`10.2×–11.0×`）**，且全程 **`23.9°C → 23.9°C`（+0.0°C）**、**0% 掉电** | 接口必须原生支持 **`batch >= 1`**，把 NPU 过剩算力通过听书跨句预读榨出来 |

---

## 3. 总体分层与数据流

```mermaid
flowchart TB
    App["Android App / TextToSpeechService / CLI"]
    Contract["crates/voice-contract (冻结 6-API C-ABI, 0 改动)"]
    Service["crates/voice-service (单例 / 并发准入 / 温控 / 插件目录配置)"]

    subgraph Models["crates/voice-models"]
        Planner["runtime/planner.rs (PlacementPlanner: 加载前决策 & 失败降级)"]
        Subgraph["runtime/subgraph.rs (PatchDiffusionSolver Trait)"]
        Decoder["runtime/decoder.rs (已有 StreamingDecoder Trait)"]
        Cache["runtime/cache.rs (统一内容指纹派生缓存管理)"]
        Pipe["qwen3_tts / voxcpm15 (只认 Stage Trait, 跳过被 NPU 接管的权重)"]
    end

    subgraph HAL["crates/voice-hal (~1.2 MB 核心内置)"]
        Topo["topology.rs (CPU 拓扑 + 只读 NpuProbe)"]
        PAbi["plugin_abi.rs (6 函数 C-ABI + dlopen 懒加载器)"]
        CPU["KleidiAI Q4/Q8 + W8A8 i8mm (100% 全平台内置兜底)"]
    end

    subgraph Plugins["可选独立插件 .so (不编进 libvoice_engine.so)"]
        QNN["libvoice_plugin_qnn.so (高通 QNN HTP v69/v73/v75/v79/v81)"]
        Future["未来可扩展: NeuroPilot / CoreML / Vulkan"]
    end

    App --> Contract --> Service --> Models
    Planner --> Topo
    Planner --> PAbi
    Pipe --> Subgraph
    Pipe --> Decoder
    Pipe --> Cache
    Subgraph --> CPU
    Decoder --> CPU
    Subgraph -. "命中时走插件" .-> PAbi
    Decoder -. "远期可选走插件" .-> PAbi
    PAbi -. "dlopen" .-> QNN
    PAbi -. "dlopen" .-> Future
```

### 运行时单块错峰时序（消灭 LPDDR5 总线争抢）

```mermaid
sequenceDiagram
    participant CPU_AR as CPU 大核 (base_lm + res_lm + LocEnc)
    participant HTP as Hexagon HTP NPU (LocDiT 静态图)
    participant CPU_VAE as CPU 声码器线程 (AudioVAE INT8)

    Note over CPU_AR,HTP: Patch i 开始（CPU LM 与 HTP DiT 天然串行错峰，互不抢 LPDDR5）
    CPU_AR->>CPU_AR: base_lm + res_lm 生成 mu (4 KB)
    CPU_AR->>HTP: solve_patches(mu 4KB, cond 0.5KB, noise 0.5KB, perf_hint)
    par HTP 执行 5 步 LocDiT (~48ms K60 / ~20ms XM15)
        HTP->>HTP: 单图完成多步 CFG-Zero* 求解
    and CPU 轻量重叠解码上一块 (~25 MB 小权重)
        CPU_VAE->>CPU_VAE: AudioVAE INT8 解码 Patch i-1 -> PCM
    end
    HTP-->>CPU_AR: 返回 pred_feat (0.5 KB)
    CPU_AR->>CPU_AR: LocEnc 编码 pred_feat -> 推进下一步
```

---

## 4. 精确接口设计（极简、可落地、留活口）

设计哲学：**对安全与资源做硬约束，对落点、步数、批大小、内存句柄与厂商 SDK 留活口。**

### 4.1 `crates/voice-hal/src/topology.rs`：只读硬件探针 `NpuProbe`

不引入任何第三方库，仅用标准 Linux/Android 文件与系统属性只读探测：

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuVendor {
    None,
    QualcommHexagon { arch: u16 }, // e.g. 69 (8+ Gen 1), 73 (8G2), 75 (8G3), 79 (8 Elite), 81
    // 未来扩展: MediaTekApu, AppleAne, ...
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NpuCapability {
    pub vendor: NpuVendor,
    pub fast_rpc_accessible: bool, // /dev/adsprpc-smd & /vendor/lib64/libcdsprpc.so 可读
}
```

### 4.2 `crates/voice-models/src/runtime/subgraph.rs`：意图级 `PatchDiffusionSolver` Trait

**关键设计点**：
- 绝不暴露 `run_one_euler_step`，而是暴露**整块求解意图 `solve_patches`**（支持 `batch >= 1`、`steps`、未来 1–2 步 MeanFlow/CFG 蒸馏零改动）；
- 预留 `TensorView<'a>` 枚举（v1 仅用 `HostF32`，几乎零代码成本，但为未来全 NPU 零拷贝流水线留门）；
- 暴露 `PerfHint` 直连现有 `runtime/thermal.rs` 与播放缓冲水位。

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerfHint {
    Burst,      // 首包 TTFA 突发
    Sustained,  // 常规连续合成
    Balanced,   // 息屏巡航（K60 实测 0 尖峰、+0.0°C）
    Eco,        // 温控 Moderate+ 主动降功耗
}

/// 预留零拷贝扩展位：v1 仅使用 HostF32，未来多 Stage 同驻 NPU 时可无缝引入 DeviceBuf。
pub enum TensorView<'a> {
    HostF32(&'a [f32]),
    #[allow(dead_code)]
    DeviceBuf { backend_tag: u32, handle: u64, byte_len: usize },
}

pub struct PatchSolveInput<'a> {
    pub batch_size: usize,         // 1 (首句秒开) 或 2..4 (听书跨句合批)
    pub mu: TensorView<'a>,        // [B, mu_dim]
    pub prefix_cond: &'a [f32],    // [B, P, D]
    pub init_noise: &'a [f32],     // [B, P, D] (由宿主按 seed 确定性生成，保证跨后端可复现)
    pub steps: usize,              // e.g. 6 (未来蒸馏模型可为 1 或 2)
    pub cfg_scale: f32,
    pub use_cfg_zero_star: bool,
    pub perf_hint: PerfHint,
}

/// 与 StreamingDecoder<I> 完全对称的粗粒度静态子图契约。
pub trait PatchDiffusionSolver: Send + Sync {
    fn backend_name(&self) -> &'static str; // "cpu" | "qnn-htp-v69" | ...
    fn supported_batches(&self) -> &[usize]; // e.g. &[1] 或 &[1, 4]
    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],   // [B, P, D]，返回前设备计算必须完结
        pool: &ClusterThreadPool,  // 仅 CPU 实现使用；NPU 实现忽略
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;
}
```

> **为什么把 `init_noise` 放在宿主生成？**
> 这样 CPU 与 HTP 在同一 `seed` 下输入**完全一致的初始高斯噪声**，才能在真机做严格的 **CPU vs HTP 逐样本 `SNR` & 盲听对照**（避免噪声 RNG 差异掩盖量化误差，吸取 Report 第 33 节的经验！）。

### 4.3 `crates/voice-models/src/runtime/planner.rs`：封闭式执行档位（消灭笛卡尔组合爆炸） & 单份权重驻留

> **反组合爆炸原则（用户评审拍板）**：绝不暴露 `LM × LocDiT × Vocoder` 的任意笛卡尔积开关（大多数跨后端组合在物理上毫无意义，只会造出测不完的矩阵与维护灾难）。系统只维护极少数**经过硅片验证的封闭式命名执行档位 `ExecutionProfile`**：

```rust
/// 封闭式执行档位：只收录物理合理且经真机验证的组合，拒绝无意义的笛卡尔积。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionProfile {
    /// 全平台 100% 内置兜底：全部阶段运行在 CPU KleidiAI (+ 可选 INT8 声码器)。
    CpuOnly,
    /// v1 唯一异构档位：CPU(LM + AudioVAE INT8) + 高通 HTP(LocDiT 静态图)。
    HybridHtpLocDiT { hexagon_arch: u16 },
    // 未来只有出现经过真机实证的新形态（如全 HTP 跑通长上下文）时，才新增 1 个命名档位。
}

impl ExecutionProfile {
    pub fn offloads_loc_dit(&self) -> bool {
        matches!(self, Self::HybridHtpLocDiT { .. })
    }
}
```

**核心硬约束（零双份内存）**：
1. `VoxCpm15Engine::load(container, cache_dir, profile, plugin_registry)` 首先调用 `resolve_execution_profile(...)`：
   - 仅当 **同时满足** `NpuProbe` 命中高通 Hexagon + 插件库 `dlopen` 成功 + `plugin.probe()` 返回 `Ok` + 对应 `.qnnctx` 缓存打开成功时，才选定 `ExecutionProfile::HybridHtpLocDiT { hexagon_arch }`；
   - **任何一步不满足或出错 → 确定性降级为 `ExecutionProfile::CpuOnly`**（全系统只有这两条清晰路径，测试矩阵严格闭合为 `2`！）。
2. 紧接着加载权重时：
   - 若 `profile.offloads_loc_dit()` 为 `true`：**直接跳过 `container` 中所有 `feat_decoder.*` 张量的 CPU `Repack` 与绑定**！
   - 算账（以 `VoxCPM2` 为例）：CPU 侧立省 **`~180 MB` RSS + Repack 耗时**，换成 HTP 独占映射 `~200 MB` 权重，整机总 RAM 与纯 CPU 基本持平甚至更低！

### 4.4 `crates/voice-hal/src/plugin_abi.rs`：6 函数纯 C-ABI 插件协议

插件是独立动态库（如 `libvoice_plugin_qnn.so`），与核心引擎之间**不共享 Rust ABI、不共享 Allocator、不跨边界抛异常**，只暴露 6 个稳定 C 符号：

```c
// voice_accel_plugin.h (v2, 内部协议，不对 App 暴露；详见 crates/voice-hal/include/voice_accel_plugin.h)
#define VOICE_ACCEL_ABI_VERSION 2u

typedef struct {
    uint32_t abi_version;
    uint32_t max_batch;
    uint32_t flags;             // bit0: supports_balanced, bit1: supports_zero_copy, bit2: prepare
    uint16_t hexagon_arch;      // 0 if non-Qualcomm; e.g. 69, 73, 75, 79, 81
    uint16_t reserved;
    char     backend_name[32];  // e.g. "qnn-htp-v79"
} VoiceAccelInfo;

typedef struct {
    uint32_t abi_version;       // must equal VOICE_ACCEL_ABI_VERSION
    uint16_t target_arch;       // HAL-authoritative Hexagon arch (zero env vars)
    uint16_t reserved;
    uint32_t initial_perf_hint; // VOICE_PERF_* used when opening the session
} VoiceAccelOpenConfig;

typedef struct {
    const char* name;
    const float* data;
    uint32_t rank;
    uint32_t dims[4];
} VoiceTensorIn;

typedef struct {
    const char* name;
    float* data;                // 宿主预分配输出缓冲，函数返回前必须写完
    uint32_t rank;
    uint32_t dims[4];
} VoiceTensorOut;

typedef struct {
    uint32_t batch_size;
    uint32_t steps;             // diffusion steps (LocDiT); 0 for non-diffusion subgraphs
    float    cfg_scale;
    uint32_t use_cfg_zero_star; // 0 or 1
    uint32_t perf_hint;         // 0=Burst, 1=Sustained, 2=Balanced, 3=Eco
    uint32_t seq_pos;           // autoregressive KV sequence position (LM shards)
    uint32_t reserved[2];
} VoiceAccelRunParams;

// 1. 查询协议版本与硬件能力（显式传 HAL target_arch，无副作用、失败返回非 0）
int32_t voice_accel_probe_v2(const char* runtime_dir, uint16_t target_arch, VoiceAccelInfo* out_info);

// 2. 打开已编译/缓存的静态子图会话（绑定模型 16B 指纹 + 子图 ID + 显式配置）
int32_t voice_accel_open_v2(
    const char* runtime_dir,
    const char* cache_dir,
    const uint8_t model_fp[16],
    const char* subgraph_id,    // e.g. "voxcpm2.locdit.b1" | "voxcpm2.base_lm.p0"
    const VoiceAccelOpenConfig* config,
    void** out_handle
);

// 3. 同步执行一次静态子图（返回前设备计算必须完结）
int32_t voice_accel_run(
    void* handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn* inputs,   uint32_t n_in,
    const VoiceTensorOut* outputs, uint32_t n_out
);

// 4. 释放会话与设备内存
void voice_accel_close(void* handle);

// 5. 获取最近一次错误详情（纯 ASCII 诊断，非线程共享可放 handle 或 TLS）
const char* voice_accel_last_error(void* handle);

// 6. 可选：从规范化校准/导出产物在设备端构建缓存（仅当带 prepare 能力时非空）
int32_t voice_accel_prepare_cache(
    const char* runtime_dir,
    const char* source_path,
    const char* out_ctx_path,
    uint32_t opt_level
);
```

> **为什么只用这 6 个函数？**
> - 今天用 `ORT-QNN` 写个 150 行验证插件能跑；
> - 明天把插件内部换成**纯 QNN C API**（砍掉 24 MB ORT + ~400 MB ORT 内存，只留 `15.6 MB` HTP 运行时），核心 Rust **一行代码都不用改**；
> - 后天做联发科 `NeuroPilot` 或苹果 `CoreML` 插件，还是这 6 个函数！

---

## 5. 资产与缓存体系：`.qtts` 单一真相源 + 零投毒

沿用并统一 `main` 现有的缓存机制（`RepackCache` 的 `QRPK0002` 与 `Code2WavTapCache` 的 `C2WI8P01`）：

```text
<cache_dir>/
  ├── <fp16>_repack_arm_i8mm_v2.repack        # CPU KleidiAI Q4/Q8 权重（跳过已上 NPU 的子图）
  ├── <fp16>_c2wi8_arm_i8mm_v1.c2wi8          # CPU INT8 声码器缓存（已有）
  └── <fp16>_locdit_b1_qnn_v69_v1.qnnctx      # HTP 派生上下文二进制（可删可重建）
```

**三条硬规则**：
1. `.qtts` 永远不包含任何芯片专属二进制（保持跨设备便携）；
2. 所有缓存文件名强制嵌入 `model_fingerprint (16B SHA-256 内容摘要)` + `subgraph_id` + `backend_arch` + `schema_ver`，且使用 **唯一临时名 + `fsync` + 原子 `rename`**，杜绝换权重投毒与多进程并发踩踏；
3. **APK 包体控制**：
   - 基础 APK 只含 `1.2 MB` `libvoice_engine.so`（全机型通用）；
   - 高通 HTP 插件（`libvoice_plugin_qnn.so` + `libQnnHtp.so` + `libQnnSystem.so` + 对应代际 `VxxStub/Skel`，共约 **`15.6 MB`**）作为**独立可选功能包 / 动态下发模块**存放于 App 私有 `plugin_dir`，用户无感知按芯片代际下发，不把 80 MB `libQnnHtpPrepare.so` 塞进普通用户安装包！

---

## 6. 故障隔离、息屏功耗与验收门禁

### 6.1 确定性失败矩阵（绝不静默降质、绝不崩溃）

| 故障场景 | 处理策略 | 用户感知 |
| :--- | :--- | :--- |
| 非高通设备 / 缺插件 `.so` / SELinux 拒绝 | `PlacementPlanner` 启动期判为 `Cpu`，加载全量 CPU 权重 | 零感知，走纯 CPU 路径 |
| `.qnnctx` 损坏 / 版本不匹配 / 截断 | 删除坏缓存，按策略重建或降级 `Cpu` | 零崩溃 |
| 推理中途 `CancelToken` 触发 | `LocDiT` 块边界或步边界检查取消，立即中止释放 | 毫秒级响应切章/暂停 |
| NPU 返回错误 / 超时 / `NaN` 输出 | **当前流明确报错终止**（对齐 `STAGE_RUNTIME.md` 原则，不在有状态流半途脏切换），同时熔断插件标记，下一句自动回到 CPU | 不出爆音、不卡死 |
| 息屏长听发热（`ThermalLevel >= Moderate`） | 自动把 `PerfHint` 从 `Sustained` 切到 `Balanced` / `Eco`；缓冲 `> 4 s` 时也主动切 `Balanced` | K60 实测 `Balanced` 30/30 轮 **0 尖峰**、`+0.0°C` |

### 6.2 统一验收门禁（复用 `main` 的 `bench-stage`）
* 新增 `voice-cli bench-stage --stage locdit --qtts <vox2.qtts> [--plugin-dir <dir>]`：固定输入、固定噪声 `seed`、输出与现有 `bench-stage` 完全一致的 JSON（`p50_ms`、`p95_ms`、`first_call_ms`、`checksum`、`peak_rss_mb`）；
* **上线红线**（真权重实测）：
  1. 端到端 CPU vs CPU+HTP 波形 **`SNR ≥ 22 dB`**（理想 `≥ 25 dB`）；
  2. `tools/eval-bench` 32 条语料 **SenseVoice 零脑补盲听 `DEL` / `PINYIN_SER` 不劣化**；
  3. 拔电息屏 30 分钟连续听书 **0 崩溃、0 内存增长、电池温升可控**。

---

## 7. v1 坚决不做清单（Anti-Overengineering Non-Goals）

为了确保架构始终像现在的 `main` 一样干净、易懂、好维护，**以下事项明确划出 v1 范围**：
- ❌ **不做** 算子级（Op-by-Op）自动切图或通用 IR 编译器；
- ❌ **不做** 多异构设备间（CPU/GPU/NPU）动态工作窃取调度器；
- ❌ **不做** 运行时把 80 MB `libQnnHtpPrepare.so` 静态打进主 APK；
- ❌ **不做** 异步非阻塞设备执行队列（v1 坚持 Stage 返回前同步完结，消灭异步悬垂指针与复杂生命周期）；
- ❌ **不做** 多厂商插件同步开工（v1 只做 **Qualcomm QNN HTP** 一家并打穿真机实测，其余厂商等接口经真机验证后再按需扩展）。

---

## 8. 基于 `main`（`a6ce84d`）的三阶段渐进路线

| 阶段 | 核心交付 | 验证标准（独立可验收、可随时止损） |
| :--- | :--- | :--- |
| **Phase A · 最小抽象底座** *(~1 天)* | 在 `main` 上新增 `runtime/subgraph.rs`（`PatchDiffusionSolver`）、`runtime/planner.rs`、`hal/plugin_abi.rs` + `NpuProbe`，并合入干净版 `VoxCPM2`（无 AR 融合、可选 INT8 AudioVAE 回退） | 全仓单测全绿、主 `.so` 体积与 11 符号零变化、`bench-stage --stage locdit` CPU 基准打通 |
| **Phase B · 真权重 K60 端到端出声** *(~2–3 天)* | 对真实 `VoxCPM2 LocDiT V2` 权重做 50 句中文校准量化（W8A8 / W8A16），先用隔离插件打通 **红米 K60 CPU(LM+VAE) + HTP(真权重 LocDiT)** 端到端合成 WAV | 实听音质无损 + SenseVoice 盲听 0 劣化 + 红米 K60 `VoxCPM2` E2E 从 `RTF 3.82` 压进 **`< 1.0` 真实时** |
| **Phase C · 纯 QNN C API 瘦身 + `Batch=4` 10× 冲刺** *(~3–5 天)* | 插件内部切纯 **QNN C API**（彻底移除 24 MB ORT 与 ~400 MB ORT RSS）、将 5 步循环合进单图、接入 `Batch=4` 跨句异构合批与 `Balanced` 息屏巡航 | 插件最小化至 `~15.6 MB`、红米 K60 跑出 **`RTF < 0.5`**、息屏 30 分钟长测零抖动低温 |

---

## 9. 需要你拍板的 3 个关键设计决策

在动一行代码之前，以下 3 个取舍直接决定 Phase B/C 的实现形态，想听听你的偏好：

1. **量化校准路线（Phase B 真权重音质关键）**：`LocDiT V2` 在 K60（`v69`）上优先验证 **W8A16（INT8 权重 + UINT16 激活，音质几乎无损，速度约慢 15–20%）** 还是 **W8A8（最极致速度，但需严格测 50 句校准后的 SNR/听感）**？*(建议：先测 W8A16 保底音质、同场对照 W8A8 速度与 SNR，用数据说话。)*
2. **上下文二进制生成方式**：正式分发时，你更倾向 **A（离线构建机用 QNN SDK 按芯片代际 `v69/v73/v75/v79` 预编 `.qnnctx` 按需下发，手机免 80 MB 编译器 & 免 10 秒首次编译）**，还是 **B（手机端首次按需下载编译器现场编图缓存）**？*(建议：正式版选 A，开发验证期用 B。)*
3. **Phase A 是否立刻开独立分支落地**：确认方向后，我可以直接基于 `main` (`a6ce84d`) 拉一条干净分支把 **Phase A + Phase B（红米 K60 真权重端到端出声）** 打通，全程不碰 `main` 和小米 15。
