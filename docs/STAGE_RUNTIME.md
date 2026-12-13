# M10 阶段接口与测量方法

M10 是当前主线的调度实现。保留 [M9 与 M10 的对照记录](M10_EVALUATION.md) 作为回归基线。合入依据是执行边界更清晰，已有数据不足以说明 M10 在所有设备上更快。Android 的 11 个 C 符号和 24 kHz PCM16 输出契约保持原样。

## 模块职责

| 位置 | 修改这里的场景 |
|---|---|
| [runtime/stream.rs](../crates/voice-models/src/runtime/stream.rs) | 请求准入、PCM 字节预算、取消、错误与 EOF |
| [runtime/thermal.rs](../crates/voice-models/src/runtime/thermal.rs) | 按温控等级收紧线程预算 |
| [qwen3_tts/policy.rs](../crates/voice-models/src/qwen3_tts/policy.rs) | 分块与批量决策，单测可喂入合成的时间与缓冲观测 |
| [qwen3_tts/generation.rs](../crates/voice-models/src/qwen3_tts/generation.rs) | Qwen 在统一 CPU 池上分时推进 AR 和解码，按句顺序交付 |
| [voxcpm15/pipeline.rs](../crates/voice-models/src/voxcpm15/pipeline.rs) | Vox 的生成线程通过有界 patch 队列把数据交给独立声码器线程 |
| [runtime/decoder.rs](../crates/voice-models/src/runtime/decoder.rs) | 替换流式声码器、管理各流独立状态和检查 PCM |
| [runtime/profile.rs](../crates/voice-models/src/runtime/profile.rs) | 汇总单个作用域内的阶段耗时 |
| [bench_stage.rs](../crates/voice-cli/src/bench_stage.rs) | 生成固定输入，控制预热、重复和校验 |

## 为什么先替换声码器

Qwen 的 Talker 预测第一个码本，Code Predictor 生成其余码本并参与下一帧输入。跨设备拆分这两个步骤会在每一帧引入同步。已完成的码本块可以独立交给声码器，因果历史只需要跟随同一个解码会话。Vox 的潜变量块也具有相同的交付性质，但输入类型和采样率不同。

Rust 调用方可在加载流水线后、开始请求前调用 `with_decoder_factory`。默认使用 CPU。工厂每次返回独立的 `StreamingDecoder<I>`，可捕获共享的设备权重。Qwen 使用 `I = CodeFrames`，即每帧 16 个 u16。Vox 使用 `I = [f32]`，按时间排列，每个潜帧包含模型指定的 latent_dim 个值。一次调用可以包含多帧。

- `reset` 清空句间状态。工厂必须返回干净的会话，不能把上一条请求的 KV、卷积历史或取消状态带到下一条请求。
- `decode` 必须按序完成当前块并返回自有的单声道 f32 数据。Qwen 每帧输出 total_upsample_rate 个 24 kHz 采样，Vox 每潜帧输出 hop_length 个原生采样，之后统一重采样和变速。输入切片不能异步留存。
- 流边界检查取消、输出长度和有限数值。设备实现也必须在长操作中检查取消。中途失败终止流，避免在没有因果状态时静默改用 CPU。
- 现阶段只支持 Rust 侧替换流式解码器。默认 CPU 权重仍在模型加载时校验和绑定。CLI 的独立回放和离线便捷 API 直接走 CPU。没有承诺 GPU 实现、异步设备队列或任意节点的动态加载。

[端到端替换测试](../crates/voice-models/src/qwen3_tts/tests.rs) 将静音解码器及失败工厂分别插入真实的合成路径。对照标准包括重置、多会话隔离、错误传播、PCM 形状及非有限值。新增设备实现还应在相同输入下对照连续块、变长尾块、跨句和中途取消。

## 独立回放

在设备可写目录中放置对应的 voice-cli、模型与缓存目录。示例中的 QWEN 与 VOX 是设备端 .qtts 文件路径。以下命令不需要输入用户文本。

```sh
./voice-cli bench-stage --stage frontend --frames 1
./voice-cli bench-stage --stage qwen-ar --qtts "$QWEN" --repack-dir ./cache --frames 4
./voice-cli bench-stage --stage code2wav --qtts "$QWEN" --repack-dir ./cache --frames 12 --warmup 2 --rounds 10 --threads 4
./voice-cli bench-stage --stage vox-ar --qtts "$VOX" --repack-dir ./cache --frames 2
./voice-cli bench-stage --stage audiovae --qtts "$VOX" --frames 4
./voice-cli bench-stage --stage resample --frames 12
./voice-cli bench-stage --stage sonic --frames 12
```

| stage | 每个 --frames 单位 | 计时内容 |
|---|---|---|
| frontend | 固定段落 | 规则与分句，不含模型分词 |
| qwen-ar | RVQ 帧 | 固定短句的提示构造、预填充、Talker 和 CP，含输入分词，不跑声码器 |
| vox-ar | 潜变量 patch | 从固定短句到潜变量，含 LocDiT，不跑 AudioVAE |
| code2wav | RVQ 帧 | 固定码本序列，指定 --repack-dir 时使用预转置缓存，见 tap_cache |
| audiovae | 潜帧 | 固定时序潜变量，默认模型 4 个潜帧为一个 patch |
| resample | 20 ms 原生 PCM | 44.1 kHz 转 24 kHz |
| sonic | 20 ms 24 kHz PCM | 1.25× 变速含收尾 |

每条命令输出一条 JSON。first_call_ms 包含第一次实际执行，first_ms 取预热后的首轮。P50 和 P95 采用最近秩。计时排除模型加载、建池、解码器 reset 和校验和计算。每轮独立重置解码器，因此测的是固定的初始块，不代表连续解码的平均块。AR 重用模型级缓存。相同输入的输出计数和校验和用于发现漂移，不能代替跨后端音质检查。比较多次运行时应固定输入长度、权重、线程、缓存和设备状态。

## Qwen3 声码器的可选 INT8 卷积

默认仍为 FP16。Rust 调用方可在加载 Qwen3 时显式传入 `Code2WavPrecision::Auto` 或 `Code2WavPrecision::Fp16`，同一进程内的模型可以独立选择。Auto 只在设备支持 i8mm 和 DotProd、张量形状合适且缓存可用时绑定 INT8，其余层保持原来的浮点路径。每层只绑定一种预打包权重，播放过程中不会切换。更换策略需要重新加载模型，无需更改模型包或重启进程。

```rust
use voice_models::code2wav::Code2WavPrecision;
use voice_models::qwen3_tts::Qwen3TtsPipeline;

let pipeline = Qwen3TtsPipeline::load_with_precision(
    &source, cache_dir, profile, Code2WavPrecision::Auto,
)?;
```

直接使用声码器时可调用 `Code2WavTapCache::open_with_precision`，或经由统一的 `ModelLoadConfig { vocoder_precision, htp }` 传入 `Qwen3TtsPipeline::from_container_with_config` / `VoxCpm15Pipeline::from_container_with_config`（不依赖进程级环境变量或 `OnceLock`）。

[缓存和精度策略](../crates/voice-models/src/code2wav/cache.rs) 负责张量筛选、文件布局与发布，兼容原有 v1 缓存。[预打包卷积](../crates/voice-models/src/code2wav/packed.rs) 负责整段与流式共用的卷积位置和历史索引。W8A8 按输出通道和卷积位置量化权重，按行量化激活。Talker、Code Predictor 和 PCM 输出格式不变。

```sh
./voice-cli bench-stage --stage code2wav --qtts "$QWEN" --repack-dir ./cache --vocoder-precision fp16 --frames 12 --threads 4 --warmup 2 --rounds 10
./voice-cli bench-stage --stage code2wav --qtts "$QWEN" --repack-dir ./cache --vocoder-precision auto --frames 12 --threads 4 --warmup 2 --rounds 10
```

检查 JSON 中的 `threads` 和 `int8_tensors`。后者是实际可用的 INT8 卷积权重张量数。未指定缓存目录、设备不支持、开关关闭或可选缓存构建失败时为 0。启用时仍需原 FP16 缓存，另建独立的 `*_c2w_i8p_v1.bin` 文件。关闭开关不会删除已有文件。若可选缓存无法打开或建立，仍可使用原 FP16 路径，开启 `VOICE_PROFILE=1` 可以看到 `i8_cache_error=1` 记录。

两条路径的浮点输出可能不同。除阶段耗时外，需在相同文本、音色、语速和设备状态下验证逐块连续性、削波、盲转写与听感。阶段回放不包含首次建缓存耗时。

## 端到端分析

```sh
VOICE_PROFILE=1 ./voice-cli stream-sim --qtts "$QWEN" --repack-dir ./cache --rounds 3 --rate 1.25
```

Android 应用沿用 [BellbirdPerf 开关](RESIDENT_RUNTIME.md)，使用 `python3 tools/resident/summarize.py` 从标准输入汇总。未配置时不启用额外的逐块计时。计时记录不包含文本。命令行的常规输出可能含本地路径，不要直接上传完整原始日志。

- frontend、code2wav、audiovae、locdit、resample、sonic、pcm_send 按作用域输出 calls、total_us、max_us。LocDiT 每次生成汇总一次，其余按对应流的执行作用域汇总。pcm_send 只覆盖音频数据入队，包含背压等待，不代表用户听到的时间。
- Qwen 的 ar 事件分列 prefill_ms、talker_ms 和 cp_ms，b1 至 b4 为实际活跃 CP 步数。Vox 的 vox_ar.ar_inclusive_ms 含 LocDiT 和 patch 回调等待。解码与生成可以并行，不要把这些时长直接相加。跨请求事件没有关联 ID，汇总工具不会按日志邻近关系拼接。
- 比较 GPU 候选时要包含输入传输、排队、计算、输出回传和同步。两个独立资源可以让相邻块重叠，稳态每块耗时下界接近较慢阶段的用时，首块通常仍需依次完成两段。共享内存带宽和功耗上限可能抵消收益。先测隔离阶段，再测端到端首包、停顿、温度和取消。只有证明存在可遮蔽的等待，才值得增加异步提交和限深队列。

## 一次真机验证如何解读

[小米 15 检查数据](benchmarks/m10-stage-smoke.json) 来自 2026-12-12 的 CPU 构建。七项各预热一次、测量三次，同一阶段的输出长度与校验和均一致。这只能验证回放路径。样本不足以判定 P95 稳定性。以下为另一轮短句的完整流测量，不能把各独立测试的中位数直接相加。

- Qwen 的生成循环耗时 3475.96 ms，其中 Code2Wav 的两次调用共 934.27 ms。若其他开销全部不变，即使解码耗时完全消失，理论上限也只有约 1.37 倍。应同时检查预填充、Talker 和 CP。
- Vox 的生成阶段为 1660.07 ms，AudioVAE 累计 1464.35 ms，整条流约 1790 ms。两段已重叠，LocDiT 的 1248.61 ms 还包含在生成阶段里。单看累计耗时会高估可节省的时间。
- 这两次模拟仍分别有 1 次和 3 次欠载。阶段可观测与流式播放可用性需分别验收。
