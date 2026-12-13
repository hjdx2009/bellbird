# Bellbird 开发导航

主线采用 M10。Qwen3-TTS 在统一 CPU 线程池上分时执行，VoxCPM 用有界队列连接生成和声码器线程。两者都复用已绑定的模型，并在每次请求中独立管理解码状态。默认后端为 CPU，Rust 调用方可替换两个流式声码器。Vulkan 探针与低余量 B2 上限仍是独立实验。

## 从哪里开始

| 任务 | 入口 | 如何验证 |
|---|---|---|
| 了解执行路径与后端替换 | [阶段接口](STAGE_RUNTIME.md) · [解码器契约](../crates/voice-models/src/runtime/decoder.rs) | 测试多流隔离、重置、输出长度、错误与取消 |
| 修改调度或背压 | [Qwen 调度策略](../crates/voice-models/src/qwen3_tts/policy.rs) · [共享 PCM 队列](../crates/voice-models/src/runtime/stream.rs) · [Vox 流水线](../crates/voice-models/src/voxcpm15/pipeline.rs) | 对照首包、欠载次数、最长停顿和累计停顿 |
| 排查听书卡顿 | [常驻运行时与真机诊断](RESIDENT_RUNTIME.md) · [播放评测](BENCHMARK_DESIGN.md) | 分别检查离线音频、模拟消费、真实阅读器回调和播放日志 |
| 复核数据 | [M9/M10 对照](M10_EVALUATION.md) · [逐轮数据](benchmarks/m10-mi15.csv) · [七阶段样本](benchmarks/m10-stage-smoke.json) | 固定模型、语料、倍率、缓存与唤醒状态，记录实际每批句数 |
| 生成模型包 | [打包器](../tools/qtts-packer/README.md) · [容器格式](QTTS_FORMAT.md) · [VoxCPM 笔记](VOXCPM15_NOTES.md) | 先用合成夹具验证打包、映射与重排，再测真实权重 |
| 打包与推机 APK（默认 Full-NPU 精简） | [APK 打包指南 (中文)](BUILD_APK.zh-CN.md) · [Build Guide (EN)](BUILD_APK.md) · [`scripts/build-apk.py`](../scripts/build-apk.py) · [`build/profiles/`](../build/profiles/) | 默认走 Full-NPU 精简包（`slim_npu=true`），支持 `--bundle-prosody` 内嵌导演或 `--with-prosody` 伴随推送 |
| 接入 Android | [应用说明](../app/README.md) · [C 头文件](../crates/voice-contract/include/voice_engine.h) | 检查 ABI 符号、16 KB 对齐和停止/释放交错 |
| 手机硬件探测与 NPU 适配 | [AI 领航手册（有手就行）](AI_ONBOARDING.zh-CN.md) · [AI Playbook (EN)](AI_ONBOARDING.md) · [NPU 贡献指南](CONTRIBUTING_NPU.zh-CN.md) | 跑 `Bellbird-Detect.apk` 或 `gen_soc_arches_header.py --check`、`voice-cli verify-plugin` |
| 查阅设计目标 | [初始规格](SPEC.md) | 以当前源码与实测记录核对目标完成度 |

## 不下载模型也能做的检查

在仓库根目录运行以下命令。前两项需要 Rust 工具链和 C 编译器。最后两项使用内置固定输入，输出 JSON。

```sh
cargo test --workspace --locked
cargo test -p voice-service --locked --no-default-features --features kleidiai-backend
cargo run --locked -q -p voice-cli -- bench-stage --stage frontend --frames 1 --rounds 3
cargo run --locked -q -p voice-cli -- bench-stage --stage sonic --frames 12 --rounds 3
```

`voice-service` 默认使用 mock。构建 Android 真实推理库时显式选择 `kleidiai-backend`。先准备 Rust 的 `aarch64-linux-android` 目标和 Android NDK，按需设置 `ANDROID_NDK_HOME`。

```sh
VOICE_BACKEND=kleidiai-backend bash scripts/build-android.sh
```

独立回放有七个入口。上面的文本前端、变速以及 `resample` 无需模型。两个 AR 阶段和两个声码器需要各自的模型包。参见 [完整命令及计时范围](STAGE_RUNTIME.md)。

## 读懂结果

`bench-stage` 测单个阶段，`stream-sim --pace-ms 600` 模拟下游消费，耗时包含等待。并行阶段的累计时间可能超过整段墙钟时间。离线 WAV 不保留计算过程中等待下一块的静音，所以识别没有漏字时，实际播放仍可能卡顿。

真机验收还需同时覆盖亮屏和息屏。现有小米 15 对照只覆盖一个固定段落，每版本两轮。它能揭示问题，无法给出所有设备的持续播放保证。
