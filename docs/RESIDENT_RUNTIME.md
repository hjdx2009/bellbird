# M9 常驻听书运行时

## 运行策略

- Qwen 和 Vox 在加载期绑定权重，借助 self_cell 把视图和 mmap 的生命周期绑定在一起。每条流水线常驻一个已校验实例。第二条被准入的流在常驻实例忙时独立绑定，避免慢消费者阻塞另一条流。跨请求只复用模型、原有音色缓存和有限工作空间。每次重新设置温控引用。
- Qwen 首句 B1 最多保留一组 32 MiB 的空闲 KV 容量，复用时清零，超限即释放。采样先部分选择再排序，保留区或边界并列时恢复原输入并全排序，以保持相同种子的结果。
- 两模型按 24 kHz 单声道 PCM16 计算未读字节。内部还有 3 秒待读时限制下一块入队，空队列允许单个超大块。该预算包含已取出但尚未读完的部分，不含 Android 已接受的字节和上游声码器任务。取消时可退出等待。
- 两模型采用相同的分句、日期、章节、时间、温度和小数保护规则。句级位置是原始文本的 UTF-8 字节区间。现有 ABI 未返回高亮数据。
- 默认保持原有首块策略。仅在 CLI 设置 `VOICE_QWEN_PROGRESSIVE_CHUNKS=1` 才实验性提前首句第二块，温控升高、余量不足或没有首块反馈时保持原策略。

## 复核与测量

在主仓库运行 `cargo test --locked --workspace` 和 `cargo test --locked -p voice-service --no-default-features --features kleidiai-backend`。用 `VOICE_BACKEND=kleidiai-backend bash scripts/build-android.sh` 构建真实后端，检查 16 KB 页对齐及 11 个 ABI 符号。

- `python3 tools/resident/test_cancel.py` 用 JVM 验证取消持锁及释放顺序。使用 kotlinc 或把 KOTLIN_LIB 指向 Gradle 的 lib 目录。
- `bash tools/resident/device-cancel.sh /data/local/tmp/qwen3_tts_1.7b.qtts` 使用 ANDROID_SERIAL、ANDROID_HOME、KOTLIN_LIB，依赖 SDK 35 与 Build Tools 36.0.0。事先准备匹配的 libvoice_jni.so 和 libvoice_engine.so 到 app 的 jniLibs/arm64-v8a，或用 VOICE_SO 指向本轮构建的 libvoice_engine.so。测试通过 app_process 调用生产版停止方法及真实 JNI，令牌发布、解绑由测试程序模拟。每条路径 500 次检查取消状态，另 500 次让停止与解绑竞争，最后检查正常 EOF。耗时从提交停止任务至流与令牌释放完成，包含线程调度。该测试不含系统阅读器和扬声器。
- 诊断开启时仅在 BellbirdPerf 标签写数字和固定状态。对测试机临时使用 `adb shell setprop log.tag.BellbirdPerf DEBUG`，每个场景用 `adb logcat -d -T "$START" -v raw BellbirdPerf:D '*:S' | python3 tools/resident/summarize.py` 统计，START 为设备端测试开始时间。完成后还原原属性。测量窗口按阅读器和冷热态分开。初始化失败和空文本不进统计。开流返回、首次读到 PCM、首次系统接受均无法确定扬声器出声时间。
- CLI 设置 `VOICE_PROFILE=1` 输出同类原生阶段统计。bind_us 计量取得已准备实例或临时绑定的耗时，不含进程初始化。AR 事件按生成批次计，b1 至 b4 是不同活跃通道数的 CP 步数。并发阶段不可直接相加，跨流事件不按时间邻近强行匹配。
- `voice-cli stream-sim --pace-ms 600` 以 600 ms 的下游余量模拟实时消费，记录的墙钟与 RTF 含等待时间，不能作为纯合成速度。长测时把脚本 tools/resident/soak-device.sh、voice-cli、模型放在设备独立目录并进入该目录执行 `sh soak-device.sh 3600 qwen3_tts_1.7b_customvoice.qtts`。脚本每分钟记录电量、温度和唤醒状态，电池温度达到 39°C 或电量不高于 30% 时提前结束。仅用于测试，不改设备设置，不播放声音。长测只统计完整轮次，最后一轮可能截断。

## 验收边界

按相同机型、模型、语速、亮息屏、温控和缓存状态复测。先检查首句及整段欠载、音节删除、切换稳定性，再比较 P50/P95、RSS 与功耗。保留原始对照结果，勿用一次短测推断持续性能。正式发布前仍需通过阅读器实际请求及 AudioTrack 播放验证。
