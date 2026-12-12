# Bellbird (`app/`) — 极简单页 Flutter UI + 纯原生 Android TTS 壳

本目录承载 Bellbird 应用侧全部代码，严格遵循 [docs/SPEC.md](../docs/SPEC.md) 冻结 6-API 契约：

- **后台纯原生铁律**：`BellbirdTtsService`（[BellbirdTtsService.kt](android/app/src/main/kotlin/io/bellbird/tts/BellbirdTtsService.kt)）在息屏听书时**绝不拉起 Flutter Engine**，直接通过 `EngineBridge` + `libvoice_jni.so`（9.6KB `DirectByteBuffer` 零拷贝）调用 Rust `libvoice_engine.so`。
- **单页极简视觉**：1:1 落地「竖向博朗玻璃游标听书机 × 莫兰迪 5 色」（实机渲染：[flutter_4screens_real_render.png](../design/flutter_renders/flutter_4screens_real_render.png)），配备 `19×16` 负空间 120fps PCM 声波微孔与 Braun ET66 莫兰迪哑光陶釉主钮。
- **双模零拷贝模型发现**：`build.gradle.kts` 已配置 `androidResources { noCompress += "qtts" }` 与 `useLegacyPackaging = false`（16KB 页对齐）。`EngineBridge` 优先通过 `AssetFileDescriptor` 零拷贝 `mmap` 挂载 APK 内置 `assets/*.qtts`（支持 `Qwen3-TTS 1.7B` / `VoxCPM 1.5`），次选外部私有目录 `getExternalFilesDir("models")/*.qtts`。发版可直接运行仓库根目录 `../scripts/release.sh`。

## 构建与校验

```bash
# 1. 编译 arm64-v8a Rust libvoice_engine.so + C JNI libvoice_jni.so（16KB 页对齐）
./scripts/build_native.sh

# 2. 静态分析与 Widget 单元测试
flutter analyze
flutter test

# 3. 构建 arm64-v8a Android APK
flutter build apk --debug --target-platform android-arm64
```
