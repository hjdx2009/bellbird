# Bellbird (`app/`) — 极简单页 Flutter UI + 纯原生 Android TTS 壳

本目录承载 Bellbird 应用侧全部代码，严格遵循 [docs/SPEC.md](../docs/SPEC.md) 冻结 6-API 契约：

- **后台纯原生铁律**：`QwenTtsService`（[QwenTtsService.kt](android/app/src/main/kotlin/com/qwen/voice/QwenTtsService.kt)）在息屏听书时**绝不拉起 Flutter Engine**，直接通过 `EngineBridge` + `libvoice_jni.so`（9.6KB `DirectByteBuffer` 零拷贝）调用 Rust `libvoice_engine.so`。
- **单页极简视觉**：1:1 落地「竖向博朗玻璃游标听书机 × 莫兰迪 5 色」（实机渲染：[flutter_4screens_real_render.png](../design/flutter_renders/flutter_4screens_real_render.png)），配备 `19×16` 负空间 120fps PCM 声波微孔与 Braun ET66 莫兰迪哑光陶釉主钮。
- **零拷贝模型内置预留**：`build.gradle.kts` 已配置 `androidResources { noCompress += "qtts" }` 与 `useLegacyPackaging = false`（16KB 页对齐）。未来合入真实量化模型时，仅需将 `qwen3_1.7b_customvoice.qtts` 放入 `android/app/src/main/assets/` 并重新运行 `./scripts/build_native.sh` 即可无缝切换。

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
