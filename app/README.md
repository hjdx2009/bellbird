# Bellbird (`app/`) — 极简单页 Flutter UI + 纯原生 Android TTS 壳

本目录承载 Bellbird 应用侧全部代码，严格遵循 [docs/SPEC.md](../docs/SPEC.md) 冻结 6-API 契约：

- **后台纯原生铁律**：`BellbirdTtsService`（[BellbirdTtsService.kt](android/app/src/main/kotlin/io/bellbird/tts/BellbirdTtsService.kt)）在息屏听书时**绝不拉起 Flutter Engine**，直接通过 `EngineBridge` + `libvoice_jni.so`（9.6KB `DirectByteBuffer` 零拷贝）调用 Rust `libvoice_engine.so`。
- **单页试听**采用深色莫兰迪配色。首页左右滑动或点击前后切换键会保存音色。点标题打开列表，轻点任意一行即可切换、保存并播放。再点当前行暂停或继续。收起面板保留当前选择和播放状态。参见 [首页预览](../design/flutter_renders/voice_selection/bellbird-voice-selection.png) 和 [音色列表](../design/flutter_renders/voice_selection/bellbird-voice-picker.png)。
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

## Android 朗读文本

系统 TTS 与应用试听在进入 JNI 前共用 [spokenText](android/app/src/main/kotlin/io/bellbird/tts/SpokenText.kt)。Android 侧只负责按 UTF-16 字素簇边界安全切片（若起点落在组合字符或代理对内部则跳到下一个完整字符）与纯符号/纯表情/纯键帽快速短路（与 Rust UAX #44 `Letter|Number` 对齐，不触发 1.5 GB 模型初始化）；所有文本预处理（Emoji、不可见字符、网址、Markdown、四级停顿规范化与口语化）统一收敛在 Rust `voice-models::text_frontend`，JNI 桥接层通过 UTF-16 转标准 UTF-8 确保辅助平面字符安全透传，预览播放器也将纯网址等零字节正常 EOF 视为正常完成。

[设备回归用例](../tools/resident/DeviceSpokenText.kt) 与 Android 壳的 Kotlin 源文件一起编译，用 `app_process` 和独立的 mock 引擎验证切片偏移、空请求回调和标准 UTF-8 JNI 透传。该用例不播放声音。请勿将测试用的 mock 动态库打入发布包。

## 维护试听页

- [BraunVoiceHome](lib/screens/braun_voice_home.dart) 管理平台事件、前后台切换、音色和播放状态。[VoiceHeader](lib/widgets/voice_header.dart) 与 [PlayerControls](lib/widgets/player_controls.dart) 通过回调传递操作。切换音色沿用原有 Android 存储键，不改变系统朗读引擎。
- [PassageTimeline](lib/models/passage_timeline.dart) 在选段变化时缓存每行的 UTF-16 起点。游标按行等分，Android 试听按全文字符比例定位。变更分行方式时，需同时检查 [进度换算测试](test/passage_timeline_test.dart) 和 [PreviewPlayer](android/app/src/main/kotlin/io/bellbird/tts/PreviewPlayer.kt) 的截取逻辑。
- [音色列表](lib/widgets/voice_list_sheet.dart)、[文本编辑](lib/widgets/excerpt_editor_sheet.dart) 和 [朗读设置](lib/widgets/reading_settings_sheet.dart) 共用 [SheetContainer](lib/widgets/sheet_container.dart)。[音色切换测试](test/voice_selection_test.dart) 覆盖首次加载、保存回调顺序和小屏大字号。
- [ReadingWindow](lib/widgets/reading_window.dart) 负责高亮、滚动和渐隐。界面使用引擎返回的估算进度，实际朗读节奏可能与高亮略有偏差。

在 `app/` 下执行 `flutter test test/render_snapshots_test.dart` 会将播放器截图写入 `build/review/`，系统朗读流程的 9 张截图位于 `build/review/setup/`。测试模拟 392 × 872 dp、1.16 倍字号和系统栏。在 Linux 上复核定稿时使用 `/usr/share/fonts/opentype/noto/` 下的 Noto Sans CJK 常规体和粗体。不同字体或 Flutter 版本可能影响像素对比。

## 试听与单音色预览

首次试听使用 1.0×，已保存的倍速继续生效。单音色时隐藏音色切换与列表，底部保留倍速、播放、编辑，设置移至右上角。

[播放状态测试](test/preview_phase_test.dart) 覆盖等待、取消、失败重试及旧请求回调。每次试听都有独立的 `requestId`。准备期间再次点击可取消。Android 预缓冲后调用 `AudioTrack.play()` 并确认播放状态，Flutter 才展示暂停和声孔动效。该信号无法确认设备是否静音或扬声器实际出声。

执行截图测试后，在 `build/review/phase2/` 查看 8 张模拟状态图。参见[多音色与单音色对比](../design/flutter_renders/phase2/layout.png)和[试听状态](../design/flutter_renders/phase2/playback.png)。

## 系统朗读启用

[ReadingSetupState](lib/models/reading_setup.dart) 区分系统默认引擎、上次设置跳转与短暂的成功提示。Android 仅在实际打开设置时记住引导已完成。正常恢复前台会刷新状态，只有主动配置后复查到 Bellbird 且模型可用才显示成功。阅读应用是否使用系统朗读仍需真机验证。

[流程测试](test/reading_setup_test.dart) 模拟系统设置直达、手动搜索、跳转失败、读取异常及外部切换。设备验证时还要确认 ROM 的页面名称、后台设置入口和第三方应用的实际发声。
