import 'dart:async';
import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:qwen_voice/models/voice_models.dart';
import 'package:qwen_voice/screens/braun_voice_home.dart';
import 'package:qwen_voice/services/tts_platform_channel.dart';
import 'package:qwen_voice/theme/morandi_palettes.dart';

class FakeVoicePlatformBridge implements VoicePlatformBridge {
  FakeVoicePlatformBridge({
    this.systemDefaultTts = false,
    this.defaultVoiceId = 'zh_story_warm',
    this.speechRate = 1.25,
    this.voices,
    this.engineStatus = const EngineStatus(ready: true, modelName: 'qwen3_1.7b_customvoice.qtts'),
  });

  bool systemDefaultTts;
  String defaultVoiceId;
  double speechRate;
  List<VoiceItem>? voices;
  EngineStatus engineStatus;

  bool openedTtsSettings = false;
  bool openedBatterySettings = false;
  bool openedAutoStartSettings = false;

  String? lastPreviewVoiceId;
  String? lastPreviewText;
  double? lastPreviewRate;
  double lastStart = 0;
  int stopCount = 0;

  final StreamController<PreviewPlaybackEvent> controller =
      StreamController<PreviewPlaybackEvent>.broadcast();

  @override
  Future<EngineStatus> getEngineStatus() async => engineStatus;

  @override
  Future<List<VoiceItem>> listVoices() async =>
      voices ?? VoiceItem.fallbackDefaults();

  @override
  Future<bool> isDefaultTtsEngine() async => systemDefaultTts;

  @override
  Future<String> getDefaultVoiceId() async => defaultVoiceId;

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    defaultVoiceId = voiceId;
  }

  @override
  Future<double> getSpeechRate() async => speechRate;

  @override
  Future<void> setSpeechRate(double rate) async {
    speechRate = rate;
  }

  @override
  Future<void> openTtsSettings() async {
    openedTtsSettings = true;
  }

  @override
  Future<void> openHyperOsBatterySettings() async {
    openedBatterySettings = true;
  }

  @override
  Future<void> openHyperOsAutoStartSettings() async {
    openedAutoStartSettings = true;
  }

  @override
  Future<void> startPreview({
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  }) async {
    lastStart = startProgress;
    lastPreviewVoiceId = voiceId;
    lastPreviewText = text;
    lastPreviewRate = speechRate;
    controller.add(PreviewPlaybackEvent(
      playing: true,
      progress: startProgress,
      elapsedMs: 0,
      totalMs: 12000,
      completed: false,
    ));
  }

  @override
  Future<void> stopPreview() async {
    stopCount++;
    controller.add(const PreviewPlaybackEvent(
      playing: false,
      progress: -1,
      elapsedMs: -1,
      totalMs: -1,
      completed: false,
    ));
  }

  @override
  Stream<PreviewPlaybackEvent> get playbackEvents => controller.stream;
}

void main() {
  testWidgets('Same-language voice switches replay the selected line', (tester) async {
    tester.view.physicalSize = const Size(784, 1744);
    tester.view.devicePixelRatio = 2;
    addTearDown(tester.view.reset);
    final fake = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pumpAndSettle();

    final passage = SamplePassage.defaultForVoice(fake.defaultVoiceId);
    await tester.tap(find.text(passage.lines[2]));
    await tester.pump();
    await tester.tap(find.byKey(const Key('next_voice_btn')));
    await tester.pump(const Duration(milliseconds: 500));
    expect(fake.lastPreviewVoiceId, 'zh_narrator_calm');
    expect(fake.lastPreviewText, passage.fullText);
    final offset = (fake.lastStart * passage.fullText.length).floor();
    expect(passage.fullText.substring(offset), startsWith(passage.lines[2]));
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pumpAndSettle();
  });


  testWidgets('Renders Braun Vertical Vernier Home with unenabled TTS bar and switches voices',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(1200, 2670);
    tester.view.devicePixelRatio = 3.0;
    addTearDown(tester.view.reset);

    final fake = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pumpAndSettle();

    // 1. Verify pure single faceplate (NO redundant Bellbird bar / NO `···` / NO defensive genre tag)
    expect(find.byKey(const Key('hyperos_menu_btn')), findsNothing);
    expect(find.text('温润女播音'), findsOneWidget);
    expect(find.text('文学 · 都市'), findsNothing);
    expect(find.text('已默认'), findsOneWidget);
    expect(find.text('尚未设为系统默认语音'), findsOneWidget);
    expect(find.text('一键开启 →'), findsOneWidget);
    // Verify zero 24kHz jargon on home screen
    expect(find.textContaining('24kHz'), findsNothing);

    // 2. Tap "一键开启 →" triggers system TTS settings intent
    await tester.tap(find.byKey(const Key('open_tts_settings_btn')));
    await tester.pump();
    expect(fake.openedTtsSettings, isTrue);

    // 3. Control Inversion: Tap Next (`⏭`) switches to next voice ("沉稳男旁白")
    await tester.tap(find.byKey(const Key('next_voice_btn')));
    await tester.pumpAndSettle();
    expect(find.text('沉稳男旁白'), findsOneWidget);
    expect(find.text('悬疑 · 历史'), findsNothing);
    expect(find.text('设为默认'), findsOneWidget);

    // 3b. Tapping the Voice Title directly opens the Voice List Sheet & lets user pick "清朗青年音"
    await tester.tap(find.byKey(const Key('voice_title_picker_trigger')));
    await tester.pumpAndSettle();
    expect(find.text('选择朗读音色'), findsOneWidget);
    expect(find.textContaining('烟粉陶灰'), findsNothing);
    await tester.tap(find.text('清朗青年音'));
    await tester.pump(const Duration(milliseconds: 400));
    await tester.pump(const Duration(milliseconds: 400));
    expect(find.byKey(const ValueKey('voice_title_zh_youth_clear')), findsOneWidget);
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pumpAndSettle();

    // Switch back to "沉稳男旁白" to verify default lock
    await tester.tap(find.byKey(const Key('prev_voice_btn')));
    await tester.pumpAndSettle();
    expect(find.text('沉稳男旁白'), findsOneWidget);

    // 4. Lock as default voice via pill
    await tester.tap(find.byKey(const Key('default_voice_pill')));
    await tester.pumpAndSettle();
    expect(fake.defaultVoiceId, 'zh_narrator_calm');
    expect(find.text('已默认'), findsOneWidget);

    // 5. Cycle speed 1.25× -> 1.5×
    expect(find.text('1.25×'), findsOneWidget);
    await tester.tap(find.byKey(const Key('speed_cycle_btn')));
    await tester.pumpAndSettle();
    expect(find.text('1.5×'), findsOneWidget);
    expect(fake.speechRate, 1.5);
  });

  testWidgets('Custom audition text editor sheet & HyperOS anti-kill sheet work cleanly',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(1200, 2670);
    tester.view.devicePixelRatio = 3.0;
    addTearDown(tester.view.reset);

    final fake = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pumpAndSettle();

    // Enabled TTS hides the dark espresso prompt bar
    expect(find.byKey(const Key('enable_system_tts_bar')), findsNothing);

    // Open Custom Excerpt Editor sheet via "秋风旧信 · ✎"
    await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
    await tester.pumpAndSettle();
    expect(find.text('试听文本'), findsOneWidget);

    await tester.enterText(
      find.byKey(const Key('custom_audition_text_field')),
      '这是我在地铁上自己输入的一段测试小说台词。',
    );
    await tester.tap(find.byKey(const Key('audition_custom_text_btn')));
    await tester.pump(const Duration(milliseconds: 400));

    expect(fake.lastPreviewText, contains('这是我在地铁上自己输入的一段测试小说台词'));
    expect(find.textContaining('自定义试听'), findsOneWidget);

    final scale = find.byKey(const Key('vertical_glass_vernier'));
    expect(tester.getSize(scale).height, greaterThanOrEqualTo(112));
    final gesture = await tester.startGesture(tester.getCenter(scale));
    await gesture.moveBy(const Offset(0, 24));
    await tester.pump();
    await gesture.cancel();
    await tester.pump();
    expect(fake.stopCount, 0);

    // Stop playback before opening next sheet
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pumpAndSettle();
    expect(fake.stopCount, greaterThan(0));

    // Open Voice List sheet (`≡`) -> tap integrated HyperOS entry
    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pumpAndSettle();
    expect(find.text('选择朗读音色'), findsOneWidget);
    expect(find.text('Bellbird v1.0'), findsOneWidget);

    await tester.tap(find.byKey(const Key('sheet_hyperos_entry_btn')));
    await tester.pumpAndSettle();
    expect(find.text('小米 HyperOS 息屏保活'), findsOneWidget);
    expect(find.text('省电策略设为「无限制」'), findsOneWidget);
    expect(find.text('允许后台自启动'), findsOneWidget);
    expect(find.text('Bellbird · 本地离线语音引擎 · v1.0'), findsOneWidget);

    await tester.tap(find.text('省电策略设为「无限制」'));
    await tester.pump();
    expect(fake.openedBatterySettings, isTrue);

    await tester.tap(find.text('允许后台自启动'));
    await tester.pump();
    expect(fake.openedAutoStartSettings, isTrue);
  });

  testWidgets('Bottom 1.25x speed button never overflows at 1.35x HyperOS large font scale',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(1176, 2616); // 392x872 dp @ 3.0x
    tester.view.devicePixelRatio = 3.0;
    addTearDown(tester.view.reset);

    final fake = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(
      MaterialApp(
        builder: (context, child) => MediaQuery(
          data: MediaQuery.of(context).copyWith(
            textScaler: const TextScaler.linear(1.35),
          ),
          child: child!,
        ),
        home: BraunVoiceHome(bridge: fake),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('1.25×'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('VoxCPM 1.5 single voice maps to Slate Mist and prev/next no-op safely',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(1200, 2670);
    tester.view.devicePixelRatio = 3.0;
    addTearDown(tester.view.reset);

    final voxVoice = VoiceItem.fromJson(const {
      'voice_id': 'voxcpm_default',
      'display_name': 'VoxCPM 1.5 默认音色 (44.1kHz)',
      'language_tag': 'zh-CN',
      'preview_text': '夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。',
    });
    expect(voxVoice.palette, MorandiPalette.slateMist);

    final fake = FakeVoicePlatformBridge(
      systemDefaultTts: true,
      defaultVoiceId: 'voxcpm_default',
      voices: [voxVoice],
      engineStatus: const EngineStatus(ready: true, modelName: 'voxcpm_1.5.qtts'),
    );

    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pumpAndSettle();

    expect(find.text('VoxCPM 1.5 默认音色'), findsOneWidget);
    await tester.tap(find.byKey(const Key('prev_voice_btn')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('next_voice_btn')));
    await tester.pumpAndSettle();
    expect(find.text('VoxCPM 1.5 默认音色'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Empty shell APK shows subtle missing-model notice and guards play button',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(1200, 2670);
    tester.view.devicePixelRatio = 3.0;
    addTearDown(tester.view.reset);

    final fake = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      voices: const [],
      engineStatus: const EngineStatus(
        ready: false,
        error: '未找到内置模型文件（.qtts）',
      ),
    );

    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('missing_model_notice_bar')), findsOneWidget);
    expect(find.textContaining('未找到内置模型文件（.qtts）'), findsOneWidget);

    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pumpAndSettle();
    expect(fake.lastPreviewText, isNull);
    expect(tester.takeException(), isNull);
  });
}
