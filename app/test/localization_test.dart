import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:qwen_voice/l10n/app_strings.dart';
import 'package:qwen_voice/main.dart';
import 'package:qwen_voice/models/reading_setup.dart';
import 'package:qwen_voice/models/voice_models.dart';
import 'package:qwen_voice/services/role_api.dart';
import 'package:qwen_voice/services/tts_platform_channel.dart';
import 'package:qwen_voice/widgets/reading_settings_sheet.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

class _LongVideoRoles extends FakeRoles {
  @override
  Future<ReferenceClip> pick() async => ReferenceClip(
    1,
    'evening_by_the_harbor_recording.mp4',
    30000,
    List.filled(112, 0.55),
    totalMs: 65000,
  );
}

class _SlowEnrollRoles extends FakeRoles {
  final finish = Completer<String>();

  @override
  Future<String> enroll(VoiceRegion region, String name) => finish.future;
}

void main() {
  test('Locale resolution maps zh* to Chinese and all other locales to English', () {
    expect(
      AppStrings.resolveLocale(
        const [Locale('zh', 'CN')],
        AppStrings.supportedLocales,
      ),
      const Locale('zh'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale.fromSubtags(languageCode: 'zh', scriptCode: 'Hant')],
        AppStrings.supportedLocales,
      ),
      const Locale('zh'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('en', 'US')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('en', 'US'), Locale('zh', 'CN')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('ja', 'JP')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('de', 'DE')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(null, AppStrings.supportedLocales),
      const Locale('en'),
    );
  });

  testWidgets('English and non-Chinese system locales start in English with English defaults', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
    tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });

    final roles = FakeRoles()..active = 'natural';
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(QwenVoiceApp(bridge: bridge, roleApi: roles));
    await tester.pumpAndSettle();

    // VoxCPM2 built-in preset & default audition passage render in English.
    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('标准自然'), findsNothing);
    expect(find.text('Set as system TTS'), findsOneWidget);
    expect(find.text('设为手机朗读引擎'), findsNothing);
    expect(
      find.text('Across the quiet harbor at dawn,'),
      findsOneWidget,
    );

    // Role picker renders localized built-in styles while keeping custom names.
    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pumpAndSettle();
    expect(find.text('Select Role'), findsOneWidget);
    expect(find.text('New'), findsOneWidget);
    expect(find.text('My Roles'), findsOneWidget);
    expect(find.text('Built-in Styles'), findsOneWidget);
    expect(find.text('Brisk'), findsOneWidget);
    expect(find.text('Fast & Crisp'), findsOneWidget);
    expect(find.text('Calm & Deep'), findsOneWidget);
    expect(find.text('Warm & Gentle'), findsOneWidget);
    expect(find.text('夜航'), findsOneWidget);

    // Non-Chinese system locale (ja_JP) also resolves to English.
    tester.platformDispatcher.localesTestValue = const [Locale('ja', 'JP')];
    tester.platformDispatcher.localeTestValue = const Locale('ja', 'JP');
    await tester.pumpWidget(
      QwenVoiceApp(
        key: const ValueKey('ja_app'),
        bridge: FakeVoicePlatformBridge(systemDefaultTts: false),
        roleApi: FakeRoles()..active = 'natural',
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('Set as system TTS'), findsOneWidget);
  });

  testWidgets('Chinese system locale starts in Simplified Chinese', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });

    final roles = FakeRoles()..active = 'natural';
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(QwenVoiceApp(bridge: bridge, roleApi: roles));
    await tester.pumpAndSettle();

    expect(find.text('标准自然'), findsOneWidget);
    expect(find.text('设为手机朗读引擎'), findsOneWidget);
    expect(find.text('像一封迟迟没有寄出的旧信'), findsOneWidget);
  });

  testWidgets('In-app language switcher updates UI live and persists across restarts', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
    tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });

    final roles = FakeRoles()..active = 'natural';
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(QwenVoiceApp(bridge: bridge, roleApi: roles));
    await tester.pumpAndSettle();

    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('Set as system TTS'), findsOneWidget);

    // Open Voice Settings: compact language switcher sits immediately at the top,
    // Expressive Prosody is hidden, and troubleshooting stays at the bottom.
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    expect(find.text('Voice Settings'), findsOneWidget);
    expect(find.byKey(const Key('language_switcher')), findsOneWidget);
    expect(find.byIcon(Icons.translate_rounded), findsOneWidget);
    expect(find.text('System'), findsOneWidget);
    expect(find.text('English'), findsOneWidget);
    expect(find.text('简体中文'), findsOneWidget);
    expect(find.text('Expressive Prosody'), findsNothing);
    expect(find.text('智能情感朗读'), findsNothing);
    expect(
      tester.getTopLeft(find.byKey(const Key('language_switcher'))).dy,
      lessThan(tester.getTopLeft(find.text('System TTS Engine')).dy),
    );
    expect(
      tester.getTopLeft(find.text('System TTS Engine')).dy,
      lessThan(tester.getTopLeft(find.text('Battery settings')).dy),
    );

    final zhOption = find.byKey(const Key('language_option_zh'));
    await tester.tap(zhOption);
    await tester.pumpAndSettle();

    // Settings sheet updates immediately in place and persists 'zh'.
    expect(bridge.appLanguage, 'zh');
    expect(find.text('语音设置'), findsOneWidget);
    expect(find.text('跟随系统'), findsOneWidget);
    expect(find.text('智能情感朗读'), findsNothing);
    expect(
      tester.getTopLeft(find.byKey(const Key('language_switcher'))).dy,
      lessThan(tester.getTopLeft(find.text('手机朗读引擎')).dy),
    );

    // Dismiss settings and verify Home updated to Chinese including default passage.
    await tester.tapAt(const Offset(10, 20));
    await tester.pumpAndSettle();
    expect(find.text('标准自然'), findsOneWidget);
    expect(find.text('设为手机朗读引擎'), findsOneWidget);
    expect(find.text('像一封迟迟没有寄出的旧信'), findsOneWidget);

    // Simulate cold restart with persisted 'zh' on an English device.
    await tester.pumpWidget(
      QwenVoiceApp(
        key: const ValueKey('restarted_zh'),
        bridge: bridge,
        roleApi: roles,
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('标准自然'), findsOneWidget);
    expect(find.text('设为手机朗读引擎'), findsOneWidget);

    // Switch back to System (should restore English on en_US device).
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    final sysOption = find.byKey(const Key('language_option_system'));
    await tester.ensureVisible(sysOption);
    await tester.tap(sysOption);
    await tester.pumpAndSettle();
    expect(bridge.appLanguage, 'system');
    expect(find.text('Voice Settings'), findsOneWidget);

    await tester.tapAt(const Offset(10, 20));
    await tester.pumpAndSettle();
    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('Across the quiet harbor at dawn,'), findsOneWidget);

    // Persisted 'en' also overrides a Chinese system locale.
    tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    final enOverrideBridge = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      appLanguage: 'en',
    );
    await tester.pumpWidget(
      QwenVoiceApp(
        key: const ValueKey('en_override_on_zh'),
        bridge: enOverrideBridge,
        roleApi: FakeRoles()..active = 'natural',
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('Set as system TTS'), findsOneWidget);
    expect(find.text('Across the quiet harbor at dawn,'), findsOneWidget);
  });

  testWidgets('AndroidVoicePlatformBridge reads and writes appLanguage over MethodChannel', (
    tester,
  ) async {
    const channel = MethodChannel('io.bellbird.tts/tts');
    final messenger = tester.binding.defaultBinaryMessenger;
    String stored = 'system';
    messenger.setMockMethodCallHandler(channel, (call) async {
      if (call.method == 'getAppLanguage') return stored;
      if (call.method == 'setAppLanguage') {
        stored = (call.arguments as Map)['language'] as String;
        return null;
      }
      return null;
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

    final bridge = AndroidVoicePlatformBridge();
    expect(await bridge.getAppLanguage(), 'system');
    await bridge.setAppLanguage('en');
    expect(stored, 'en');
    expect(await bridge.getAppLanguage(), 'en');
    await bridge.setAppLanguage('zh');
    expect(stored, 'zh');
    expect(await bridge.getAppLanguage(), 'zh');
  });

  testWidgets(
    'English UI has zero layout overflow across all screens and sheets on 320dp phone at 1.35x text scale',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
      tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
      tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      final roles = _LongVideoRoles()..active = 'natural';
      final bridge = FakeVoicePlatformBridge(
        systemDefaultTts: false,
        autoPlay: false,
        engineStatus: const EngineStatus(ready: true, htpActive: true),
      );

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: QwenVoiceApp(bridge: bridge, roleApi: roles),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);

      // 1. Home states: NPU tooltip, failed retry, resume/unknown/confirmed prompt, missing model.
      await tester.tap(find.text('NPU'));
      await tester.pump(const Duration(milliseconds: 200));
      expect(find.text('Engine accelerated by NPU'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const Key('play_pause_btn')));
      await tester.pump();
      bridge.emit(failed: true);
      await tester.pumpAndSettle();
      expect(find.text('Playback failed'), findsOneWidget);
      expect(find.text('Retry'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Clear failed state by playing and completing.
      await tester.tap(find.byKey(const Key('preview_retry')));
      await tester.pump();
      bridge.emit(completed: true);
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);

      // 2. Reading Guide (default -> manual -> failed).
      bridge.destination = SettingsDestination.manual;
      await tester.tap(find.byKey(const Key('open_tts_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Use Bellbird for system TTS'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final launchBtn = find.byKey(const Key('launch_reading_settings'));
      await tester.ensureVisible(launchBtn);
      await tester.tap(launchBtn);
      await tester.pumpAndSettle();
      expect(find.text('Find TTS settings manually'), findsOneWidget);
      expect(tester.takeException(), isNull);

      bridge.destination = SettingsDestination.failed;
      await tester.ensureVisible(launchBtn);
      await tester.tap(launchBtn);
      await tester.pumpAndSettle();
      expect(find.text("Couldn't open settings"), findsOneWidget);
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text("Couldn't open settings"))).pop();
      await tester.pumpAndSettle();

      // 3. Voice Settings Sheet (top compact Language switcher, TTS engine, Battery, AutoStart; no Prosody).
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Voice Settings'), findsOneWidget);
      expect(find.byKey(const Key('language_switcher')), findsOneWidget);
      expect(find.text('Expressive Prosody'), findsNothing);
      expect(find.text('Bellbird $kBellbirdDisplayVersion'), findsOneWidget);
      expect(
        tester.getTopLeft(find.byKey(const Key('language_switcher'))).dy,
        lessThan(tester.getTopLeft(find.text('System TTS Engine')).dy),
      );
      expect(tester.takeException(), isNull);

      // Switch to Chinese inside narrow 320dp @ 1.35x sheet and verify zero overflow too.
      await tester.tap(find.byKey(const Key('language_option_zh')));
      await tester.pumpAndSettle();
      expect(find.text('语音设置'), findsOneWidget);
      expect(find.text('智能情感朗读'), findsNothing);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const Key('language_option_system')));
      await tester.pumpAndSettle();
      expect(find.text('Voice Settings'), findsOneWidget);
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('Voice Settings'))).pop();
      await tester.pumpAndSettle();

      // 4. Excerpt Editor Sheet (English passages listed first).
      await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
      await tester.pumpAndSettle();
      expect(find.text('Audition Text'), findsOneWidget);
      expect(find.text('Curated Passages'), findsOneWidget);
      expect(find.text('Harbor Dawn'), findsOneWidget);
      expect(find.text('Autumn Express'), findsOneWidget);
      expect(
        tester.getTopLeft(find.text('Harbor Dawn')).dy,
        lessThan(tester.getTopLeft(find.text('秋风旧信')).dy),
      );
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('Audition Text'))).pop();
      await tester.pumpAndSettle();

      // 5. Voice List Sheet -> Role Menu -> Delete Confirm.
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Select Role'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const ValueKey('manage_night0')));
      await tester.pumpAndSettle();
      expect(find.text('Edit role'), findsOneWidget);
      expect(find.text('Duplicate role'), findsOneWidget);
      expect(find.text('Delete role'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.text('Delete role'));
      await tester.pumpAndSettle();
      expect(find.text('Delete'), findsOneWidget);
      expect(find.text('Cancel'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Cancel'));
      await tester.pumpAndSettle();

      // 6. Role Editor (design guide -> import -> RoleTrim -> clone guide -> edit line -> discard).
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('create_role')));
      await tester.pumpAndSettle();
      expect(find.text('New Role'), findsOneWidget);
      expect(find.text('Save'), findsOneWidget);
      expect(find.textContaining('Format: voice'), findsOneWidget);
      expect(find.text('Young female, bright, playful'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Open RoleTrim with long video.
      final importBtn = find.byKey(const Key('role_import'));
      await tester.ensureVisible(importBtn);
      await tester.tap(importBtn);
      await tester.pumpAndSettle();
      expect(find.text('Trim Voice'), findsOneWidget);
      expect(find.text('Select a clear speech clip'), findsOneWidget);
      expect(find.text('Use this clip'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final consent = find.byKey(const Key('voice_consent'));
      await tester.ensureVisible(consent);
      await tester.tap(consent);
      await tester.pumpAndSettle();
      final useClip = find.byKey(const Key('use_clip'));
      await tester.ensureVisible(useClip);
      await tester.tap(useClip);
      await tester.pumpAndSettle();

      // Clone guide is visible and has no overflow.
      expect(find.textContaining('Voice locked'), findsOneWidget);
      expect(find.text('Fast pace, crisp and tight'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Reference options sheet.
      final attachment = find.byKey(const Key('role_attachment'));
      await tester.ensureVisible(attachment);
      await tester.tap(attachment);
      await tester.pumpAndSettle();
      expect(find.text('Reference Audio'), findsOneWidget);
      expect(find.text('Trim again'), findsOneWidget);
      expect(find.text('Choose another file'), findsOneWidget);
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('Reference Audio'))).pop();
      await tester.pumpAndSettle();

      // Edit sentence sheet.
      final sentenceBtn = find.byKey(const Key('role_sentence'));
      await tester.ensureVisible(sentenceBtn);
      await tester.tap(sentenceBtn);
      await tester.pumpAndSettle();
      expect(find.text('Edit Line'), findsOneWidget);
      expect(find.text('Done'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Done'));
      await tester.pumpAndSettle();

      // Back -> Discard changes dialog.
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(find.text('Discard changes?'), findsOneWidget);
      expect(find.text('Discard'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Discard'));
      await tester.pumpAndSettle();

      // 7. Missing model notice in English (even if native returns Chinese fallback text).
      bridge.engineStatus = const EngineStatus(
        ready: false,
        error: '未找到模型文件（.qtts），请安装配套模型包或导入本地模型',
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(
        find.textContaining('No built-in model (.qtts) found'),
        findsOneWidget,
      );
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('RoleTrim busy state renders English strings cleanly', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
    tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });

    final roles = _SlowEnrollRoles();
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(QwenVoiceApp(bridge: bridge, roleApi: roles));
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('create_role')));
    await tester.pumpAndSettle();
    final importBtn = find.byKey(const Key('role_import'));
    await tester.ensureVisible(importBtn);
    await tester.tap(importBtn);
    await tester.pumpAndSettle();
    final consent = find.byKey(const Key('voice_consent'));
    await tester.ensureVisible(consent);
    await tester.tap(consent);
    await tester.pumpAndSettle();
    final useClip = find.byKey(const Key('use_clip'));
    await tester.ensureVisible(useClip);
    await tester.tap(useClip);
    await tester.pump();

    expect(find.text('Cloning Voice'), findsOneWidget);
    expect(find.text('Preparing voice'), findsOneWidget);
    expect(find.text('Cancel'), findsOneWidget);
    await tester.tap(find.text('Cancel'));
    roles.finish.complete('late');
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });
}
