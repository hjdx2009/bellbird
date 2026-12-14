import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:qwen_voice/l10n/app_strings.dart';
import 'package:qwen_voice/screens/diagnostics_page.dart';
import 'package:qwen_voice/services/tts_platform_channel.dart';
import 'package:qwen_voice/theme/morandi_palettes.dart';

import 'fake_voice_platform_bridge.dart';

void main() {
  testWidgets(
    'leaving during synthesis discards a late clip without exporting',
    (tester) async {
      const channel = MethodChannel('io.bellbird.tts/tts');
      final messenger = tester.binding.defaultBinaryMessenger;
      final pending = Completer<String>();
      final discarded = <Object?>[];
      messenger.setMockMethodCallHandler(channel, (call) async {
        switch (call.method) {
          case 'getDiagnosticReport':
            return 'stats';
          case 'runSelfCheck':
            return pending.future;
          case 'discardSelfCheck':
            discarded.add(call.arguments);
            return null;
          default:
            fail('Unexpected method: ${call.method}');
        }
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: DiagnosticsPage(
              bridge: AndroidVoicePlatformBridge(),
              palette: MorandiPalette.slateMist,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.text('运行 5 秒标准自检'));
      await tester.pumpWidget(const SizedBox());
      pending.complete('19');
      await tester.pumpAndSettle();
      expect(discarded, ['19']);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('only a fresh public check can launch the WAV picker', (
    tester,
  ) async {
    const channel = MethodChannel('io.bellbird.tts/tts');
    const sensitive = 'private preview /data/voice.wav';
    final messenger = tester.binding.defaultBinaryMessenger;
    final first = Completer<String>();
    final calls = <String>[];
    var runs = 0;
    messenger.setMockMethodCallHandler(channel, (call) async {
      calls.add(call.method);
      switch (call.method) {
        case 'getDiagnosticReport':
          expect(call.arguments, isNull);
          if (runs == 1) return 'protocol=1 outcome=DONE verdict=HEALTHY';
          return 'stats $runs';
        case 'runSelfCheck':
          expect(call.arguments, isNull);
          if (++runs == 1) return first.future;
          throw PlatformException(code: 'error', message: sensitive);
        case 'exportSelfCheck':
          expect(call.arguments, '17');
          return null; // cancelled
        default:
          fail('Unexpected method: ${call.method}');
      }
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    await tester.pumpWidget(
      MaterialApp(
        home: AppLanguageScope(
          controller: AppLanguageController(AppLanguage.en),
          child: DiagnosticsPage(
            bridge: AndroidVoicePlatformBridge(),
            palette: MorandiPalette.slateMist,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    final run = find.text('Run 5s Self-Check');
    final save = find.text('Save test WAV');
    expect(calls, ['getDiagnosticReport']);
    expect(save, findsNothing);
    await tester.tap(run);
    await tester.tap(run);
    await tester.pump();
    expect(runs, 1);
    expect(find.text('Running…'), findsOneWidget);
    expect(save, findsNothing);
    first.complete('17');
    await tester.pumpAndSettle();
    expect(find.text('Self-check passed'), findsOneWidget);
    expect(save, findsOneWidget);
    expect(calls, [
      'getDiagnosticReport',
      'runSelfCheck',
      'getDiagnosticReport',
    ]);
    await tester.tap(save);
    await tester.pumpAndSettle();
    expect(calls.last, 'exportSelfCheck');
    expect(find.text('Test WAV saved'), findsNothing);
    await tester.tap(run);
    await tester.pumpAndSettle();
    expect(find.text('stats 2'), findsOneWidget);
    expect(save, findsNothing);
    expect(find.textContaining(sensitive), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    '320dp preview and explicit copy share one immutable bilingual snapshot',
    (tester) async {
      tester.view.physicalSize = const Size(320, 640);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      final bridge = FakeVoicePlatformBridge()
        ..report =
            '## Bellbird diagnostics v2\n```text\n${'peak_abs=16384\n' * 60}```';
      final original = bridge.report!;
      final language = AppLanguageController(AppLanguage.en);
      final clipboard = <String>[];
      final messenger = tester.binding.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
        if (call.method == 'Clipboard.setData') {
          clipboard.add(call.arguments['text'] as String);
        }
        return null;
      });
      addTearDown(
        () => messenger.setMockMethodCallHandler(SystemChannels.platform, null),
      );
      await tester.pumpWidget(
        MaterialApp(
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context)
                .copyWith(textScaler: const TextScaler.linear(1.35)),
            child: AppLanguageScope(controller: language, child: child!),
          ),
          home: DiagnosticsPage(
            bridge: bridge,
            palette: MorandiPalette.slateMist,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text(original), findsOneWidget);
      expect(find.text('Copy report'), findsOneWidget);
      expect(tester.takeException(), isNull);
      expect(clipboard, isEmpty);
      expect(bridge.openedExternalUrls, isEmpty);

      bridge.report = 'changed after preview';
      language.setPreference(AppLanguage.zh);
      await tester.pumpAndSettle();
      expect(find.text('诊断报告'), findsOneWidget);
      expect(find.text(original), findsOneWidget);
      await tester.drag(
        find.byType(SingleChildScrollView),
        const Offset(0, -2400),
      );
      await tester.pumpAndSettle();
      expect(
        tester.getBottomLeft(find.text(original)).dy,
        lessThanOrEqualTo(tester.getTopLeft(find.text('复制报告')).dy),
      );
      await tester.tap(find.text('打开 GitHub 议题页'));
      await tester.pumpAndSettle();
      expect(clipboard, isEmpty);
      expect(bridge.openedExternalUrls, [
        'https://github.com/keanji-x/bellbird/issues/new',
      ]);
      await tester.tap(find.text('复制报告'));
      await tester.pumpAndSettle();
      expect(clipboard, [original]);
      expect(bridge.diagnosticCalls, 1);
      expect(bridge.openedExternalUrls, hasLength(1));
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'platform failures never render exception details and retry is explicit',
    (tester) async {
      const channel = MethodChannel('io.bellbird.tts/tts');
      const sensitive = '我的书名 /data/private/custom_voice.wav';
      final messenger = tester.binding.defaultBinaryMessenger;
      var calls = 0;
      messenger.setMockMethodCallHandler(channel, (call) async {
        expect(call.method, 'getDiagnosticReport');
        expect(call.arguments, isNull);
        calls++;
        if (calls == 1) {
          throw PlatformException(code: 'error', message: sensitive);
        }
        return '## Bellbird diagnostics v2';
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.en),
            child: DiagnosticsPage(
              bridge: AndroidVoicePlatformBridge(),
              palette: MorandiPalette.dustyRose,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.textContaining(sensitive), findsNothing);
      expect(find.text('Copy report'), findsNothing);
      expect(find.text('Open GitHub Issues'), findsNothing);
      expect(calls, 1);
      await tester.tap(find.text('Retry'));
      await tester.pumpAndSettle();
      expect(find.text('Copy report'), findsOneWidget);
      expect(calls, 2);
    },
  );
}
