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
    '320dp preview and explicit copy share one immutable bilingual snapshot',
    (tester) async {
      tester.view.physicalSize = const Size(320, 640);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      final bridge = FakeVoicePlatformBridge()
        ..report =
            '## Bellbird diagnostics v1\n```text\n${'peak_abs=16384\n' * 60}```';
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
        return '## Bellbird diagnostics v1';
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
