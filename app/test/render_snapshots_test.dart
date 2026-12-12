import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:qwen_voice/screens/braun_voice_home.dart';

import 'widget_test.dart';

Future<void> _loadRealFonts() async {
  final regularFile = File('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');
  final boldFile = File('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc');
  if (regularFile.existsSync()) {
    final loader = FontLoader('NotoSansCJK');
    loader.addFont(Future.value(ByteData.sublistView(regularFile.readAsBytesSync())));
    if (boldFile.existsSync()) {
      loader.addFont(Future.value(ByteData.sublistView(boldFile.readAsBytesSync())));
    }
    await loader.load();
  }

  final iconFile = File(
    '/mnt/data2/kenji/qwen-tts-toolchains/flutter/bin/cache/artifacts/material_fonts/MaterialIcons-Regular.otf',
  );
  if (iconFile.existsSync()) {
    final iconLoader = FontLoader('MaterialIcons');
    iconLoader.addFont(Future.value(ByteData.sublistView(iconFile.readAsBytesSync())));
    await iconLoader.load();
  }
}

Future<void> _saveRepaintBoundary(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String outPath,
) async {
  final boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final image = await tester.runAsync(() => boundary.toImage(pixelRatio: 2.0));
  final byteData = await tester.runAsync(
    () => image!.toByteData(format: ui.ImageByteFormat.png),
  );
  final file = File(outPath);
  file.parent.createSync(recursive: true);
  file.writeAsBytesSync(byteData!.buffer.asUint8List());
  image?.dispose();
}

void main() {
  testWidgets('Render real Flutter UI snapshots for visual audit', (tester) async {
    await _loadRealFonts();

    tester.view.physicalSize = const Size(784, 1744); // 392x872 dp @ 2.0x
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);

    final boundaryKey = GlobalKey();
    final theme = ThemeData(
      useMaterial3: true,
      fontFamily: 'NotoSansCJK',
    );

    // 1. Dusty Rose (温润女播音 · 已就绪播放态)
    final fakeReady = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundaryKey,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: theme,
          home: BraunVoiceHome(bridge: fakeReady),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundaryKey,
      '../design/flutter_renders/01_dusty_rose_ready.png',
    );

    // 2. Switch to Slate Mist (沉稳男旁白 · 莫兰迪切色态)
    await tester.tap(find.byKey(const Key('next_voice_btn')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundaryKey,
      '../design/flutter_renders/02_slate_mist_calm.png',
    );

    // 3. Unenabled System TTS Prompt Bar state (温润女播音 · 未启用引导态)
    final fakeUnenabled = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundaryKey,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: theme,
          home: BraunVoiceHome(
            key: const ValueKey('unenabled_home'),
            bridge: fakeUnenabled,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundaryKey,
      '../design/flutter_renders/03_unenabled_tts_prompt.png',
    );

    // 4. Voice Selector Sheet (opened by tapping Voice Title directly — zero AI annotations!)
    await tester.tap(find.byKey(const Key('voice_title_picker_trigger')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundaryKey,
      '../design/flutter_renders/04_voice_picker_sheet.png',
    );
    await tester.tapAt(const Offset(20, 40));
    await tester.pumpAndSettle();

    // 5. Excerpt & Custom Text Editor Sheet
    await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundaryKey,
      '../design/flutter_renders/04_excerpt_editor_sheet.png',
    );
  });
}
