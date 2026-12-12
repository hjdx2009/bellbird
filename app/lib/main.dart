import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import 'screens/braun_voice_home.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  SystemChrome.setEnabledSystemUIMode(SystemUiMode.edgeToEdge);
  SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  runApp(const QwenVoiceApp());
}

class QwenVoiceApp extends StatelessWidget {
  const QwenVoiceApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Bellbird',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.light,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF9C695A),
          brightness: Brightness.light,
        ),
        fontFamilyFallback: const [
          'MiSans',
          'Noto Sans CJK SC',
          'PingFang SC',
          'Roboto',
        ],
      ),
      home: const BraunVoiceHome(),
    );
  }
}
