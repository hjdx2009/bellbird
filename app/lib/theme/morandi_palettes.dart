import 'package:material_ui/material_ui.dart';

/// Curated Giorgio Morandi matte architectural palettes for each built-in voice.
/// Smoothly interpolated via [MorandiPalette.lerp] when switching voices (450ms).
@immutable
class MorandiPalette {
  const MorandiPalette({
    required this.name,
    required this.surfaceTop,
    required this.surfaceBottom,
    required this.accent,
    required this.ink,
    required this.inkSecondary,
  });

  final String name;
  final Color surfaceTop;
  final Color surfaceBottom;
  final Color accent;
  final Color ink;
  final Color inkSecondary;

  Color get surfaceFlat => Color.lerp(surfaceTop, surfaceBottom, 0.36)!;

  LinearGradient get editorGradient => LinearGradient(
    begin: const Alignment(-.2, -1),
    end: const Alignment(.2, 1),
    colors: [Color.lerp(surfaceTop, surfaceBottom, .56)!, surfaceBottom],
  );

  static const MorandiPalette dustyRose = MorandiPalette(
    name: '暮玫瑰',
    surfaceTop: Color(0xFF895F67),
    surfaceBottom: Color(0xFF30212B),
    accent: Color(0xFFF3B6A5),
    ink: Color(0xFFFFF3EF),
    inkSecondary: Color(0xFFE4C9C6),
  );

  static const MorandiPalette slateMist = MorandiPalette(
    name: '雾海蓝',
    surfaceTop: Color(0xFF426E89),
    surfaceBottom: Color(0xFF112A40),
    accent: Color(0xFFA2D8F3),
    ink: Color(0xFFEDF8FF),
    inkSecondary: Color(0xFFC3DCEB),
  );

  static const MorandiPalette sageAsh = MorandiPalette(
    name: '松石绿',
    surfaceTop: Color(0xFF50786E),
    surfaceBottom: Color(0xFF162F2D),
    accent: Color(0xFFB4E4C9),
    ink: Color(0xFFF2FFF7),
    inkSecondary: Color(0xFFC2DBCE),
  );

  static const MorandiPalette oatKhaki = MorandiPalette(
    name: '暖檀褐',
    surfaceTop: Color(0xFF846E5A),
    surfaceBottom: Color(0xFF302623),
    accent: Color(0xFFF0D1A0),
    ink: Color(0xFFFFF7EA),
    inkSecondary: Color(0xFFE4D2BB),
  );

  static const MorandiPalette lilacSmoke = MorandiPalette(
    name: '暮烟紫',
    surfaceTop: Color(0xFF71668B),
    surfaceBottom: Color(0xFF2C243E),
    accent: Color(0xFFD1BAEF),
    ink: Color(0xFFF9F4FF),
    inkSecondary: Color(0xFFDCD2EC),
  );

  static const List<MorandiPalette> orderedFallbacks = [
    dustyRose,
    slateMist,
    sageAsh,
    oatKhaki,
    lilacSmoke,
  ];

  static MorandiPalette forVoiceId(String voiceId) {
    if (voiceId.startsWith('voxcpm')) {
      return slateMist;
    }
    switch (voiceId) {
      case 'zh_story_warm':
        return dustyRose;
      case 'zh_narrator_calm':
        return slateMist;
      case 'zh_youth_clear':
        return sageAsh;
      case 'zh_night_soft':
        return lilacSmoke;
      case 'en_narrator_studio':
        return oatKhaki;
      default:
        final hash = voiceId.codeUnits.fold<int>(0, (acc, c) => acc * 31 + c);
        return orderedFallbacks[hash.abs() % orderedFallbacks.length];
    }
  }

  static MorandiPalette lerp(MorandiPalette a, MorandiPalette b, double t) {
    return MorandiPalette(
      name: t < 0.5 ? a.name : b.name,
      surfaceTop: Color.lerp(a.surfaceTop, b.surfaceTop, t)!,
      surfaceBottom: Color.lerp(a.surfaceBottom, b.surfaceBottom, t)!,
      accent: Color.lerp(a.accent, b.accent, t)!,
      ink: Color.lerp(a.ink, b.ink, t)!,
      inkSecondary: Color.lerp(a.inkSecondary, b.inkSecondary, t)!,
    );
  }
}

class MorandiPaletteTween extends Tween<MorandiPalette> {
  MorandiPaletteTween({super.begin, super.end});

  @override
  MorandiPalette lerp(double t) => MorandiPalette.lerp(begin!, end!, t);
}
