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
    required this.buttonCap,
    required this.glassTint,
  });

  final String name;
  final Color surfaceTop;
  final Color surfaceBottom;
  final Color accent;
  final Color ink;
  final Color inkSecondary;
  final Color buttonCap;
  final Color glassTint;

  /// Pure uniform unglazed stoneware/clay body color (zero digital gradient).
  Color get surfaceFlat => Color.lerp(surfaceTop, surfaceBottom, 0.36)!;

  static const MorandiPalette dustyRose = MorandiPalette(
    name: '烟粉陶灰',
    surfaceTop: Color(0xFFE4D6CE),
    surfaceBottom: Color(0xFFCDB9AE),
    accent: Color(0xFF9C695A),
    ink: Color(0xFF28201C),
    inkSecondary: Color(0xFF6B5D56),
    buttonCap: Color(0xFFE9DFD9),
    glassTint: Color(0xFFF6EFEA),
  );

  static const MorandiPalette slateMist = MorandiPalette(
    name: '雾霾黛蓝灰',
    surfaceTop: Color(0xFFCCD6DB),
    surfaceBottom: Color(0xFFB3C0C8),
    accent: Color(0xFF4B6270),
    ink: Color(0xFF1E262B),
    inkSecondary: Color(0xFF56646D),
    buttonCap: Color(0xFFDCE3E7),
    glassTint: Color(0xFFEDF2F5),
  );

  static const MorandiPalette sageAsh = MorandiPalette(
    name: '鼠尾草灰绿',
    surfaceTop: Color(0xFFD1D9CF),
    surfaceBottom: Color(0xFFB8C4B5),
    accent: Color(0xFF4D6450),
    ink: Color(0xFF1F2720),
    inkSecondary: Color(0xFF566357),
    buttonCap: Color(0xFFDFE5DD),
    glassTint: Color(0xFFEEF3ED),
  );

  static const MorandiPalette oatKhaki = MorandiPalette(
    name: '燕麦卡其灰',
    surfaceTop: Color(0xFFE0D9CD),
    surfaceBottom: Color(0xFFCAC0B0),
    accent: Color(0xFF74614E),
    ink: Color(0xFF28221D),
    inkSecondary: Color(0xFF665D53),
    buttonCap: Color(0xFFEAE5DC),
    glassTint: Color(0xFFF5F1EA),
  );

  static const MorandiPalette lilacSmoke = MorandiPalette(
    name: '丁香烟紫灰',
    surfaceTop: Color(0xFFD5CFD8),
    surfaceBottom: Color(0xFFC0B8C7),
    accent: Color(0xFF5E536B),
    ink: Color(0xFF242029),
    inkSecondary: Color(0xFF5E5766),
    buttonCap: Color(0xFFE2DDE5),
    glassTint: Color(0xFFF2EFF4),
  );

  static const List<MorandiPalette> orderedFallbacks = [
    dustyRose,
    slateMist,
    sageAsh,
    oatKhaki,
    lilacSmoke,
  ];

  static MorandiPalette forVoiceId(String voiceId) {
    if (voiceId == 'voxcpm_default' || voiceId.startsWith('voxcpm')) {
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
        return oatKhaki;
      case 'en_narrator_studio':
        return lilacSmoke;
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
      buttonCap: Color.lerp(a.buttonCap, b.buttonCap, t)!,
      glassTint: Color.lerp(a.glassTint, b.glassTint, t)!,
    );
  }
}

class MorandiPaletteTween extends Tween<MorandiPalette> {
  MorandiPaletteTween({super.begin, super.end});

  @override
  MorandiPalette lerp(double t) => MorandiPalette.lerp(begin!, end!, t);
}
