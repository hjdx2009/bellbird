import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../theme/morandi_palettes.dart';

/// Braun ET66-inspired Powdery Ultra-Matte Morandi Ceramic/PBT Play/Pause Keycap.
///
/// Zero metallic reflection, zero chrome sheen, zero muddy outer ring:
/// - Velvety flat matte `palette.accent` keycap linking the default pill & vernier needle
/// - Crisp warm alabaster-white Play/Pause glyph inside
/// - Whisper-clean contact shadow and tactile depression on press
class BraunPlayButton extends StatefulWidget {
  const BraunPlayButton({
    super.key,
    required this.palette,
    required this.isPlaying,
    required this.onTap,
    this.size = 60,
  });

  final MorandiPalette palette;
  final bool isPlaying;
  final VoidCallback onTap;
  final double size;

  @override
  State<BraunPlayButton> createState() => _BraunPlayButtonState();
}

class _BraunPlayButtonState extends State<BraunPlayButton> {
  bool _pressed = false;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: widget.isPlaying ? '暂停试听' : '开始试听',
      child: GestureDetector(
        onTapDown: (_) => setState(() => _pressed = true),
        onTapUp: (_) {
          setState(() => _pressed = false);
          HapticFeedback.lightImpact();
          widget.onTap();
        },
        onTapCancel: () => setState(() => _pressed = false),
        child: AnimatedScale(
          scale: _pressed ? 0.94 : 1.0,
          duration: const Duration(milliseconds: 110),
          curve: Curves.easeOutCubic,
          child: SizedBox(
            width: widget.size,
            height: widget.size,
            child: CustomPaint(
              painter: _MatteCeramicButtonPainter(
                palette: widget.palette,
                isPlaying: widget.isPlaying,
                pressed: _pressed,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _MatteCeramicButtonPainter extends CustomPainter {
  _MatteCeramicButtonPainter({
    required this.palette,
    required this.isPlaying,
    required this.pressed,
  });

  final MorandiPalette palette;
  final bool isPlaying;
  final bool pressed;

  @override
  void paint(Canvas canvas, Size size) {
    final center = Offset(size.width / 2, size.height / 2);
    final radius = size.width / 2;

    // 1. Soft, clean matte contact shadow (zero muddy halo)
    if (!pressed) {
      canvas.drawCircle(
        center + const Offset(0, 3.5),
        radius - 1.5,
        Paint()
          ..color = palette.accent.withValues(alpha: 0.26)
          ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 8),
      );
    }

    // 2. Pure powdery ultra-matte Morandi ceramic/PBT keycap (ZERO metallic sheen)
    final Color keycapColor = pressed
        ? Color.lerp(palette.accent, palette.ink, 0.14)!
        : palette.accent;
    canvas.drawCircle(
      center,
      radius,
      Paint()
        ..color = keycapColor
        ..isAntiAlias = true,
    );

    // 3. Subtle powdery top micro-edge (non-reflective matte chamfer)
    canvas.drawCircle(
      center,
      radius - 0.5,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 0.8
        ..color = Colors.white.withValues(alpha: 0.16),
    );

    // 4. Crisp warm alabaster-white Play/Pause glyph
    final glyphPaint = Paint()
      ..color = const Color(0xFFFAF6F1)
      ..style = PaintingStyle.fill
      ..isAntiAlias = true;

    if (isPlaying) {
      const double barW = 4.2;
      const double barH = 16.0;
      const double gap = 5.4;
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromCenter(
            center: Offset(center.dx - (barW / 2 + gap / 2), center.dy),
            width: barW,
            height: barH,
          ),
          const Radius.circular(1.6),
        ),
        glyphPaint,
      );
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromCenter(
            center: Offset(center.dx + (barW / 2 + gap / 2), center.dy),
            width: barW,
            height: barH,
          ),
          const Radius.circular(1.6),
        ),
        glyphPaint,
      );
    } else {
      // Optically centered right-pointing play triangle
      final path = Path()
        ..moveTo(center.dx - 5.0, center.dy - 8.8)
        ..lineTo(center.dx + 9.4, center.dy)
        ..lineTo(center.dx - 5.0, center.dy + 8.8)
        ..close();
      canvas.drawPath(path, glyphPaint);
    }
  }

  @override
  bool shouldRepaint(covariant _MatteCeramicButtonPainter oldDelegate) {
    return oldDelegate.palette != palette ||
        oldDelegate.isPlaying != isPlaying ||
        oldDelegate.pressed != pressed;
  }
}
