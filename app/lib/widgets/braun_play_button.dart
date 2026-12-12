import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../theme/morandi_palettes.dart';

/// Braun-inspired Horizontal Monochrome Matte Clay 3-Key Transport Capsule (v1.4).
///
/// Architectural & ergonomic craft:
/// - Left semicircle cap (`|◀`) + 4dp gap + Center rounded rectangle (`▶`/`⏸`) + 4dp gap + Right semicircle cap (`▶|`)
/// - Pure powdery unglazed matte `palette.accent` solid blocks (zero metallic sheen, zero thin outlines)
/// - Crisp solid warm-white `#FBF7F2` block glyphs
/// - Centered at the bottom deck (>110dp from screen edges) for 100% immunity to Android edge-back gestures
class BraunTransportPill extends StatelessWidget {
  const BraunTransportPill({
    super.key,
    required this.palette,
    required this.isPlaying,
    required this.onPrev,
    required this.onTogglePlay,
    required this.onNext,
    this.prevKey,
    this.playKey,
    this.nextKey,
    this.height = 46.0,
    this.capWidth = 42.0,
    this.centerWidth = 68.0,
  });

  final MorandiPalette palette;
  final bool isPlaying;
  final VoidCallback onPrev;
  final VoidCallback onTogglePlay;
  final VoidCallback onNext;
  final Key? prevKey;
  final Key? playKey;
  final Key? nextKey;
  final double height;
  final double capWidth;
  final double centerWidth;

  @override
  Widget build(BuildContext context) {
    final outerR = Radius.circular(height / 2);
    const innerR = Radius.circular(7);

    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        _MatteClayKeySegment(
          key: prevKey,
          tooltip: '上一个音色',
          palette: palette,
          width: capWidth,
          height: height,
          borderRadius: BorderRadius.horizontal(left: outerR, right: innerR),
          glyph: _SolidTransportGlyph.prevSkip,
          onTap: onPrev,
        ),
        const SizedBox(width: 4),
        _MatteClayKeySegment(
          key: playKey,
          tooltip: isPlaying ? '暂停试听' : '开始试听',
          palette: palette,
          width: centerWidth,
          height: height,
          borderRadius: const BorderRadius.all(Radius.circular(8)),
          glyph: isPlaying
              ? _SolidTransportGlyph.pause
              : _SolidTransportGlyph.play,
          glyphScale: 1.06,
          heavyHaptic: true,
          onTap: onTogglePlay,
        ),
        const SizedBox(width: 4),
        _MatteClayKeySegment(
          key: nextKey,
          tooltip: '下一个音色',
          palette: palette,
          width: capWidth,
          height: height,
          borderRadius: BorderRadius.horizontal(left: innerR, right: outerR),
          glyph: _SolidTransportGlyph.nextSkip,
          onTap: onNext,
        ),
      ],
    );
  }
}

enum _SolidTransportGlyph { prevSkip, nextSkip, play, pause }

class _MatteClayKeySegment extends StatefulWidget {
  const _MatteClayKeySegment({
    super.key,
    required this.tooltip,
    required this.palette,
    required this.width,
    required this.height,
    required this.borderRadius,
    required this.glyph,
    required this.onTap,
    this.glyphScale = 1.0,
    this.heavyHaptic = false,
  });

  final String tooltip;
  final MorandiPalette palette;
  final double width;
  final double height;
  final BorderRadius borderRadius;
  final _SolidTransportGlyph glyph;
  final VoidCallback onTap;
  final double glyphScale;
  final bool heavyHaptic;

  @override
  State<_MatteClayKeySegment> createState() => _MatteClayKeySegmentState();
}

class _MatteClayKeySegmentState extends State<_MatteClayKeySegment> {
  bool _pressed = false;

  @override
  Widget build(BuildContext context) {
    final Color fillColor = _pressed
        ? Color.lerp(widget.palette.accent, widget.palette.ink, 0.14)!
        : widget.palette.accent;

    return Semantics(
      button: true,
      label: widget.tooltip,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTapDown: (_) => setState(() => _pressed = true),
        onTapUp: (_) {
          setState(() => _pressed = false);
          if (widget.heavyHaptic) {
            HapticFeedback.lightImpact();
          } else {
            HapticFeedback.selectionClick();
          }
          widget.onTap();
        },
        onTapCancel: () => setState(() => _pressed = false),
        child: AnimatedScale(
          scale: _pressed ? 0.94 : 1.0,
          duration: const Duration(milliseconds: 100),
          curve: Curves.easeOutCubic,
          child: Container(
            width: widget.width,
            height: widget.height,
            decoration: BoxDecoration(
              color: fillColor,
              borderRadius: widget.borderRadius,
              boxShadow: _pressed
                  ? null
                  : [
                      BoxShadow(
                        color: widget.palette.ink.withValues(alpha: 0.13),
                        offset: const Offset(0, 3),
                        blurRadius: 6,
                        spreadRadius: -1,
                      ),
                    ],
            ),
            child: CustomPaint(
              painter: _SolidTransportGlyphPainter(
                glyph: widget.glyph,
                color: const Color(0xFFFBF7F2),
                scale: widget.glyphScale,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _SolidTransportGlyphPainter extends CustomPainter {
  const _SolidTransportGlyphPainter({
    required this.glyph,
    required this.color,
    this.scale = 1.0,
  });

  final _SolidTransportGlyph glyph;
  final Color color;
  final double scale;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = color
      ..style = PaintingStyle.fill
      ..isAntiAlias = true;
    final cx = size.width / 2;
    final cy = size.height / 2;

    switch (glyph) {
      case _SolidTransportGlyph.play:
        final h = 16.5 * scale;
        final w = 13.8 * scale;
        final left = cx - w * 0.42;
        final path = Path()
          ..moveTo(left, cy - h / 2)
          ..lineTo(left + w, cy)
          ..lineTo(left, cy + h / 2)
          ..close();
        canvas.drawPath(path, paint);
        break;
      case _SolidTransportGlyph.pause:
        final barW = 4.4 * scale;
        final barH = 15.6 * scale;
        final gap = 4.4 * scale;
        final r = Radius.circular(1.4 * scale);
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            Rect.fromLTWH(cx - gap / 2 - barW, cy - barH / 2, barW, barH),
            r,
          ),
          paint,
        );
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            Rect.fromLTWH(cx + gap / 2, cy - barH / 2, barW, barH),
            r,
          ),
          paint,
        );
        break;
      case _SolidTransportGlyph.prevSkip:
        final barW = 2.6 * scale;
        final h = 11.4 * scale;
        final triW = 8.4 * scale;
        final gap = 1.6 * scale;
        final totalW = barW + gap + triW;
        // Optically nudge slightly into the semicircle centroid
        final startX = cx - totalW / 2 + 1.4;
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            Rect.fromLTWH(startX, cy - h / 2, barW, h),
            Radius.circular(1.0 * scale),
          ),
          paint,
        );
        final triLeft = startX + barW + gap;
        final path = Path()
          ..moveTo(triLeft + triW, cy - h / 2)
          ..lineTo(triLeft, cy)
          ..lineTo(triLeft + triW, cy + h / 2)
          ..close();
        canvas.drawPath(path, paint);
        break;
      case _SolidTransportGlyph.nextSkip:
        final barW = 2.6 * scale;
        final h = 11.4 * scale;
        final triW = 8.4 * scale;
        final gap = 1.6 * scale;
        final totalW = barW + gap + triW;
        // Optically nudge slightly into the semicircle centroid
        final startX = cx - totalW / 2 - 1.4;
        final path = Path()
          ..moveTo(startX, cy - h / 2)
          ..lineTo(startX + triW, cy)
          ..lineTo(startX, cy + h / 2)
          ..close();
        canvas.drawPath(path, paint);
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            Rect.fromLTWH(startX + triW + gap, cy - h / 2, barW, h),
            Radius.circular(1.0 * scale),
          ),
          paint,
        );
        break;
    }
  }

  @override
  bool shouldRepaint(covariant _SolidTransportGlyphPainter oldDelegate) =>
      oldDelegate.glyph != glyph ||
      oldDelegate.color != color ||
      oldDelegate.scale != scale;
}
