import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../theme/morandi_palettes.dart';

/// Right-edge Vertical Matte Clay Vernier Timeline Scale (v1.4).
///
/// Honest unglazed stoneware craft (zero fake glass gradients, zero outlines):
/// - 36dp recessed same-tone matte clay slot carved directly into the chassis
/// - 24 crisp horizontal ruler ticks + tabular timestamps (00:00 .. total)
/// - Tactile solid Morandi accent clay slider thumb with a crisp warm-white index dash
///   echoing the active default pill & bottom 3-key transport capsule
/// - Co-axially synchronized 1:1 with vertical lyrics; supports thumb scrubbing & tapping
class VerticalGlassVernier extends StatefulWidget {
  const VerticalGlassVernier({
    super.key,
    required this.palette,
    required this.progress,
    required this.totalSeconds,
    required this.lineCount,
    required this.onScrubCancel,
    required this.onScrubUpdate,
    required this.onScrubEnd,
  });

  static const double trackInset = 36;
  static const double minHeight = 2 * trackInset + 40;
  final MorandiPalette palette;
  final double progress;
  final int totalSeconds;
  final int lineCount;
  final VoidCallback onScrubCancel;
  final ValueChanged<double> onScrubUpdate;
  final ValueChanged<double> onScrubEnd;

  @override
  State<VerticalGlassVernier> createState() => _VerticalGlassVernierState();
}

class _VerticalGlassVernierState extends State<VerticalGlassVernier> {
  static const _inset = VerticalGlassVernier.trackInset;
  int _lastHapticLine = -1;
  bool _dragging = false;
  double _lastProgress = 0;

  double _offsetToProgress(double dy, double totalHeight) {
    final trackHeight = (totalHeight - _inset - _inset).clamp(
      40.0,
      double.infinity,
    );
    return ((dy - _inset) / trackHeight).clamp(0.0, 1.0);
  }

  void _emitScrub(double dy, double height) {
    final p = _offsetToProgress(dy, height);
    final lineIdx = ((p * (widget.lineCount - 1)).round()).clamp(
      0,
      (widget.lineCount - 1).clamp(0, 999),
    );
    if (lineIdx != _lastHapticLine) {
      _lastHapticLine = lineIdx;
      HapticFeedback.selectionClick();
    }
    _lastProgress = p;
    widget.onScrubUpdate(p);
  }

  String _formatDuration(int totalSeconds) {
    final s = totalSeconds.clamp(1, 3599);
    final mins = (s ~/ 60).toString().padLeft(2, '0');
    final secs = (s % 60).toString().padLeft(2, '0');
    return '$mins:$secs';
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final h = constraints.maxHeight;
        if (h < VerticalGlassVernier.minHeight) {
          return const SizedBox(width: 48);
        }
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapUp: (details) {
            final p = _offsetToProgress(details.localPosition.dy, h);
            HapticFeedback.selectionClick();
            widget.onScrubEnd(p);
          },
          onVerticalDragStart: (details) {
            _lastHapticLine = -1;
            setState(() => _dragging = true);
            _emitScrub(details.localPosition.dy, h);
          },
          onVerticalDragUpdate: (details) {
            _emitScrub(details.localPosition.dy, h);
          },
          onVerticalDragEnd: (_) {
            setState(() => _dragging = false);
            widget.onScrubEnd(_lastProgress);
          },
          onVerticalDragCancel: () {
            if (!_dragging) return;
            widget.onScrubCancel();
            setState(() => _dragging = false);
          },
          child: SizedBox(
            width: 48,
            height: h,
            child: CustomPaint(
              painter: _MatteClayVernierPainter(
                palette: widget.palette,
                progress: widget.progress.clamp(0.0, 1.0),
                dragging: _dragging,
                topLabel: '00:00',
                bottomLabel: _formatDuration(widget.totalSeconds),
                topInset: _inset,
                bottomInset: _inset,
                fontFamily: Theme.of(context).textTheme.bodyMedium?.fontFamily,
              ),
            ),
          ),
        );
      },
    );
  }
}

class _MatteClayVernierPainter extends CustomPainter {
  _MatteClayVernierPainter({
    required this.palette,
    required this.progress,
    required this.dragging,
    required this.topLabel,
    required this.bottomLabel,
    required this.topInset,
    required this.bottomInset,
    this.fontFamily,
  });

  final MorandiPalette palette;
  final double progress;
  final bool dragging;
  final String topLabel;
  final String bottomLabel;
  final double topInset;
  final double bottomInset;
  final String? fontFamily;

  @override
  void paint(Canvas canvas, Size size) {
    // 1. Slotless pure same-tone matte surface: ZERO glass capsule, ZERO recessed box.
    //    Clean 24-tick Braun silkscreen ruler printed directly onto the matte stoneware body.
    final double trackTop = topInset;
    final double trackBottom = size.height - bottomInset;
    final double trackHeight = trackBottom - trackTop;
    final double centerX = size.width / 2.0;

    const int tickCount = 24;
    final majorTickPaint = Paint()
      ..color = palette.ink.withValues(alpha: 0.28)
      ..strokeWidth = 1.05
      ..strokeCap = StrokeCap.round;
    final minorTickPaint = Paint()
      ..color = palette.ink.withValues(alpha: 0.14)
      ..strokeWidth = 0.8
      ..strokeCap = StrokeCap.round;

    for (int i = 0; i <= tickCount; i++) {
      final y = trackTop + (trackHeight * i / tickCount);
      final isMajor = i % 4 == 0;
      final halfLen = isMajor ? 8.0 : 3.0;
      canvas.drawLine(
        Offset(centerX - halfLen, y),
        Offset(centerX + halfLen, y),
        isMajor ? majorTickPaint : minorTickPaint,
      );
    }

    // 2. Clean tabular timestamps
    _drawCenteredText(
      canvas,
      topLabel,
      Offset(centerX, 16.0),
      palette.ink.withValues(alpha: 0.48),
    );
    _drawCenteredText(
      canvas,
      bottomLabel,
      Offset(centerX, size.height - 16.0),
      palette.ink.withValues(alpha: 0.48),
    );

    // 3. Tactile solid matte clay slider thumb gliding cleanly along the bare ticks
    final double needleY = trackTop + trackHeight * progress;
    final double thumbWidth = dragging ? 38.0 : 32.0;
    final double thumbHeight = dragging ? 13 : 10;
    final Rect thumbRect = Rect.fromCenter(
      center: Offset(centerX, needleY),
      width: thumbWidth,
      height: thumbHeight,
    );
    final RRect thumbRRect = RRect.fromRectAndRadius(
      thumbRect,
      const Radius.circular(6.75),
    );

    // Subtle grounded contact shadow (zero muddy bloom)
    canvas.drawRRect(
      thumbRRect.shift(const Offset(0, 2.0)),
      Paint()
        ..color = palette.ink.withValues(alpha: 0.14)
        ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 2.5),
    );

    final Color thumbColor = dragging
        ? Color.lerp(palette.accent, palette.ink, 0.10)!
        : palette.accent;
    canvas.drawRRect(thumbRRect, Paint()..color = thumbColor);

    // Crisp warm-white index dash stamped cleanly in the center of the clay thumb
    final Rect dashRect = Rect.fromCenter(
      center: Offset(centerX, needleY),
      width: 12.0,
      height: 1.5,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(dashRect, const Radius.circular(1.0)),
      Paint()..color = const Color(0xFFFBF7F2),
    );
  }

  void _drawCenteredText(
    Canvas canvas,
    String text,
    Offset center,
    Color color,
  ) {
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          color: color,
          fontFamily: fontFamily,
          fontSize: 10,
          fontWeight: FontWeight.w600,
          letterSpacing: 0.2,
          fontFeatures: const [FontFeature.tabularFigures()],
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(
      canvas,
      Offset(center.dx - tp.width / 2, center.dy - tp.height / 2),
    );
  }

  @override
  bool shouldRepaint(covariant _MatteClayVernierPainter oldDelegate) {
    return oldDelegate.palette != palette ||
        oldDelegate.progress != progress ||
        oldDelegate.dragging != dragging ||
        oldDelegate.bottomLabel != bottomLabel;
  }
}
