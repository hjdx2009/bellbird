import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../theme/morandi_palettes.dart';

/// Crystal-clean right-edge Vertical Translucent Glass Vernier Timeline Scale.
///
/// Architectural purity:
/// - Slim 34dp translucent glass pill with crisp hairline bezel (zero muddy blur halos)
/// - 24 clean precision horizontal ruler ticks (zero noisy cross-spine or shadow double-lines)
/// - Razor-sharp 2.8dp Morandi accent hairline needle with subtle precision drop shadow
/// - Co-axially synchronized 1:1 with vertical lyrics; supports thumb scrubbing & tapping
class VerticalGlassVernier extends StatefulWidget {
  const VerticalGlassVernier({
    super.key,
    required this.palette,
    required this.progress,
    required this.totalSeconds,
    required this.lineCount,
    required this.onScrubStart,
    required this.onScrubUpdate,
    required this.onScrubEnd,
  });

  final MorandiPalette palette;
  final double progress;
  final int totalSeconds;
  final int lineCount;
  final VoidCallback onScrubStart;
  final ValueChanged<double> onScrubUpdate;
  final ValueChanged<double> onScrubEnd;

  @override
  State<VerticalGlassVernier> createState() => _VerticalGlassVernierState();
}

class _VerticalGlassVernierState extends State<VerticalGlassVernier> {
  static const double _topTrackInset = 34.0;
  static const double _bottomTrackInset = 34.0;
  int _lastHapticLine = -1;

  double _offsetToProgress(double dy, double totalHeight) {
    final trackHeight = (totalHeight - _topTrackInset - _bottomTrackInset)
        .clamp(40.0, double.infinity);
    return ((dy - _topTrackInset) / trackHeight).clamp(0.0, 1.0);
  }

  void _emitScrub(double dy, double height) {
    final p = _offsetToProgress(dy, height);
    final lineIdx = ((p * (widget.lineCount - 1)).round())
        .clamp(0, (widget.lineCount - 1).clamp(0, 999));
    if (lineIdx != _lastHapticLine) {
      _lastHapticLine = lineIdx;
      HapticFeedback.selectionClick();
    }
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
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapDown: (details) {
            final p = _offsetToProgress(details.localPosition.dy, h);
            HapticFeedback.selectionClick();
            widget.onScrubEnd(p);
          },
          onVerticalDragStart: (details) {
            _lastHapticLine = -1;
            widget.onScrubStart();
            _emitScrub(details.localPosition.dy, h);
          },
          onVerticalDragUpdate: (details) {
            _emitScrub(details.localPosition.dy, h);
          },
          onVerticalDragEnd: (_) {
            widget.onScrubEnd(widget.progress);
          },
          child: SizedBox(
            width: 48,
            height: h,
            child: CustomPaint(
              painter: _VerticalGlassVernierPainter(
                palette: widget.palette,
                progress: widget.progress.clamp(0.0, 1.0),
                topLabel: '00:00',
                bottomLabel: _formatDuration(widget.totalSeconds),
                topInset: _topTrackInset,
                bottomInset: _bottomTrackInset,
                fontFamily: Theme.of(context).textTheme.bodyMedium?.fontFamily,
              ),
            ),
          ),
        );
      },
    );
  }
}

class _VerticalGlassVernierPainter extends CustomPainter {
  _VerticalGlassVernierPainter({
    required this.palette,
    required this.progress,
    required this.topLabel,
    required this.bottomLabel,
    required this.topInset,
    required this.bottomInset,
    this.fontFamily,
  });

  final MorandiPalette palette;
  final double progress;
  final String topLabel;
  final String bottomLabel;
  final double topInset;
  final double bottomInset;
  final String? fontFamily;

  @override
  void paint(Canvas canvas, Size size) {
    const double capsuleWidth = 34.0;
    final double capsuleLeft = (size.width - capsuleWidth) / 2.0;
    final Rect capsuleRect =
        Rect.fromLTWH(capsuleLeft, 0, capsuleWidth, size.height);
    final RRect capsuleRRect =
        RRect.fromRectAndRadius(capsuleRect, const Radius.circular(17));

    // 1. Pure translucent frosted glass capsule (clean, crisp, zero muddy outer blur)
    final glassFill = Paint()
      ..shader = LinearGradient(
        begin: Alignment.centerLeft,
        end: Alignment.centerRight,
        colors: [
          Colors.white.withValues(alpha: 0.36),
          palette.glassTint.withValues(alpha: 0.22),
          Colors.white.withValues(alpha: 0.30),
        ],
        stops: const [0.0, 0.5, 1.0],
      ).createShader(capsuleRect);
    canvas.drawRRect(capsuleRRect, glassFill);

    // 2. Whisper-thin crisp glass rim (0.8px)
    final borderPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 0.8
      ..color = Colors.white.withValues(alpha: 0.58);
    canvas.drawRRect(capsuleRRect, borderPaint);

    // 3. Clean 24-tick precision ruler (no center cross-spine, no fuzzy white double-strokes)
    final double trackTop = topInset;
    final double trackBottom =
        (size.height - bottomInset).clamp(trackTop + 24, size.height);
    final double trackHeight = trackBottom - trackTop;
    final double centerX = size.width / 2.0;

    const int tickCount = 24;
    final majorTickPaint = Paint()
      ..color = palette.ink.withValues(alpha: 0.26)
      ..strokeWidth = 0.9
      ..strokeCap = StrokeCap.round;
    final minorTickPaint = Paint()
      ..color = palette.ink.withValues(alpha: 0.14)
      ..strokeWidth = 0.75
      ..strokeCap = StrokeCap.round;

    for (int i = 0; i <= tickCount; i++) {
      final y = trackTop + (trackHeight * i / tickCount);
      final isMajor = i % 4 == 0;
      final halfLen = isMajor ? 6.5 : 3.2;
      canvas.drawLine(
        Offset(centerX - halfLen, y),
        Offset(centerX + halfLen, y),
        isMajor ? majorTickPaint : minorTickPaint,
      );
    }

    // 4. Clean tabular timestamps with comfortable margin away from needle endpoints
    _drawCenteredText(
      canvas,
      topLabel,
      Offset(centerX, 15.0),
      palette.ink.withValues(alpha: 0.46),
    );
    _drawCenteredText(
      canvas,
      bottomLabel,
      Offset(centerX, size.height - 15.0),
      palette.ink.withValues(alpha: 0.46),
    );

    // 5. Razor-sharp 2.8dp Morandi accent precision needle (extends cleanly 5dp past glass rail)
    final double needleY = trackTop + trackHeight * progress;
    const double needleWidth = 44.0;
    const double needleHeight = 2.8;
    final Rect needleRect = Rect.fromCenter(
      center: Offset(centerX, needleY),
      width: needleWidth,
      height: needleHeight,
    );
    final RRect needleRRect =
        RRect.fromRectAndRadius(needleRect, const Radius.circular(1.4));

    // Crisp minimal hairline drop shadow (no dirty bloom)
    canvas.drawRRect(
      needleRRect.shift(const Offset(0, 1.2)),
      Paint()
        ..color = palette.ink.withValues(alpha: 0.14)
        ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 1.4),
    );

    canvas.drawRRect(
      needleRRect,
      Paint()..color = palette.accent,
    );
  }

  void _drawCenteredText(
      Canvas canvas, String text, Offset center, Color color) {
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          color: color,
          fontFamily: fontFamily,
          fontSize: 9.2,
          fontWeight: FontWeight.w500,
          letterSpacing: 0.2,
          fontFeatures: const [FontFeature.tabularFigures()],
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(
        canvas, Offset(center.dx - tp.width / 2, center.dy - tp.height / 2));
  }

  @override
  bool shouldRepaint(covariant _VerticalGlassVernierPainter oldDelegate) {
    return oldDelegate.palette != palette ||
        oldDelegate.progress != progress ||
        oldDelegate.bottomLabel != bottomLabel;
  }
}
