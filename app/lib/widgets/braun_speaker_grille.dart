import 'dart:math' as math;
import 'package:material_ui/material_ui.dart';

import '../theme/morandi_palettes.dart';

/// Full-Width Braun Pocket-Radio Perforated Top Faceplate.
///
/// Architectural craft:
/// - Spans the entire top header width as one unified, CNC-milled speaker micro-perforation
///   field (~56 cols x 18 rows), giving unmistakable 0.05s Braun T3/TP1 pocket-radio identity
/// - Leaves a clean, unperforated matte Morandi nameplate blank zone on the left for the
///   voice title ("温润女播音 ⌄") and default pill ("● 已默认") with generous breathing room
/// - Carves a subtle live PCM-reactive negative-space acoustic wave along the lower-right
///   edge of the perforated field (zero LED, zero fake screen, 120fps pure Flutter vector)
class BraunTopSpeakerFaceplate extends StatefulWidget {
  const BraunTopSpeakerFaceplate({
    super.key,
    required this.palette,
    required this.isPlaying,
    required this.amplitude,
    required this.child,
  });

  final MorandiPalette palette;
  final bool isPlaying;
  final double amplitude;
  final Widget child;

  @override
  State<BraunTopSpeakerFaceplate> createState() =>
      _BraunTopSpeakerFaceplateState();
}

class _BraunTopSpeakerFaceplateState extends State<BraunTopSpeakerFaceplate>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1450),
    );
    if (widget.isPlaying) {
      _controller.repeat();
    }
  }

  @override
  void didUpdateWidget(covariant BraunTopSpeakerFaceplate oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.isPlaying && !_controller.isAnimating) {
      _controller.repeat();
    } else if (!widget.isPlaying && _controller.isAnimating) {
      _controller.stop();
      _controller.value = 0.0;
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Stack(
      children: [
        Positioned.fill(
          child: AnimatedBuilder(
            animation: _controller,
            builder: (context, _) => CustomPaint(
              painter: _FullWidthRadioGrillePainter(
                palette: widget.palette,
                phase: widget.isPlaying ? _controller.value : 0.0,
                isPlaying: widget.isPlaying,
                amplitude: widget.amplitude.clamp(0.0, 1.0),
              ),
            ),
          ),
        ),
        widget.child,
      ],
    );
  }
}

class _FullWidthRadioGrillePainter extends CustomPainter {
  _FullWidthRadioGrillePainter({
    required this.palette,
    required this.phase,
    required this.isPlaying,
    required this.amplitude,
  });

  final MorandiPalette palette;
  final double phase;
  final bool isPlaying;
  final double amplitude;

  double _smoothstep(double edge0, double edge1, double x) {
    final t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  /// Negative-space soundwave height carved into the lower-right acoustic grille zone.
  double _rightWaveHeight(double localX) {
    final double t = phase * math.pi * 2.0;

    double peak(double center, double width, double height) {
      final d = (localX - center) / width;
      return height * math.exp(-d * d);
    }

    if (!isPlaying) {
      final double h = peak(0.16, 0.075, 0.14) +
          peak(0.36, 0.08, 0.28) +
          peak(0.55, 0.085, 0.40) +
          peak(0.74, 0.08, 0.26) +
          peak(0.90, 0.07, 0.14);
      return h.clamp(0.0, 0.55);
    }

    final double energy = 0.45 + amplitude * 0.55;
    final double p1 = (0.12 + 0.14 * (0.5 + 0.5 * math.sin(t + 0.0))) * energy;
    final double p2 = (0.18 + 0.22 * (0.5 + 0.5 * math.sin(t * 1.3 + 1.1))) * energy;
    final double p3 = (0.24 + 0.30 * (0.5 + 0.5 * math.sin(t * 1.1 + 2.2))) * energy;
    final double p4 = (0.18 + 0.22 * (0.5 + 0.5 * math.sin(t * 1.4 + 3.4))) * energy;
    final double p5 = (0.10 + 0.14 * (0.5 + 0.5 * math.sin(t * 1.2 + 4.5))) * energy;
    final double h = peak(0.16, 0.075, p1) +
        peak(0.36, 0.08, p2) +
        peak(0.55, 0.085, p3) +
        peak(0.74, 0.08, p4) +
        peak(0.90, 0.07, p5);
    return h.clamp(0.0, 0.62);
  }

  @override
  void paint(Canvas canvas, Size size) {
    const double marginH = 20.0;
    const double marginTop = 10.0;
    const double marginBottom = 14.0;
    const double pitch = 6.2;

    final double fieldLeft = marginH;
    final double fieldRight = size.width - marginH;
    final double fieldTop = marginTop;
    final double fieldBottom = (size.height - marginBottom).clamp(fieldTop + 20, size.height);
    final double fieldW = (fieldRight - fieldLeft).clamp(1.0, double.infinity);
    final double fieldH = (fieldBottom - fieldTop).clamp(1.0, double.infinity);

    final int cols = (fieldW / pitch).floor().clamp(12, 80);
    final int rows = (fieldH / pitch).floor().clamp(6, 30);
    final double stepX = fieldW / (cols - 1);
    final double stepY = fieldH / (rows - 1);
    const double dotRadius = 1.12;

    // Clean unperforated matte blank nameplate zone carved out for the voice title + default pill.
    // Leaves 3 continuous rows of perforations sweeping edge-to-edge above the nameplate,
    // and full-height speaker perforations across the right ~40% of the faceplate.
    final Rect blankZone = Rect.fromLTRB(
      fieldLeft - 4,
      fieldTop + stepY * 2.6,
      fieldLeft + fieldW * 0.60,
      fieldBottom + 4,
    );

    final dotPaint = Paint()
      ..style = PaintingStyle.fill
      ..isAntiAlias = true;

    for (int c = 0; c < cols; c++) {
      final double x = fieldLeft + c * stepX;
      final bool inRightAcousticZone = x > blankZone.right + stepX * 0.5;
      final double rightLocalX = inRightAcousticZone
          ? ((x - (blankZone.right + stepX * 0.5)) /
                  (fieldRight - (blankZone.right + stepX * 0.5)).clamp(1.0, double.infinity))
              .clamp(0.0, 1.0)
          : 0.0;
      final double waveCeiling =
          inRightAcousticZone ? (1.0 - _rightWaveHeight(rightLocalX)) : 1.05;

      for (int r = 0; r < rows; r++) {
        final double y = fieldTop + r * stepY;

        // 1. Clean blank nameplate cutout for the voice title & default pill
        if (blankZone.contains(Offset(x, y))) continue;

        final double ny = r / (rows - 1);

        // 2. Subtle live negative-space acoustic wave along the lower-right speaker grille
        double edgeFactor = 1.0;
        bool nearWaveLip = false;
        if (inRightAcousticZone) {
          if (ny > waveCeiling + 0.02) continue;
          edgeFactor =
              1.0 - _smoothstep(waveCeiling - 0.07, waveCeiling + 0.02, ny);
          if (edgeFactor <= 0.14) continue;
          nearWaveLip = (waveCeiling - ny) < 0.13 && waveCeiling < 0.94;
        }

        // Gentle fade near top-left/top-right corners? Keep crisp rectangular Dieter Rams precision!
        final double radius = dotRadius * (0.84 + 0.16 * edgeFactor);
        final Color baseColor = nearWaveLip
            ? Color.lerp(palette.ink, palette.accent, 0.55)!
            : palette.ink;
        final double alpha =
            (nearWaveLip ? 0.54 : 0.34) * (0.65 + 0.35 * edgeFactor);

        dotPaint.color = baseColor.withValues(alpha: alpha);
        canvas.drawCircle(Offset(x, y), radius, dotPaint);
      }
    }
  }

  @override
  bool shouldRepaint(covariant _FullWidthRadioGrillePainter oldDelegate) {
    return oldDelegate.palette != palette ||
        oldDelegate.phase != phase ||
        oldDelegate.isPlaying != isPlaying ||
        (oldDelegate.amplitude - amplitude).abs() > 0.01;
  }
}
