import 'dart:math' as math;
import 'package:material_ui/material_ui.dart';

import '../theme/morandi_palettes.dart';

/// Dense Square Acoustic Micro-Perforation Matrix with Negative-Space Bottom Soundwave.
///
/// Architectural craft:
/// - 15x15 ultra-fine milled micro-dots forming a tight, tactile square speaker mesh
/// - The lower negative space (blank matte Morandi surface) carves an organic acoustic
///   soundwave silhouette up into the bottom edge of the perforation field
/// - Zero LED glow, zero fake black OLED screen; responds smoothly to live PCM amplitude
class BraunSpeakerGrille extends StatefulWidget {
  const BraunSpeakerGrille({
    super.key,
    required this.palette,
    required this.isPlaying,
    this.amplitude = 0.0,
    this.size = 58,
  });

  final MorandiPalette palette;
  final bool isPlaying;
  final double amplitude;
  final double size;

  @override
  State<BraunSpeakerGrille> createState() => _BraunSpeakerGrilleState();
}

class _BraunSpeakerGrilleState extends State<BraunSpeakerGrille>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1400),
    );
    if (widget.isPlaying) {
      _controller.repeat();
    }
  }

  @override
  void didUpdateWidget(covariant BraunSpeakerGrille oldWidget) {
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
    return SizedBox(
      width: widget.size,
      height: widget.size,
      child: AnimatedBuilder(
        animation: _controller,
        builder: (context, _) => CustomPaint(
          painter: _NegativeSpaceWaveGrillePainter(
            palette: widget.palette,
            phase: widget.isPlaying ? _controller.value : 0.0,
            isPlaying: widget.isPlaying,
            amplitude: widget.amplitude.clamp(0.0, 1.0),
          ),
        ),
      ),
    );
  }
}

class _NegativeSpaceWaveGrillePainter extends CustomPainter {
  _NegativeSpaceWaveGrillePainter({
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

  /// Height of the blank negative-space soundwave rising from the bottom edge (0.0 .. 1.0).
  /// Carves 3-5 sharp, unmistakable rhythmic acoustic peaks separated by deep valleys
  /// directly out of the bottom edge of a dense 19x16 square micro-perforation mesh.
  double _negativeWaveHeight(double nx) {
    final double t = phase * math.pi * 2.0;

    double peak(double center, double width, double height) {
      final d = (nx - center) / width;
      return height * math.exp(-d * d);
    }

    if (!isPlaying) {
      // Unmistakable poised 5-peak acoustic waveform carved from the bottom blank space
      final double h = peak(0.14, 0.055, 0.24) +
          peak(0.32, 0.058, 0.44) +
          peak(0.50, 0.062, 0.64) +
          peak(0.68, 0.058, 0.48) +
          peak(0.86, 0.055, 0.26);
      return (0.02 + h).clamp(0.0, 0.72);
    }

    // Live audio-reactive 5-peak negative-space waveform driven by real PCM RMS amplitude
    final double energy = 0.45 + amplitude * 0.55;
    final double p1 = (0.18 + 0.18 * (0.5 + 0.5 * math.sin(t + 0.0))) * energy;
    final double p2 = (0.28 + 0.26 * (0.5 + 0.5 * math.sin(t * 1.3 + 1.1))) * energy;
    final double p3 = (0.38 + 0.34 * (0.5 + 0.5 * math.sin(t * 1.1 + 2.2))) * energy;
    final double p4 = (0.28 + 0.28 * (0.5 + 0.5 * math.sin(t * 1.4 + 3.4))) * energy;
    final double p5 = (0.18 + 0.20 * (0.5 + 0.5 * math.sin(t * 1.2 + 4.5))) * energy;
    final double h = peak(0.14, 0.055, p1) +
        peak(0.32, 0.058, p2) +
        peak(0.50, 0.062, p3) +
        peak(0.68, 0.058, p4) +
        peak(0.86, 0.055, p5);
    return (0.02 + h).clamp(0.0, 0.78);
  }

  @override
  void paint(Canvas canvas, Size size) {
    const int cols = 19;
    const int rows = 16;
    final double inset = size.width * 0.02;
    final double stepX = (size.width - inset * 2) / (cols - 1);
    final double stepY = (size.height - inset * 2) / (rows - 1);
    final double maxRadius = stepX * 0.33;

    final dotPaint = Paint()
      ..style = PaintingStyle.fill
      ..isAntiAlias = true;

    for (int c = 0; c < cols; c++) {
      final double nx = c / (cols - 1);
      final double ceiling = 1.0 - _negativeWaveHeight(nx);

      for (int r = 0; r < rows; r++) {
        final double ny = r / (rows - 1);
        // Clean negative-space cutout below the acoustic waveform peaks
        if (ny > ceiling + 0.015) continue;

        final double edgeFactor =
            1.0 - _smoothstep(ceiling - 0.045, ceiling + 0.015, ny);
        if (edgeFactor <= 0.15) continue;

        final double distToWave = (ceiling - ny).clamp(0.0, 1.0);
        final bool nearWaveLip = distToWave < 0.10;
        final double radius = maxRadius * (0.82 + 0.18 * edgeFactor);

        final Color baseColor = nearWaveLip
            ? Color.lerp(palette.ink, palette.accent, 0.55)!
            : palette.ink;
        final double alpha =
            (nearWaveLip ? 0.62 : 0.48) * (0.65 + 0.35 * edgeFactor);

        dotPaint.color = baseColor.withValues(alpha: alpha);
        canvas.drawCircle(
          Offset(inset + c * stepX, inset + r * stepY),
          radius,
          dotPaint,
        );
      }
    }
  }

  @override
  bool shouldRepaint(covariant _NegativeSpaceWaveGrillePainter oldDelegate) {
    return oldDelegate.palette != palette ||
        oldDelegate.phase != phase ||
        oldDelegate.isPlaying != isPlaying ||
        (oldDelegate.amplitude - amplitude).abs() > 0.01;
  }
}
