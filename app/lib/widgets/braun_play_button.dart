import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

/// Keep the full tap target while only the glyph responds to pressure.
class TransportKey extends StatefulWidget {
  const TransportKey({
    super.key,
    required this.label,
    required this.icon,
    required this.color,
    required this.onTap,
    this.primary = false,
  });

  final String label;
  final IconData icon;
  final Color color;
  final VoidCallback onTap;
  final bool primary;

  @override
  State<TransportKey> createState() => _TransportKeyState();
}

class _TransportKeyState extends State<TransportKey> {
  bool _pressed = false;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: widget.label,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTapDown: (_) => setState(() => _pressed = true),
        onTapCancel: () => setState(() => _pressed = false),
        onTapUp: (_) => setState(() => _pressed = false),
        onTap: () {
          if (widget.primary) {
            HapticFeedback.lightImpact();
          } else {
            HapticFeedback.selectionClick();
          }
          widget.onTap();
        },
        child: Center(
          child: AnimatedScale(
            scale: _pressed ? 0.88 : 1,
            duration: const Duration(milliseconds: 110),
            child: Icon(
              widget.icon,
              color: widget.color,
              size: widget.primary ? 48 : 30,
            ),
          ),
        ),
      ),
    );
  }
}
