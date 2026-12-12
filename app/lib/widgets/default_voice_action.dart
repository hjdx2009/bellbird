import 'package:material_ui/material_ui.dart';

/// Keep the same marker and text positions when the action becomes a status.
class DefaultVoiceAction extends StatelessWidget {
  const DefaultVoiceAction({
    super.key,
    required this.isDefault,
    required this.color,
    required this.accent,
    required this.onSetDefault,
    this.alignment = Alignment.centerRight,
  });

  final bool isDefault;
  final Color color;
  final Color accent;
  final VoidCallback onSetDefault;
  final Alignment alignment;

  @override
  Widget build(BuildContext context) {
    final label = Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        SizedBox.square(
          dimension: 17,
          child: Icon(
            isDefault ? Icons.check_rounded : Icons.radio_button_unchecked,
            size: isDefault ? 17 : 13,
            color: isDefault ? accent : color,
          ),
        ),
        const SizedBox(width: 4),
        Text(
          isDefault ? '默认音色' : '设为默认',
          style: TextStyle(
            color: color,
            fontSize: 12.5,
            fontWeight: FontWeight.w400,
          ),
        ),
      ],
    );
    if (isDefault) {
      return SizedBox(
        height: 48,
        child: Align(alignment: alignment, widthFactor: 1, child: label),
      );
    }
    return TextButton(
      onPressed: onSetDefault,
      style: TextButton.styleFrom(
        foregroundColor: color,
        minimumSize: const Size(48, 48),
        padding: EdgeInsets.zero,
        alignment: alignment,
      ),
      child: label,
    );
  }
}
