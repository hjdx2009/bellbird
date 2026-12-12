import 'package:material_ui/material_ui.dart';
import 'package:flutter/foundation.dart';

import '../models/voice_models.dart';
import 'player_symbol.dart';
import 'sheet_container.dart';

/// One tap target per voice. Dismissing the sheet leaves playback untouched.
Future<void> showVoiceListSheet({
  required BuildContext context,
  required List<VoiceItem> voices,
  required ValueListenable<VoicePlayback> playback,
  required ValueChanged<VoiceItem> onTap,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (_) => ValueListenableBuilder<VoicePlayback>(
      valueListenable: playback,
      builder: (context, state, _) => SheetContainer(
        tint: state.voice.palette.surfaceFlat,
        title: '选择音色',
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            for (final voice in voices)
              _VoiceSheetRow(
                voice: voice,
                selected: voice.voiceId == state.voice.voiceId,
                phase: voice.voiceId == state.voice.voiceId
                    ? state.phase
                    : PreviewPhase.ready,
                amplitude: state.amplitude,
                onTap: () => onTap(voice),
              ),
          ],
        ),
      ),
    ),
  );
}

class _VoiceSheetRow extends StatelessWidget {
  const _VoiceSheetRow({
    required this.voice,
    required this.selected,
    required this.phase,
    required this.amplitude,
    required this.onTap,
  });

  final VoiceItem voice;
  final bool selected;
  final PreviewPhase phase;
  bool get playing => phase == PreviewPhase.playing;
  final double amplitude;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final accent = voice.palette.accent;
    return Semantics(
      selected: selected,
      button: true,
      hint: switch (phase) {
        PreviewPhase.queued || PreviewPhase.generating => '取消试听',
        PreviewPhase.failed => '重试',
        PreviewPhase.playing => '暂停',
        _ => selected ? '播放' : '切换并播放',
      },
      child: Material(
        color: selected ? accent.withValues(alpha: 0.09) : Colors.transparent,
        borderRadius: BorderRadius.circular(18),
        child: InkWell(
          key: ValueKey('voice_row_${voice.voiceId}'),
          onTap: onTap,
          borderRadius: BorderRadius.circular(18),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 16),
            child: Row(
              children: [
                Container(
                  width: 36,
                  height: 36,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: accent.withValues(alpha: selected ? 0.95 : 0.12),
                  ),
                  alignment: Alignment.center,
                  child: _symbol(accent),
                ),
                const SizedBox(width: 14),
                Expanded(
                  child: Text(
                    voice.title,
                    style: TextStyle(
                      color: selected ? accent : sheetInk,
                      fontSize: 15.5,
                      fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
                    ),
                  ),
                ),
                if (phase == PreviewPhase.failed)
                  Text('重试', style: TextStyle(color: accent, fontSize: 13)),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _symbol(Color accent) {
    final color = selected ? voice.palette.surfaceBottom : accent;
    if (!playing) {
      final icon = switch (phase) {
        PreviewPhase.queued || PreviewPhase.generating => Icons.stop_rounded,
        PreviewPhase.failed => Icons.refresh_rounded,
        _ => Icons.play_arrow_rounded,
      };
      return Icon(icon, color: color, size: 23);
    }
    return TweenAnimationBuilder<double>(
      tween: Tween(end: 0.75 + amplitude.clamp(0.0, 1.0) * 0.55),
      duration: const Duration(milliseconds: 90),
      builder: (_, value, child) =>
          Transform.scale(scaleY: value, child: child),
      child: PlayerIcon(PlayerSymbol.waveform, color: color, size: 21),
    );
  }
}
