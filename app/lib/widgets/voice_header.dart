import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../models/voice_models.dart';
import '../theme/morandi_palettes.dart';
import 'braun_speaker_grille.dart';
import 'player_symbol.dart';

class VoiceHeader extends StatelessWidget {
  const VoiceHeader({
    super.key,
    required this.palette,
    required this.voice,
    required this.htpActive,
    required this.compact,
    required this.playing,
    required this.amplitude,
    required this.onSelect,
    required this.onSettings,
  });

  final MorandiPalette palette;
  final VoiceItem voice;
  final bool? htpActive;
  final bool compact;
  final bool playing;
  final double amplitude;
  final VoidCallback? onSelect;
  final VoidCallback onSettings;

  @override
  Widget build(BuildContext context) {
    final showSettings = onSelect != null;
    final height = compact ? 106.0 : 134.0;
    const titleAlignment = Alignment(-1, 0.19);
    final settingsTop = (height - 48) * (1 + titleAlignment.y) / 2;
    return SizedBox(
      height: height,
      child: Stack(
        fit: StackFit.expand,
        children: [
          RepaintBoundary(
            child: BraunTopSpeakerGrille(
              palette: palette,
              isPlaying: playing,
              amplitude: amplitude,
              settingsCenter: showSettings ? settingsTop + 24 : null,
            ),
          ),
          if (htpActive case final active?)
            Positioned(
              left: 28,
              top: settingsTop + 45,
              child: Row(
                children: [
                  DecoratedBox(
                    decoration: BoxDecoration(
                      color: active ? palette.accent : palette.inkSecondary,
                      shape: BoxShape.circle,
                    ),
                    child: const SizedBox.square(dimension: 5),
                  ),
                  const SizedBox(width: 6),
                  Text(
                    active ? 'NPU 加速' : 'CPU',
                    semanticsLabel: active ? '当前引擎使用 NPU 加速' : '当前引擎使用 CPU',
                    style: TextStyle(
                      fontSize: 12,
                      height: 1.3,
                      letterSpacing: .5,
                      fontWeight: FontWeight.w500,
                      color: palette.inkSecondary,
                    ),
                  ),
                ],
              ),
            ),
          if (showSettings)
            Positioned(
              right: 20,
              top: settingsTop,
              child: IconButton(
                key: const Key('system_settings_btn'),
                tooltip: '系统语音与息屏设置',
                onPressed: onSettings,
                constraints: const BoxConstraints.tightFor(
                  width: 48,
                  height: 48,
                ),
                icon: PlayerIcon(
                  PlayerSymbol.settings,
                  color: palette.ink.withValues(alpha: 0.84),
                ),
              ),
            ),
          Align(
            alignment: titleAlignment,
            child: FractionallySizedBox(
              widthFactor: 0.79,
              child: Padding(
                padding: const EdgeInsets.only(left: 27),
                child: _title(),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _title() {
    return Semantics(
      button: onSelect != null,
      hint: onSelect == null
          ? null
          : voice.style != null
          ? '选择角色'
          : '选择音色',
      child: GestureDetector(
        key: onSelect == null ? null : const Key('voice_title_picker_trigger'),
        behavior: HitTestBehavior.opaque,
        onTap: onSelect == null
            ? null
            : () {
                HapticFeedback.selectionClick();
                onSelect!();
              },
        child: SizedBox(
          height: 48,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Flexible(
                child: AnimatedSwitcher(
                  duration: const Duration(milliseconds: 240),
                  child: Text(
                    voice.title,
                    key: ValueKey('voice_title_${voice.voiceId}'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: palette.ink,
                      fontSize: 22,
                      fontWeight: FontWeight.w500,
                      letterSpacing: -0.5,
                    ),
                  ),
                ),
              ),
              if (onSelect != null) ...[
                const SizedBox(width: 5),
                Icon(
                  Icons.keyboard_arrow_down_rounded,
                  size: 20,
                  color: palette.ink.withValues(alpha: 0.70),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
