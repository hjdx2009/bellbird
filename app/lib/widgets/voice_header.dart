import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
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
    final s = AppStrings.of(context);
    final showSettings = onSelect != null;
    const backendWidth = 64.0;
    final backendRight = showSettings ? 80.0 : 26.0;
    final trailingWidth = htpActive != null
        ? backendRight + backendWidth
        : (showSettings ? 68.0 : 20.0);
    final height = compact ? 106.0 : 134.0;
    final settingsTop = (height - 48) * 0.595;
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
              controlBounds: showSettings || htpActive != null
                  ? Rect.fromLTRB(
                      38,
                      settingsTop,
                      trailingWidth - 10,
                      settingsTop + 48,
                    )
                  : null,
            ),
          ),
          if (htpActive case final active?)
            Positioned(
              right: backendRight,
              top: settingsTop,
              height: 48,
              width: backendWidth,
              child: Tooltip(
                message: active ? s.npuActiveTooltip : s.cpuActiveTooltip,
                triggerMode: TooltipTriggerMode.tap,
                child: FittedBox(
                  fit: BoxFit.scaleDown,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      PlayerIcon(
                        active ? PlayerSymbol.npu : PlayerSymbol.cpu,
                        size: 23,
                        color: active ? palette.accent : palette.inkSecondary,
                      ),
                      const SizedBox(width: 4),
                      Text(
                        active ? 'NPU' : 'CPU',
                        style: TextStyle(
                          fontSize: 14,
                          fontWeight: FontWeight.w600,
                          letterSpacing: .5,
                          color: active ? palette.accent : palette.inkSecondary,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          if (showSettings)
            Positioned(
              right: 20,
              top: settingsTop,
              child: IconButton(
                key: const Key('system_settings_btn'),
                tooltip: s.systemSettingsTooltip,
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
          Positioned(
            left: 27,
            right: trailingWidth + 8,
            top: settingsTop,
            child: _title(s),
          ),
        ],
      ),
    );
  }

  Widget _title(AppStrings s) {
    final displayTitle = s.voiceTitle(voice);
    return Semantics(
      button: onSelect != null,
      hint: onSelect == null
          ? null
          : voice.style != null
          ? s.chooseRoleHint
          : s.chooseVoiceHint,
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
                    displayTitle,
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
