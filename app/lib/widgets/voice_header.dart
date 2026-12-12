import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../models/voice_models.dart';
import '../theme/morandi_palettes.dart';
import 'braun_speaker_grille.dart';

class VoiceHeader extends StatelessWidget {
  const VoiceHeader({
    super.key,
    required this.palette,
    required this.voice,
    required this.isDefault,
    required this.compact,
    required this.playing,
    required this.amplitude,
    required this.onSelect,
    required this.onSetDefault,
  });

  final MorandiPalette palette;
  final VoiceItem voice;
  final bool isDefault;
  final bool compact;
  final bool playing;
  final double amplitude;
  final VoidCallback onSelect;
  final VoidCallback onSetDefault;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: compact ? 106 : 134,
      child: Stack(
        fit: StackFit.expand,
        children: [
          RepaintBoundary(
            child: BraunTopSpeakerGrille(
              palette: palette,
              isPlaying: playing,
              amplitude: amplitude,
            ),
          ),
          Align(
            alignment: const Alignment(-1, 0.58),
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
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Semantics(
          button: true,
          hint: '选择音色',
          child: GestureDetector(
            key: const Key('voice_title_picker_trigger'),
            behavior: HitTestBehavior.opaque,
            onTap: () {
              HapticFeedback.selectionClick();
              onSelect();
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
                  const SizedBox(width: 5),
                  if (isDefault)
                    Icon(
                      Icons.check_rounded,
                      size: 20,
                      color: palette.accent,
                      semanticLabel: '默认音色',
                    )
                  else
                    Icon(
                      Icons.keyboard_arrow_down_rounded,
                      size: 20,
                      color: palette.ink.withValues(alpha: 0.70),
                    ),
                ],
              ),
            ),
          ),
        ),
        SizedBox(
          height: 48,
          child: isDefault
              ? null
              : TextButton(
                  key: const Key('default_voice_pill'),
                  onPressed: onSetDefault,
                  style: TextButton.styleFrom(
                    foregroundColor: palette.ink,
                    padding: EdgeInsets.zero,
                    alignment: Alignment.topLeft,
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Text(
                        '设为默认',
                        style: TextStyle(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w400,
                        ),
                      ),
                      Icon(
                        Icons.chevron_right_rounded,
                        size: 16,
                        color: palette.accent,
                      ),
                    ],
                  ),
                ),
        ),
      ],
    );
  }
}
