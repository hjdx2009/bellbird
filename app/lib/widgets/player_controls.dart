import 'package:material_ui/material_ui.dart';

import '../models/voice_models.dart';
import '../models/reading_setup.dart';
import '../theme/morandi_palettes.dart';
import 'braun_play_button.dart';
import 'player_symbol.dart';

class PlayerControls extends StatelessWidget {
  const PlayerControls({
    super.key,
    required this.palette,
    required this.compact,
    required this.phase,
    required this.showWaitHint,
    required this.singleVoice,
    required this.roleMode,
    required this.speed,
    required this.engineStatus,
    required this.prompt,
    required this.onEdit,
    required this.onSettings,
    required this.onEnable,
    required this.onSpeed,
    required this.onSkip,
    required this.onPlay,
    required this.onVoices,
  });

  final MorandiPalette palette;
  final bool compact;
  final PreviewPhase phase;
  final bool showWaitHint;
  final bool singleVoice;
  final bool roleMode;
  bool get _busy => phase == PreviewPhase.loading || phase.waiting;
  final String speed;
  final EngineStatus engineStatus;
  final ReadingPrompt prompt;
  final VoidCallback onEdit;
  final VoidCallback onSettings;
  final VoidCallback onEnable;
  final VoidCallback onSpeed;
  final ValueChanged<int> onSkip;
  final VoidCallback onPlay;
  final VoidCallback onVoices;

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        if (!engineStatus.ready && !_busy) _modelNotice(),
        SizedBox(height: compact ? 66 : 110, child: _buildTools(palette)),
        _buildBottomControlDeck(palette),
      ],
    );
  }

  Widget _modelNotice() {
    final error = engineStatus.error?.trim();
    final message = error == null || error.isEmpty ? '未找到内置模型文件（.qtts）' : error;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 26),
      child: Text(
        '$message · 请安装含模型版本或放入 models/ 目录',
        key: const Key('missing_model_notice_bar'),
        style: TextStyle(color: palette.ink, fontSize: 12.5),
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
        textAlign: TextAlign.center,
      ),
    );
  }

  Widget _setupPrompt() {
    if (_busy) {
      if (!showWaitHint) return const SizedBox.shrink();
      return Semantics(
        liveRegion: true,
        child: Text(
          '正在准备声音',
          style: TextStyle(
            fontSize: 13,
            color: palette.inkSecondary,
            letterSpacing: 0.6,
          ),
        ),
      );
    }
    if (phase == PreviewPhase.failed) {
      return TextButton(
        key: const Key('preview_retry'),
        onPressed: onPlay,
        style: TextButton.styleFrom(foregroundColor: palette.ink),
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Text('暂时无法播放', style: TextStyle(fontSize: 13)),
              const SizedBox(width: 12),
              Icon(Icons.refresh_rounded, size: 17, color: palette.accent),
              const SizedBox(width: 2),
              Text('重试', style: TextStyle(color: palette.accent, fontSize: 13)),
            ],
          ),
        ),
      );
    }
    if (!engineStatus.ready || prompt == ReadingPrompt.hidden) {
      return const SizedBox.shrink();
    }
    if (prompt == ReadingPrompt.confirmed) {
      return Semantics(
        liveRegion: true,
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.check_rounded, size: 17, color: palette.accent),
              const SizedBox(width: 4),
              Text(
                '已设置',
                semanticsLabel: '已将 Bellbird 设为手机朗读引擎',
                style: TextStyle(
                  color: palette.ink,
                  fontSize: 14,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ],
          ),
        ),
      );
    }
    final title = switch (prompt) {
      ReadingPrompt.resume => '继续设置朗读引擎',
      ReadingPrompt.unknown => '未能确认 · 重新检测',
      _ => '设为手机朗读引擎',
    };
    return Center(
      key: const Key('enable_system_tts_bar'),
      child: TextButton(
        key: const Key('open_tts_settings_btn'),
        onPressed: onEnable,
        style: TextButton.styleFrom(
          padding: const EdgeInsets.symmetric(horizontal: 4),
          foregroundColor: palette.ink,
          minimumSize: const Size(48, 48),
        ),
        child: DecoratedBox(
          decoration: ShapeDecoration(
            color: palette.accent.withValues(alpha: 0.16),
            shape: StadiumBorder(
              side: BorderSide(
                color: palette.accent.withValues(alpha: 0.38),
                width: 0.8,
              ),
            ),
          ),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(17, 9, 10, 9),
            child: FittedBox(
              fit: BoxFit.scaleDown,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    title,
                    style: const TextStyle(
                      fontSize: 14,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                  const SizedBox(width: 4),
                  Icon(
                    Icons.chevron_right_rounded,
                    size: 17,
                    color: palette.accent,
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildTools(MorandiPalette pal) {
    final color = pal.ink.withValues(alpha: 0.49);
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 12),
      child: Row(
        children: [
          Expanded(
            child: singleVoice || roleMode
                ? const SizedBox.shrink()
                : _editButton(color),
          ),
          Expanded(
            flex: 3,
            child: AnimatedSwitcher(
              duration: const Duration(milliseconds: 240),
              child: _setupPrompt(),
            ),
          ),
          Expanded(
            child: singleVoice || roleMode
                ? const SizedBox.shrink()
                : IconButton(
                    key: const Key('system_settings_btn'),
                    tooltip: '系统语音与息屏设置',
                    onPressed: onSettings,
                    icon: PlayerIcon(PlayerSymbol.settings, color: color),
                  ),
          ),
        ],
      ),
    );
  }

  Widget _editButton(Color color) => IconButton(
    key: const Key('excerpt_editor_trigger'),
    tooltip: '编辑试听文本',
    onPressed: onEdit,
    icon: PlayerIcon(PlayerSymbol.edit, color: color),
  );

  Widget _buildBottomControlDeck(MorandiPalette pal) {
    final secondary = pal.ink.withValues(alpha: 0.8);
    final (label, icon) = switch (phase) {
      PreviewPhase.queued ||
      PreviewPhase.generating => ('取消试听', Icons.stop_rounded),
      PreviewPhase.playing => ('暂停试听', Icons.pause_rounded),
      PreviewPhase.failed => ('重试', Icons.play_arrow_rounded),
      _ => ('开始试听', Icons.play_arrow_rounded),
    };
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 12),
      child: SizedBox(
        height: 60,
        child: Row(
          children: [
            Expanded(
              child: roleMode
                  ? _editButton(pal.inkSecondary)
                  : TextButton(
                      key: const Key('speed_cycle_btn'),
                      onPressed: onSpeed,
                      style: TextButton.styleFrom(
                        padding: EdgeInsets.zero,
                        foregroundColor: pal.inkSecondary,
                      ),
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        child: Text(
                          speed,
                          semanticsLabel: '切换语速 $speed',
                          maxLines: 1,
                          style: const TextStyle(
                            fontSize: 14,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                    ),
            ),
            if (!singleVoice)
              Expanded(
                child: TransportKey(
                  key: const Key('prev_voice_btn'),
                  label: roleMode ? '上一个角色' : '上一个音色',
                  icon: Icons.skip_previous_rounded,
                  color: secondary,
                  onTap: () => onSkip(-1),
                ),
              ),
            Expanded(
              child: TransportKey(
                key: const Key('play_pause_btn'),
                label: label,
                icon: icon,
                busy: _busy,
                primary: true,
                color: pal.ink,
                onTap: onPlay,
              ),
            ),
            if (!singleVoice)
              Expanded(
                child: TransportKey(
                  key: const Key('next_voice_btn'),
                  label: roleMode ? '下一个角色' : '下一个音色',
                  icon: Icons.skip_next_rounded,
                  color: secondary,
                  onTap: () => onSkip(1),
                ),
              ),
            Expanded(
              child: singleVoice
                  ? _editButton(pal.inkSecondary)
                  : IconButton(
                      key: const Key('voice_list_btn'),
                      tooltip: roleMode ? '切换角色' : '切换音色',
                      onPressed: onVoices,
                      icon: PlayerIcon(
                        PlayerSymbol.list,
                        color: pal.inkSecondary,
                      ),
                    ),
            ),
          ],
        ),
      ),
    );
  }
}
