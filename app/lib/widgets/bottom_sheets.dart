import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../models/voice_models.dart';
import '../models/reading_setup.dart';
import '../theme/morandi_palettes.dart';
import 'default_voice_action.dart';
import 'player_symbol.dart';

const Color _sheetBg = Color(0xFF16171F);
const Color _sheetCardBg = Color(0x16FFFFFF);
const Color _sheetInk = Color(0xFFF8F2F0);
const Color _sheetMuted = Color(0xFFCCBEBC);

/// The home screen has a dedicated settings button, so this sheet only handles voices.
Future<void> showVoiceListSheet({
  required BuildContext context,
  required List<VoiceItem> voices,
  required VoiceItem currentVoice,
  required String defaultVoiceId,
  required ValueChanged<VoiceItem> onSelectVoice,
  required ValueChanged<VoiceItem> onSetDefaultVoice,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) {
      final palette = currentVoice.palette;
      return _SheetContainer(
        tint: palette.surfaceFlat,
        title: '选择音色',
        trailingText: '轻点试听',
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (final voice in voices)
              _VoiceSheetRow(
                voice: voice,
                isCurrent: voice.voiceId == currentVoice.voiceId,
                isDefault: voice.voiceId == defaultVoiceId,
                onTap: () {
                  onSelectVoice(voice);
                  Navigator.of(ctx).pop();
                },
                onSetDefault: () {
                  onSetDefaultVoice(voice);
                  Navigator.of(ctx).pop();
                },
              ),
          ],
        ),
      );
    },
  );
}

class _VoiceSheetRow extends StatelessWidget {
  const _VoiceSheetRow({
    required this.voice,
    required this.isCurrent,
    required this.isDefault,
    required this.onTap,
    required this.onSetDefault,
  });

  final VoiceItem voice;
  final bool isCurrent;
  final bool isDefault;
  final VoidCallback onTap;
  final VoidCallback onSetDefault;

  @override
  Widget build(BuildContext context) {
    final accent = voice.palette.accent;
    final text = isCurrent ? accent : _sheetInk;
    return Material(
      color: isCurrent ? accent.withValues(alpha: 0.09) : Colors.transparent,
      borderRadius: BorderRadius.circular(18),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 10),
        child: Row(
          children: [
            Expanded(
              child: Semantics(
                selected: isCurrent,
                button: true,
                child: InkWell(
                  onTap: onTap,
                  borderRadius: BorderRadius.circular(16),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    child: Row(
                      children: [
                        Container(
                          width: 36,
                          height: 36,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: accent.withValues(
                              alpha: isCurrent ? 0.95 : 0.12,
                            ),
                          ),
                          alignment: Alignment.center,
                          child: isCurrent
                              ? PlayerIcon(
                                  PlayerSymbol.waveform,
                                  color: voice.palette.surfaceBottom,
                                  size: 21,
                                )
                              : Icon(
                                  Icons.play_arrow_rounded,
                                  color: accent,
                                  size: 22,
                                ),
                        ),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Text(
                            voice.title,
                            style: TextStyle(
                              color: text,
                              fontSize: 15.5,
                              fontWeight: isCurrent
                                  ? FontWeight.w600
                                  : FontWeight.w400,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
            const SizedBox(width: 8),
            DefaultVoiceAction(
              key: ValueKey(
                isDefault
                    ? 'default_mark_${voice.voiceId}'
                    : 'set_default_${voice.voiceId}',
              ),
              isDefault: isDefault,
              color: isDefault || isCurrent
                  ? accent
                  : _sheetInk.withValues(alpha: 0.64),
              accent: accent,
              onSetDefault: onSetDefault,
            ),
          ],
        ),
      ),
    );
  }
}

/// Edit a passage or select a preset for audition.
Future<void> showExcerptEditorSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required SamplePassage currentPassage,
  required ValueChanged<SamplePassage> onSelectPassage,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) => _ExcerptEditorSheetContent(
      palette: palette,
      currentPassage: currentPassage,
      onSelectPassage: (p) {
        onSelectPassage(p);
        Navigator.of(ctx).pop();
      },
    ),
  );
}

class _ExcerptEditorSheetContent extends StatefulWidget {
  const _ExcerptEditorSheetContent({
    required this.palette,
    required this.currentPassage,
    required this.onSelectPassage,
  });

  final MorandiPalette palette;
  final SamplePassage currentPassage;
  final ValueChanged<SamplePassage> onSelectPassage;

  @override
  State<_ExcerptEditorSheetContent> createState() =>
      _ExcerptEditorSheetContentState();
}

class _ExcerptEditorSheetContentState
    extends State<_ExcerptEditorSheetContent> {
  late final TextEditingController _controller;

  @override
  void initState() {
    super.initState();
    _controller = TextEditingController(
      text: widget.currentPassage.isCustom
          ? widget.currentPassage.fullText
          : '',
    );
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _submitCustom() {
    final text = _controller.text.trim();
    if (text.isEmpty) return;
    HapticFeedback.lightImpact();
    widget.onSelectPassage(SamplePassage.custom(text));
  }

  @override
  Widget build(BuildContext context) {
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;
    return Padding(
      padding: EdgeInsets.only(bottom: bottomInset),
      child: _SheetContainer(
        tint: widget.palette.surfaceFlat,
        title: '试听文本',
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Custom editable text input card
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: _sheetCardBg,
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: _sheetInk.withValues(alpha: 0.10)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  TextField(
                    key: const Key('custom_audition_text_field'),
                    controller: _controller,
                    maxLines: 3,
                    minLines: 2,
                    style: const TextStyle(
                      color: _sheetInk,
                      fontSize: 14.5,
                      height: 1.5,
                    ),
                    decoration: InputDecoration(
                      hintText: '输入或粘贴文字',
                      hintStyle: TextStyle(
                        color: _sheetMuted.withValues(alpha: 0.72),
                        fontSize: 14,
                      ),
                      border: InputBorder.none,
                      isDense: true,
                      contentPadding: EdgeInsets.zero,
                    ),
                  ),
                  const SizedBox(height: 10),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.end,
                    children: [
                      FilledButton(
                        key: const Key('audition_custom_text_btn'),
                        onPressed: _submitCustom,
                        style: FilledButton.styleFrom(
                          backgroundColor: widget.palette.accent,
                          foregroundColor: const Color(0xFF282127),
                          padding: const EdgeInsets.symmetric(
                            horizontal: 16,
                            vertical: 9,
                          ),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(12),
                          ),
                          textStyle: TextStyle(
                            fontFamily: DefaultTextStyle.of(context)
                                .style
                                .fontFamily,
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        child: const Text('试听'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),
            const Padding(
              padding: EdgeInsets.only(left: 2, bottom: 8),
              child: Text(
                '精选片段',
                style: TextStyle(
                  color: _sheetMuted,
                  fontSize: 12.5,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ),
            for (final passage in SamplePassage.curatedPassages) ...[
              _PassageRow(
                passage: passage,
                isSelected:
                    !widget.currentPassage.isCustom &&
                    widget.currentPassage.id == passage.id,
                accent: widget.palette.accent,
                onTap: () {
                  HapticFeedback.selectionClick();
                  widget.onSelectPassage(passage);
                },
              ),
              const SizedBox(height: 8),
            ],
          ],
        ),
      ),
    );
  }
}

class _PassageRow extends StatelessWidget {
  const _PassageRow({
    required this.passage,
    required this.isSelected,
    required this.accent,
    required this.onTap,
  });

  final SamplePassage passage;
  final bool isSelected;
  final Color accent;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: isSelected ? accent.withValues(alpha: 0.11) : Colors.transparent,
      borderRadius: BorderRadius.circular(14),
      child: InkWell(
        borderRadius: BorderRadius.circular(14),
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: isSelected
                  ? accent.withValues(alpha: 0.45)
                  : Colors.transparent,
            ),
          ),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      passage.title,
                      style: const TextStyle(
                        color: _sheetInk,
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      passage.lines.length >= 2
                          ? (RegExp(r'[，。！？,.!?]$').hasMatch(passage.lines[0])
                                ? '${passage.lines[0]} ${passage.lines[1]}'
                                : '${passage.lines[0]}，${passage.lines[1]}')
                          : passage.lines.first,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: _sheetMuted,
                        fontSize: 12.5,
                      ),
                    ),
                  ],
                ),
              ),
              if (isSelected) ...[
                const SizedBox(width: 8),
                Icon(Icons.check_rounded, size: 18, color: accent),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

enum ReadingSettingsAction { system, guide, retry }

Future<ReadingSettingsAction?> showReadingSettings({
  required BuildContext context,
  required MorandiPalette palette,
  required ReadingSetup setup,
  required Future<bool> Function() openBattery,
  required Future<bool> Function() openAutoStart,
}) {
  return showModalBottomSheet<ReadingSettingsAction>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) {
      Future<void> openHelp(Future<bool> Function() launch) async {
        if (!await launch() && ctx.mounted) {
          Navigator.pop(ctx);
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('无法打开，请在系统设置中查找 Bellbird 的应用信息')),
          );
        }
      }

      final accent = palette.accent;
      return _SheetContainer(
        tint: palette.surfaceFlat,
        title: '语音设置',
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _SettingsRow(
              icon: setup.enabled == true
                  ? Icons.check_rounded
                  : Icons.record_voice_over_outlined,
              title: '系统朗读',
              subtitle: switch (setup.enabled) {
                true => '当前使用 Bellbird',
                false => '选择 Bellbird 作为首选引擎',
                null => '暂时无法确认，轻点重新检测',
              },
              accent: accent,
              onTap: () => Navigator.pop(
                ctx,
                setup.enabled == null
                    ? ReadingSettingsAction.retry
                    : ReadingSettingsAction.system,
              ),
            ),
            Align(
              alignment: Alignment.centerLeft,
              child: TextButton.icon(
                onPressed: () =>
                    Navigator.pop(ctx, ReadingSettingsAction.guide),
                style: TextButton.styleFrom(foregroundColor: accent),
                icon: const Icon(Icons.help_outline_rounded, size: 16),
                label: const Text('查看启用指南'),
              ),
            ),
            Divider(height: 24, color: _sheetInk.withValues(alpha: 0.10)),
            const Padding(
              padding: EdgeInsets.only(top: 4, bottom: 12),
              child: Text(
                '息屏朗读中断？',
                style: TextStyle(color: _sheetMuted, fontSize: 13),
              ),
            ),
            _SettingsRow(
              icon: Icons.battery_charging_full_rounded,
              title: '电池设置',
              subtitle: '检查 Bellbird 的后台耗电限制',
              accent: accent,
              onTap: () => openHelp(openBattery),
            ),
            if (setup.autoStart) ...[
              const SizedBox(height: 9),
              _SettingsRow(
                icon: Icons.power_settings_new_rounded,
                title: '后台自启动',
                subtitle: '允许阅读应用唤醒 Bellbird',
                accent: accent,
                onTap: () => openHelp(openAutoStart),
              ),
            ],
            const SizedBox(height: 16),
            const Center(
              child: Text(
                'Bellbird v1.0',
                style: TextStyle(color: _sheetMuted, fontSize: 11.5),
              ),
            ),
          ],
        ),
      );
    },
  );
}

/// True only after an explicit tap. Dismissing the sheet never opens Android.
Future<bool?> showReadingGuide({
  required BuildContext context,
  required MorandiPalette palette,
  SettingsDestination? fallback,
}) {
  final failed = fallback == SettingsDestination.failed;
  final manual = fallback == SettingsDestination.manual;
  final steps = [
    if (failed || manual)
      ('搜索「文字转语音」', '打开手机设置，在搜索框输入关键词')
    else
      ('找到「首选引擎」', '在「文字转语音」设置中选择引擎'),
    ('选择 Bellbird', '按提示确认，再返回 Bellbird'),
    ('打开阅读应用', '在朗读设置中选择「系统朗读」'),
  ];
  return showModalBottomSheet<bool>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) => _SheetContainer(
      tint: palette.surfaceFlat,
      title: failed
          ? '无法打开设置'
          : manual
          ? '手动查找朗读设置'
          : '启用 Bellbird 朗读',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            failed
                ? '可以按以下步骤手动设置，或重新尝试。'
                : manual
                ? '未能直达朗读设置，请在系统设置中搜索。'
                : '在阅读应用中使用你选好的音色。',
            style: const TextStyle(color: _sheetMuted, fontSize: 14),
          ),
          const SizedBox(height: 14),
          for (final (i, step) in steps.indexed)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 12),
              child: Row(
                children: [
                  Container(
                    width: 32,
                    height: 32,
                    alignment: Alignment.center,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: palette.accent.withValues(alpha: 0.12),
                    ),
                    child: Text(
                      '${i + 1}',
                      style: TextStyle(
                        color: palette.accent,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  const SizedBox(width: 15),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          step.$1,
                          style: const TextStyle(
                            color: _sheetInk,
                            fontSize: 16,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          step.$2,
                          style: const TextStyle(
                            color: _sheetMuted,
                            fontSize: 12.5,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          const SizedBox(height: 18),
          FilledButton(
            key: const Key('launch_reading_settings'),
            style: FilledButton.styleFrom(
              foregroundColor: palette.surfaceBottom,
              backgroundColor: palette.accent,
              minimumSize: const Size.fromHeight(50),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(16),
              ),
            ),
            onPressed: () => Navigator.pop(ctx, true),
            child: Text(
              failed
                  ? '重试'
                  : manual
                  ? '打开系统设置首页'
                  : '前往系统设置',
            ),
          ),
        ],
      ),
    ),
  );
}

class _SettingsRow extends StatelessWidget {
  const _SettingsRow({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.accent,
    required this.onTap,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final Color accent;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: _sheetCardBg,
      borderRadius: BorderRadius.circular(15),
      child: InkWell(
        borderRadius: BorderRadius.circular(15),
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 13),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(15),
            border: Border.all(color: _sheetInk.withValues(alpha: 0.07)),
          ),
          child: Row(
            children: [
              Container(
                width: 34,
                height: 34,
                decoration: BoxDecoration(
                  color: accent.withValues(alpha: 0.12),
                  borderRadius: BorderRadius.circular(10),
                ),
                alignment: Alignment.center,
                child: Icon(icon, color: accent, size: 20),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      style: const TextStyle(
                        color: _sheetInk,
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      subtitle,
                      style: const TextStyle(color: _sheetMuted, fontSize: 12),
                    ),
                  ],
                ),
              ),
              Icon(
                Icons.chevron_right_rounded,
                size: 20,
                color: _sheetMuted.withValues(alpha: 0.75),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _SheetContainer extends StatelessWidget {
  const _SheetContainer({
    required this.tint,
    required this.title,
    this.trailingText,
    required this.child,
  });

  final String title;
  final Color tint;
  final String? trailingText;
  final Widget child;

  @override
  Widget build(BuildContext context) {
    final bottomSafe = MediaQuery.of(context).padding.bottom;
    return Container(
      decoration: BoxDecoration(
        color: Color.lerp(_sheetBg, tint, 0.50),
        borderRadius: const BorderRadius.vertical(top: Radius.circular(24)),
      ),
      padding: EdgeInsets.fromLTRB(20, 10, 20, bottomSafe + 20),
      child: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Center(
              child: Container(
                width: 36,
                height: 4,
                decoration: BoxDecoration(
                  color: _sheetInk.withValues(alpha: 0.16),
                  borderRadius: BorderRadius.circular(2),
                ),
              ),
            ),
            const SizedBox(height: 16),
            Row(
              children: [
                Expanded(
                  child: Text(
                    title,
                    style: const TextStyle(
                      color: _sheetInk,
                      fontSize: 18,
                      fontWeight: FontWeight.w700,
                      letterSpacing: -0.3,
                    ),
                  ),
                ),
                if (trailingText case final hint?)
                  Text(
                    hint,
                    style: const TextStyle(
                      color: _sheetMuted,
                      fontSize: 12.5,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 14),
            child,
          ],
        ),
      ),
    );
  }
}
