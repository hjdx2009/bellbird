import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../models/voice_models.dart';
import '../theme/morandi_palettes.dart';

const Color _sheetBg = Color(0xFFF6F2EC);
const Color _sheetCardBg = Color(0xFFFFFFFF);
const Color _sheetInk = Color(0xFF26211D);
const Color _sheetMuted = Color(0xFF766E67);

/// Sheet 1 (`≡`): Voice Channel Selector + Integrated System/HyperOS Access Footer.
Future<void> showVoiceListSheet({
  required BuildContext context,
  required List<VoiceItem> voices,
  required String currentVoiceId,
  required String defaultVoiceId,
  required bool isSystemDefaultTts,
  required ValueChanged<VoiceItem> onSelectVoice,
  required ValueChanged<VoiceItem> onSetDefaultVoice,
  required VoidCallback onOpenHyperOsGuide,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) {
      return _SheetContainer(
        title: '选择朗读音色',
        trailingText: '${voices.length} 款离线音色',
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (final voice in voices) ...[
              _VoiceSheetRow(
                voice: voice,
                isCurrent: voice.voiceId == currentVoiceId,
                isDefault: voice.voiceId == defaultVoiceId,
                onTap: () {
                  HapticFeedback.selectionClick();
                  onSelectVoice(voice);
                  Navigator.of(ctx).pop();
                },
                onSetDefault: () {
                  HapticFeedback.selectionClick();
                  onSetDefaultVoice(voice);
                  Navigator.of(ctx).pop();
                },
              ),
              const SizedBox(height: 8),
            ],
            const SizedBox(height: 6),
            Divider(height: 1, color: _sheetInk.withValues(alpha: 0.08)),
            const SizedBox(height: 10),
            Material(
              color: Colors.transparent,
              borderRadius: BorderRadius.circular(12),
              child: InkWell(
                key: const Key('sheet_hyperos_entry_btn'),
                borderRadius: BorderRadius.circular(12),
                onTap: () {
                  HapticFeedback.selectionClick();
                  Navigator.of(ctx).pop();
                  onOpenHyperOsGuide();
                },
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 10),
                  child: Row(
                    children: [
                      Expanded(
                        child: Text(
                          isSystemDefaultTts
                              ? '息屏防杀与系统语音设置'
                              : '启用系统语音与息屏防杀',
                          style: const TextStyle(
                            color: _sheetMuted,
                            fontSize: 13.5,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                      const Text(
                        'Bellbird v1.0',
                        style: TextStyle(
                          color: Color(0xFF9D958E),
                          fontSize: 12,
                        ),
                      ),
                      const SizedBox(width: 4),
                      Icon(
                        Icons.chevron_right_rounded,
                        size: 18,
                        color: _sheetMuted.withValues(alpha: 0.72),
                      ),
                    ],
                  ),
                ),
              ),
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
    final pal = voice.palette;
    return Material(
      color: isCurrent ? pal.surfaceTop.withValues(alpha: 0.42) : _sheetCardBg,
      borderRadius: BorderRadius.circular(16),
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 13),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(16),
            border: Border.all(
              color: isCurrent
                  ? pal.accent.withValues(alpha: 0.55)
                  : _sheetInk.withValues(alpha: 0.07),
              width: isCurrent ? 1.2 : 0.8,
            ),
          ),
          child: Row(
            children: [
              // Signature Morandi swatch circle
              Container(
                width: 34,
                height: 34,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  gradient: LinearGradient(
                    begin: Alignment.topLeft,
                    end: Alignment.bottomRight,
                    colors: [pal.surfaceTop, pal.surfaceBottom],
                  ),
                  border: Border.all(
                    color: pal.accent.withValues(alpha: 0.45),
                    width: 1.5,
                  ),
                ),
                child: isCurrent
                    ? Center(
                        child: Container(
                          width: 9,
                          height: 9,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: pal.accent,
                          ),
                        ),
                      )
                    : null,
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Text(
                  voice.title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    color: _sheetInk,
                    fontSize: 15.5,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              const SizedBox(width: 8),
              if (isDefault)
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                  decoration: BoxDecoration(
                    color: pal.accent.withValues(alpha: 0.88),
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: const Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(Icons.circle, size: 6, color: Color(0xFFFDFBF8)),
                      SizedBox(width: 5),
                      Text(
                        '已默认',
                        style: TextStyle(
                          color: Color(0xFFFDFBF8),
                          fontSize: 11.5,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ],
                  ),
                )
              else
                GestureDetector(
                  onTap: onSetDefault,
                  child: Container(
                    padding:
                        const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(
                        color: _sheetInk.withValues(alpha: 0.22),
                      ),
                    ),
                    child: const Text(
                      '设为默认',
                      style: TextStyle(
                        color: _sheetInk,
                        fontSize: 11.5,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Sheet 2 (`✎` / Lyrics footer): Custom Audition Text Editor + Preset Passages.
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
      text: widget.currentPassage.isCustom ? widget.currentPassage.fullText : '',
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
        title: '试听文本',
        trailingText: '自定义或选段',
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
                      hintText: '输入或粘贴任意小说句子，立即试听当前音色…',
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
                          foregroundColor: const Color(0xFFFDFBF8),
                          padding: const EdgeInsets.symmetric(
                            horizontal: 16,
                            vertical: 9,
                          ),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(12),
                          ),
                          textStyle: TextStyle(
                            fontFamily: DefaultTextStyle.of(context).style.fontFamily,
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        child: const Text('试听这段'),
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
                '精选小说试听段',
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
                isSelected: !widget.currentPassage.isCustom &&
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
      color: isSelected ? accent.withValues(alpha: 0.11) : _sheetCardBg,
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
                  : _sheetInk.withValues(alpha: 0.06),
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

/// Sheet 3 (`···`): Xiaomi HyperOS Anti-Kill 2-Step Guide + System TTS Shortcut + Version Footer.
/// Strictly off the main home screen to keep the hardware faceplate pristine.
Future<void> showHyperOsInfoSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required bool isSystemDefaultTts,
  required VoidCallback onOpenTtsSettings,
  required VoidCallback onOpenBatterySettings,
  required VoidCallback onOpenAutoStartSettings,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) {
      return _SheetContainer(
        title: '小米 HyperOS 息屏保活',
        trailingText: isSystemDefaultTts ? '系统语音已就绪' : '待启用',
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _ActionStepCard(
              stepNum: '01',
              title: '省电策略设为「无限制」',
              subtitle: '避免息屏听书时系统挂起原生语音进程',
              accent: palette.accent,
              onTap: () {
                HapticFeedback.lightImpact();
                onOpenBatterySettings();
              },
            ),
            const SizedBox(height: 9),
            _ActionStepCard(
              stepNum: '02',
              title: '允许后台自启动',
              subtitle: '切回阅读 App 时可直接无感唤醒本地播音',
              accent: palette.accent,
              onTap: () {
                HapticFeedback.lightImpact();
                onOpenAutoStartSettings();
              },
            ),
            const SizedBox(height: 9),
            _ActionStepCard(
              stepNum: 'TTS',
              title: isSystemDefaultTts ? '系统默认语音已启用' : '前往启用系统默认语音',
              subtitle: '系统设置 · 文字转语音输出',
              accent: palette.accent,
              onTap: () {
                HapticFeedback.lightImpact();
                onOpenTtsSettings();
              },
            ),
            const SizedBox(height: 14),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
              decoration: BoxDecoration(
                color: palette.surfaceTop.withValues(alpha: 0.34),
                borderRadius: BorderRadius.circular(12),
              ),
              child: const Text(
                '纯原生后台音频内核，锁屏朗读时不启动界面引擎；息屏连播 1 小时约耗电 5%。',
                style: TextStyle(
                  color: _sheetMuted,
                  fontSize: 12.2,
                  height: 1.45,
                ),
              ),
            ),
            const SizedBox(height: 16),
            const Center(
              child: Text(
                'Bellbird · 本地离线语音引擎 · v1.0',
                style: TextStyle(
                  color: Color(0xFF9A928B),
                  fontSize: 11.5,
                  letterSpacing: 0.3,
                ),
              ),
            ),
          ],
        ),
      );
    },
  );
}

class _ActionStepCard extends StatelessWidget {
  const _ActionStepCard({
    required this.stepNum,
    required this.title,
    required this.subtitle,
    required this.accent,
    required this.onTap,
  });

  final String stepNum;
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
                child: Text(
                  stepNum,
                  style: TextStyle(
                    color: accent,
                    fontSize: 12,
                    fontWeight: FontWeight.w700,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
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
                      style: const TextStyle(
                        color: _sheetMuted,
                        fontSize: 12,
                      ),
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
    required this.title,
    required this.trailingText,
    required this.child,
  });

  final String title;
  final String trailingText;
  final Widget child;

  @override
  Widget build(BuildContext context) {
    final bottomSafe = MediaQuery.of(context).padding.bottom;
    return Container(
      decoration: const BoxDecoration(
        color: _sheetBg,
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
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
                Text(
                  title,
                  style: const TextStyle(
                    color: _sheetInk,
                    fontSize: 18,
                    fontWeight: FontWeight.w700,
                    letterSpacing: -0.3,
                  ),
                ),
                const Spacer(),
                Text(
                  trailingText,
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
