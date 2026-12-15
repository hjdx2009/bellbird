import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../l10n/app_strings.dart';
import '../models/voice_models.dart';
import '../theme/morandi_palettes.dart';
import 'sheet_container.dart';

/// Edit a passage or select a preset for audition.
Future<void> showExcerptEditorSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required SamplePassage currentPassage,
  required ValueChanged<SamplePassage> onSelectPassage,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) {
      final sheet = _ExcerptEditorSheetContent(
        palette: palette,
        currentPassage: currentPassage,
        onSelectPassage: (p) {
          onSelectPassage(p);
          Navigator.of(ctx).pop();
        },
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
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
    widget.onSelectPassage(
      SamplePassage.custom(text, title: AppStrings.of(context).customPassageTitle),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;
    final curated = SamplePassage.curatedForLanguage(
      languageCode: s.languageCode,
    );
    return Padding(
      padding: EdgeInsets.only(bottom: bottomInset),
      child: SheetContainer(
        tint: widget.palette.surfaceFlat,
        title: s.excerptSheetTitle,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Custom editable text input card
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: sheetCardBg,
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: sheetInk.withValues(alpha: 0.10)),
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
                      color: sheetInk,
                      fontSize: 14.5,
                      height: 1.5,
                    ),
                    decoration: InputDecoration(
                      hintText: s.excerptInputHint,
                      hintStyle: TextStyle(
                        color: sheetMuted.withValues(alpha: 0.72),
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
                        child: Text(s.excerptPreviewAction),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),
            Padding(
              padding: const EdgeInsets.only(left: 2, bottom: 8),
              child: Text(
                s.curatedPassagesTitle,
                style: const TextStyle(
                  color: sheetMuted,
                  fontSize: 12.5,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ),
            for (final passage in curated) ...[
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
                        color: sheetInk,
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
                      style: const TextStyle(color: sheetMuted, fontSize: 12.5),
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
