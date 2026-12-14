import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/model_guide_info.dart';
import '../models/voice_models.dart';
import '../theme/morandi_palettes.dart';

/// Restrained Morandi architectural card displayed in the home center slot
/// when the Core APK has no bundled model and no matching Companion Model Pack.
class ModelPackSetupCard extends StatelessWidget {
  const ModelPackSetupCard({
    super.key,
    required this.palette,
    required this.compact,
    required this.engineStatus,
    required this.guide,
    required this.rechecking,
    required this.onOpenDownload,
    required this.onCopyLink,
    required this.onRecheck,
  });

  final MorandiPalette palette;
  final bool compact;
  final EngineStatus engineStatus;
  final DeviceModelGuideInfo guide;
  final bool rechecking;
  final VoidCallback onOpenDownload;
  final VoidCallback onCopyLink;
  final VoidCallback onRecheck;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final cardSurface = Color.lerp(
      palette.surfaceBottom,
      palette.surfaceTop,
      0.34,
    )!.withValues(alpha: 0.78);
    final specSurface = palette.surfaceBottom.withValues(alpha: 0.42);
    final hairline = palette.ink.withValues(alpha: 0.14);
    final chipLabel = guide.localizedChipLabel(
      isZh: s.isZh,
      unknownLabel: s.modelGuideUnknownChip,
    );
    final step1 = guide.isNpuPackRecommended
        ? s.modelGuideStep1Supported
        : s.modelGuideStep1Detect;
    final step2 = guide.isNpuPackRecommended
        ? s.modelGuideStep2Supported
        : s.modelGuideStep2Detect;

    return LayoutBuilder(
      builder: (context, constraints) {
        final horizontalInset = constraints.maxWidth < 360 ? 16.0 : 20.0;
        final cardPadding = compact || constraints.maxWidth < 360 ? 15.0 : 17.0;
        return SingleChildScrollView(
          padding: EdgeInsets.symmetric(
            horizontal: horizontalInset,
            vertical: compact ? 4 : 6,
          ),
          child: ConstrainedBox(
            constraints: BoxConstraints(
              minHeight: (constraints.maxHeight - (compact ? 8 : 12)).clamp(
                0.0,
                double.infinity,
              ),
            ),
            child: Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 420),
                child: DecoratedBox(
                  key: const Key('model_pack_setup_card'),
                  decoration: BoxDecoration(
                    color: cardSurface,
                    borderRadius: BorderRadius.circular(22),
                    border: Border.all(color: hairline, width: 0.8),
                  ),
                  child: Padding(
                    padding: EdgeInsets.all(cardPadding),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Container(
                              width: 32,
                              height: 32,
                              alignment: Alignment.center,
                              decoration: BoxDecoration(
                                color: palette.accent.withValues(alpha: 0.16),
                                borderRadius: BorderRadius.circular(10),
                              ),
                              child: Icon(
                                Icons.memory_rounded,
                                size: 18,
                                color: palette.accent,
                              ),
                            ),
                            const SizedBox(width: 11),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    s.modelGuideTitle,
                                    style: TextStyle(
                                      color: palette.ink,
                                      fontSize: 16,
                                      fontWeight: FontWeight.w600,
                                      letterSpacing: -0.2,
                                    ),
                                  ),
                                  const SizedBox(height: 2),
                                  Text(
                                    s.localizeEngineError(engineStatus.error),
                                    key: const Key('missing_model_notice_bar'),
                                    style: TextStyle(
                                      color: palette.inkSecondary,
                                      fontSize: 12,
                                      height: 1.3,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 11),
                        Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 13,
                            vertical: 10,
                          ),
                          decoration: BoxDecoration(
                            color: specSurface,
                            borderRadius: BorderRadius.circular(14),
                            border: Border.all(
                              color: palette.ink.withValues(alpha: 0.10),
                              width: 0.7,
                            ),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              _SpecField(
                                label: s.modelGuideChipLabel,
                                value: chipLabel,
                                valueKey: const Key('model_guide_chip_value'),
                                palette: palette,
                                accentValue: guide.isChipRecognized,
                              ),
                              Divider(
                                height: 14,
                                thickness: 0.6,
                                color: palette.ink.withValues(alpha: 0.10),
                              ),
                              _SpecField(
                                label: guide.isNpuPackRecommended
                                    ? s.modelGuideRecommendedPackLabel
                                    : s.modelGuideRecommendedDetectLabel,
                                value: guide.recommendedPackFilename,
                                valueKey: const Key('model_guide_pack_value'),
                                palette: palette,
                                technical: true,
                              ),
                              if (guide.installedPackCount > 0) ...[
                                const SizedBox(height: 6),
                                Text(
                                  s.modelGuideIncompatibleHint,
                                  key: const Key(
                                    'model_guide_incompatible_hint',
                                  ),
                                  style: TextStyle(
                                    color: palette.accent,
                                    fontSize: 11.5,
                                    height: 1.3,
                                  ),
                                ),
                              ],
                            ],
                          ),
                        ),
                        const SizedBox(height: 11),
                        _StepRow(number: '1', text: step1, palette: palette),
                        const SizedBox(height: 6),
                        _StepRow(number: '2', text: step2, palette: palette),
                        const SizedBox(height: 13),
                        FilledButton(
                          key: const Key('model_guide_open_url_btn'),
                          onPressed: onOpenDownload,
                          style: FilledButton.styleFrom(
                            backgroundColor: palette.accent,
                            foregroundColor: palette.surfaceBottom,
                            minimumSize: const Size(double.infinity, 42),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 14,
                              vertical: 9,
                            ),
                            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(14),
                            ),
                          ),
                          child: Row(
                            mainAxisAlignment: MainAxisAlignment.center,
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              const Icon(Icons.open_in_new_rounded, size: 17),
                              const SizedBox(width: 7),
                              Flexible(
                                child: Text(
                                  s.modelGuideOpenDownloadBtn,
                                  textAlign: TextAlign.center,
                                  style: const TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 7),
                        OutlinedButton(
                          key: const Key('model_guide_recheck_btn'),
                          onPressed: rechecking ? null : onRecheck,
                          style: OutlinedButton.styleFrom(
                            foregroundColor: palette.ink,
                            disabledForegroundColor: palette.inkSecondary,
                            backgroundColor: palette.ink.withValues(
                              alpha: 0.06,
                            ),
                            side: BorderSide(
                              color: palette.accent.withValues(alpha: 0.36),
                              width: 0.9,
                            ),
                            minimumSize: const Size(double.infinity, 42),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 14,
                              vertical: 9,
                            ),
                            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(14),
                            ),
                          ),
                          child: Row(
                            mainAxisAlignment: MainAxisAlignment.center,
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              if (rechecking)
                                SizedBox(
                                  width: 15,
                                  height: 15,
                                  child: CircularProgressIndicator(
                                    strokeWidth: 1.8,
                                    color: palette.accent,
                                  ),
                                )
                              else
                                Icon(
                                  Icons.refresh_rounded,
                                  size: 17,
                                  color: palette.accent,
                                ),
                              const SizedBox(width: 7),
                              Flexible(
                                child: Text(
                                  rechecking
                                      ? s.modelGuideRecheckingBtn
                                      : s.modelGuideRecheckBtn,
                                  textAlign: TextAlign.center,
                                  style: const TextStyle(
                                    fontSize: 13,
                                    fontWeight: FontWeight.w500,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 4),
                        TextButton(
                          key: const Key('model_guide_copy_url_btn'),
                          onPressed: onCopyLink,
                          style: TextButton.styleFrom(
                            foregroundColor: palette.inkSecondary,
                            minimumSize: const Size(double.infinity, 36),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 12,
                              vertical: 6,
                            ),
                            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(12),
                            ),
                          ),
                          child: Row(
                            mainAxisAlignment: MainAxisAlignment.center,
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(
                                Icons.copy_rounded,
                                size: 15,
                                color: palette.inkSecondary,
                              ),
                              const SizedBox(width: 6),
                              Flexible(
                                child: Text(
                                  s.modelGuideCopyLinkBtn,
                                  textAlign: TextAlign.center,
                                  style: const TextStyle(
                                    fontSize: 12.5,
                                    fontWeight: FontWeight.w500,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}

class _SpecField extends StatelessWidget {
  const _SpecField({
    required this.label,
    required this.value,
    required this.valueKey,
    required this.palette,
    this.accentValue = false,
    this.technical = false,
  });

  final String label;
  final String value;
  final Key valueKey;
  final MorandiPalette palette;
  final bool accentValue;
  final bool technical;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label,
          style: TextStyle(
            color: palette.inkSecondary.withValues(alpha: 0.85),
            fontSize: 11,
            letterSpacing: 0.2,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          value,
          key: valueKey,
          style: TextStyle(
            color: accentValue ? palette.accent : palette.ink,
            fontSize: technical ? 12.5 : 13.0,
            fontWeight: FontWeight.w600,
            fontFeatures: technical
                ? const [FontFeature.tabularFigures()]
                : null,
            letterSpacing: technical ? 0.1 : -0.1,
            height: 1.3,
          ),
        ),
      ],
    );
  }
}

class _StepRow extends StatelessWidget {
  const _StepRow({
    required this.number,
    required this.text,
    required this.palette,
  });

  final String number;
  final String text;
  final MorandiPalette palette;

  @override
  Widget build(BuildContext context) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Container(
          width: 20,
          height: 20,
          margin: const EdgeInsets.only(top: 1),
          alignment: Alignment.center,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: palette.accent.withValues(alpha: 0.16),
          ),
          child: Text(
            number,
            style: TextStyle(
              color: palette.accent,
              fontSize: 11.5,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
        const SizedBox(width: 9),
        Expanded(
          child: Text(
            text,
            style: TextStyle(
              color: palette.inkSecondary,
              fontSize: 12.5,
              height: 1.4,
            ),
          ),
        ),
      ],
    );
  }
}
