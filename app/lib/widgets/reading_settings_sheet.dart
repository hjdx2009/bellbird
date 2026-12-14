import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/prosody_models.dart';
import '../models/reading_setup.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import 'sheet_container.dart';

const String kBellbirdDisplayVersion = String.fromEnvironment(
  'BELLBIRD_VERSION',
  defaultValue: 'v0.2.0',
);

enum ReadingSettingsAction { system, guide }

Future<ReadingSettingsAction?> showReadingSettings({
  required BuildContext context,
  required MorandiPalette palette,
  required ReadingSetup setup,
  required Future<bool> Function() openBattery,
  required Future<bool> Function() openAutoStart,
  VoicePlatformBridge? bridge,
  AppLanguageController? languageController,
  ValueChanged<AppLanguage>? onSelectLanguage,
}) {
  return showModalBottomSheet<ReadingSettingsAction>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) {
      Widget buildSheet(BuildContext sheetCtx) {
        final s = AppStrings.of(sheetCtx);
        final activeLang =
            AppLanguageScope.maybeOf(sheetCtx)?.preference ??
            languageController?.preference ??
            AppLanguage.system;

        Future<void> openHelp(Future<bool> Function() launch) async {
          if (!await launch() && sheetCtx.mounted) {
            Navigator.pop(sheetCtx);
            ScaffoldMessenger.of(context).showSnackBar(
              SnackBar(content: Text(s.openAppInfoFallbackSnack)),
            );
          }
        }

        final accent = palette.accent;
        return SheetContainer(
          tint: palette.surfaceFlat,
          title: s.voiceSettingsTitle,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Material(
                color: accent.withValues(alpha: 0.10),
                borderRadius: BorderRadius.circular(18),
                child: InkWell(
                  borderRadius: BorderRadius.circular(18),
                  onTap: () =>
                      Navigator.pop(sheetCtx, ReadingSettingsAction.system),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 16,
                      vertical: 17,
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Expanded(
                              child: Text(
                                s.systemTtsEngineTitle,
                                style: TextStyle(
                                  color: palette.ink,
                                  fontSize: 16,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ),
                            if (setup.enabled == true)
                              Icon(
                                Icons.check_rounded,
                                size: 17,
                                color: accent,
                              ),
                            Text(
                              switch (setup.enabled) {
                                true => s.systemTtsEnabledShort,
                                false => s.systemTtsSelectAction,
                                null => s.systemTtsRecheckAction,
                              },
                              style: TextStyle(
                                color: accent,
                                fontSize: 13,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                            const SizedBox(width: 3),
                            Icon(
                              Icons.chevron_right_rounded,
                              size: 18,
                              color: accent,
                            ),
                          ],
                        ),
                        const SizedBox(height: 6),
                        Text(
                          switch (setup.enabled) {
                            true => s.systemTtsSubtitleEnabled,
                            false => s.systemTtsSubtitleDisabled,
                            null => s.systemTtsSubtitleUnknown,
                          },
                          style: TextStyle(
                            color: palette.inkSecondary,
                            fontSize: 13,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
              Align(
                alignment: Alignment.centerLeft,
                child: TextButton.icon(
                  onPressed: () =>
                      Navigator.pop(sheetCtx, ReadingSettingsAction.guide),
                  style: TextButton.styleFrom(foregroundColor: accent),
                  icon: const Icon(Icons.help_outline_rounded, size: 16),
                  label: Text(s.viewSetupSteps),
                ),
              ),
              if (bridge != null) ...[
                Divider(height: 20, color: sheetInk.withValues(alpha: 0.10)),
                _ProsodySettingsCard(
                  bridge: bridge,
                  accent: accent,
                  ink: palette.ink,
                  inkSecondary: palette.inkSecondary,
                ),
              ],
              Divider(height: 20, color: sheetInk.withValues(alpha: 0.10)),
              Padding(
                padding: const EdgeInsets.only(top: 2, bottom: 10),
                child: Text(
                  s.lockScreenSectionTitle,
                  style: const TextStyle(color: sheetMuted, fontSize: 13),
                ),
              ),
              _SettingsRow(
                icon: Icons.battery_charging_full_rounded,
                title: s.batterySettingsTitle,
                subtitle: s.batterySettingsSubtitle,
                accent: accent,
                onTap: () => openHelp(openBattery),
              ),
              if (setup.autoStart) ...[
                const SizedBox(height: 9),
                _SettingsRow(
                  icon: Icons.power_settings_new_rounded,
                  title: s.autoStartTitle,
                  subtitle: s.autoStartSubtitle,
                  accent: accent,
                  onTap: () => openHelp(openAutoStart),
                ),
              ],
              if (onSelectLanguage != null) ...[
                Divider(height: 20, color: sheetInk.withValues(alpha: 0.10)),
                _LanguageSwitcherCard(
                  selected: activeLang,
                  accent: accent,
                  onSelect: onSelectLanguage,
                ),
              ],
              const SizedBox(height: 16),
              const Center(
                child: Text(
                  'Bellbird $kBellbirdDisplayVersion',
                  style: TextStyle(color: sheetMuted, fontSize: 11.5),
                ),
              ),
            ],
          ),
        );
      }

      if (languageController == null) return buildSheet(ctx);
      return AppLanguageScope(
        controller: languageController,
        child: Builder(builder: buildSheet),
      );
    },
  );
}

/// True only after an explicit tap. Dismissing the sheet never opens Android.
Future<bool?> showReadingGuide({
  required BuildContext context,
  required MorandiPalette palette,
  SettingsDestination? fallback,
  AppLanguageController? languageController,
}) {
  final failed = fallback == SettingsDestination.failed;
  final manual = fallback == SettingsDestination.manual;
  return showModalBottomSheet<bool>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) {
      Widget buildGuide(BuildContext guideCtx) {
        final s = AppStrings.of(guideCtx);
        final steps = [
          if (failed || manual)
            (s.guideStepSearchTitle, s.guideStepSearchDesc)
          else
            (s.guideStepPreferredTitle, s.guideStepPreferredDesc),
          (s.guideStepSelectTitle, s.guideStepSelectDesc),
          (s.guideStepReaderTitle, s.guideStepReaderDesc),
        ];
        return SheetContainer(
          tint: palette.surfaceFlat,
          title: failed
              ? s.guideTitleFailed
              : manual
              ? s.guideTitleManual
              : s.guideTitleDefault,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                failed
                    ? s.guideSubtitleFailed
                    : manual
                    ? s.guideSubtitleManual
                    : s.guideSubtitleDefault,
                style: const TextStyle(color: sheetMuted, fontSize: 14),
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
                                color: sheetInk,
                                fontSize: 16,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                            const SizedBox(height: 3),
                            Text(
                              step.$2,
                              style: const TextStyle(
                                color: sheetMuted,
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
                onPressed: () => Navigator.pop(guideCtx, true),
                child: Text(
                  failed
                      ? s.retry
                      : manual
                      ? s.guideActionManual
                      : s.guideActionDefault,
                ),
              ),
            ],
          ),
        );
      }

      if (languageController == null) return buildGuide(ctx);
      return AppLanguageScope(
        controller: languageController,
        child: Builder(builder: buildGuide),
      );
    },
  );
}

class _LanguageSwitcherCard extends StatelessWidget {
  const _LanguageSwitcherCard({
    required this.selected,
    required this.accent,
    required this.onSelect,
  });

  final AppLanguage selected;
  final Color accent;
  final ValueChanged<AppLanguage> onSelect;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final options = [
      (AppLanguage.system, s.languageSystemLabel, 'language_option_system'),
      (AppLanguage.en, 'English', 'language_option_en'),
      (AppLanguage.zh, '简体中文', 'language_option_zh'),
    ];
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Padding(
          padding: const EdgeInsets.only(top: 4, bottom: 10),
          child: Row(
            children: [
              Icon(Icons.translate_rounded, size: 15, color: sheetMuted),
              const SizedBox(width: 6),
              Text(
                s.languageSectionTitle,
                style: const TextStyle(color: sheetMuted, fontSize: 13),
              ),
            ],
          ),
        ),
        Container(
          key: const Key('language_switcher'),
          padding: const EdgeInsets.all(4),
          decoration: BoxDecoration(
            color: sheetCardBg,
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: sheetInk.withValues(alpha: 0.07)),
          ),
          child: Row(
            children: [
              for (final (lang, label, keyName) in options)
                Expanded(
                  child: Semantics(
                    selected: selected == lang,
                    button: true,
                    child: Material(
                      color: selected == lang
                          ? accent.withValues(alpha: 0.18)
                          : Colors.transparent,
                      borderRadius: BorderRadius.circular(10),
                      child: InkWell(
                        key: Key(keyName),
                        borderRadius: BorderRadius.circular(10),
                        onTap: () => onSelect(lang),
                        child: Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 6,
                            vertical: 9,
                          ),
                          child: Center(
                            child: FittedBox(
                              fit: BoxFit.scaleDown,
                              child: Text(
                                label,
                                maxLines: 1,
                                style: TextStyle(
                                  color: selected == lang
                                      ? accent
                                      : sheetMuted,
                                  fontSize: 13,
                                  fontWeight: selected == lang
                                      ? FontWeight.w600
                                      : FontWeight.w400,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ),
      ],
    );
  }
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
      color: sheetCardBg,
      borderRadius: BorderRadius.circular(15),
      child: InkWell(
        borderRadius: BorderRadius.circular(15),
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 13),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(15),
            border: Border.all(color: sheetInk.withValues(alpha: 0.07)),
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
                        color: sheetInk,
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      subtitle,
                      style: const TextStyle(color: sheetMuted, fontSize: 12),
                    ),
                  ],
                ),
              ),
              Icon(
                Icons.chevron_right_rounded,
                size: 20,
                color: sheetMuted.withValues(alpha: 0.75),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ProsodySettingsCard extends StatefulWidget {
  const _ProsodySettingsCard({
    required this.bridge,
    required this.accent,
    required this.ink,
    required this.inkSecondary,
  });

  final VoicePlatformBridge bridge;
  final Color accent;
  final Color ink;
  final Color inkSecondary;

  @override
  State<_ProsodySettingsCard> createState() => _ProsodySettingsCardState();
}

class _ProsodySettingsCardState extends State<_ProsodySettingsCard> {
  ProsodyStatus _status = const ProsodyStatus();
  bool _busy = false;
  String? _message;
  int _reqSeq = 0;

  @override
  void initState() {
    super.initState();
    _refresh();
  }

  Future<void> _refresh() async {
    final seq = ++_reqSeq;
    final st = await widget.bridge.getProsodyStatus();
    if (!mounted || seq != _reqSeq) return;
    setState(() {
      _status = st;
      if (st.lastError != null && st.lastError!.isNotEmpty) {
        _message = st.lastError;
      }
    });
  }

  Future<void> _applyConfig({
    required int mode,
    required int intensity,
    String? modelPath,
  }) async {
    final seq = ++_reqSeq;
    setState(() {
      _busy = true;
      _message = null;
    });
    final st = await widget.bridge.setProsodyConfig(
      mode: mode,
      intensity: intensity,
      modelPath: modelPath,
    );
    if (!mounted || seq != _reqSeq) return;
    setState(() {
      _busy = false;
      _status = st;
      _message = st.lastError;
    });
  }

  Future<void> _importModel() async {
    final seq = ++_reqSeq;
    final s = AppStrings.of(context);
    setState(() {
      _busy = true;
      _message = s.prosodyImportingMsg;
    });
    final res = await widget.bridge.importProsodyModel();
    if (!mounted || seq != _reqSeq) return;
    final currentStrings = AppStrings.of(context);
    setState(() {
      _busy = false;
      if (res.status != null) {
        _status = res.status!;
      }
      if (res.cancelled) {
        _message = null;
      } else if (!res.ok) {
        _message = res.error ?? currentStrings.prosodyImportFailed;
      } else {
        _message = currentStrings.prosodyImportSuccess;
      }
    });
  }

  Future<void> _deleteModel(ProsodyModelItem item) async {
    final seq = ++_reqSeq;
    setState(() {
      _busy = true;
      _message = null;
    });
    final res = await widget.bridge.deleteProsodyModel(item.path);
    if (!mounted || seq != _reqSeq) return;
    final s = AppStrings.of(context);
    setState(() {
      _busy = false;
      if (res.status != null) {
        _status = res.status!;
      }
      if (!res.ok) {
        _message = res.error ?? s.prosodyDeleteFailed;
      }
    });
  }

  String _stateBadge(AppStrings s) {
    if (_busy) return s.prosodyBusy;
    if (_status.state == 'error') return s.prosodyError;
    if (_status.state == 'unloading') return s.prosodyUnloading;
    if (!_status.isEnabled) return s.prosodyOff;
    if (_status.mode == 1) return s.prosodyRulesReady;
    return switch (_status.state) {
      'ready' => s.prosodyAiReady,
      'loading' => s.prosodyLoading,
      _ => _status.models.isEmpty ? s.prosodyImportNeeded : s.prosodyPending,
    };
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final enabled = _status.isEnabled;
    final accent = widget.accent;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: sheetInk.withValues(alpha: 0.04),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Wrap(
                      spacing: 8,
                      runSpacing: 2,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: [
                        Text(
                          s.prosodyTitle,
                          style: const TextStyle(
                            color: sheetInk,
                            fontSize: 15,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        Text(
                          _stateBadge(s),
                          style: TextStyle(
                            color: accent,
                            fontSize: 11.5,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 2),
                    Text(
                      s.prosodySubtitle,
                      style: const TextStyle(color: sheetMuted, fontSize: 12),
                    ),
                  ],
                ),
              ),
              Switch(
                value: enabled,
                activeTrackColor: accent.withValues(alpha: 0.45),
                activeThumbColor: accent,
                onChanged: _busy
                    ? null
                    : (on) {
                        final targetMode = on
                            ? (_status.models.isNotEmpty ? 2 : 1)
                            : 0;
                        _applyConfig(
                          mode: targetMode,
                          intensity: _status.intensity,
                          modelPath: _status.selectedModelPath,
                        );
                      },
              ),
            ],
          ),
          if (enabled) ...[
            const SizedBox(height: 10),
            Wrap(
              spacing: 6,
              runSpacing: 6,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                _modeChip(s.prosodyModeAi, 2, accent),
                _modeChip(s.prosodyModeRules, 1, accent),
                for (final (idx, label) in [
                  (0, s.prosodyIntensitySubtle),
                  (1, s.prosodyIntensityStandard),
                  (2, s.prosodyIntensityDramatic),
                ])
                  _intensityChip(label, idx, accent),
              ],
            ),
            if (_status.mode == 2) ...[
              const SizedBox(height: 10),
              if (_status.models.isEmpty)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 6),
                  child: Text(
                    s.prosodyNoModelHint,
                    style: const TextStyle(color: sheetMuted, fontSize: 12),
                  ),
                )
              else
                for (final item in _status.models)
                  _buildModelRow(item, accent, s),
              const SizedBox(height: 4),
              Align(
                alignment: Alignment.centerLeft,
                child: TextButton.icon(
                  onPressed: _busy ? null : _importModel,
                  style: TextButton.styleFrom(
                    foregroundColor: accent,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 4,
                    ),
                  ),
                  icon: const Icon(Icons.file_upload_outlined, size: 17),
                  label: Text(
                    s.prosodyImportButton,
                    style: const TextStyle(fontSize: 12.5),
                  ),
                ),
              ),
            ],
          ],
          if (_message != null && _message!.isNotEmpty)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text(
                _message!,
                style: TextStyle(
                  color: _status.lastError != null
                      ? const Color(0xFFB44C43)
                      : sheetMuted,
                  fontSize: 11.5,
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _modeChip(String label, int mode, Color accent) {
    final selected = _status.mode == mode;
    return InkWell(
      borderRadius: BorderRadius.circular(10),
      onTap: _busy || selected
          ? null
          : () => _applyConfig(
                mode: mode,
                intensity: _status.intensity,
                modelPath: _status.selectedModelPath,
              ),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
        decoration: BoxDecoration(
          color: selected
              ? accent.withValues(alpha: 0.16)
              : sheetInk.withValues(alpha: 0.05),
          borderRadius: BorderRadius.circular(10),
        ),
        child: Text(
          label,
          style: TextStyle(
            color: selected ? accent : sheetMuted,
            fontSize: 12,
            fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
          ),
        ),
      ),
    );
  }

  Widget _intensityChip(String label, int intensity, Color accent) {
    final selected = _status.intensity == intensity;
    return InkWell(
      borderRadius: BorderRadius.circular(8),
      onTap: _busy || selected
          ? null
          : () => _applyConfig(
                mode: _status.mode,
                intensity: intensity,
                modelPath: _status.selectedModelPath,
              ),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 4),
        decoration: BoxDecoration(
          color: selected
              ? accent.withValues(alpha: 0.16)
              : Colors.transparent,
          borderRadius: BorderRadius.circular(8),
        ),
        child: Text(
          label,
          style: TextStyle(
            color: selected ? accent : sheetMuted,
            fontSize: 11.5,
            fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
          ),
        ),
      ),
    );
  }

  Widget _buildModelRow(ProsodyModelItem item, Color accent, AppStrings s) {
    final isSelected = _status.selectedModelPath == item.path;
    final isLoadedReady = _status.activePath == item.path && _status.state == 'ready';
    // Allow tapping even the selected row when it is NOT ready (e.g. failed load -> retry).
    final disableTap = _busy || isLoadedReady;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 3),
      child: InkWell(
        borderRadius: BorderRadius.circular(10),
        onTap: disableTap
            ? null
            : () => _applyConfig(
                  mode: 2,
                  intensity: _status.intensity,
                  modelPath: item.path,
                ),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
          decoration: BoxDecoration(
            color: (isSelected || isLoadedReady)
                ? accent.withValues(alpha: 0.10)
                : sheetInk.withValues(alpha: 0.03),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Row(
            children: [
              Icon(
                isLoadedReady
                    ? Icons.radio_button_checked_rounded
                    : isSelected
                        ? Icons.error_outline_rounded
                        : Icons.radio_button_unchecked_rounded,
                size: 17,
                color: isLoadedReady
                    ? accent
                    : isSelected
                        ? const Color(0xFFB44C43)
                        : sheetMuted,
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      s.prosodyModelDisplayName(item.displayName),
                      style: const TextStyle(
                        color: sheetInk,
                        fontSize: 13,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                    Text(
                      s.prosodyModelMeta(
                        item.quant,
                        item.sizeLabel,
                        item.labelCount,
                      ),
                      style: const TextStyle(color: sheetMuted, fontSize: 11),
                    ),
                  ],
                ),
              ),
              if (item.removable)
                IconButton(
                  icon: Icon(
                    Icons.delete_outline_rounded,
                    size: 18,
                    color: sheetMuted.withValues(alpha: 0.8),
                  ),
                  visualDensity: VisualDensity.compact,
                  onPressed: _busy ? null : () => _deleteModel(item),
                ),
            ],
          ),
        ),
      ),
    );
  }
}
