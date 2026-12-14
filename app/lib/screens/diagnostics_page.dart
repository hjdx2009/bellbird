import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/sheet_container.dart';

class DiagnosticsPage extends StatefulWidget {
  const DiagnosticsPage({
    super.key,
    required this.bridge,
    required this.palette,
  });

  final VoicePlatformBridge bridge;
  final MorandiPalette palette;

  @override
  State<DiagnosticsPage> createState() => _DiagnosticsPageState();
}

class _DiagnosticsPageState extends State<DiagnosticsPage> {
  // Retain exactly what was previewed, including across language changes.
  late Future<String?> _snapshot = widget.bridge.getDiagnosticReport();

  Future<void> _copy(String report) async {
    try {
      await Clipboard.setData(ClipboardData(text: report));
      if (mounted) _notify(AppStrings.of(context).reportCopied);
    } on Exception {
      if (mounted) _notify(AppStrings.of(context).copyFailed);
    }
  }

  Future<void> _openIssue() async {
    final opened = await widget.bridge.openExternalUrl(
      'https://github.com/keanji-x/bellbird/issues/new',
    );
    if (!opened && mounted) _notify(AppStrings.of(context).issueFailed);
  }

  void _notify(String text) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(text)));
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final palette = widget.palette;
    final background = Color.lerp(sheetBg, palette.surfaceFlat, .5);
    return Scaffold(
      backgroundColor: background,
      appBar: AppBar(
        backgroundColor: background,
        foregroundColor: sheetInk,
        surfaceTintColor: Colors.transparent,
        title: Text(s.diagnostics),
      ),
      body: SafeArea(
        top: false,
        child: FutureBuilder<String?>(
          future: _snapshot,
          builder: (context, state) {
            if (state.connectionState != ConnectionState.done) {
              return const Center(child: CircularProgressIndicator());
            }
            final report = state.data;
            if (report == null || report.isEmpty) {
              return Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      s.reportFailed,
                      style: const TextStyle(color: sheetInk),
                    ),
                    TextButton(
                      onPressed: () => setState(() {
                        _snapshot = widget.bridge.getDiagnosticReport();
                      }),
                      child: Text(
                        s.retry,
                        style: TextStyle(color: palette.accent),
                      ),
                    ),
                  ],
                ),
              );
            }
            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Expanded(
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.fromLTRB(20, 12, 20, 20),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Row(
                          children: [
                            Icon(
                              Icons.lock_outline_rounded,
                              size: 18,
                              color: palette.accent,
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                s.localOnly,
                                style: TextStyle(
                                  fontWeight: FontWeight.w600,
                                  color: palette.accent,
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        Text(
                          s.diagnosticsPrivacy,
                          style: const TextStyle(color: sheetInk, height: 1.45),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          s.diagnosticsClipboard,
                          style: const TextStyle(
                            color: sheetMuted,
                            fontSize: 13,
                            height: 1.45,
                          ),
                        ),
                        const SizedBox(height: 18),
                        Container(
                          padding: const EdgeInsets.all(14),
                          decoration: BoxDecoration(
                            color: sheetBg.withValues(alpha: .6),
                            borderRadius: BorderRadius.circular(16),
                          ),
                          child: Text(
                            report,
                            style: const TextStyle(
                              fontFamily: 'monospace',
                              color: sheetInk,
                              fontSize: 12.5,
                              height: 1.55,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.fromLTRB(20, 12, 20, 0),
                  child: FilledButton.icon(
                    onPressed: () => _copy(report),
                    style: FilledButton.styleFrom(
                      backgroundColor: palette.accent,
                      foregroundColor: sheetBg,
                      minimumSize: const Size(0, 48),
                    ),
                    icon: const Icon(Icons.copy_rounded, size: 18),
                    label: Text(s.copyReport),
                  ),
                ),
                TextButton.icon(
                  onPressed: _openIssue,
                  style: TextButton.styleFrom(foregroundColor: sheetMuted),
                  icon: const Icon(Icons.open_in_new_rounded, size: 16),
                  label: Text(s.openIssue),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}
