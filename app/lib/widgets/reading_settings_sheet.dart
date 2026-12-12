import 'package:material_ui/material_ui.dart';

import '../models/reading_setup.dart';
import '../theme/morandi_palettes.dart';
import 'sheet_container.dart';

enum ReadingSettingsAction { system, guide }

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
      return SheetContainer(
        tint: palette.surfaceFlat,
        title: '语音设置',
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Material(
              color: accent.withValues(alpha: 0.10),
              borderRadius: BorderRadius.circular(18),
              child: InkWell(
                borderRadius: BorderRadius.circular(18),
                onTap: () => Navigator.pop(ctx, ReadingSettingsAction.system),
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
                              '手机朗读引擎',
                              style: TextStyle(
                                color: palette.ink,
                                fontSize: 16,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                          if (setup.enabled == true)
                            Icon(Icons.check_rounded, size: 17, color: accent),
                          Text(
                            switch (setup.enabled) {
                              true => '已设置',
                              false => '选择引擎',
                              null => '重新检测',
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
                          true => '当前使用 Bellbird',
                          false => '选择 Bellbird，在阅读应用中听书',
                          null => '暂时无法确认系统使用的朗读引擎',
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
                    Navigator.pop(ctx, ReadingSettingsAction.guide),
                style: TextButton.styleFrom(foregroundColor: accent),
                icon: const Icon(Icons.help_outline_rounded, size: 16),
                label: const Text('查看设置步骤'),
              ),
            ),
            Divider(height: 24, color: sheetInk.withValues(alpha: 0.10)),
            const Padding(
              padding: EdgeInsets.only(top: 4, bottom: 12),
              child: Text(
                '锁屏后朗读中断？',
                style: TextStyle(color: sheetMuted, fontSize: 13),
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
                style: TextStyle(color: sheetMuted, fontSize: 11.5),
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
      ('找到「首选引擎」', '在手机的「文字转语音」设置中查找'),
    ('选择 Bellbird', '按系统提示确认，返回这里查看结果'),
    ('回到阅读应用', '在朗读设置中选择系统语音'),
  ];
  return showModalBottomSheet<bool>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) => SheetContainer(
      tint: palette.surfaceFlat,
      title: failed
          ? '无法打开设置'
          : manual
          ? '手动查找朗读设置'
          : '让手机用 Bellbird 朗读',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            failed
                ? '可以按以下步骤手动设置，或重新尝试。'
                : manual
                ? '未能直达朗读设置，请在系统设置中搜索。'
                : '支持系统语音的应用可使用当前音色。',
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
