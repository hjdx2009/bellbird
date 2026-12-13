import 'package:material_ui/material_ui.dart';

import '../models/prosody_models.dart';
import '../models/reading_setup.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import 'sheet_container.dart';

enum ReadingSettingsAction { system, guide }

Future<ReadingSettingsAction?> showReadingSettings({
  required BuildContext context,
  required MorandiPalette palette,
  required ReadingSetup setup,
  required Future<bool> Function() openBattery,
  required Future<bool> Function() openAutoStart,
  VoicePlatformBridge? bridge,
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
            if (bridge != null) ...[
              Divider(height: 24, color: sheetInk.withValues(alpha: 0.10)),
              _ProsodySettingsCard(
                bridge: bridge,
                accent: accent,
                ink: palette.ink,
                inkSecondary: palette.inkSecondary,
              ),
            ],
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
    setState(() {
      _busy = true;
      _message = '正在校验并导入模型…';
    });
    final res = await widget.bridge.importProsodyModel();
    if (!mounted || seq != _reqSeq) return;
    setState(() {
      _busy = false;
      if (res.status != null) {
        _status = res.status!;
      }
      if (res.cancelled) {
        _message = null;
      } else if (!res.ok) {
        _message = res.error ?? '导入失败';
      } else {
        _message = '模型已导入并通过校验';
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
    setState(() {
      _busy = false;
      if (res.status != null) {
        _status = res.status!;
      }
      if (!res.ok) {
        _message = res.error ?? '删除失败';
      }
    });
  }

  String _stateBadge() {
    if (_busy) return '处理中…';
    if (_status.state == 'error') return '加载异常';
    if (_status.state == 'unloading') return '正在释放内存…';
    if (!_status.isEnabled) return '已关闭（零占用）';
    if (_status.mode == 1) return '轻量规则就绪';
    return switch (_status.state) {
      'ready' => 'AI 导演就绪',
      'loading' => '正在加载…',
      _ => _status.models.isEmpty ? '请导入导演模型' : '待加载',
    };
  }

  @override
  Widget build(BuildContext context) {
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
                        const Text(
                          '智能情感朗读',
                          style: TextStyle(
                            color: sheetInk,
                            fontSize: 15,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        Text(
                          _stateBadge(),
                          style: TextStyle(
                            color: accent,
                            fontSize: 11.5,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 2),
                    const Text(
                      '逐句自动识别小说语气与停顿，关闭即释放全部内存',
                      style: TextStyle(color: sheetMuted, fontSize: 12),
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
                _modeChip('AI 模型', 2, accent),
                _modeChip('轻量规则 (0MB)', 1, accent),
                for (final (idx, label) in const [
                  (0, '克制'),
                  (1, '标准'),
                  (2, '戏剧'),
                ])
                  _intensityChip(label, idx, accent),
              ],
            ),
            if (_status.mode == 2) ...[
              const SizedBox(height: 10),
              if (_status.models.isEmpty)
                const Padding(
                  padding: EdgeInsets.symmetric(vertical: 6),
                  child: Text(
                    '尚未安装导演模型（.qtts），可点击下方导入本地模型，或切换至「轻量规则」。',
                    style: TextStyle(color: sheetMuted, fontSize: 12),
                  ),
                )
              else
                for (final item in _status.models)
                  _buildModelRow(item, accent),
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
                  label: const Text(
                    '导入 / 替换导演模型 (.qtts)',
                    style: TextStyle(fontSize: 12.5),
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

  Widget _buildModelRow(ProsodyModelItem item, Color accent) {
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
                      item.displayName,
                      style: const TextStyle(
                        color: sheetInk,
                        fontSize: 13,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                    Text(
                      '${item.quant.toUpperCase()} · ${item.sizeLabel} · ${item.labelCount} 类语气',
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
