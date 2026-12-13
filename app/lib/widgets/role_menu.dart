import 'package:material_ui/material_ui.dart';

import '../models/voice_models.dart';
import 'sheet_container.dart';

enum RoleAction { edit, duplicate, delete }

Future<RoleAction?> showRoleMenu(BuildContext context, VoiceItem voice) =>
    showModalBottomSheet<RoleAction>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (context) => SheetContainer(
        tint: voice.palette.surfaceFlat,
        title: voice.title,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              voice.style!.prompt.isEmpty ? '沿用原声' : voice.style!.prompt,
              style: const TextStyle(color: sheetMuted),
            ),
            const SizedBox(height: 16),
            for (final (action, label, icon) in [
              (RoleAction.edit, '编辑角色', Icons.edit_outlined),
              (RoleAction.duplicate, '复制为新角色', Icons.copy_rounded),
              (RoleAction.delete, '删除角色', Icons.delete_outline_rounded),
            ]) ...[
              Divider(height: 1, color: sheetInk.withValues(alpha: .1)),
              Material(
                color: Colors.transparent,
                child: ListTile(
                  contentPadding: EdgeInsets.zero,
                  leading: Icon(icon, size: 20),
                  textColor: action == RoleAction.delete
                      ? const Color(0xfff5b9ad)
                      : sheetInk,
                  iconColor: action == RoleAction.delete
                      ? const Color(0xfff5b9ad)
                      : sheetInk,
                  title: Text(label),
                  onTap: () => Navigator.pop(context, action),
                ),
              ),
            ],
          ],
        ),
      ),
    );

Future<bool> confirmRoleDeletion(
  BuildContext context,
  VoiceItem item,
  bool active,
) async =>
    await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text('删除「${item.title}」？'),
        content: Text(active ? '将切回「标准自然」。删除后无法恢复。' : '删除后无法恢复。'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('取消'),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('删除'),
          ),
        ],
      ),
    ) ??
    false;
