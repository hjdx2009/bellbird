import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import '../models/diagnostic_snapshot.dart';
import '../models/voice_models.dart';

/// User-selectable UI language preference persisted in platform preferences.
enum AppLanguage {
  system('system'),
  en('en'),
  zh('zh');

  const AppLanguage(this.storageKey);

  final String storageKey;

  static AppLanguage fromStorageKey(String? raw) =>
      switch (raw?.trim().toLowerCase()) {
        'en' => AppLanguage.en,
        'zh' => AppLanguage.zh,
        _ => AppLanguage.system,
      };
}

/// Reactive controller holding the user's selected UI language preference.
class AppLanguageController extends ChangeNotifier {
  AppLanguageController([AppLanguage initial = AppLanguage.system])
    : _preference = initial;

  AppLanguage _preference;

  AppLanguage get preference => _preference;

  Locale? get localeOverride => switch (_preference) {
    AppLanguage.en => const Locale('en'),
    AppLanguage.zh => const Locale('zh'),
    AppLanguage.system => null,
  };

  void setPreference(AppLanguage next) {
    if (_preference == next) return;
    _preference = next;
    notifyListeners();
  }
}

/// Propagates [AppLanguageController] to pages, sheets, and pushed routes.
class AppLanguageScope extends InheritedNotifier<AppLanguageController> {
  const AppLanguageScope({
    super.key,
    required AppLanguageController controller,
    required super.child,
  }) : super(notifier: controller);

  static AppLanguageController? maybeOf(BuildContext context) => context
      .dependOnInheritedWidgetOfExactType<AppLanguageScope>()
      ?.notifier;

  static AppLanguageController of(BuildContext context) {
    final controller = maybeOf(context);
    assert(controller != null, 'No AppLanguageScope found in context');
    return controller!;
  }
}

class _AppStringsDelegate extends LocalizationsDelegate<AppStrings> {
  const _AppStringsDelegate();

  @override
  bool isSupported(Locale locale) =>
      locale.languageCode == 'en' || locale.languageCode == 'zh';

  @override
  Future<AppStrings> load(Locale locale) => SynchronousFuture<AppStrings>(
    AppStrings.isChineseLocale(locale) ? AppStrings.zh : AppStrings.en,
  );

  @override
  bool shouldReload(_AppStringsDelegate old) => false;
}

/// Lightweight Chinese / English localization catalog for Bellbird.
///
/// Follows the same locale rule as Bellbird-Detect:
/// any `zh*` system locale resolves to Simplified Chinese; all other locales
/// resolve to English by default.
class AppStrings {
  const AppStrings._({required this.isZh});

  static const AppStrings en = AppStrings._(isZh: false);
  static const AppStrings zh = AppStrings._(isZh: true);

  static const List<Locale> supportedLocales = [Locale('en'), Locale('zh')];

  static const LocalizationsDelegate<AppStrings> delegate =
      _AppStringsDelegate();

  static List<LocalizationsDelegate<dynamic>> get localizationsDelegates => [
    delegate,
    ...GlobalMaterialLocalizations.delegates,
  ];

  final bool isZh;

  static bool isChineseLocale(Locale? locale) =>
      locale != null && locale.languageCode.toLowerCase() == 'zh';

  /// Resolve system locale list: primary `zh*` -> Simplified Chinese;
  /// everything else -> English.
  static Locale resolveLocale(
    List<Locale>? locales,
    Iterable<Locale> supported,
  ) {
    final primary = (locales != null && locales.isNotEmpty)
        ? locales.first
        : null;
    return isChineseLocale(primary) ? const Locale('zh') : const Locale('en');
  }

  static AppStrings fromPreference(
    AppLanguage preference, {
    Locale? systemLocale,
  }) => switch (preference) {
    AppLanguage.zh => zh,
    AppLanguage.en => en,
    AppLanguage.system => isChineseLocale(systemLocale) ? zh : en,
  };

  static AppStrings of(BuildContext context) {
    final controller = AppLanguageScope.maybeOf(context);
    final pref = controller?.preference ?? AppLanguage.system;
    if (pref == AppLanguage.zh) return zh;
    if (pref == AppLanguage.en) return en;

    final localized = Localizations.of<AppStrings>(context, AppStrings);
    if (localized != null) return localized;

    final locale = Localizations.maybeLocaleOf(context);
    if (locale != null && isChineseLocale(locale)) return zh;

    final platformLocale = View.maybeOf(context)?.platformDispatcher.locale;
    if (isChineseLocale(platformLocale)) return zh;
    return en;
  }

  /// Localized display title for built-in voices and style presets.
  /// Custom user-named roles always preserve the user's exact name.
  String voiceTitle(VoiceItem voice) {
    if (voice.style?.custom == true) return voice.title;
    if (isZh) return voice.title;
    return switch (voice.voiceId) {
      'natural' => 'Natural',
      'brisk' => 'Brisk',
      'fast_crisp' => 'Fast & Crisp',
      'calm_low' => 'Calm & Deep',
      'warm_gentle' => 'Warm & Gentle',
      'zh_story_warm' => 'Warm Storyteller',
      'zh_narrator_calm' => 'Calm Narrator',
      'zh_youth_clear' => 'Clear Youth',
      'zh_night_soft' => 'Soft Night',
      _ => voice.title,
    };
  }

  String newRoleName(int index) => isZh ? '新角色 $index' : 'New Role $index';

  String copyRoleName(String original) {
    if (isZh) {
      return '${String.fromCharCodes(original.runes.take(20))} 副本';
    }
    return '${String.fromCharCodes(original.runes.take(19))} Copy';
  }

  String get customPassageTitle => isZh ? '自定义试听' : 'Custom Excerpt';

  // --- Voice Header ---
  String get npuActiveTooltip =>
      isZh ? '当前引擎使用 NPU 加速' : 'Engine accelerated by NPU';
  String get cpuActiveTooltip => isZh ? '当前引擎使用 CPU' : 'Engine running on CPU';
  String get systemSettingsTooltip =>
      isZh ? '系统语音与息屏设置' : 'Voice & system settings';
  String get chooseRoleHint => isZh ? '选择角色' : 'Choose role';
  String get chooseVoiceHint => isZh ? '选择音色' : 'Choose voice';

  // --- Home & Player Controls ---
  String get missingModelDefaultError =>
      isZh ? '未找到内置模型文件（.qtts）' : 'No built-in model (.qtts) found';

  String localizeEngineError(String? raw) {
    final trimmed = raw?.trim() ?? '';
    if (trimmed.isEmpty) return missingModelDefaultError;
    if (isZh) return trimmed;
    if (trimmed.contains('未找到内置模型文件') || trimmed.contains('未找到模型文件')) {
      return missingModelDefaultError;
    }
    return trimmed;
  }

  String missingModelNotice(String? rawError) {
    final msg = localizeEngineError(rawError);
    return isZh
        ? '$msg · 请安装含模型版本或放入 models/ 目录'
        : '$msg · Install a model build or place .qtts in models/';
  }

  // --- Model Pack Setup Card ---
  String get modelGuideTitle => isZh ? '需要安装模型包' : 'Model Pack Required';
  String get modelGuideIncompatibleHint => isZh
      ? '检测到未匹配的模型包，请安装与本机芯片一致的版本'
      : 'Installed pack does not match this chip — install the pack below';
  String get modelGuideChipLabel => isZh ? '本机芯片' : 'Detected SoC';
  String get modelGuideUnknownChip => isZh ? '未识别芯片' : 'Unrecognized SoC';
  String get modelGuideRecommendedPackLabel =>
      isZh ? '推荐模型包' : 'Recommended Pack';
  String get modelGuideRecommendedDetectLabel =>
      isZh ? '建议先检测' : 'Recommended Tool';
  String get modelGuideStep1Supported => isZh
      ? '前往下载引导页，下载并安装对应模型包'
      : 'Open the download guide and install the matching pack above';
  String get modelGuideStep2Supported => isZh
      ? '装完无桌面图标，回到这里点击「重新检测」即可自动识别'
      : 'No launcher icon after install — return here and tap Recheck';
  String get modelGuideStep1Detect => isZh
      ? '暂未匹配到 NPU 模型包，请先安装 Bellbird-Detect.apk 检测硬件'
      : 'No verified NPU pack for this chip yet — install Bellbird-Detect.apk';
  String get modelGuideStep2Detect => isZh
      ? '安装完可用模型包（无桌面图标）后，回到这里点击「重新检测」'
      : 'After installing a model pack (no launcher icon), tap Recheck here';
  String get modelGuideOpenDownloadBtn =>
      isZh ? '打开下载引导页' : 'Open Download Guide';
  String get modelGuideCopyLinkBtn => isZh ? '复制链接' : 'Copy Link';
  String get modelGuideRecheckBtn =>
      isZh ? '我已安装，重新检测' : 'Installed · Recheck';
  String get modelGuideRecheckingBtn => isZh ? '正在检测…' : 'Checking…';
  String get modelGuideLinkCopiedSnack =>
      isZh ? '已复制下载引导页链接' : 'Download guide link copied';
  String get modelGuideBrowserFallbackSnack => isZh
      ? '未能打开系统浏览器，已复制下载链接'
      : "Couldn't open browser — download link copied";
  String get modelGuideStillMissingSnack => isZh
      ? '仍未检测到可用模型包，请确认已完成安装'
      : 'No compatible model pack found yet. Check your installation.';

  String get preparingVoice => isZh ? '正在准备声音' : 'Preparing voice';
  String get playbackFailed => isZh ? '暂时无法播放' : 'Playback failed';
  String get diagnostics => isZh ? '诊断报告' : 'Diagnostics';
  String get diagnosticsHint => isZh ? '先预览，再决定是否分享' : 'Review before sharing';
  String get localOnly => isZh ? '仅在本机生成' : 'Generated on this device';
  String get diagnosticsPrivacy => isZh
      ? '仅含状态和统计，无正文、音频、音色名或设备标识。不会自动上传。'
      : 'Stats only. No text, audio, voice names or device IDs. No uploads.';
  String get diagnosticsClipboard => isZh
      ? '复制会写入系统剪贴板。打开 GitHub 不会自动填写报告。'
      : 'Copy uses your clipboard. GitHub opens a blank issue. You choose what to paste.';
  String get runSelfCheck => isZh ? '运行 5 秒标准自检' : 'Run 5s Self-Check';
  String get selfCheckRunning => isZh ? '正在自检…' : 'Running…';
  String selfCheckSummary(SelfCheckVerdict verdict) => switch (verdict) {
    SelfCheckVerdict.healthy => isZh ? '标准自检通过' : 'Self-check passed',
    SelfCheckVerdict.subgraphAnomaly =>
      isZh ? '模型计算异常' : 'Model computation anomaly',
    SelfCheckVerdict.anchorFailed || SelfCheckVerdict.anchorContaminated =>
      isZh ? '音色锚点异常' : 'Voice anchor issue',
    SelfCheckVerdict.streamBoundaryArtifact =>
      isZh ? '检测到音频接缝突变' : 'Audio jump at a block boundary',
    SelfCheckVerdict.pcmAnomaly => isZh ? '输出音频异常' : 'Audio output anomaly',
    SelfCheckVerdict.slowOrFallback =>
      isZh ? '合成较慢或使用了回退路径' : 'Slow synthesis or fallback',
    SelfCheckVerdict.engineNotReady => isZh ? '引擎尚未就绪' : 'Engine unavailable',
    SelfCheckVerdict.synthesisFailed || SelfCheckVerdict.incomplete =>
      selfCheckFailed,
  };
  String get selfCheckHint => isZh
      ? '固定公开文本和内置音色。可单独导出自检音频。'
      : 'Fixed public text and built-in voice. Only the test clip can be saved.';
  String get selfCheckFailed => isZh ? '自检未完成，请稍后重试' : 'Check incomplete. Try again later.';
  String get exportSelfCheck => isZh ? '导出自检 WAV' : 'Save test WAV';
  String get selfCheckSaved => isZh ? '已保存自检 WAV' : 'Test WAV saved';
  String get selfCheckSaveFailed => isZh ? '无法保存自检 WAV' : 'Could not save test WAV';
  String get copyReport => isZh ? '复制报告' : 'Copy report';
  String get openIssue => isZh ? '打开 GitHub 议题页' : 'Open GitHub Issues';
  String get reportCopied => isZh ? '报告已复制' : 'Report copied';
  String get reportFailed => isZh ? '暂时无法生成报告' : 'Report unavailable';
  String get copyFailed => isZh ? '复制失败，请重试' : 'Could not copy the report';
  String get issueFailed => isZh ? '无法打开 GitHub' : 'Could not open GitHub';

  String get retry => isZh ? '重试' : 'Retry';
  String get systemTtsEnabledShort => isZh ? '已设置' : 'Enabled';
  String get systemTtsEnabledSemantics =>
      isZh ? '已将 Bellbird 设为手机朗读引擎' : 'Bellbird is set as system TTS engine';
  String get setupPromptEnable => isZh ? '设为手机朗读引擎' : 'Set as system TTS';
  String get setupPromptResume => isZh ? '继续设置朗读引擎' : 'Finish TTS setup';
  String get setupPromptUnknown => isZh ? '未能确认 · 重新检测' : 'Not verified · Recheck';
  String get editAuditionTextTooltip => isZh ? '编辑试听文本' : 'Edit audition text';
  String get cancelPreviewLabel => isZh ? '取消试听' : 'Cancel preview';
  String get pausePreviewLabel => isZh ? '暂停试听' : 'Pause preview';
  String get startPreviewLabel => isZh ? '开始试听' : 'Play preview';
  String get prevRoleLabel => isZh ? '上一个角色' : 'Previous role';
  String get prevVoiceLabel => isZh ? '上一个音色' : 'Previous voice';
  String get nextRoleLabel => isZh ? '下一个角色' : 'Next role';
  String get nextVoiceLabel => isZh ? '下一个音色' : 'Next voice';
  String get switchRoleTooltip => isZh ? '切换角色' : 'Switch role';
  String get switchVoiceTooltip => isZh ? '切换音色' : 'Switch voice';

  String get switchVoiceFailedSnack =>
      isZh ? '未能切换音色，请重试' : "Couldn't switch voice. Please retry.";
  String get updateRoleFailedSnack =>
      isZh ? '角色更新失败，请重试' : "Couldn't update role. Please retry.";

  // --- Reading Settings Sheet ---
  String get voiceSettingsTitle => isZh ? '语音设置' : 'Voice Settings';
  String get openAppInfoFallbackSnack => isZh
      ? '无法打开，请在系统设置中查找 Bellbird 的应用信息'
      : "Couldn't open settings. Find Bellbird in system App Info.";
  String get systemTtsEngineTitle => isZh ? '手机朗读引擎' : 'System TTS Engine';
  String get systemTtsSelectAction => isZh ? '选择引擎' : 'Select';
  String get systemTtsRecheckAction => isZh ? '重新检测' : 'Recheck';
  String get systemTtsSubtitleEnabled =>
      isZh ? '当前使用 Bellbird' : 'Currently using Bellbird';
  String get systemTtsSubtitleDisabled => isZh
      ? '选择 Bellbird，在阅读应用中听书'
      : 'Select Bellbird to read in reader apps';
  String get systemTtsSubtitleUnknown => isZh
      ? '暂时无法确认系统使用的朗读引擎'
      : 'Unable to verify the active system TTS engine';
  String get viewSetupSteps => isZh ? '查看设置步骤' : 'View setup steps';
  String get lockScreenSectionTitle =>
      isZh ? '锁屏后朗读中断？' : 'Playback stops when screen locks?';
  String get batterySettingsTitle => isZh ? '电池设置' : 'Battery settings';
  String get batterySettingsSubtitle => isZh
      ? '检查 Bellbird 的后台耗电限制'
      : 'Unrestrict background battery usage';
  String get autoStartTitle => isZh ? '后台自启动' : 'Background autostart';
  String get autoStartSubtitle =>
      isZh ? '允许阅读应用唤醒 Bellbird' : 'Allow reader apps to wake Bellbird';
  String get languageSectionTitle => isZh ? '界面语言' : 'Language';
  String get languageSystemLabel => isZh ? '跟随系统' : 'System';

  // --- Reading Setup Guide ---
  String get guideTitleFailed => isZh ? '无法打开设置' : "Couldn't open settings";
  String get guideTitleManual => isZh ? '手动查找朗读设置' : 'Find TTS settings manually';
  String get guideTitleDefault =>
      isZh ? '让手机用 Bellbird 朗读' : 'Use Bellbird for system TTS';
  String get guideSubtitleFailed => isZh
      ? '可以按以下步骤手动设置，或重新尝试。'
      : 'Follow the steps below manually, or try again.';
  String get guideSubtitleManual => isZh
      ? '未能直达朗读设置，请在系统设置中搜索。'
      : "Couldn't open TTS settings directly. Search in Settings.";
  String get guideSubtitleDefault => isZh
      ? '支持系统语音的应用可使用当前音色。'
      : 'Apps using system TTS will read with the selected voice.';
  String get guideStepSearchTitle =>
      isZh ? '搜索「文字转语音」' : 'Search "Text-to-speech"';
  String get guideStepSearchDesc =>
      isZh ? '打开手机设置，在搜索框输入关键词' : 'Open system Settings and search for it';
  String get guideStepPreferredTitle =>
      isZh ? '找到「首选引擎」' : 'Tap "Preferred engine"';
  String get guideStepPreferredDesc =>
      isZh ? '在手机的「文字转语音」设置中查找' : "In your phone's Text-to-speech settings";
  String get guideStepSelectTitle => isZh ? '选择 Bellbird' : 'Select Bellbird';
  String get guideStepSelectDesc =>
      isZh ? '按系统提示确认，返回这里查看结果' : 'Confirm the prompt, then return here';
  String get guideStepReaderTitle =>
      isZh ? '回到阅读应用' : 'Return to your reader app';
  String get guideStepReaderDesc =>
      isZh ? '在朗读设置中选择系统语音' : 'Choose system TTS in its read-aloud settings';
  String get guideActionManual => isZh ? '打开系统设置首页' : 'Open System Settings';
  String get guideActionDefault => isZh ? '前往系统设置' : 'Open TTS Settings';

  // --- Excerpt Editor Sheet ---
  String get excerptSheetTitle => isZh ? '试听文本' : 'Audition Text';
  String get excerptInputHint => isZh ? '输入或粘贴文字' : 'Type or paste text';
  String get excerptPreviewAction => isZh ? '试听' : 'Preview';
  String get curatedPassagesTitle => isZh ? '精选片段' : 'Curated Passages';

  // --- Voice List Sheet ---
  String get selectVoiceTitle => isZh ? '选择音色' : 'Select Voice';
  String get selectRoleTitle => isZh ? '选择角色' : 'Select Role';
  String get createRoleAction => isZh ? '新建' : 'New';
  String get myRolesSection => isZh ? '我的角色' : 'My Roles';
  String get builtinStylesSection => isZh ? '内置风格' : 'Built-in Styles';
  String manageRoleTooltip(String title) =>
      isZh ? '管理$title' : 'Manage $title';
  String get voiceRowPauseHint => isZh ? '暂停' : 'Pause';
  String get voiceRowPlayHint => isZh ? '播放' : 'Play';
  String get voiceRowSwitchAndPlayHint => isZh ? '切换并播放' : 'Select and play';

  // --- Role Menu & Confirmation ---
  String get roleLockedTimbre => isZh ? '已锁定专属音色' : 'Locked custom timbre';
  String get roleLinkedReference =>
      isZh ? '已绑定参考声音' : 'Reference voice linked';
  String get roleOriginalVoice => isZh ? '沿用原声' : 'Original voice';
  String get roleActionEdit => isZh ? '编辑角色' : 'Edit role';
  String get roleActionDuplicate => isZh ? '复制为新角色' : 'Duplicate role';
  String get roleActionDelete => isZh ? '删除角色' : 'Delete role';
  String deleteRoleConfirmTitle(String title) =>
      isZh ? '删除「$title」？' : 'Delete "$title"?';
  String deleteRoleConfirmDetail(bool active) => isZh
      ? (active ? '将切回「标准自然」。删除后无法恢复。' : '删除后无法恢复。')
      : (active
            ? 'Will switch back to "Natural". This cannot be undone.'
            : 'This cannot be undone.');
  String get deleteAction => isZh ? '删除' : 'Delete';
  String get cancelAction => isZh ? '取消' : 'Cancel';

  // --- Role Editor ---
  String get backTooltip => isZh ? '返回' : 'Back';
  String get editRoleTitle => isZh ? '编辑角色' : 'Edit Role';
  String get newRoleTitle => isZh ? '新建角色' : 'New Role';
  String get savingSemantics => isZh ? '保存中' : 'Saving';
  String get saveAction => isZh ? '保存' : 'Save';
  String get roleNameHint => isZh ? '名称' : 'Name';
  String get rolePromptDesignHint => isZh
      ? '写音色、情绪和语速，如「甜美软萌少女，轻快俏皮」'
      : 'Describe timbre, mood & pace, e.g. "Warm female, calm"';
  String get rolePromptCloneHint => isZh
      ? '写语速或腔调，如「语速偏快，语调轻快上扬」（可选）'
      : 'Describe pace or tone, e.g. "Brisk, upbeat" (optional)';
  String get roleGuideDesignFormula => isZh
      ? '写法：性别年龄 · 音色质感 · 语气情绪 · 语速'
      : 'Format: voice · timbre · mood · pace';
  String get roleGuideCloneFormula => isZh
      ? '已锁定原声线，只需写语速、情绪或腔调'
      : 'Voice locked — only describe pace, mood, or tone';
  List<String> get roleDesignExamples => isZh
      ? const [
          '年轻甜美少女，嗓音清脆软萌，轻快俏皮',
          '沉稳中年男声，低沉磁性，语速舒缓',
          '青年女声，清亮自然，语速偏快利落',
        ]
      : const [
          'Young female, bright, playful',
          'Mature male, deep, calm pace',
          'Crisp female, brisk, clear',
        ];
  List<String> get roleCloneExamples => isZh
      ? const ['语速很快，紧凑利落', '语速偏快，语调轻快上扬', '温柔舒缓，娓娓道来']
      : const [
          'Fast pace, crisp and tight',
          'Slightly brisk, bright tone',
          'Warm, gentle, unhurried',
        ];
  String get roleGuideDesignBoundary => isZh
      ? '只描述「怎么说」，不会改写正文或自动加口癖（如句尾加「喵」）。'
      : "Describes how it sounds only — won't rewrite text or add catchphrases.";
  String get roleGuideCloneBoundary => isZh
      ? '无需重复写性别音色，避免与原声冲突；只控腔调，不改正文。'
      : 'No need to repeat voice timbre; controls delivery only.';
  String get roleValidationInvalidPrompt =>
      isZh ? '请用文字描述说话风格' : 'Describe the speaking style in words';
  String get roleValidationNameTooLong =>
      isZh ? '名称最多 24 个字' : 'Name can be at most 24 characters';
  String get roleValidationPromptTooLong =>
      isZh ? '说话风格最多 32 个字' : 'Style prompt can be at most 32 characters';
  String get roleValidationDuplicateName =>
      isZh ? '这个名称已被使用' : 'This name is already in use';
  String get roleValidationMaxRoles => isZh
      ? '已保存 24 个角色，请先删除不再使用的角色'
      : 'Limit of 24 roles reached. Delete one first.';
  String get discardChangesTitle => isZh ? '放弃修改？' : 'Discard changes?';
  String get discardChangesDetail =>
      isZh ? '未保存的内容会丢失。' : 'Unsaved changes will be lost.';
  String get discardAction => isZh ? '放弃' : 'Discard';
  String get saveRoleFailedError => isZh
      ? '没有保存成功，内容已保留，请重试'
      : "Couldn't save. Your edits are kept — please retry.";
  String get editLineTitle => isZh ? '换一句' : 'Edit Line';
  String get editLineHint => isZh ? '输入朗读句子' : 'Enter a line to preview';
  String get doneAction => isZh ? '完成' : 'Done';
  String get referenceAudioTitle => isZh ? '参考声音' : 'Reference Audio';
  String get retrimAction => isZh ? '重新截取' : 'Trim again';
  String get replaceFileAction => isZh ? '更换文件' : 'Choose another file';
  String get importLoadingLabel => isZh ? '正在读取…' : 'Loading…';
  String get importAudioVideoLabel =>
      isZh ? '导入视频或音频' : 'Import video or audio';
  String get replaceReferenceLabel =>
      isZh ? '更换参考声音' : 'Replace reference audio';
  String get savedVoiceLabel => isZh ? '已保存的声音' : 'Saved voice';
  String clipDurationLabel(String seconds) =>
      isZh ? '  $seconds 秒' : '  ${seconds}s';
  String get removeReferenceTooltip =>
      isZh ? '移除参考声音' : 'Remove reference audio';
  String get removeReferenceTitle =>
      isZh ? '移除参考声音？' : 'Remove reference audio?';
  String get removeReferenceDetail => isZh
      ? '保留名称和描述，改用内置音色。'
      : 'Keep name & style and switch to the built-in voice.';
  String get removeAction => isZh ? '移除' : 'Remove';
  String get importNoSpeechError => isZh
      ? '请选一段更长、更清晰的人声'
      : 'Choose a longer, clearer speech clip';
  String get importReadFailedError => isZh
      ? '无法读取声音，请选择带声音的视频或音频'
      : "Couldn't read audio. Pick an audio or video file with speech.";
  String get rolePreviewFailedHint =>
      isZh ? '暂时无法播放，轻点波形重试' : 'Playback failed — tap waveform to retry';

  // --- Voice Ribbon ---
  String get cancelGenerationLabel => isZh ? '取消生成' : 'Cancel generation';
  String get pausePlaybackLabel => isZh ? '暂停播放' : 'Pause playback';
  String get playThisLineLabel => isZh ? '播放这句话' : 'Play this line';

  // --- Role Trim ---
  String get cloningVoiceTitle => isZh ? '克隆声音' : 'Cloning Voice';
  String get trimVoiceTitle => isZh ? '截取人声' : 'Trim Voice';
  String get cancelProcessingAction => isZh ? '取消处理' : 'Cancel';
  String get trimHeading => isZh ? '选一段清晰的独白' : 'Select a clear speech clip';
  String get trimSubheading => isZh
      ? '拖动两端，选取只有一个人说话的片段。'
      : 'Drag the handles to select a clean single-speaker clip.';
  String get trimStartLabel => isZh ? '起点' : 'Start';
  String get trimEndLabel => isZh ? '终点' : 'End';
  String get trimEarlierTooltip => isZh ? '提前 0.1 秒' : 'Earlier 0.1s';
  String get trimLaterTooltip => isZh ? '延后 0.1 秒' : 'Later 0.1s';
  String get trimPrevSegmentTooltip => isZh ? '上一段' : 'Previous segment';
  String get trimNextSegmentTooltip => isZh ? '下一段' : 'Next segment';
  String trimSelectedDuration(String seconds) =>
      isZh ? '已选 $seconds 秒' : 'Selected ${seconds}s';
  String get stopOriginalTooltip => isZh ? '停止原声' : 'Stop original';
  String get playOriginalTooltip => isZh ? '播放原声' : 'Play original';
  String get voiceConsentLabel => isZh
      ? '这是我的声音，或已获本人授权'
      : 'This is my voice, or I have permission to use it';
  String get useThisClipAction => isZh ? '使用这段声音' : 'Use this clip';
  String get trimPlayError => isZh
      ? '原声播放失败，请重新选择片段'
      : 'Playback failed. Please select another clip.';
  String get trimSeekError => isZh
      ? '无法读取这一段，请换一个位置'
      : "Couldn't load this segment. Try another position.";
  String get trimEnrollError => isZh
      ? '未能提取声音，请换一段清晰的独白'
      : "Couldn't extract voice. Try a clearer solo speech clip.";

  // --- Platform Bridge Fallbacks ---
  String engineStatusCheckFailed(Object error) =>
      isZh ? '引擎状态检查失败：$error' : 'Engine status check failed: $error';
  String get prosodyStatusUnavailable =>
      isZh ? '无法读取语气导演状态' : 'Unable to read prosody director status';
  String prosodyStatusReadFailed(Object error) =>
      isZh ? '读取状态失败：$error' : 'Failed to read status: $error';
  String get prosodyConfigNoResult =>
      isZh ? '更新语气导演配置未返回结果' : 'Updating prosody settings returned no result';
  String prosodyConfigUpdateFailed(Object error) =>
      isZh ? '更新配置失败：$error' : 'Failed to update settings: $error';
  String get prosodyImportNoResult =>
      isZh ? '导入未返回结果' : 'Import returned no result';
  String prosodyImportException(Object error) =>
      isZh ? '导入失败：$error' : 'Import failed: $error';
  String get prosodyDeleteNoResult =>
      isZh ? '删除未返回结果' : 'Delete returned no result';
  String prosodyDeleteException(Object error) =>
      isZh ? '删除失败：$error' : 'Delete failed: $error';
}
