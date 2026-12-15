import 'dart:async';

import 'package:qwen_voice/models/diagnostic_snapshot.dart';
import 'package:qwen_voice/models/model_guide_info.dart';
import 'package:qwen_voice/models/prosody_models.dart';
import 'package:qwen_voice/models/voice_models.dart';
import 'package:qwen_voice/models/reading_setup.dart';
import 'package:qwen_voice/services/tts_platform_channel.dart';

class FakeVoicePlatformBridge implements VoicePlatformBridge {
  FakeVoicePlatformBridge({
    this.systemDefaultTts = false,
    this.defaultVoiceId = 'zh_story_warm',
    this.speechRate = 1.0,
    this.appLanguage = 'system',
    this.autoPlay = true,
    this.initialization,
    this.voices,
    this.engineStatus = const EngineStatus(
      ready: true,
      modelName: 'qwen3_1.7b_customvoice.qtts',
    ),
    this.deviceModelGuideInfo = const DeviceModelGuideInfo(
      socModel: 'SM8750',
      hardware: 'qcom',
      board: 'sun',
      displaySocCode: 'SM8750',
      chipNameZh: '骁龙 8 至尊版',
      chipNameEn: 'Snapdragon 8 Elite',
      targetTag: 'qnn:v79',
      hexagonArch: 'v79',
      supportTier: 'verified',
      recommendedPackFilename: 'bellbird-model-v1-sd8elite-v79.apk',
      downloadUrl: 'https://keanji-x.github.io/bellbird/download.html?chip=v79',
    ),
  });

  bool? systemDefaultTts;
  bool autoStartAvailable = true;
  bool guideOpened = false;
  bool openedGeneral = false;
  SettingsDestination destination = SettingsDestination.tts;
  String defaultVoiceId;
  double speechRate;
  String appLanguage;
  List<VoiceItem>? voices;
  EngineStatus engineStatus;
  DeviceModelGuideInfo deviceModelGuideInfo;
  bool openExternalUrlResult = true;
  final List<String> openedExternalUrls = <String>[];
  int engineStatusCalls = 0;
  int diagnosticCalls = 0;
  SelfCheckVerdict? verdict;
  String? report = '## Bellbird diagnostics v2\n```text\nstreams=0\n```';

  @override
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot() async {
    diagnosticCalls++;
    final text = report;
    return text == null ? null : DiagnosticSnapshot(text, verdict: verdict);
  }

  @override
  Future<SelfCheckResult?> runSelfCheck() async {
    final snapshot = await getDiagnosticSnapshot();
    return snapshot == null ? null : (snapshot: snapshot, exportId: '1');
  }

  @override
  Future<bool?> exportSelfCheck(String runId) async => true;

  @override
  Future<void> discardSelfCheck(String runId) async {}

  bool openedTtsSettings = false;
  bool openedBatterySettings = false;
  bool openedAutoStartSettings = false;

  String? lastPreviewVoiceId;
  String? lastPrompt;
  bool lastVoiceDesign = false;
  String? lastPreviewText;
  double? lastPreviewRate;
  double lastStart = 0;
  int stopCount = 0;
  int starts = 0;
  int lastRequest = 0;
  bool autoPlay;
  Future<void>? initialization;

  final StreamController<PreviewPlaybackEvent> controller =
      StreamController<PreviewPlaybackEvent>.broadcast();

  @override
  Future<EngineStatus> getEngineStatus() async {
    engineStatusCalls++;
    await initialization;
    return engineStatus;
  }

  @override
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo() async =>
      deviceModelGuideInfo;

  @override
  Future<bool> openExternalUrl(String url) async {
    openedExternalUrls.add(url);
    return openExternalUrlResult;
  }

  @override
  Future<List<VoiceItem>> listVoices() async =>
      voices ?? VoiceItem.fallbackDefaults();

  @override
  Future<ReadingSetup> readingSetup() async => ReadingSetup(
    enabled: systemDefaultTts,
    opened: guideOpened,
    autoStart: autoStartAvailable,
  );

  @override
  Future<String> getDefaultVoiceId() async => defaultVoiceId;

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    defaultVoiceId = voiceId;
  }

  @override
  Future<double> getSpeechRate() async => speechRate;

  @override
  Future<void> setSpeechRate(double rate) async {
    speechRate = rate;
  }

  @override
  Future<String> getAppLanguage() async => appLanguage;

  @override
  Future<void> setAppLanguage(String language) async {
    appLanguage = language;
  }

  @override
  Future<SettingsDestination> openTtsSettings({bool general = false}) async {
    openedTtsSettings = true;
    openedGeneral = general;
    if (destination == SettingsDestination.tts ||
        destination == SettingsDestination.general) {
      guideOpened = true;
    }
    return destination;
  }

  @override
  Future<bool> openHyperOsBatterySettings() async {
    openedBatterySettings = true;
    return true;
  }

  @override
  Future<bool> openHyperOsAutoStartSettings() async {
    openedAutoStartSettings = true;
    return true;
  }

  @override
  Future<void> startPreview({
    required int requestId,
    String? controlPrompt,
    bool voiceDesign = false,
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  }) async {
    lastStart = startProgress;
    lastPreviewVoiceId = voiceId;
    lastPrompt = controlPrompt;
    lastVoiceDesign = voiceDesign;
    lastPreviewText = text;
    lastPreviewRate = speechRate;
    starts++;
    lastRequest = requestId;
    if (autoPlay) emit();
  }

  void emit({
    bool failed = false,
    bool completed = false,
    int? request,
    bool stopped = false,
  }) {
    controller.add(
      PreviewPlaybackEvent(
        requestId: request ?? lastRequest,
        playing: !failed && !completed && !stopped,
        failed: failed,
        progress: stopped ? -1 : lastStart,
        elapsedMs: 0,
        totalMs: 12000,
        completed: completed,
        amplitude: 0.45,
      ),
    );
  }

  @override
  Future<void> stopPreview() async {
    stopCount++;
    emit(stopped: true);
  }

  @override
  Stream<PreviewPlaybackEvent> get playbackEvents => controller.stream;

  ProsodyStatus prosodyStatus = const ProsodyStatus();

  @override
  Future<ProsodyStatus> getProsodyStatus() async => prosodyStatus;

  @override
  Future<ProsodyStatus> setProsodyConfig({
    required int mode,
    required int intensity,
    String? modelPath,
  }) async {
    prosodyStatus = ProsodyStatus(
      mode: mode,
      intensity: intensity,
      selectedModelPath: modelPath ?? prosodyStatus.selectedModelPath,
      state: mode == 0 ? 'off' : 'ready',
      activePath: mode == 2 ? (modelPath ?? prosodyStatus.selectedModelPath) : null,
      models: prosodyStatus.models,
    );
    return prosodyStatus;
  }

  @override
  Future<ProsodyActionResult> importProsodyModel() async =>
      ProsodyActionResult(ok: true, status: prosodyStatus);

  @override
  Future<ProsodyActionResult> deleteProsodyModel(String modelPath) async =>
      ProsodyActionResult(ok: true, status: prosodyStatus);
}
