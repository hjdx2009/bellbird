import 'dart:async';

import 'package:qwen_voice/models/voice_models.dart';
import 'package:qwen_voice/services/tts_platform_channel.dart';

class FakeVoicePlatformBridge implements VoicePlatformBridge {
  FakeVoicePlatformBridge({
    this.systemDefaultTts = false,
    this.defaultVoiceId = 'zh_story_warm',
    this.speechRate = 1.25,
    this.voices,
    this.engineStatus = const EngineStatus(
      ready: true,
      modelName: 'qwen3_1.7b_customvoice.qtts',
    ),
  });

  bool systemDefaultTts;
  String defaultVoiceId;
  double speechRate;
  List<VoiceItem>? voices;
  EngineStatus engineStatus;

  bool openedTtsSettings = false;
  bool openedBatterySettings = false;
  bool openedAutoStartSettings = false;

  String? lastPreviewVoiceId;
  String? lastPreviewText;
  double? lastPreviewRate;
  double lastStart = 0;
  int stopCount = 0;

  final StreamController<PreviewPlaybackEvent> controller =
      StreamController<PreviewPlaybackEvent>.broadcast();

  @override
  Future<EngineStatus> getEngineStatus() async => engineStatus;

  @override
  Future<List<VoiceItem>> listVoices() async =>
      voices ?? VoiceItem.fallbackDefaults();

  @override
  Future<bool> isDefaultTtsEngine() async => systemDefaultTts;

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
  Future<void> openTtsSettings() async {
    openedTtsSettings = true;
  }

  @override
  Future<void> openHyperOsBatterySettings() async {
    openedBatterySettings = true;
  }

  @override
  Future<void> openHyperOsAutoStartSettings() async {
    openedAutoStartSettings = true;
  }

  @override
  Future<void> startPreview({
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  }) async {
    lastStart = startProgress;
    lastPreviewVoiceId = voiceId;
    lastPreviewText = text;
    lastPreviewRate = speechRate;
    controller.add(
      PreviewPlaybackEvent(
        playing: true,
        progress: startProgress,
        elapsedMs: 0,
        totalMs: 12000,
        completed: false,
      ),
    );
  }

  @override
  Future<void> stopPreview() async {
    stopCount++;
    controller.add(
      const PreviewPlaybackEvent(
        playing: false,
        progress: -1,
        elapsedMs: -1,
        totalMs: -1,
        completed: false,
      ),
    );
  }

  @override
  Stream<PreviewPlaybackEvent> get playbackEvents => controller.stream;
}
