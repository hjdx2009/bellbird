import 'dart:async';
import 'dart:convert';
import 'package:flutter/services.dart';

import '../models/voice_models.dart';

/// Platform bridge contract between single-page Flutter UI and Kotlin Android shell.
/// Injectable for clean widget tests.
abstract class VoicePlatformBridge {
  Future<EngineStatus> getEngineStatus();
  Future<List<VoiceItem>> listVoices();
  Future<bool> isDefaultTtsEngine();
  Future<String> getDefaultVoiceId();
  Future<void> setDefaultVoiceId(String voiceId);
  Future<double> getSpeechRate();
  Future<void> setSpeechRate(double rate);
  Future<void> openTtsSettings();
  Future<void> openHyperOsBatterySettings();
  Future<void> openHyperOsAutoStartSettings();
  Future<void> startPreview({
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  });
  Future<void> stopPreview();
  Stream<PreviewPlaybackEvent> get playbackEvents;
}

class AndroidVoicePlatformBridge implements VoicePlatformBridge {
  AndroidVoicePlatformBridge();

  static const MethodChannel _channel = MethodChannel('io.bellbird.tts/tts');
  static const EventChannel _eventChannel =
      EventChannel('io.bellbird.tts/preview_events');

  Stream<PreviewPlaybackEvent>? _cachedStream;

  @override
  Future<EngineStatus> getEngineStatus() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>('getEngineStatus');
      if (raw == null) {
        return const EngineStatus(ready: true);
      }
      return EngineStatus.fromMap(raw);
    } on MissingPluginException {
      return const EngineStatus(ready: true);
    } catch (e) {
      return EngineStatus(ready: false, error: '引擎状态检查失败：$e');
    }
  }

  @override
  Future<List<VoiceItem>> listVoices() async {
    try {
      final raw = await _channel.invokeMethod<String>('listVoicesJson');
      if (raw == null || raw.isEmpty) {
        return VoiceItem.fallbackDefaults();
      }
      final decoded = jsonDecode(raw) as List<dynamic>;
      final list = decoded
          .whereType<Map<String, dynamic>>()
          .map(VoiceItem.fromJson)
          .toList();
      if (list.isEmpty) return VoiceItem.fallbackDefaults();
      // Place zh_story_warm first to open on the warm Morandi Dusty Rose signature view.
      list.sort((a, b) {
        const order = {
          'zh_story_warm': 0,
          'zh_narrator_calm': 1,
          'zh_youth_clear': 2,
          'zh_night_soft': 3,
          'en_narrator_studio': 4,
        };
        return (order[a.voiceId] ?? 99).compareTo(order[b.voiceId] ?? 99);
      });
      return list;
    } on MissingPluginException {
      return VoiceItem.fallbackDefaults();
    } catch (_) {
      return VoiceItem.fallbackDefaults();
    }
  }

  @override
  Future<bool> isDefaultTtsEngine() async {
    try {
      return (await _channel.invokeMethod<bool>('isDefaultTtsEngine')) ?? false;
    } on MissingPluginException {
      return false;
    }
  }

  @override
  Future<String> getDefaultVoiceId() async {
    try {
      return (await _channel.invokeMethod<String>('getDefaultVoiceId')) ??
          'zh_story_warm';
    } on MissingPluginException {
      return 'zh_story_warm';
    }
  }

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    try {
      await _channel.invokeMethod<void>('setDefaultVoiceId', {'voiceId': voiceId});
    } on MissingPluginException {
      // No-op on non-Android hosts
    }
  }

  @override
  Future<double> getSpeechRate() async {
    try {
      return (await _channel.invokeMethod<double>('getSpeechRate')) ?? 1.25;
    } on MissingPluginException {
      return 1.25;
    }
  }

  @override
  Future<void> setSpeechRate(double rate) async {
    try {
      await _channel.invokeMethod<void>('setSpeechRate', {'rate': rate});
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<void> openTtsSettings() async {
    try {
      await _channel.invokeMethod<void>('openTtsSettings');
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<void> openHyperOsBatterySettings() async {
    try {
      await _channel.invokeMethod<void>('openHyperOsBatterySettings');
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<void> openHyperOsAutoStartSettings() async {
    try {
      await _channel.invokeMethod<void>('openHyperOsAutoStartSettings');
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<void> startPreview({
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  }) async {
    try {
      await _channel.invokeMethod<void>('startPreview', {
        'voiceId': voiceId,
        'text': text,
        'speechRate': speechRate,
        'startProgress': startProgress,
      });
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<void> stopPreview() async {
    try {
      await _channel.invokeMethod<void>('stopPreview');
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Stream<PreviewPlaybackEvent> get playbackEvents {
    _cachedStream ??= _eventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => PreviewPlaybackEvent.fromMap(event as Map));
    return _cachedStream!;
  }
}
