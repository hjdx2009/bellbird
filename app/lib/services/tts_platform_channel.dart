import 'dart:async';
import 'dart:convert';
import 'dart:ui' show PlatformDispatcher;

import 'package:flutter/services.dart';

import '../l10n/app_strings.dart';
import '../models/diagnostic_snapshot.dart';
import '../models/model_guide_info.dart';
import '../models/prosody_models.dart';
import '../models/voice_models.dart';
import '../models/reading_setup.dart';

/// Platform bridge contract between single-page Flutter UI and Kotlin Android shell.
/// Injectable for clean widget tests.
abstract class VoicePlatformBridge {
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot();
  Future<SelfCheckResult?> runSelfCheck();
  Future<bool?> exportSelfCheck(String runId);
  Future<void> discardSelfCheck(String runId);
  Future<EngineStatus> getEngineStatus();
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo();
  Future<bool> openExternalUrl(String url);
  Future<List<VoiceItem>> listVoices();
  Future<ReadingSetup> readingSetup();
  Future<String> getDefaultVoiceId();
  Future<void> setDefaultVoiceId(String voiceId);
  Future<double> getSpeechRate();
  Future<void> setSpeechRate(double rate);
  Future<String> getAppLanguage();
  Future<void> setAppLanguage(String language);
  Future<SettingsDestination> openTtsSettings({bool general = false});
  Future<bool> openHyperOsBatterySettings();
  Future<bool> openHyperOsAutoStartSettings();
  Future<void> startPreview({
    required int requestId,
    String? controlPrompt,
    bool voiceDesign = false,
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  });
  Future<void> stopPreview();
  Stream<PreviewPlaybackEvent> get playbackEvents;
  Future<ProsodyStatus> getProsodyStatus();
  Future<ProsodyStatus> setProsodyConfig({
    required int mode,
    required int intensity,
    String? modelPath,
  });
  Future<ProsodyActionResult> importProsodyModel();
  Future<ProsodyActionResult> deleteProsodyModel(String modelPath);
}

class AndroidVoicePlatformBridge implements VoicePlatformBridge {
  AndroidVoicePlatformBridge();

  static const MethodChannel _channel = MethodChannel('io.bellbird.tts/tts');
  static const EventChannel _eventChannel = EventChannel(
    'io.bellbird.tts/preview_events',
  );

  Stream<PreviewPlaybackEvent>? _cachedStream;
  AppLanguage _cachedLanguage = AppLanguage.system;

  AppStrings get _strings => AppStrings.fromPreference(
    _cachedLanguage,
    systemLocale: PlatformDispatcher.instance.locale,
  );

  @override
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot() async {
    final data = await _channel.invokeMapMethod<Object?, Object?>(
      'getDiagnosticSnapshot',
    );
    return DiagnosticSnapshot.fromMap(data);
  }

  @override
  Future<SelfCheckResult?> runSelfCheck() async {
    final data = await _channel.invokeMapMethod<Object?, Object?>('runSelfCheck');
    final snapshot = DiagnosticSnapshot.fromMap(data);
    if (snapshot == null) return null;
    final id = data?['exportId'];
    return (snapshot: snapshot, exportId: id is String ? id : null);
  }

  @override
  Future<bool?> exportSelfCheck(String runId) =>
      _channel.invokeMethod<bool>('exportSelfCheck', runId);

  @override
  Future<void> discardSelfCheck(String runId) async {
    try {
      await _channel.invokeMethod<void>('discardSelfCheck', runId);
    } on Exception {
      // Activity teardown also drops the in-memory clip.
    }
  }

  @override
  Future<EngineStatus> getEngineStatus() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getEngineStatus',
      );
      if (raw == null) {
        return const EngineStatus(ready: true);
      }
      return EngineStatus.fromMap(raw);
    } on MissingPluginException {
      return const EngineStatus(ready: true);
    } catch (e) {
      return EngineStatus(
        ready: false,
        error: _strings.engineStatusCheckFailed(e),
      );
    }
  }

  @override
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getDeviceModelGuideInfo',
      );
      if (raw == null) {
        return DeviceModelGuideInfo.fallback();
      }
      return DeviceModelGuideInfo.fromMap(raw);
    } on Exception {
      return DeviceModelGuideInfo.fallback();
    }
  }

  @override
  Future<bool> openExternalUrl(String url) async {
    try {
      return await _channel.invokeMethod<bool>('openExternalUrl', {
            'url': url,
          }) ??
          false;
    } on Exception {
      return false;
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
  Future<ReadingSetup> readingSetup() async {
    try {
      final data = await _channel.invokeMapMethod<String, dynamic>(
        'readingSetup',
      );
      return ReadingSetup(
        enabled: data?['enabled'] as bool?,
        opened: data?['opened'] == true,
        autoStart: data?['autoStart'] == true,
      );
    } on Exception {
      return const ReadingSetup();
    }
  }

  @override
  Future<String> getDefaultVoiceId() async {
    try {
      return (await _channel.invokeMethod<String>('getDefaultVoiceId')) ??
          'zh_story_warm';
    } on Exception {
      return 'zh_story_warm';
    }
  }

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    try {
      await _channel.invokeMethod<void>('setDefaultVoiceId', {
        'voiceId': voiceId,
      });
    } on MissingPluginException {
      // No-op on non-Android hosts
    }
  }

  @override
  Future<double> getSpeechRate() async {
    try {
      return (await _channel.invokeMethod<double>('getSpeechRate')) ?? 1.0;
    } on Exception {
      return 1.0;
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
  Future<String> getAppLanguage() async {
    try {
      final raw =
          (await _channel.invokeMethod<String>('getAppLanguage')) ?? 'system';
      _cachedLanguage = AppLanguage.fromStorageKey(raw);
      return _cachedLanguage.storageKey;
    } on Exception {
      return 'system';
    }
  }

  @override
  Future<void> setAppLanguage(String language) async {
    _cachedLanguage = AppLanguage.fromStorageKey(language);
    try {
      await _channel.invokeMethod<void>('setAppLanguage', {
        'language': _cachedLanguage.storageKey,
      });
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<SettingsDestination> openTtsSettings({bool general = false}) async {
    try {
      final route = await _channel.invokeMethod<String>('openTtsSettings', {
        'general': general,
      });
      return switch (route) {
        'tts' => SettingsDestination.tts,
        'manual' => SettingsDestination.manual,
        'general' => SettingsDestination.general,
        _ => SettingsDestination.failed,
      };
    } on Exception {
      return SettingsDestination.failed;
    }
  }

  Future<bool> _openBackgroundSettings(String method) async {
    try {
      return await _channel.invokeMethod<bool>(method) ?? false;
    } on Exception {
      return false;
    }
  }

  @override
  Future<bool> openHyperOsBatterySettings() =>
      _openBackgroundSettings('openHyperOsBatterySettings');

  @override
  Future<bool> openHyperOsAutoStartSettings() =>
      _openBackgroundSettings('openHyperOsAutoStartSettings');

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
    await _channel.invokeMethod<void>('startPreview', {
      'requestId': requestId,
      'controlPrompt': ?controlPrompt,
      if (voiceDesign) 'voiceDesign': true,
      'voiceId': voiceId,
      'text': text,
      'speechRate': speechRate,
      'startProgress': startProgress,
    });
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

  @override
  Future<ProsodyStatus> getProsodyStatus() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getProsodyStatus',
      );
      if (raw == null) {
        return ProsodyStatus(
          state: 'error',
          lastError: _strings.prosodyStatusUnavailable,
        );
      }
      return ProsodyStatus.fromMap(raw);
    } on Exception catch (e) {
      return ProsodyStatus(
        state: 'error',
        lastError: _strings.prosodyStatusReadFailed(e),
      );
    }
  }

  @override
  Future<ProsodyStatus> setProsodyConfig({
    required int mode,
    required int intensity,
    String? modelPath,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'setProsodyConfig',
        {'mode': mode, 'intensity': intensity, 'modelPath': ?modelPath},
      );
      if (raw == null) {
        return ProsodyStatus(
          state: 'error',
          lastError: _strings.prosodyConfigNoResult,
        );
      }
      return ProsodyStatus.fromMap(raw);
    } on Exception catch (e) {
      return ProsodyStatus(
        state: 'error',
        lastError: _strings.prosodyConfigUpdateFailed(e),
      );
    }
  }

  @override
  Future<ProsodyActionResult> importProsodyModel() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'importProsodyModel',
      );
      if (raw == null) {
        return ProsodyActionResult(
          ok: false,
          error: _strings.prosodyImportNoResult,
        );
      }
      return ProsodyActionResult.fromMap(raw);
    } on Exception catch (e) {
      return ProsodyActionResult(
        ok: false,
        error: _strings.prosodyImportException(e),
      );
    }
  }

  @override
  Future<ProsodyActionResult> deleteProsodyModel(String modelPath) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'deleteProsodyModel',
        {'modelPath': modelPath},
      );
      if (raw == null) {
        return ProsodyActionResult(
          ok: false,
          error: _strings.prosodyDeleteNoResult,
        );
      }
      return ProsodyActionResult.fromMap(raw);
    } on Exception catch (e) {
      return ProsodyActionResult(
        ok: false,
        error: _strings.prosodyDeleteException(e),
      );
    }
  }
}
