import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../models/passage_timeline.dart';
import '../models/voice_models.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/bottom_sheets.dart';
import '../widgets/player_controls.dart';
import '../widgets/voice_header.dart';
import '../widgets/vertical_glass_vernier.dart';
import '../widgets/reading_window.dart';

/// Single-page voice selection and audition controls.
class BraunVoiceHome extends StatefulWidget {
  const BraunVoiceHome({super.key, this.bridge});

  final VoicePlatformBridge? bridge;

  @override
  State<BraunVoiceHome> createState() => _BraunVoiceHomeState();
}

class _BraunVoiceHomeState extends State<BraunVoiceHome>
    with WidgetsBindingObserver {
  static const List<double> _speedStops = [1.0, 1.25, 1.5, 2.0];

  late final VoicePlatformBridge _bridge;
  StreamSubscription<PreviewPlaybackEvent>? _playbackSub;

  List<VoiceItem> _voices = VoiceItem.fallbackDefaults();
  int _voiceIndex = 0;
  String _defaultVoiceId = 'zh_story_warm';
  bool _isSystemDefaultTts = false;
  double _speechRate = 1.25;
  EngineStatus _engineStatus = const EngineStatus(ready: true);

  late PassageTimeline _timeline;
  SamplePassage get _passage => _timeline.passage;

  bool _isPlaying = false;
  double? _scrubProgress;
  double _progress = 0.0;
  double _amplitude = 0.0;
  int _totalSeconds = 12;

  MorandiPalette _fromPalette = MorandiPalette.dustyRose;

  VoiceItem get _currentVoice =>
      _voices[_voiceIndex.clamp(0, _voices.length - 1)];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _bridge = widget.bridge ?? AndroidVoicePlatformBridge();
    _timeline = PassageTimeline(
      SamplePassage.defaultForVoice(_voices.first.voiceId),
    );
    _recomputeEstimatedSeconds();
    _subscribePlayback();
    _hydrateFromNative();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _playbackSub?.cancel();
    _bridge.stopPreview();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _refreshSystemTtsStatus();
    } else if (state == AppLifecycleState.paused && _isPlaying) {
      _stopPreview();
    }
  }

  void _subscribePlayback() {
    _playbackSub = _bridge.playbackEvents.listen(
      (event) {
        if (!mounted) return;
        setState(() {
          _isPlaying = event.playing;
          _amplitude = event.playing ? event.amplitude : 0.0;
          if (event.progress >= 0.0) {
            _progress = event.progress.clamp(0.0, 1.0);
          }
          if (event.totalMs > 0) {
            _totalSeconds = (event.totalMs / 1000).round().clamp(1, 3599);
          }
          if (event.completed) {
            _isPlaying = false;
            _progress = 0.0;
          }
        });
      },
      onError: (_) {
        // Non-Android / widget test environment may not attach native EventChannel.
      },
    );
  }

  Future<void> _hydrateFromNative() async {
    final (
      engineStatus,
      loadedVoices,
      isDefaultEngine,
      savedDefaultVoiceId,
      savedRate,
    ) = await (
      _bridge.getEngineStatus(),
      _bridge.listVoices(),
      _bridge.isDefaultTtsEngine(),
      _bridge.getDefaultVoiceId(),
      _bridge.getSpeechRate(),
    ).wait;
    if (!mounted) return;

    final voices = loadedVoices.isNotEmpty
        ? loadedVoices
        : VoiceItem.fallbackDefaults();
    final matchedIdx = voices.indexWhere(
      (v) => v.voiceId == savedDefaultVoiceId,
    );
    final initialIdx = matchedIdx >= 0 ? matchedIdx : 0;
    final activeVoice = voices[initialIdx];

    setState(() {
      _engineStatus = engineStatus;
      _voices = voices;
      _voiceIndex = initialIdx;
      _defaultVoiceId = matchedIdx >= 0
          ? savedDefaultVoiceId
          : activeVoice.voiceId;
      _isSystemDefaultTts = isDefaultEngine;
      _speechRate = _snapSpeed(savedRate);
      _fromPalette = activeVoice.palette;
      if (!_passage.isCustom) {
        _timeline = PassageTimeline(
          SamplePassage.defaultForVoice(activeVoice.voiceId),
        );
      }
      _recomputeEstimatedSeconds();
    });
  }

  Future<void> _refreshSystemTtsStatus() async {
    final (enabled, status) = await (
      _bridge.isDefaultTtsEngine(),
      _bridge.getEngineStatus(),
    ).wait;
    if (!mounted) return;
    final becameReady = !_engineStatus.ready && status.ready;
    if (enabled != _isSystemDefaultTts ||
        status.ready != _engineStatus.ready ||
        status.error != _engineStatus.error) {
      setState(() {
        _isSystemDefaultTts = enabled;
        _engineStatus = status;
      });
    }
    if (becameReady) {
      await _hydrateFromNative();
    }
  }

  double _snapSpeed(double rate) {
    double best = _speedStops[1];
    double minDiff = double.infinity;
    for (final stop in _speedStops) {
      final d = (stop - rate).abs();
      if (d < minDiff) {
        minDiff = d;
        best = stop;
      }
    }
    return best;
  }

  void _recomputeEstimatedSeconds() {
    final chars = _timeline.text.replaceAll(RegExp(r'\s+'), '').length;
    final secs = ((chars.clamp(1, 5000) * 0.18) / _speechRate).round();
    _totalSeconds = secs.clamp(2, 120);
  }

  String _formatSpeed(double rate) {
    if (rate == 1.25) return '1.25×';
    return '${rate.toStringAsFixed(1)}×';
  }

  Future<void> _switchVoiceByDelta(int delta) async {
    if (_voices.length <= 1) return;
    final nextIdx = (_voiceIndex + delta + _voices.length) % _voices.length;
    await _selectVoiceAt(nextIdx);
  }

  Future<void> _selectVoiceAt(
    int newIndex, {
    bool startAudition = false,
  }) async {
    if (newIndex < 0 || newIndex >= _voices.length) return;
    final wasPlaying = _isPlaying;
    final nextVoice = _voices[newIndex];
    final keepPassage =
        _passage.isCustom || nextVoice.languageTag == _currentVoice.languageTag;
    final resumeFrom = wasPlaying && keepPassage
        ? _timeline.startOf(_activeLineIndex())
        : 0.0;
    final prevPalette = _currentVoice.palette;

    if (wasPlaying) {
      await _bridge.stopPreview();
    }

    if (!mounted) return;
    HapticFeedback.selectionClick();

    setState(() {
      _fromPalette = prevPalette;
      _voiceIndex = newIndex;
      _isPlaying = false;
      _progress = 0.0;
      if (!keepPassage) {
        _timeline = PassageTimeline(
          SamplePassage.defaultForVoice(nextVoice.voiceId),
        );
      }
      _recomputeEstimatedSeconds();
    });

    if (startAudition || wasPlaying) {
      await _startPreview(startProgress: resumeFrom);
    }
  }

  Future<void> _setAsDefaultVoice(VoiceItem voice) async {
    HapticFeedback.mediumImpact();
    setState(() => _defaultVoiceId = voice.voiceId);
    await _bridge.setDefaultVoiceId(voice.voiceId);
    if (!mounted || _defaultVoiceId != voice.voiceId) return;
    ScaffoldMessenger.of(context)
      ..removeCurrentSnackBar()
      ..showSnackBar(
        SnackBar(
          duration: const Duration(milliseconds: 1500),
          behavior: SnackBarBehavior.floating,
          content: Text('已将${voice.title}设为默认音色'),
        ),
      );
  }

  Future<void> _cycleSpeed() async {
    final idx = _speedStops.indexOf(_speechRate);
    final nextRate = _speedStops[(idx + 1) % _speedStops.length];
    HapticFeedback.selectionClick();

    final resumeFrom = _progress;
    final wasPlaying = _isPlaying;

    setState(() {
      _speechRate = nextRate;
      _recomputeEstimatedSeconds();
    });
    await _bridge.setSpeechRate(nextRate);

    if (mounted && wasPlaying && _isPlaying && _speechRate == nextRate) {
      await _startPreview(startProgress: resumeFrom);
    }
  }

  Future<void> _togglePlayPause() async {
    if (_isPlaying) {
      await _stopPreview();
    } else {
      final start = _progress >= 0.96 ? 0.0 : _progress;
      await _startPreview(startProgress: start);
    }
  }

  Future<void> _startPreview({required double startProgress}) async {
    if (!_engineStatus.ready) {
      HapticFeedback.lightImpact();
      return;
    }
    final p = startProgress.clamp(0.0, 0.92);
    setState(() {
      _isPlaying = true;
      _progress = p;
    });
    await _bridge.startPreview(
      voiceId: _currentVoice.voiceId,
      text: _timeline.text,
      speechRate: _speechRate,
      startProgress: p,
    );
  }

  Future<void> _stopPreview() async {
    setState(() => _isPlaying = false);
    await _bridge.stopPreview();
  }

  Future<void> _jumpToLine(int lineIndex) async {
    HapticFeedback.selectionClick();
    await _startPreview(startProgress: _timeline.startOf(lineIndex));
  }

  void _openVoiceSheet() {
    showVoiceListSheet(
      context: context,
      voices: _voices,
      currentVoice: _currentVoice,
      defaultVoiceId: _defaultVoiceId,
      onSelectVoice: (voice) {
        final idx = _voices.indexWhere((v) => v.voiceId == voice.voiceId);
        if (idx >= 0) {
          _selectVoiceAt(idx, startAudition: true);
        }
      },
      onSetDefaultVoice: (voice) {
        final idx = _voices.indexWhere((v) => v.voiceId == voice.voiceId);
        if (idx >= 0 && idx != _voiceIndex) {
          _selectVoiceAt(idx);
        }
        _setAsDefaultVoice(voice);
      },
    );
  }

  void _openExcerptSheet() {
    showExcerptEditorSheet(
      context: context,
      palette: _currentVoice.palette,
      currentPassage: _passage,
      onSelectPassage: (passage) {
        setState(() {
          _timeline = PassageTimeline(passage);
          _progress = 0.0;
          _recomputeEstimatedSeconds();
        });
        _startPreview(startProgress: 0.0);
      },
    );
  }

  void _openHyperOsSheet() {
    showHyperOsInfoSheet(
      context: context,
      palette: _currentVoice.palette,
      isSystemDefaultTts: _isSystemDefaultTts,
      onOpenTtsSettings: _bridge.openTtsSettings,
      onOpenBatterySettings: _bridge.openHyperOsBatterySettings,
      onOpenAutoStartSettings: _bridge.openHyperOsAutoStartSettings,
    );
  }

  int _activeLineIndex() {
    if (_scrubProgress case final position?) {
      return _timeline.lineAtSlider(position);
    }
    // Show context above the focus line before the first playback.
    if (!_isPlaying && _progress == 0 && _timeline.lastLine >= 2) return 2;
    return _timeline.lineAt(_progress);
  }

  void _finishScrub(double position) {
    setState(() => _scrubProgress = null);
    _startPreview(startProgress: _timeline.seekAtSlider(position));
  }

  @override
  Widget build(BuildContext context) {
    final targetPalette = _currentVoice.palette;
    return TweenAnimationBuilder<MorandiPalette>(
      tween: MorandiPaletteTween(begin: _fromPalette, end: targetPalette),
      duration: const Duration(milliseconds: 450),
      curve: Curves.easeOutCubic,
      builder: (context, pal, _) {
        return AnnotatedRegion<SystemUiOverlayStyle>(
          value: const SystemUiOverlayStyle(
            statusBarColor: Colors.transparent,
            statusBarIconBrightness: Brightness.light,
            systemNavigationBarColor: Colors.transparent,
            systemNavigationBarIconBrightness: Brightness.light,
          ),
          child: Scaffold(
            resizeToAvoidBottomInset: false,
            backgroundColor: pal.surfaceBottom,
            body: DecoratedBox(
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: const Alignment(-0.4, -1),
                  end: const Alignment(0.1, 1),
                  colors: [pal.surfaceTop, pal.surfaceBottom],
                ),
              ),
              child: SafeArea(
                child: LayoutBuilder(
                  builder: (context, bounds) {
                    final compact = bounds.maxHeight < 640;
                    return Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        VoiceHeader(
                          palette: pal,
                          voice: _currentVoice,
                          isDefault: _currentVoice.voiceId == _defaultVoiceId,
                          compact: compact,
                          playing: _isPlaying,
                          amplitude: _amplitude,
                          onSelect: _openVoiceSheet,
                          onSetDefault: () => _setAsDefaultVoice(_currentVoice),
                        ),
                        Expanded(child: _buildReader(pal)),
                        PlayerControls(
                          palette: pal,
                          compact: compact,
                          playing: _isPlaying,
                          speed: _formatSpeed(_speechRate),
                          engineStatus: _engineStatus,
                          isSystemDefault: _isSystemDefaultTts,
                          onEdit: _openExcerptSheet,
                          onSettings: _openHyperOsSheet,
                          onEnable: _bridge.openTtsSettings,
                          onSpeed: _cycleSpeed,
                          onSkip: _switchVoiceByDelta,
                          onPlay: _togglePlayPause,
                          onVoices: _openVoiceSheet,
                        ),
                        SizedBox(
                          height: compact ? 12 : bounds.maxHeight * 0.076,
                        ),
                      ],
                    );
                  },
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildReader(MorandiPalette pal) {
    final activeLine = _activeLineIndex();
    final visualProgress =
        _scrubProgress ?? _timeline.sliderAt(activeLine, _progress);
    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onHorizontalDragEnd: (details) {
        final v = details.primaryVelocity ?? 0;
        if (v.abs() > 260) {
          _switchVoiceByDelta(v < 0 ? 1 : -1);
        }
      },
      child: Stack(
        fit: StackFit.expand,
        children: [
          ReadingWindow(
            key: ObjectKey(_passage),
            lines: _passage.lines,
            activeLine: activeLine,
            ink: pal.ink,
            onSelect: _jumpToLine,
          ),
          Positioned(
            top: 46,
            bottom: 28,
            right: 2,
            width: 48,
            child: VerticalGlassVernier(
              key: const Key('vertical_glass_vernier'),
              palette: pal,
              progress: visualProgress,
              totalSeconds: _totalSeconds,
              lineCount: _passage.lines.length,
              onScrubUpdate: (p) => setState(() => _scrubProgress = p),
              onScrubCancel: () => setState(() => _scrubProgress = null),
              onScrubEnd: _finishScrub,
            ),
          ),
        ],
      ),
    );
  }
}
