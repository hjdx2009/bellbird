import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../models/passage_timeline.dart';
import '../models/voice_models.dart';
import '../models/reading_setup.dart';
import '../services/tts_platform_channel.dart';
import '../services/role_api.dart';
import '../widgets/role_menu.dart';
import 'role_editor.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/excerpt_editor_sheet.dart';
import '../widgets/reading_settings_sheet.dart';
import '../widgets/voice_list_sheet.dart';
import '../widgets/player_controls.dart';
import '../widgets/voice_header.dart';
import '../widgets/vertical_glass_vernier.dart';
import '../widgets/reading_window.dart';

/// Single-page voice selection and audition controls.
class BraunVoiceHome extends StatefulWidget {
  const BraunVoiceHome({super.key, this.bridge, this.roleApi});
  final RoleApi? roleApi;

  final VoicePlatformBridge? bridge;

  @override
  State<BraunVoiceHome> createState() => _BraunVoiceHomeState();
}

class _BraunVoiceHomeState extends State<BraunVoiceHome>
    with WidgetsBindingObserver {
  static const List<double> _speedStops = [1.0, 1.25, 1.5, 2.0];

  late final VoicePlatformBridge _bridge;
  late final RoleApi? _roleApi =
      widget.roleApi ?? (widget.bridge == null ? RoleApi() : null);
  RoleCatalog? _catalog;
  bool _initialCleanup = true;
  StreamSubscription<PreviewPlaybackEvent>? _playbackSub;

  List<VoiceItem> _voices = VoiceItem.fallbackDefaults();
  late final _playback = ValueNotifier<VoicePlayback>((
    voice: _voices.first,
    phase: PreviewPhase.loading,
    amplitude: 0.0,
  ));
  VoiceItem get _currentVoice => _playback.value.voice;
  PreviewPhase get _phase => _playback.value.phase;
  int _requestId = 0;
  double _retryProgress = 0;
  bool _loading = true;
  bool _showWaitHint = false;
  Timer? _hintTimer;
  VoiceItem? _pendingVoice;
  int _selectionRevision = 0;
  late Future<void> _voiceLoad;
  final _reading = ReadingSetupState();
  Timer? _confirmationTimer;
  Future<SettingsDestination>? _launch;
  bool _configuring = false;
  int _refreshRevision = 0;
  double _speechRate = 1.0;
  EngineStatus _engineStatus = const EngineStatus(ready: false);

  late PassageTimeline _timeline;
  SamplePassage get _passage => _timeline.passage;

  double? _scrubProgress;
  double _progress = 0.0;
  int _totalSeconds = 12;

  MorandiPalette _fromPalette = MorandiPalette.dustyRose;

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
    _voiceLoad = _hydrateFromNative();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _confirmationTimer?.cancel();
    _hintTimer?.cancel();
    _playbackSub?.cancel();
    _playback.dispose();
    _bridge.stopPreview();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _refreshSystemTtsStatus();
    } else if (state == AppLifecycleState.paused && _phase.active) {
      _stopPreview();
    }
  }

  void _setPreview(
    PreviewPhase phase, {
    double amplitude = 0,
    VoiceItem? voice,
  }) {
    if (!phase.waiting) {
      _hintTimer?.cancel();
      _showWaitHint = false;
    } else if (!_phase.waiting) {
      _hintTimer = Timer(const Duration(milliseconds: 500), () {
        if (mounted && _phase.waiting) setState(() => _showWaitHint = true);
      });
    }
    _playback.value = (
      voice: voice ?? _currentVoice,
      phase: phase,
      amplitude: amplitude,
    );
  }

  void _subscribePlayback() {
    _playbackSub = _bridge.playbackEvents.listen(
      (event) {
        if (!mounted || event.requestId != _requestId || !_phase.active) return;
        setState(() {
          if (event.failed) {
            _setPreview(PreviewPhase.failed);
            return;
          }
          if (event.progress >= 0.0) _progress = event.progress.clamp(0.0, 1.0);
          if (event.totalMs > 0) {
            _totalSeconds = (event.totalMs / 1000).round().clamp(1, 3599);
          }
          if (event.completed) _progress = 0;
          if (event.playing && !event.completed) {
            _setPreview(PreviewPhase.playing, amplitude: event.amplitude);
          } else {
            _setPreview(PreviewPhase.ready);
          }
        });
      },
      onError: (_) {
        if (mounted && _phase.active) {
          setState(() => _setPreview(PreviewPhase.failed));
        }
      },
    );
  }

  Future<void> _hydrateFromNative() async {
    final revision = _refreshRevision;
    final (
      engineStatus,
      loadedVoices,
      setup,
      savedDefaultVoiceId,
      savedRate,
      catalog,
    ) = await (
      _bridge.getEngineStatus(),
      _bridge.listVoices(),
      _bridge.readingSetup(),
      _bridge.getDefaultVoiceId(),
      _bridge.getSpeechRate(),
      _readRoles(),
    ).wait;
    if (!mounted) return;

    final voices =
        catalog?.voices ??
        (loadedVoices.isNotEmpty ? loadedVoices : VoiceItem.fallbackDefaults());
    final matchedIdx = voices.indexWhere(
      (v) => v.voiceId == (catalog?.activeId ?? savedDefaultVoiceId),
    );
    final initialIdx = matchedIdx >= 0 ? matchedIdx : 0;
    final activeVoice = voices[initialIdx];

    setState(() {
      if (revision == _refreshRevision) {
        _engineStatus = engineStatus;
        _reading.refresh(setup, modelReady: engineStatus.ready);
      }
      _catalog = catalog;
      _voices = voices;
      _loading = false;
      _playback.value = (
        voice: activeVoice,
        phase: _phase == PreviewPhase.queued
            ? PreviewPhase.queued
            : PreviewPhase.ready,
        amplitude: 0.0,
      );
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
    // Avoid a resume racing first-load state and overwriting a queued request.
    if (_loading) {
      await _voiceLoad;
      if (!mounted) return;
    }
    final revision = ++_refreshRevision;
    // A rapid return can race the method-channel response.
    await _launch;
    if (!mounted || revision != _refreshRevision) return;
    final (setup, status) = await (
      _bridge.readingSetup(),
      _bridge.getEngineStatus(),
    ).wait;
    if (!mounted || revision != _refreshRevision) return;
    final becameReady = !_loading && !_engineStatus.ready && status.ready;
    setState(() {
      _engineStatus = status;
      _reading.refresh(setup, modelReady: status.ready);
    });
    _confirmationTimer?.cancel();
    if (_reading.prompt == ReadingPrompt.confirmed) {
      _confirmationTimer = Timer(const Duration(seconds: 3), () {
        if (mounted) setState(_reading.dismissConfirmation);
      });
    }
    if (becameReady) {
      _loading = true;
      _voiceLoad = _hydrateFromNative();
      await _voiceLoad;
    }
  }

  Future<SettingsDestination> _launchSettings(bool general) async {
    final route = await _bridge.openTtsSettings(general: general);
    if (route == SettingsDestination.tts ||
        route == SettingsDestination.general) {
      _reading.openedSettings();
    }
    return route;
  }

  Future<void> _enableReading({bool showGuide = false}) async {
    if (_configuring) return;
    _configuring = true;
    try {
      if (!showGuide && _reading.prompt == ReadingPrompt.unknown) {
        await _refreshSystemTtsStatus();
        if (!mounted || _reading.prompt != ReadingPrompt.unknown) return;
        showGuide = true;
      }
      final setup = _reading.snapshot;
      if (showGuide || (!setup.opened && setup.enabled != true)) {
        final proceed = await showReadingGuide(
          context: context,
          palette: _currentVoice.palette,
        );
        if (!mounted || proceed != true) return;
      }
      var general = false;
      while (mounted) {
        _launch = _launchSettings(general);
        final route = await _launch;
        if (!mounted ||
            route == SettingsDestination.tts ||
            route == SettingsDestination.general) {
          return;
        }
        final retry = await showReadingGuide(
          context: context,
          palette: _currentVoice.palette,
          fallback: route,
        );
        if (retry != true) return;
        general = route == SettingsDestination.manual;
      }
    } finally {
      _launch = null;
      _configuring = false;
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
    final secs =
        ((chars.clamp(1, 5000) * 0.18) / (_catalog == null ? _speechRate : 1.0))
            .round();
    _totalSeconds = secs.clamp(2, 120);
  }

  String _formatSpeed(double rate) {
    if (rate == 1.25) return '1.25×';
    return '${rate.toStringAsFixed(1)}×';
  }

  Future<void> _switchVoiceByDelta(int delta) async {
    // Resolve relative to the persisted selection, never to the fallback list.
    await _voiceLoad;
    if (!mounted || _voices.length <= 1) return;
    final index = _voices.indexOf(_pendingVoice ?? _currentVoice);
    await _selectVoice(_voices[(index + delta) % _voices.length]);
  }

  Future<void> _selectVoice(VoiceItem voice, {bool fromSheet = false}) async {
    if (_pendingVoice == null && voice == _currentVoice) {
      if (fromSheet) await _togglePlayPause();
      return;
    }
    if (!_engineStatus.ready) return;
    // MethodChannel writes are ordered. Only the latest tap should start audio.
    final revision = ++_selectionRevision;
    _pendingVoice = voice;
    try {
      if (voice.style != null) {
        await _roleApi!.select(voice.voiceId);
      } else {
        await _bridge.setDefaultVoiceId(voice.voiceId);
      }
    } on PlatformException {
      if (mounted && revision == _selectionRevision) {
        ScaffoldMessenger.of(context)
            .showSnackBar(const SnackBar(content: Text('未能切换音色，请重试')));
      }
      return;
    } finally {
      if (revision == _selectionRevision) _pendingVoice = null;
    }
    if (!mounted || revision != _selectionRevision) return;

    HapticFeedback.selectionClick();
    final keep =
        _passage.isCustom || voice.languageTag == _currentVoice.languageTag;
    final play =
        (_phase.active || fromSheet) &&
        WidgetsBinding.instance.lifecycleState != AppLifecycleState.paused;
    // Before audio starts, the visual focus may be a placeholder line.
    final resume = switch (_phase) {
      _ when !play || !keep => 0.0,
      PreviewPhase.queued || PreviewPhase.generating => _retryProgress,
      _ => _timeline.startOf(_activeLineIndex()),
    };
    setState(() {
      _fromPalette = _currentVoice.palette;
      if (_catalog case final catalog?) {
        _catalog = RoleCatalog(
          catalog.voices,
          voice.voiceId,
          catalog.canImport,
        );
      }
      _setPreview(PreviewPhase.ready, voice: voice);
      _progress = 0;
      if (!keep) {
        _timeline = PassageTimeline(
          SamplePassage.defaultForVoice(voice.voiceId),
        );
      }
      _recomputeEstimatedSeconds();
    });
    if (play) await _startPreview(startProgress: resume);
  }

  Future<void> _cycleSpeed() async {
    await _voiceLoad;
    if (!mounted) return;
    final idx = _speedStops.indexOf(_speechRate);
    final nextRate = _speedStops[(idx + 1) % _speedStops.length];
    HapticFeedback.selectionClick();

    final resumeFrom = _progress;
    final wasPlaying = _phase.active;

    setState(() {
      _speechRate = nextRate;
      _recomputeEstimatedSeconds();
    });
    await _bridge.setSpeechRate(nextRate);

    if (mounted && wasPlaying && _phase.active && _speechRate == nextRate) {
      await _startPreview(startProgress: resumeFrom);
    }
  }

  Future<void> _togglePlayPause() async {
    if (_phase.active) {
      await _stopPreview();
    } else {
      final start = _phase == PreviewPhase.failed
          ? _retryProgress
          : (_progress >= 0.96 ? 0.0 : _progress);
      await _startPreview(startProgress: start);
    }
  }

  Future<void> _startPreview({required double startProgress}) async {
    final id = ++_requestId;
    _retryProgress = startProgress.clamp(0.0, 0.92);
    if (_loading) {
      setState(() => _setPreview(PreviewPhase.queued));
      await _voiceLoad;
      if (!mounted || id != _requestId) return;
    }
    if (!_engineStatus.ready) {
      setState(() => _setPreview(PreviewPhase.ready));
      HapticFeedback.lightImpact();
      return;
    }
    setState(() {
      _progress = _retryProgress;
      _setPreview(PreviewPhase.generating);
    });
    try {
      await _bridge.startPreview(
        requestId: id,
        voiceId: _currentVoice.speakerId,
        controlPrompt: _currentVoice.style?.prompt,
        text: _timeline.text,
        speechRate: _catalog == null ? _speechRate : 1.0,
        startProgress: _progress,
      );
    } on Exception {
      if (mounted && id == _requestId) {
        setState(() => _setPreview(PreviewPhase.failed));
      }
    }
  }

  Future<void> _stopPreview() async {
    ++_requestId;
    final queued = _phase == PreviewPhase.queued;
    setState(
      () => _setPreview(_loading ? PreviewPhase.loading : PreviewPhase.ready),
    );
    if (!queued) await _bridge.stopPreview();
  }

  Future<void> _jumpToLine(int lineIndex) async {
    HapticFeedback.selectionClick();
    await _startPreview(startProgress: _timeline.startOf(lineIndex));
  }

  Future<RoleCatalog?> _readRoles() async {
    try {
      final catalog = await _roleApi?.load();
      if (_initialCleanup && catalog != null && mounted) {
        _initialCleanup = false;
        await _roleApi!.cleanup();
      }
      return catalog;
    } on PlatformException {
      return null;
    }
  }

  Future<void> _openVoiceSheet() async {
    await _voiceLoad;
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    final catalog = _catalog;
    bool create = false;
    VoiceItem? manage;
    await showVoiceListSheet(
      context: context,
      voices: _voices,
      playback: _playback,
      onTap: (voice) => _selectVoice(voice, fromSheet: true),
      onCreate: catalog == null
          ? null
          : () {
              create = true;
              Navigator.pop(context);
            },
      onManage: (voice) {
        manage = voice;
        Navigator.pop(context);
      },
    );
    if (!mounted || catalog == null || (!create && manage == null)) return;
    await _manageRole(manage);
  }

  Future<void> _manageRole(VoiceItem? voice) async {
    final api = _roleApi!;
    final catalog = _catalog!;
    final action = voice == null
        ? RoleAction.edit
        : await showRoleMenu(context, voice);
    if (!mounted || action == null) return;
    final deleting = action == RoleAction.delete;
    if (deleting &&
        !await confirmRoleDeletion(
          context,
          voice!,
          voice.voiceId == _currentVoice.voiceId,
        )) {
      return;
    }
    if (!mounted) return;
    if (_phase.active) await _stopPreview();
    if (!mounted) return;
    try {
      if (deleting) {
        await api.delete(voice!.voiceId);
      } else {
        final saved = await Navigator.push<bool>(
          context,
          MaterialPageRoute(
            builder: (_) => RoleEditor(
              api: api,
              bridge: _bridge,
              palette: voice?.palette ?? _currentVoice.palette,
              catalog: catalog,
              initial: voice,
              copy: action == RoleAction.duplicate,
              sentence: _passage.lines[_activeLineIndex()],
            ),
          ),
        );
        if (saved != true) return;
      }
      final next = await api.load();
      if (!mounted) return;
      if (next == null) throw PlatformException(code: 'ROLE_UNAVAILABLE');
      setState(() {
        _fromPalette = _currentVoice.palette;
        _catalog = next;
        _voices = next.voices;
        final selected = _voices.firstWhere(
          (v) => v.voiceId == next.activeId,
          orElse: () => _voices.first,
        );
        _setPreview(PreviewPhase.ready, voice: selected);
      });
    } on PlatformException {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(const SnackBar(content: Text('角色更新失败，请重试')));
      }
    } finally {
      await api.cleanup();
    }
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

  Future<void> _openSettings() async {
    final action = await showReadingSettings(
      context: context,
      palette: _currentVoice.palette,
      setup: _reading.snapshot,
      openBattery: _bridge.openHyperOsBatterySettings,
      openAutoStart: _bridge.openHyperOsAutoStartSettings,
      bridge: _bridge,
    );
    if (!mounted || action == null) return;
    await _enableReading(showGuide: action == ReadingSettingsAction.guide);
  }

  int _activeLineIndex() {
    if (_scrubProgress case final position?) {
      return _timeline.lineAtSlider(position);
    }
    // Show context above the focus line before the first playback.
    if (_phase != PreviewPhase.playing &&
        _progress == 0 &&
        _timeline.lastLine >= 2) {
      return 2;
    }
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
                          compact: compact,
                          playing: _phase == PreviewPhase.playing,
                          amplitude: _playback.value.amplitude,
                          onSelect: _voices.length > 1 ? _openVoiceSheet : null,
                          onSettings: _openSettings,
                        ),
                        Expanded(child: _buildReader(pal)),
                        PlayerControls(
                          palette: pal,
                          compact: compact,
                          phase: _phase,
                          singleVoice: _voices.length == 1,
                          roleMode: _catalog != null,
                          showWaitHint: _showWaitHint,
                          speed: _formatSpeed(_speechRate),
                          engineStatus: _engineStatus,
                          prompt: _reading.prompt,
                          onEdit: _openExcerptSheet,
                          onSettings: _openSettings,
                          onEnable: _enableReading,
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
      onHorizontalDragEnd: _voices.length == 1
          ? null
          : (details) {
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
