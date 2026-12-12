import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../models/voice_models.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/bottom_sheets.dart';
import '../widgets/braun_play_button.dart';
import '../widgets/braun_speaker_grille.dart';
import '../widgets/vertical_glass_vernier.dart';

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

  late SamplePassage _passage;
  bool _hasCustomPassage = false;

  bool _isPlaying = false;
  double? _scrubProgress;
  bool get _isScrubbing => _scrubProgress != null;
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
    _passage = SamplePassage.defaultForVoice(_voices.first.voiceId);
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
    final results = await Future.wait([
      _bridge.getEngineStatus(),
      _bridge.listVoices(),
      _bridge.isDefaultTtsEngine(),
      _bridge.getDefaultVoiceId(),
      _bridge.getSpeechRate(),
    ]);

    if (!mounted) return;
    final engineStatus = results[0] as EngineStatus;
    final loadedVoices = results[1] as List<VoiceItem>;
    final isDefaultEngine = results[2] as bool;
    final savedDefaultVoiceId = results[3] as String;
    final savedRate = results[4] as double;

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
      if (!_hasCustomPassage) {
        _passage = SamplePassage.defaultForVoice(activeVoice.voiceId);
      }
      _recomputeEstimatedSeconds();
    });
  }

  Future<void> _refreshSystemTtsStatus() async {
    final results = await Future.wait([
      _bridge.isDefaultTtsEngine(),
      _bridge.getEngineStatus(),
    ]);
    if (!mounted) return;
    final enabled = results[0] as bool;
    final status = results[1] as EngineStatus;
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
    final chars = _passage.fullText.replaceAll(RegExp(r'\s+'), '').length;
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
        _hasCustomPassage || nextVoice.languageTag == _currentVoice.languageTag;
    final resumeFrom = wasPlaying && keepPassage
        ? _lineStartProgress(_activeLineIndex())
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
        _passage = SamplePassage.defaultForVoice(nextVoice.voiceId);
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

    if (wasPlaying) {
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
      text: _passage.fullText,
      speechRate: _speechRate,
      startProgress: p,
    );
  }

  Future<void> _stopPreview() async {
    setState(() => _isPlaying = false);
    await _bridge.stopPreview();
  }

  // PreviewPlayer truncates progress * UTF-16 length to a substring offset.
  // Aim inside the first code unit so floating-point rounding cannot skip back.
  double _lineStartProgress(int index) {
    if (index == 0) return 0;
    final offset = _passage.lines
        .take(index)
        .fold<int>(0, (sum, line) => sum + line.length + 1);
    return (offset + 0.5) / _passage.fullText.length;
  }

  Future<void> _jumpToLine(int lineIndex) async {
    HapticFeedback.selectionClick();
    await _startPreview(startProgress: _lineStartProgress(lineIndex));
  }

  void _openVoiceSheet() {
    showVoiceListSheet(
      context: context,
      voices: _voices,
      currentVoice: _currentVoice,
      defaultVoiceId: _defaultVoiceId,
      isSystemDefaultTts: _isSystemDefaultTts,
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
      onOpenHyperOsGuide: _openHyperOsSheet,
    );
  }

  void _openExcerptSheet() {
    showExcerptEditorSheet(
      context: context,
      palette: _currentVoice.palette,
      currentPassage: _passage,
      onSelectPassage: (passage) {
        setState(() {
          _passage = passage;
          _hasCustomPassage = passage.isCustom;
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
    final len = _passage.lines.length;
    if (len <= 1) return 0;
    if (!_isPlaying && !_isScrubbing && _progress == 0.0) {
      return _isSystemDefaultTts ? (len > 2 ? 2 : 0) : 0;
    }
    if (_isScrubbing) return (_scrubProgress! * (len - 1)).round();
    final offset = (_progress * _passage.fullText.length).floor();
    var end = 0;
    for (var i = 0; i < len; i++) {
      end += _passage.lines[i].length + 1;
      if (offset < end) return i;
    }
    return len - 1;
  }

  @override
  Widget build(BuildContext context) {
    final targetPalette = _currentVoice.palette;
    final isCurrentDefault = _currentVoice.voiceId == _defaultVoiceId;
    final activeLine = _activeLineIndex();
    final lastLine = _passage.lines.length - 1;
    final visualProgress =
        _scrubProgress ?? (lastLine == 0 ? _progress : activeLine / lastLine);

    return TweenAnimationBuilder<MorandiPalette>(
      tween: MorandiPaletteTween(begin: _fromPalette, end: targetPalette),
      duration: const Duration(milliseconds: 450),
      curve: Curves.easeOutCubic,
      builder: (context, pal, _) {
        return AnnotatedRegion<SystemUiOverlayStyle>(
          value: const SystemUiOverlayStyle(
            statusBarColor: Colors.transparent,
            statusBarIconBrightness: Brightness.dark,
            systemNavigationBarColor: Colors.transparent,
            systemNavigationBarIconBrightness: Brightness.dark,
          ),
          child: Scaffold(
            backgroundColor: pal.surfaceFlat,
            body: ColoredBox(
              color: pal.surfaceFlat,
              child: SafeArea(
                bottom: false,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    // 1. Compact Full-Width Braun Acoustic-Wave Perforated Speaker Grille
                    BraunTopSpeakerGrille(
                      palette: pal,
                      isPlaying: _isPlaying,
                      amplitude: _amplitude,
                      height: 92,
                    ),

                    // 2. Cohesive Main Stage: Voice Title + Lyrics tightly anchored right below
                    //    the speaker grille on left; Vertical Glass Vernier co-axially locked 1:1 to lyrics on right
                    Expanded(
                      child: GestureDetector(
                        behavior: HitTestBehavior.translucent,
                        onHorizontalDragEnd: (details) {
                          final v = details.primaryVelocity ?? 0;
                          if (v < -260) {
                            _switchVoiceByDelta(1);
                          } else if (v > 260) {
                            _switchVoiceByDelta(-1);
                          }
                        },
                        child: Padding(
                          padding: const EdgeInsets.fromLTRB(26, 16, 20, 12),
                          child: _buildLyricsColumn(
                            pal,
                            activeLine,
                            isCurrentDefault,
                            VerticalGlassVernier(
                              key: const Key('vertical_glass_vernier'),
                              palette: pal,
                              progress: visualProgress,
                              totalSeconds: _totalSeconds,
                              lineCount: _passage.lines.length,
                              onScrubUpdate: (p) =>
                                  setState(() => _scrubProgress = p),
                              onScrubCancel: () =>
                                  setState(() => _scrubProgress = null),
                              onScrubEnd: (p) {
                                _scrubProgress = null;
                                final line = (p * lastLine).round();
                                _startPreview(
                                  startProgress: lastLine == 0
                                      ? p
                                      : _lineStartProgress(line),
                                );
                              },
                            ),
                          ),
                        ),
                      ),
                    ),

                    // 3. Empty-Shell Model Notice or Unenabled System TTS Prompt Bar
                    AnimatedSize(
                      duration: const Duration(milliseconds: 280),
                      curve: Curves.easeOutCubic,
                      child: !_engineStatus.ready
                          ? _buildMissingModelNoticeBar(pal)
                          : (_isSystemDefaultTts
                              ? const SizedBox.shrink()
                              : _buildEnableTtsPromptBar(pal)),
                    ),

                    // 4. Bottom 5-Control Tactile Deck (separated by serene whitespace, no harsh seam)
                    _buildBottomControlDeck(pal),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildVoiceHeaderInline(MorandiPalette pal, bool isCurrentDefault) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        GestureDetector(
          key: const Key('voice_title_picker_trigger'),
          behavior: HitTestBehavior.opaque,
          onTap: () {
            HapticFeedback.selectionClick();
            _openVoiceSheet();
          },
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: 2),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.center,
              children: [
                Flexible(
                  child: AnimatedSwitcher(
                    duration: const Duration(milliseconds: 240),
                    transitionBuilder: (child, anim) =>
                        FadeTransition(opacity: anim, child: child),
                    layoutBuilder: (current, previous) => Stack(
                      alignment: Alignment.centerLeft,
                      children: [...previous, ?current],
                    ),
                    child: Text(
                      _currentVoice.title,
                      key: ValueKey('voice_title_${_currentVoice.voiceId}'),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: pal.ink,
                        fontSize: 27,
                        fontWeight: FontWeight.w700,
                        letterSpacing: -0.5,
                        height: 1.15,
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 4),
                Icon(
                  Icons.keyboard_arrow_down_rounded,
                  size: 22,
                  color: pal.ink.withValues(alpha: 0.36),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 8),
        _buildDefaultVoicePill(pal, isCurrentDefault),
      ],
    );
  }

  Widget _buildDefaultVoicePill(MorandiPalette pal, bool isCurrentDefault) {
    return GestureDetector(
      key: const Key('default_voice_pill'),
      onTap: isCurrentDefault ? null : () => _setAsDefaultVoice(_currentVoice),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 240),
        curve: Curves.easeOutCubic,
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 3.5),
        decoration: BoxDecoration(
          color: isCurrentDefault
              ? pal.accent
              : pal.ink.withValues(alpha: 0.05),
          borderRadius: BorderRadius.circular(11),
          border: isCurrentDefault
              ? null
              : Border.all(color: pal.ink.withValues(alpha: 0.18), width: 0.8),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 5.5,
              height: 5.5,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: isCurrentDefault
                    ? const Color(0xFFFDFBF8)
                    : Colors.transparent,
                border: isCurrentDefault
                    ? null
                    : Border.all(
                        color: pal.ink.withValues(alpha: 0.55),
                        width: 1.0,
                      ),
              ),
            ),
            const SizedBox(width: 5),
            Text(
              isCurrentDefault ? '已默认' : '设为默认',
              style: TextStyle(
                color: isCurrentDefault
                    ? const Color(0xFFFDFBF8)
                    : pal.ink.withValues(alpha: 0.72),
                fontSize: 11.2,
                fontWeight: FontWeight.w500,
                height: 1.1,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildLyricsColumn(
    MorandiPalette pal,
    int activeLine,
    bool isCurrentDefault,
    Widget vernier,
  ) {
    const fontSize = 19.0;
    const lineHeight = 1.36;
    const verticalPadding = 9.0;
    final lines = _passage.lines;
    final baseFontFamily = Theme.of(context).textTheme.bodyMedium?.fontFamily;

    Widget buildLineItem(int idx) {
      final hasHighlight = _isPlaying || _isScrubbing || _isSystemDefaultTts;
      final isActive = hasHighlight && idx == activeLine;
      final dist = (idx - activeLine).abs();
      final double opacity = !hasHighlight
          ? (idx == 0 ? 0.80 : 0.56)
          : (isActive ? 0.96 : (dist == 1 ? 0.66 : 0.52));

      return GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: () => _jumpToLine(idx),
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: verticalPadding),
          child: AnimatedDefaultTextStyle(
            duration: const Duration(milliseconds: 220),
            curve: Curves.easeOutCubic,
            style: TextStyle(
              fontFamily: baseFontFamily,
              color: pal.ink.withValues(alpha: opacity),
              fontSize: fontSize,
              fontWeight: isActive ? FontWeight.w600 : FontWeight.w400,
              height: lineHeight,
              letterSpacing: 0.1,
            ),
            child: Text(
              lines[idx],
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ),
      );
    }

    Widget excerptTag() => GestureDetector(
      key: const Key('excerpt_editor_trigger'),
      behavior: HitTestBehavior.opaque,
      onTap: () {
        HapticFeedback.selectionClick();
        _openExcerptSheet();
      },
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
        decoration: BoxDecoration(
          color: pal.ink.withValues(alpha: 0.055),
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              _passage.title,
              style: TextStyle(
                color: pal.inkSecondary.withValues(alpha: 0.90),
                fontSize: 12.8,
                fontWeight: FontWeight.w500,
              ),
            ),
            const SizedBox(width: 5),
            Icon(
              Icons.edit_outlined,
              size: 13,
              color: pal.inkSecondary.withValues(alpha: 0.82),
            ),
          ],
        ),
      ),
    );

    if (lines.length <= 7) {
      // The scale spans the centres of the first and last single-line rows.
      final rowHeight =
          MediaQuery.textScalerOf(context).scale(fontSize) * lineHeight +
          2 * verticalPadding;
      const trackInset = VerticalGlassVernier.trackInset;
      final inset = (trackInset - rowHeight / 2).clamp(0.0, trackInset);
      return SingleChildScrollView(
        physics: const ClampingScrollPhysics(),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const SizedBox(height: 50),
            _buildVoiceHeaderInline(pal, isCurrentDefault),
            const SizedBox(height: 33),
            ConstrainedBox(
              constraints: const BoxConstraints(
                minWidth: double.infinity,
                minHeight: VerticalGlassVernier.minHeight,
              ),
              child: Stack(
                children: [
                  Padding(
                    padding: EdgeInsets.fromLTRB(0, inset, 56, inset),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        for (int i = 0; i < lines.length; i++) buildLineItem(i),
                      ],
                    ),
                  ),
                  Positioned(
                    right: 0,
                    top: 0,
                    bottom: 0,
                    width: 48,
                    child: vernier,
                  ),
                ],
              ),
            ),
            const SizedBox(height: 8),
            excerptTag(),
          ],
        ),
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _buildVoiceHeaderInline(pal, isCurrentDefault),
        const SizedBox(height: 16),
        Expanded(
          child: Row(
            children: [
              Expanded(
                child: ListView.builder(
                  padding: const EdgeInsets.symmetric(vertical: 6),
                  itemCount: lines.length,
                  itemBuilder: (_, i) => buildLineItem(i),
                ),
              ),
              const SizedBox(width: 8),
              vernier,
            ],
          ),
        ),
        const SizedBox(height: 8),
        excerptTag(),
      ],
    );
  }

  Widget _buildMissingModelNoticeBar(MorandiPalette pal) {
    final message =
        (_engineStatus.error != null && _engineStatus.error!.trim().isNotEmpty)
            ? _engineStatus.error!.trim()
            : '未找到内置模型文件（.qtts）';
    return Padding(
      padding: const EdgeInsets.fromLTRB(26, 0, 26, 14),
      child: Container(
        key: const Key('missing_model_notice_bar'),
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 11),
        decoration: BoxDecoration(
          color: pal.ink.withValues(alpha: 0.88),
          borderRadius: BorderRadius.circular(15),
        ),
        child: Row(
          children: [
            Icon(
              Icons.info_outline_rounded,
              size: 16,
              color: const Color(0xFFF3ECE6).withValues(alpha: 0.88),
            ),
            const SizedBox(width: 9),
            Expanded(
              child: Text(
                '$message · 请安装含模型版本或放入 models/ 目录',
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  color: Color(0xFFF3ECE6),
                  fontSize: 12.5,
                  fontWeight: FontWeight.w500,
                  height: 1.35,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildEnableTtsPromptBar(MorandiPalette pal) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(26, 0, 26, 14),
      child: Container(
        key: const Key('enable_system_tts_bar'),
        padding: const EdgeInsets.fromLTRB(16, 9, 9, 9),
        decoration: BoxDecoration(
          color: const Color(0xFF2D2824),
          borderRadius: BorderRadius.circular(15),
        ),
        child: Row(
          children: [
            const Expanded(
              child: Text(
                '尚未设为系统默认语音',
                style: TextStyle(
                  color: Color(0xFFF3ECE6),
                  fontSize: 13.5,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ),
            const SizedBox(width: 10),
            Material(
              color: const Color(0xFFF5EFE9),
              borderRadius: BorderRadius.circular(17),
              child: InkWell(
                key: const Key('open_tts_settings_btn'),
                borderRadius: BorderRadius.circular(17),
                onTap: () {
                  HapticFeedback.mediumImpact();
                  _bridge.openTtsSettings();
                },
                child: const Padding(
                  padding: EdgeInsets.symmetric(horizontal: 13, vertical: 7),
                  child: Text(
                    '一键开启 →',
                    style: TextStyle(
                      color: Color(0xFF28221E),
                      fontSize: 12.5,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildBottomControlDeck(MorandiPalette pal) {
    final bottomSafe = MediaQuery.of(context).padding.bottom;
    return Padding(
      padding: EdgeInsets.fromLTRB(20, 8, 20, bottomSafe + 42),
      child: SizedBox(
        height: 46,
        child: Stack(
          alignment: Alignment.center,
          children: [
            // Left utility: Speed control aligned flush with 26dp left text margin
            Align(
              alignment: Alignment.centerLeft,
              child: _DeckTextButton(
                key: const Key('speed_cycle_btn'),
                label: _formatSpeed(_speechRate),
                color: pal.ink.withValues(alpha: 0.62),
                onTap: _cycleSpeed,
              ),
            ),
            // Dead-center focal anchor: Braun horizontal monochrome matte clay 3-key capsule
            BraunTransportPill(
              palette: pal,
              isPlaying: _isPlaying,
              prevKey: const Key('prev_voice_btn'),
              playKey: const Key('play_pause_btn'),
              nextKey: const Key('next_voice_btn'),
              onPrev: () => _switchVoiceByDelta(-1),
              onTogglePlay: _togglePlayPause,
              onNext: () => _switchVoiceByDelta(1),
            ),
            // Right utility: Solid 3-bar voice channel list aligned straight under the right vernier axis
            Align(
              alignment: Alignment.centerRight,
              child: _VoiceListDeckButton(
                key: const Key('voice_list_btn'),
                color: pal.ink.withValues(alpha: 0.62),
                onTap: () {
                  HapticFeedback.selectionClick();
                  _openVoiceSheet();
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _DeckTextButton extends StatelessWidget {
  const _DeckTextButton({
    super.key,
    required this.label,
    required this.color,
    required this.onTap,
  });

  final String label;
  final Color color;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: '切换语速 $label',
      child: InkWell(
        borderRadius: BorderRadius.circular(14),
        onTap: onTap,
        child: ConstrainedBox(
          constraints: const BoxConstraints(minWidth: 58, minHeight: 44),
          child: Padding(
            padding: const EdgeInsets.only(left: 6, right: 4),
            child: Align(
              alignment: Alignment.centerLeft,
              widthFactor: 1.0,
              child: FittedBox(
                fit: BoxFit.scaleDown,
                child: Text(
                  label,
                  maxLines: 1,
                  softWrap: false,
                  style: TextStyle(
                    color: color,
                    fontSize: 15.0,
                    fontWeight: FontWeight.w600,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// Custom solid-bar 3-tier voice channel selector icon aligned underneath the right vernier.
class _VoiceListDeckButton extends StatelessWidget {
  const _VoiceListDeckButton({
    super.key,
    required this.color,
    required this.onTap,
  });

  final Color color;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: '音色列表与系统设置',
      child: InkWell(
        borderRadius: BorderRadius.circular(22),
        onTap: onTap,
        child: SizedBox(
          width: 48,
          height: 44,
          child: Center(
            child: CustomPaint(
              size: const Size(18, 15),
              painter: _SolidListBarsPainter(color: color),
            ),
          ),
        ),
      ),
    );
  }
}

class _SolidListBarsPainter extends CustomPainter {
  const _SolidListBarsPainter({required this.color});

  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = color
      ..style = PaintingStyle.fill;
    const double barH = 2.5;
    const Radius r = Radius.circular(1.25);
    final widths = [size.width, size.width * 0.78, size.width * 0.54];
    final ys = [2.5, size.height / 2 - barH / 2, size.height - 2.5 - barH];
    for (int i = 0; i < 3; i++) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(Rect.fromLTWH(0, ys[i], widths[i], barH), r),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _SolidListBarsPainter oldDelegate) =>
      oldDelegate.color != color;
}
