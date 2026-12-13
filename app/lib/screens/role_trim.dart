import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../services/role_api.dart';
import '../theme/morandi_palettes.dart';

typedef ImportedVoice = ({String source, VoiceRegion region});

class RoleTrim extends StatefulWidget {
  const RoleTrim({
    super.key,
    required this.clip,
    required this.palette,
    required this.api,
    required this.name,
    this.initial,
  });
  final ReferenceClip clip;
  final VoiceRegion? initial;
  final String name;
  final RoleApi api;
  final MorandiPalette palette;
  @override
  State<RoleTrim> createState() => _RoleTrimState();
}

class _RoleTrimState extends State<RoleTrim> with WidgetsBindingObserver {
  late int start = widget.initial?.startMs ?? 0;
  late int end =
      widget.initial?.endMs ?? widget.clip.durationMs.clamp(0, 10000);
  bool authorized = false, playing = false, busy = false;
  String? error;
  Timer? timer;
  int revision = 0;
  VoiceRegion get region => VoiceRegion(widget.clip, start, end);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused && playing) _stop();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    timer?.cancel();
    if (playing) unawaited(widget.api.stop());
    if (busy) unawaited(widget.api.cancel());
    super.dispose();
  }

  void _stop() {
    revision++;
    timer?.cancel();
    if (playing) {
      setState(() => playing = false);
      unawaited(widget.api.stop());
    }
  }

  Future<void> _play() async {
    if (playing) {
      _stop();
      return;
    }
    final token = ++revision;
    setState(() {
      playing = true;
      error = null;
    });
    try {
      final ok = await widget.api.play(region);
      if (!mounted || token != revision) return;
      if (!ok) {
        _stop();
        return;
      }
      timer = Timer(Duration(milliseconds: region.duration), _stop);
    } on Exception {
      if (mounted && token == revision) {
        setState(() {
          playing = false;
          error = '原声播放失败，请重新选择片段';
        });
      }
    }
  }

  Future<void> _use() async {
    if (busy || !authorized) return;
    _stop();
    setState(() {
      busy = true;
      error = null;
    });
    try {
      final source = await widget.api.enroll(region, widget.name);
      if (!mounted) return;
      busy = false;
      Navigator.of(context)
          .pop<ImportedVoice>((source: source, region: region));
    } on Exception {
      if (mounted) {
        setState(() {
          busy = false;
          error = '未能提取声音，请换一段清晰的独白';
        });
      }
    }
  }

  void _set(int a, int b) {
    _stop();
    setState(() {
      start = a.clamp(0, end - 1000);
      end = b.clamp(start + 1000, widget.clip.durationMs);
      error = null;
    });
  }

  String _time(int ms) =>
      '${(ms ~/ 60000).toString().padLeft(2, '0')}:${((ms ~/ 1000) % 60).toString().padLeft(2, '0')}.${ms ~/ 100 % 10}';

  Widget _edge(bool left) {
    void nudge(int delta) =>
        left ? _set(start + delta, end) : _set(start, end + delta);
    return Column(
      children: [
        Text(
          left ? '起点' : '终点',
          style: TextStyle(color: widget.palette.inkSecondary, fontSize: 12),
        ),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            IconButton(
              tooltip: '提前 0.1 秒',
              onPressed: () => nudge(-100),
              icon: const Icon(Icons.remove, size: 16),
            ),
            Text(
              _time(left ? start : end),
              style: const TextStyle(
                fontSize: 14,
                fontFeatures: [FontFeature.tabularFigures()],
              ),
            ),
            IconButton(
              tooltip: '延后 0.1 秒',
              onPressed: () => nudge(100),
              icon: const Icon(Icons.add, size: 16),
            ),
          ],
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final p = widget.palette;
    final length = widget.clip.durationMs;
    return Scaffold(
      backgroundColor: p.surfaceBottom,
      appBar: AppBar(
        backgroundColor: Colors.transparent,
        centerTitle: true,
        title: Text(
          busy ? '克隆声音' : '截取人声',
          style: const TextStyle(fontSize: 16),
        ),
      ),
      body: SafeArea(
        child: busy
            ? Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    CircularProgressIndicator(color: p.accent, strokeWidth: 2),
                    const SizedBox(height: 22),
                    const Text('正在准备声音'),
                    TextButton(
                      onPressed: () => Navigator.pop(context),
                      child: const Text('取消处理'),
                    ),
                  ],
                ),
              )
            : ListView(
                padding: const EdgeInsets.fromLTRB(25, 38, 25, 22),
                children: [
                  const Text(
                    '选一段清晰的独白',
                    style: TextStyle(fontSize: 23, fontWeight: FontWeight.w500),
                  ),
                  const SizedBox(height: 10),
                  Text(
                    '拖动两端，选取只有一个人说话的片段。',
                    style: TextStyle(color: p.inkSecondary, height: 1.6),
                  ),
                  const SizedBox(height: 24),
                  Row(
                    children: [
                      Icon(Icons.graphic_eq_rounded, color: p.accent),
                      const SizedBox(width: 10),
                      Expanded(
                        child: Text(
                          widget.clip.name,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      TextButton(
                        onPressed: () => Navigator.pop(context),
                        child: Text('返回', style: TextStyle(color: p.accent)),
                      ),
                    ],
                  ),
                  if (length >= 30000)
                    Text('当前载入前 30 秒', style: TextStyle(color: p.inkSecondary)),
                  const SizedBox(height: 28),
                  Text(
                    '已选 ${(region.duration / 1000).toStringAsFixed(1)} 秒',
                    style: const TextStyle(fontSize: 15),
                  ),
                  const SizedBox(height: 18),
                  SizedBox(
                    height: 116,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 16),
                          child: CustomPaint(
                            painter: _Peaks(
                              widget.clip.peaks,
                              start / length,
                              end / length,
                              p.accent,
                            ),
                          ),
                        ),
                        SliderTheme(
                          data: SliderTheme.of(context).copyWith(
                            trackHeight: 1,
                            trackShape: const RectangularSliderTrackShape(),
                            rangeTrackShape:
                                const RectangularRangeSliderTrackShape(),
                            activeTrackColor: Colors.transparent,
                            inactiveTrackColor: Colors.transparent,
                            thumbColor: p.accent,
                            overlayShape: const RoundSliderOverlayShape(
                              overlayRadius: 16,
                            ),
                            rangeThumbShape: const RoundRangeSliderThumbShape(
                              enabledThumbRadius: 7,
                            ),
                          ),
                          child: RangeSlider(
                            key: const Key('voice_region'),
                            min: 0,
                            max: length.toDouble(),
                            values: RangeValues(
                              start.toDouble(),
                              end.toDouble(),
                            ),
                            semanticFormatterCallback: (v) => _time(v.round()),
                            onChanged: (v) =>
                                _set(v.start.round(), v.end.round()),
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 15),
                  Row(
                    children: [
                      Expanded(
                        child: FittedBox(
                          fit: BoxFit.scaleDown,
                          child: _edge(true),
                        ),
                      ),
                      IconButton.filledTonal(
                        key: const Key('raw_play'),
                        tooltip: playing ? '停止原声' : '播放原声',
                        style: IconButton.styleFrom(
                          backgroundColor: p.accent.withValues(alpha: .16),
                          foregroundColor: p.accent,
                        ),
                        onPressed: _play,
                        icon: Icon(
                          playing
                              ? Icons.pause_rounded
                              : Icons.play_arrow_rounded,
                          size: 30,
                        ),
                      ),
                      Expanded(
                        child: FittedBox(
                          fit: BoxFit.scaleDown,
                          child: _edge(false),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 46),
                  if (error != null)
                    Text(
                      error!,
                      style: const TextStyle(color: Color(0xffffc4ac)),
                    ),
                  CheckboxListTile(
                    key: const Key('voice_consent'),
                    controlAffinity: ListTileControlAffinity.leading,
                    contentPadding: EdgeInsets.zero,
                    activeColor: p.accent,
                    checkColor: p.surfaceBottom,
                    title: Text(
                      '这是我的声音，或已获本人授权',
                      style: TextStyle(fontSize: 13, color: p.inkSecondary),
                    ),
                    value: authorized,
                    onChanged: (v) => setState(() => authorized = v == true),
                  ),
                  FilledButton(
                    key: const Key('use_clip'),
                    onPressed: authorized ? _use : null,
                    style: FilledButton.styleFrom(
                      backgroundColor: p.accent,
                      foregroundColor: p.surfaceBottom,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(16),
                      ),
                      minimumSize: const Size.fromHeight(52),
                    ),
                    child: const Text('使用这段声音'),
                  ),
                ],
              ),
      ),
    );
  }
}

class _Peaks extends CustomPainter {
  const _Peaks(this.values, this.start, this.end, this.color);
  final List<double> values;
  final double start, end;
  final Color color;
  @override
  void paint(Canvas canvas, Size size) {
    final rect = Rect.fromLTRB(
      size.width * start,
      0,
      size.width * end,
      size.height,
    );
    final paint = Paint()..color = color.withValues(alpha: .09);
    canvas.drawRect(rect, paint);
    paint
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.3
      ..color = color;
    canvas.drawRect(rect, paint);
    for (var i = 0; i < values.length; i++) {
      final t = (i + .5) / values.length;
      final h = values[i].clamp(.02, 1) * size.height * .44;
      final x = t * size.width;
      paint.color = color.withValues(
        alpha: t >= start && t <= end ? 0.9 : 0.22,
      );
      canvas.drawLine(
        Offset(x, size.height / 2 - h),
        Offset(x, size.height / 2 + h),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_Peaks old) =>
      old.start != start ||
      old.end != end ||
      old.values != values ||
      old.color != color;
}
