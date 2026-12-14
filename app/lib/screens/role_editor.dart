import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/voice_models.dart';
import '../services/role_api.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/voice_ribbon.dart';
import '../widgets/role_menu.dart';
import '../widgets/sheet_container.dart';
import 'role_trim.dart';

class RoleEditor extends StatefulWidget {
  const RoleEditor({
    super.key,
    required this.api,
    required this.bridge,
    required this.palette,
    required this.catalog,
    required this.sentence,
    this.initial,
    this.copy = false,
  });
  final RoleApi api;
  final VoicePlatformBridge bridge;
  final MorandiPalette palette;
  final RoleCatalog catalog;
  final String sentence;
  final VoiceItem? initial;
  final bool copy;

  @override
  State<RoleEditor> createState() => _RoleEditorState();
}

class _RoleEditorState extends State<RoleEditor> with WidgetsBindingObserver {
  // Editor previews must never be interpreted as home playback, even after a quick pop.
  static int _nextId = 0;
  int? _request;
  StreamSubscription<PreviewPlaybackEvent>? _events;
  late final TextEditingController _name = TextEditingController();
  late final TextEditingController _prompt;
  bool _didInitName = false;
  static String _sanitizePrompt(String raw) => raw
      .replaceAll(RegExp(r'[()（）<>|\s\x00-\x1f\x7f-\x9f]+'), ' ')
      .trim();

  late String _sentence = widget.sentence;
  late String _source = widget.initial?.style?.source ?? '';
  late bool _designed =
      _source.isNotEmpty && (widget.initial?.style?.designed ?? false);
  late String _designedPrompt = _designed
      ? _sanitizePrompt(widget.initial?.style?.prompt ?? '')
      : '';
  late bool _dirty = widget.copy;
  VoiceRegion? _region;
  PreviewPhase _phase = PreviewPhase.ready;
  double _amplitude = 0;
  bool _saving = false;
  bool _picking = false;
  String? _error;
  bool get _editing => widget.initial != null && !widget.copy;
  bool get _hasReferenceMedia => _source.isNotEmpty && !_designed;
  bool get _hasMatchingDesignedAnchor =>
      _designed && _source.isNotEmpty && _description == _designedPrompt;
  String _resolvedTitle(AppStrings s) => _name.text.trim().isEmpty
      ? widget.catalog.nextName(format: s.newRoleName)
      : _name.text.trim();
  String get _description => _sanitizePrompt(_prompt.text);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _prompt = TextEditingController(text: widget.initial?.style?.prompt ?? '');
    _events = widget.bridge.playbackEvents.listen(
      (event) {
        if (!mounted || event.requestId != _request) return;
        setState(() {
          _phase = event.failed
              ? PreviewPhase.failed
              : event.playing && !event.completed
              ? PreviewPhase.playing
              : PreviewPhase.ready;
          _amplitude = event.amplitude;
          if (!_phase.active) _request = null;
        });
      },
      onError: (_) {
        if (mounted && _request != null) {
          setState(() {
            _request = null;
            _phase = PreviewPhase.failed;
          });
        }
      },
    );
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (!_didInitName) {
      _didInitName = true;
      final s = AppStrings.of(context);
      final original = widget.initial == null
          ? ''
          : s.voiceTitle(widget.initial!);
      _name.text = widget.copy ? s.copyRoleName(original) : original;
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused && _phase.active) {
      setState(() {
        unawaited(_stop());
      });
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _events?.cancel();
    if (_saving) unawaited(widget.api.cancel());
    if (_region case final region?) unawaited(widget.api.release(region.clip));
    unawaited(_stop());
    _name.dispose();
    _prompt.dispose();
    super.dispose();
  }

  Future<void> _stop() async {
    final active = _request != null;
    _request = null;
    _phase = PreviewPhase.ready;
    _amplitude = 0;
    if (active) await widget.bridge.stopPreview();
  }

  void _changed(String value) {
    unawaited(_stop());
    setState(() {
      _dirty = true;
      _error = null;
    });
  }

  void _applyExample(String sample) {
    _prompt.value = TextEditingValue(
      text: sample,
      selection: TextSelection.collapsed(offset: sample.length),
    );
    _changed(sample);
  }

  String? _validation(AppStrings s) {
    final title = _resolvedTitle(s);
    if (_prompt.text.trim().isNotEmpty && _description.isEmpty) {
      return s.roleValidationInvalidPrompt;
    }
    if (title.runes.length > 24) return s.roleValidationNameTooLong;
    if (_prompt.text.runes.length > 32) return s.roleValidationPromptTooLong;
    if (widget.catalog.voices.any(
      (v) =>
          (v.title == title || s.voiceTitle(v) == title) &&
          (!_editing || v.voiceId != widget.initial!.voiceId),
    )) {
      return s.roleValidationDuplicateName;
    }
    if (!_editing &&
        widget.catalog.voices.where((v) => v.style!.custom).length >= 24) {
      return s.roleValidationMaxRoles;
    }
    return null;
  }

  Future<void> _listen() async {
    FocusScope.of(context).unfocus();
    if (_phase.active) {
      final stop = _stop();
      setState(() {});
      await stop;
      return;
    }
    final id = --_nextId;
    setState(() {
      _request = id;
      _phase = PreviewPhase.generating;
      _error = null;
    });
    try {
      final isUnsavedDesign =
          !_hasReferenceMedia && !_hasMatchingDesignedAnchor;
      await widget.bridge.startPreview(
        requestId: id,
        voiceId: _hasReferenceMedia || _hasMatchingDesignedAnchor
            ? _source
            : VoiceStyle.baseSpeaker,
        text: _sentence,
        speechRate: 1,
        controlPrompt: _hasMatchingDesignedAnchor ? '' : _description,
        voiceDesign: isUnsavedDesign && _description.isNotEmpty,
      );
    } on Exception {
      if (mounted && _request == id) {
        setState(() {
          _request = null;
          _phase = PreviewPhase.failed;
        });
      }
    }
  }

  Future<bool> _confirm(String title, String detail, String action) =>
      confirmRoleChange(
        context,
        widget.palette.surfaceFlat,
        title,
        detail,
        action,
        languageController: AppLanguageScope.maybeOf(context),
      );

  Future<void> _close() async {
    if (_saving) return;
    await _stop();
    if (!mounted) return;
    final s = AppStrings.of(context);
    if (_dirty &&
        !await _confirm(
          s.discardChangesTitle,
          s.discardChangesDetail,
          s.discardAction,
        )) {
      return;
    }
    if (mounted) Navigator.of(context).pop();
  }

  Future<void> _save() async {
    final s = AppStrings.of(context);
    if (_saving ||
        _picking ||
        _validation(s) != null ||
        (!_hasReferenceMedia && _description.isEmpty)) {
      return;
    }
    final title = _resolvedTitle(s);
    setState(() {
      _saving = true;
      _error = null;
    });
    try {
      await _stop();
      if (!mounted) return;
      String saveSource;
      bool saveDesigned;
      if (_hasReferenceMedia) {
        saveSource = _source;
        saveDesigned = false;
      } else if (_hasMatchingDesignedAnchor) {
        saveSource = _source;
        saveDesigned = true;
      } else {
        final designedSource = await widget.api.design(_description, title);
        if (!mounted) return;
        if (designedSource != null && designedSource.isNotEmpty) {
          saveSource = designedSource;
          saveDesigned = true;
          _source = designedSource;
          _designed = true;
          _designedPrompt = _description;
        } else {
          saveSource = '';
          saveDesigned = false;
        }
      }
      await widget.api.save(
        id: _editing ? widget.initial!.voiceId : null,
        name: title,
        prompt: _description,
        source: saveSource,
        designed: saveDesigned,
        activate:
            !_editing || widget.catalog.activeId == widget.initial!.voiceId,
      );
      if (mounted) Navigator.of(context).pop(true);
    } on Exception {
      if (mounted) {
        setState(() {
          _saving = false;
          _error = AppStrings.of(context).saveRoleFailedError;
        });
      }
    }
  }

  Widget _selectionTheme(Widget child) => TextSelectionTheme(
    data: TextSelectionThemeData(
      cursorColor: widget.palette.accent,
      selectionColor: widget.palette.accent.withValues(alpha: .24),
      selectionHandleColor: widget.palette.accent,
    ),
    child: child,
  );

  Future<void> _editSentence() async {
    await _stop();
    if (!mounted) return;
    setState(() {});
    final langController = AppLanguageScope.maybeOf(context);
    String text = _sentence;
    final value = await showModalBottomSheet<String>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      useSafeArea: true,
      builder: (ctx) {
        Widget buildSheet(BuildContext sheetCtx) {
          final s = AppStrings.of(sheetCtx);
          return Padding(
            padding: EdgeInsets.only(
              bottom: MediaQuery.viewInsetsOf(sheetCtx).bottom,
            ),
            child: SheetContainer(
              tint: widget.palette.surfaceFlat,
              title: s.editLineTitle,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  _selectionTheme(
                    TextFormField(
                      key: const Key('role_sentence_field'),
                      initialValue: text,
                      autofocus: true,
                      maxLines: 3,
                      onChanged: (v) => text = v,
                      decoration: InputDecoration(
                        hintText: s.editLineHint,
                        border: InputBorder.none,
                      ),
                    ),
                  ),
                  Align(
                    alignment: Alignment.centerRight,
                    child: TextButton(
                      style: TextButton.styleFrom(
                        foregroundColor: widget.palette.accent,
                      ),
                      onPressed: () {
                        if (text.trim().isNotEmpty) {
                          Navigator.pop(sheetCtx, text.trim());
                        }
                      },
                      child: Text(s.doneAction),
                    ),
                  ),
                ],
              ),
            ),
          );
        }

        if (langController == null) return buildSheet(ctx);
        return AppLanguageScope(
          controller: langController,
          child: Builder(builder: buildSheet),
        );
      },
    );
    if (value != null && mounted) setState(() => _sentence = value);
  }

  Future<void> _attachmentOptions() async {
    if (_region == null) return _import();
    await _stop();
    if (!mounted) return;
    setState(() {});
    final langController = AppLanguageScope.maybeOf(context);
    final replace = await showModalBottomSheet<bool>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      backgroundColor: Colors.transparent,
      builder: (ctx) {
        Widget buildSheet(BuildContext sheetCtx) {
          final s = AppStrings.of(sheetCtx);
          return SheetContainer(
            title: s.referenceAudioTitle,
            tint: widget.palette.surfaceFlat,
            child: Material(
              color: Colors.transparent,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  for (final (label, icon, replace) in [
                    (s.retrimAction, Icons.content_cut_rounded, false),
                    (s.replaceFileAction, Icons.folder_open_rounded, true),
                  ])
                    ListTile(
                      leading: Icon(icon, color: widget.palette.accent),
                      title: Text(
                        label,
                        style: const TextStyle(color: sheetInk),
                      ),
                      onTap: () => Navigator.pop(sheetCtx, replace),
                    ),
                ],
              ),
            ),
          );
        }

        if (langController == null) return buildSheet(ctx);
        return AppLanguageScope(
          controller: langController,
          child: Builder(builder: buildSheet),
        );
      },
    );
    if (mounted && replace != null) await _import(replace: replace);
  }

  Future<void> _import({bool replace = false}) async {
    if (_picking) return;
    FocusScope.of(context).unfocus();
    final langController = AppLanguageScope.maybeOf(context);
    final resolvedTitle = _resolvedTitle(AppStrings.of(context));
    setState(() {
      _picking = true;
      _error = null;
    });
    final old = _region;
    ReferenceClip? clip;
    try {
      await _stop();
      clip = replace
          ? await widget.api.pick()
          : old?.clip ?? await widget.api.pick();
      if (!mounted ||
          clip == null ||
          ModalRoute.of(context)?.isCurrent != true) {
        return;
      }
      final result = await Navigator.push<ImportedVoice>(
        context,
        MaterialPageRoute(
          builder: (_) {
            final page = RoleTrim(
              api: widget.api,
              palette: widget.palette,
              clip: clip!,
              initial: replace ? null : old,
              name: resolvedTitle,
            );
            return langController == null
                ? page
                : AppLanguageScope(controller: langController, child: page);
          },
        ),
      );
      if (!mounted || result == null) return;
      setState(() {
        _region = result.region;
        _source = result.source;
        _designed = false;
        _designedPrompt = '';
        _dirty = true;
      });
      if (replace && old != null) await widget.api.release(old.clip);
    } on PlatformException catch (e) {
      if (mounted && e.code != 'CANCELLED') {
        final s = AppStrings.of(context);
        setState(() {
          _error = e.code == 'NO_SPEECH'
              ? s.importNoSpeechError
              : s.importReadFailedError;
        });
      }
    } finally {
      if (clip != null && clip != _region?.clip) await widget.api.release(clip);
      if (mounted) setState(() => _picking = false);
    }
  }

  Future<void> _detach() async {
    final s = AppStrings.of(context);
    if (!await _confirm(
          s.removeReferenceTitle,
          s.removeReferenceDetail,
          s.removeAction,
        ) ||
        !mounted) {
      return;
    }
    await _stop();
    if (!mounted) return;
    final clip = _region?.clip;
    setState(() {
      _region = null;
      _source = '';
      _designed = false;
      _designedPrompt = '';
      _dirty = true;
    });
    if (clip != null) await widget.api.release(clip);
  }

  Widget _promptGuide(MorandiPalette palette, AppStrings s) {
    final hasSource = _hasReferenceMedia;
    final formula = hasSource
        ? s.roleGuideCloneFormula
        : s.roleGuideDesignFormula;
    final examples = hasSource ? s.roleCloneExamples : s.roleDesignExamples;
    final boundary = hasSource
        ? s.roleGuideCloneBoundary
        : s.roleGuideDesignBoundary;
    final subtle = palette.ink.withValues(alpha: .54);
    final caption = palette.ink.withValues(alpha: .46);

    return Padding(
      key: const Key('role_prompt_guide'),
      padding: const EdgeInsets.only(top: 10),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            formula,
            style: TextStyle(fontSize: 12.5, height: 1.5, color: subtle),
          ),
          const SizedBox(height: 8),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              for (final sample in examples)
                Material(
                  type: MaterialType.transparency,
                  child: InkWell(
                    borderRadius: BorderRadius.circular(14),
                    onTap: _saving ? null : () => _applyExample(sample),
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 11,
                        vertical: 6,
                      ),
                      decoration: BoxDecoration(
                        color: palette.ink.withValues(alpha: .07),
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(
                          color: palette.ink.withValues(alpha: .14),
                          width: .8,
                        ),
                      ),
                      child: Text(
                        sample,
                        style: TextStyle(
                          fontSize: 13,
                          height: 1.35,
                          color: palette.ink.withValues(alpha: .82),
                        ),
                      ),
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            boundary,
            style: TextStyle(fontSize: 12, height: 1.45, color: caption),
          ),
        ],
      ),
    );
  }

  Widget _attachment(AppStrings s) {
    final color = widget.palette.accent;
    final clip = _region;
    if (!_hasReferenceMedia) {
      if (!widget.catalog.canImport) return const SizedBox.shrink();
      return TextButton.icon(
        key: const Key('role_import'),
        style: TextButton.styleFrom(
          padding: EdgeInsets.zero,
          foregroundColor: color,
        ),
        onPressed: _picking || _saving ? null : _import,
        icon: const Icon(Icons.attach_file_rounded, size: 20),
        label: Text(
          _picking ? s.importLoadingLabel : s.importAudioVideoLabel,
          style: const TextStyle(fontSize: 14),
        ),
      );
    }
    return Row(
      children: [
        Icon(Icons.graphic_eq_rounded, size: 18, color: color),
        const SizedBox(width: 7),
        Flexible(
          child: TextButton(
            key: const Key('role_attachment'),
            onPressed: widget.catalog.canImport && !_picking && !_saving
                ? _attachmentOptions
                : null,
            style: TextButton.styleFrom(
              padding: EdgeInsets.zero,
              foregroundColor: color,
            ),
            child: Text(
              clip?.clip.name ??
                  (widget.catalog.canImport
                      ? s.replaceReferenceLabel
                      : s.savedVoiceLabel),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ),
        if (clip != null)
          Text(
            s.clipDurationLabel((clip.duration / 1000).toStringAsFixed(1)),
            style: TextStyle(fontSize: 12, color: color),
          ),
        IconButton(
          tooltip: s.removeReferenceTooltip,
          onPressed: _picking || _saving ? null : _detach,
          icon: Icon(Icons.close_rounded, size: 18, color: color),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final palette = widget.palette;
    final length = _prompt.text.runes.length;
    final validationError = _validation(s);
    final message = validationError ?? _error;
    final canSave =
        validationError == null &&
        !_saving &&
        !_picking &&
        (_hasReferenceMedia || _description.isNotEmpty);
    final hint = palette.ink.withValues(alpha: .59);
    return PopScope<bool>(
      canPop: !_dirty && !_saving,
      onPopInvokedWithResult: (popped, _) {
        if (!popped) unawaited(_close());
      },
      child: _selectionTheme(
        Scaffold(
          backgroundColor: palette.surfaceBottom,
          body: DecoratedBox(
            decoration: BoxDecoration(gradient: palette.editorGradient),
            child: SafeArea(
              child: Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 14),
                    child: Row(
                      children: [
                        SizedBox(
                          width: 68,
                          child: Align(
                            alignment: Alignment.centerLeft,
                            child: IconButton(
                              tooltip: s.backTooltip,
                              onPressed: _close,
                              icon: const Icon(
                                Icons.arrow_back_ios_new_rounded,
                                size: 19,
                              ),
                            ),
                          ),
                        ),
                        Expanded(
                          child: Text(
                            _editing ? s.editRoleTitle : s.newRoleTitle,
                            textAlign: TextAlign.center,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              fontSize: 15,
                              color: palette.ink.withValues(alpha: .86),
                              letterSpacing: .5,
                            ),
                          ),
                        ),
                        SizedBox(
                          width: 68,
                          child: TextButton(
                            key: const Key('role_save'),
                            onPressed: canSave ? _save : null,
                            style: TextButton.styleFrom(
                              padding: EdgeInsets.zero,
                              foregroundColor: palette.accent,
                            ),
                            child: _saving
                                ? SizedBox.square(
                                    dimension: 18,
                                    child: CircularProgressIndicator(
                                      color: palette.accent,
                                      strokeWidth: 2,
                                      semanticsLabel: s.savingSemantics,
                                    ),
                                  )
                                : FittedBox(
                                    fit: BoxFit.scaleDown,
                                    child: Text(
                                      s.saveAction,
                                      style: const TextStyle(fontSize: 16),
                                    ),
                                  ),
                          ),
                        ),
                      ],
                    ),
                  ),
                  Expanded(
                    child: LayoutBuilder(
                      builder: (ctx, bounds) => SingleChildScrollView(
                        keyboardDismissBehavior:
                            ScrollViewKeyboardDismissBehavior.onDrag,
                        padding: const EdgeInsets.symmetric(horizontal: 29),
                        child: ConstrainedBox(
                          constraints: BoxConstraints(
                            minHeight: bounds.maxHeight,
                          ),
                          child: Column(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  SizedBox(
                                    height: bounds.maxHeight > 500 ? 54 : 20,
                                  ),
                                  TextField(
                                    key: const Key('role_name'),
                                    controller: _name,
                                    onChanged: _changed,
                                    readOnly: _saving,
                                    textInputAction: TextInputAction.next,
                                    cursorColor: palette.accent,
                                    style: TextStyle(
                                      fontSize: 28,
                                      fontWeight: FontWeight.w500,
                                      color: palette.ink,
                                    ),
                                    decoration: InputDecoration(
                                      hintText: s.roleNameHint,
                                      hintStyle: TextStyle(color: hint),
                                      border: InputBorder.none,
                                      contentPadding: EdgeInsets.zero,
                                    ),
                                  ),
                                  const SizedBox(height: 15),
                                  TextField(
                                    key: const Key('role_prompt'),
                                    controller: _prompt,
                                    onChanged: _changed,
                                    readOnly: _saving,
                                    maxLines: null,
                                    minLines: 2,
                                    cursorColor: palette.accent,
                                    style: TextStyle(
                                      fontSize: 18,
                                      height: 1.9,
                                      color: palette.ink,
                                      letterSpacing: .5,
                                    ),
                                    decoration: InputDecoration(
                                      hintText: !_hasReferenceMedia
                                          ? s.rolePromptDesignHint
                                          : s.rolePromptCloneHint,
                                      hintStyle: TextStyle(color: hint),
                                      border: InputBorder.none,
                                      contentPadding: EdgeInsets.zero,
                                    ),
                                  ),
                                  if (_prompt.text.trim().isEmpty)
                                    _promptGuide(palette, s),
                                  if (length >= 25)
                                    Align(
                                      alignment: Alignment.centerRight,
                                      child: Text(
                                        '$length / 32',
                                        style: TextStyle(
                                          fontSize: 12,
                                          color: hint,
                                        ),
                                      ),
                                    ),
                                  const SizedBox(height: 16),
                                  _attachment(s),
                                  if (message != null)
                                    Text(
                                      message,
                                      style: const TextStyle(
                                        color: Color(0xffffbcaa),
                                      ),
                                    ),
                                ],
                              ),
                              Padding(
                                padding: EdgeInsets.only(
                                  top: 32,
                                  bottom: bounds.maxHeight > 500 ? 70 : 16,
                                ),
                                child: Column(
                                  children: [
                                    TextButton(
                                      key: const Key('role_sentence'),
                                      onPressed: _editSentence,
                                      style: TextButton.styleFrom(
                                        foregroundColor: palette.ink,
                                        padding: EdgeInsets.zero,
                                      ),
                                      child: Row(
                                        mainAxisAlignment:
                                            MainAxisAlignment.center,
                                        children: [
                                          Flexible(
                                            child: Text(
                                              _sentence,
                                              maxLines: 2,
                                              overflow: TextOverflow.ellipsis,
                                              textAlign: TextAlign.center,
                                              style: const TextStyle(
                                                fontSize: 16,
                                                fontWeight: FontWeight.w400,
                                                letterSpacing: .4,
                                              ),
                                            ),
                                          ),
                                          const SizedBox(width: 7),
                                          Icon(
                                            Icons.edit_outlined,
                                            size: 14,
                                            color: hint,
                                          ),
                                        ],
                                      ),
                                    ),
                                    VoiceRibbon(
                                      palette: palette,
                                      phase: _phase,
                                      amplitude: _amplitude,
                                      onTap:
                                          _saving ||
                                              _picking ||
                                              length > 32 ||
                                              (_prompt.text.trim().isNotEmpty &&
                                                  _description.isEmpty)
                                          ? null
                                          : _listen,
                                    ),
                                    if (_phase == PreviewPhase.failed)
                                      Text(
                                        s.rolePreviewFailedHint,
                                        style: TextStyle(
                                          color: palette.inkSecondary,
                                        ),
                                      ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
