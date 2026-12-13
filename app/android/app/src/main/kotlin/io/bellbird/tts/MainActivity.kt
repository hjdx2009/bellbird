package io.bellbird.tts

import android.content.ComponentName
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    companion object {
        private const val METHOD_CHANNEL = "io.bellbird.tts/tts"
        private const val EVENT_CHANNEL = "io.bellbird.tts/preview_events"
    }

    private var eventSink: EventChannel.EventSink? = null
    private lateinit var previewPlayer: PreviewPlayer

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        // Warm up native .qtts mmap + first-launch KleidiAI repack off the Android UI thread.
        Thread({ EngineBridge.ensureInitialized(applicationContext) }, "BellbirdInit").start()

        previewPlayer = PreviewPlayer(applicationContext) { payload ->
            eventSink?.success(payload)
        }

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, EVENT_CHANNEL)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    eventSink = events
                }

                override fun onCancel(arguments: Any?) {
                    eventSink = null
                }
            })

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, METHOD_CHANNEL)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "getEngineStatus" -> {
                        Thread({
                            val status = EngineBridge.getEngineStatus(applicationContext)
                            runOnUiThread { result.success(status) }
                        }, "BellbirdEngineStatus").start()
                    }
                    "listVoicesJson" -> {
                        Thread({
                            val json = EngineBridge.listVoicesJson(applicationContext)
                            runOnUiThread { result.success(json) }
                        }, "BellbirdListVoices").start()
                    }
                    "readingSetup" -> result.success(
                        mapOf(
                            "enabled" to VoicePreferences.isDefaultSystemTts(applicationContext),
                            "opened" to VoicePreferences.hasOpenedSetup(applicationContext),
                            "autoStart" to autoStartIntents().any(::canOpen),
                        ),
                    )
                    "getDefaultVoiceId" -> {
                        result.success(VoicePreferences.getDefaultVoiceId(applicationContext))
                    }
                    "setDefaultVoiceId" -> {
                        val voiceId = call.argument<String>("voiceId")
                        if (!voiceId.isNullOrBlank()) {
                            VoicePreferences.setDefaultVoiceId(applicationContext, voiceId)
                        }
                        result.success(null)
                    }
                    "getSpeechRate" -> {
                        result.success(VoicePreferences.getSpeechRate(applicationContext).toDouble())
                    }
                    "setSpeechRate" -> {
                        val rate = call.argument<Double>("rate")?.toFloat() ?: 1.0f
                        VoicePreferences.setSpeechRate(applicationContext, rate)
                        result.success(null)
                    }
                    "listStylePresets" -> {
                        Thread({
                            try {
                                val supported = EngineBridge.supportsStyleControl(applicationContext)
                                val builtins = EngineBridge.listBuiltinStylePresets()
                                val all = VoicePreferences.listAllStylePresets(applicationContext, builtins)
                                val activeId = VoicePreferences.getValidDefaultStylePresetId(
                                    applicationContext,
                                    builtins,
                                )
                                val payload = mapOf(
                                    "supported" to supported,
                                    "activePresetId" to activeId,
                                    "presets" to all.map { it.toMap() },
                                )
                                runOnUiThread { result.success(payload) }
                            } catch (e: Exception) {
                                runOnUiThread {
                                    result.error("INTERNAL", e.message ?: "Failed to list style presets", null)
                                }
                            }
                        }, "BellbirdListStylePresets").start()
                    }
                    "getDefaultStylePresetId" -> {
                        val builtins = EngineBridge.listBuiltinStylePresets()
                        result.success(
                            VoicePreferences.getValidDefaultStylePresetId(applicationContext, builtins),
                        )
                    }
                    "setDefaultStylePresetId" -> {
                        val presetId = call.argument<String>("presetId")?.trim().orEmpty()
                        if (presetId.isEmpty()) {
                            result.error("INVALID_ARG", "presetId must not be empty", null)
                        } else {
                            val builtins = EngineBridge.listBuiltinStylePresets()
                            val updated = VoicePreferences.setDefaultStylePresetIfExists(
                                applicationContext,
                                presetId,
                                builtins,
                            )
                            if (updated) {
                                result.success(presetId)
                            } else {
                                result.error("UNKNOWN_PRESET", "Unknown style preset: $presetId", null)
                            }
                        }
                    }
                    "saveCustomStylePreset" -> {
                        val displayName = call.argument<String>("displayName").orEmpty()
                        val controlPrompt = call.argument<String>("controlPrompt").orEmpty()
                        val description = call.argument<String>("description").orEmpty()
                        val id = call.argument<String>("id")
                        val setAsDefault = call.argument<Boolean>("setAsDefault") == true
                        val builtinIds = EngineBridge.listBuiltinStylePresets().mapTo(HashSet()) { it.id }
                        val saved = VoicePreferences.saveCustomStylePreset(
                            context = applicationContext,
                            displayName = displayName,
                            controlPrompt = controlPrompt,
                            builtinIds = builtinIds,
                            description = description,
                            id = id,
                            setAsDefault = setAsDefault,
                        )
                        if (saved != null) {
                            result.success(saved.toMap())
                        } else {
                            result.error(
                                "INVALID_ARG",
                                "controlPrompt is empty or id collides with built-in preset",
                                null,
                            )
                        }
                    }
                    "deleteCustomStylePreset" -> {
                        val presetId = call.argument<String>("presetId")?.trim().orEmpty()
                        val removed = if (presetId.isNotEmpty()) {
                            VoicePreferences.deleteCustomStylePreset(applicationContext, presetId)
                        } else {
                            false
                        }
                        result.success(removed)
                    }
                    "openTtsSettings" -> {
                        val general = call.argument<Boolean>("general") == true
                        val destination = if (general) Settings.ACTION_SETTINGS else "com.android.settings.TTS_SETTINGS"
                        val opened = launchFirstResolvable(listOf(Intent(destination)))
                        if (opened) VoicePreferences.markSetupOpened(applicationContext)
                        result.success(when {
                            opened && general -> "general"
                            opened -> "tts"
                            !general && canOpen(Intent(Settings.ACTION_SETTINGS)) -> "manual"
                            else -> "failed"
                        })
                    }
                    "openHyperOsBatterySettings" -> result.success(openHyperOsBatterySettings())
                    "openHyperOsAutoStartSettings" -> result.success(launchFirstResolvable(autoStartIntents()))
                    "startPreview" -> {
                        val voiceId = call.argument<String>("voiceId")
                            ?: VoicePreferences.getDefaultVoiceId(applicationContext)
                        val text = call.argument<String>("text") ?: ""
                        val rate = call.argument<Double>("speechRate")?.toFloat() ?: 1.0f
                        val startProgress = call.argument<Double>("startProgress") ?: 0.0
                        val requestId = call.argument<Number>("requestId")?.toLong() ?: 0L
                        val explicitPrompt = call.argument<String>("controlPrompt")
                        val presetId = call.argument<String>("stylePresetId")?.trim()
                        if (explicitPrompt != null || presetId.isNullOrEmpty()) {
                            previewPlayer.start(
                                voiceId = voiceId,
                                text = text,
                                speechRate = rate,
                                startProgress = startProgress,
                                requestId = requestId,
                                controlPromptOverride = explicitPrompt,
                            )
                            result.success(null)
                        } else {
                            val match = VoicePreferences.findStylePresetById(
                                applicationContext,
                                presetId,
                                EngineBridge.listBuiltinStylePresets(),
                            )
                            if (match == null) {
                                result.error("UNKNOWN_PRESET", "Unknown style preset: $presetId", null)
                            } else {
                                previewPlayer.start(
                                    voiceId = voiceId,
                                    text = text,
                                    speechRate = rate,
                                    startProgress = startProgress,
                                    requestId = requestId,
                                    controlPromptOverride = match.controlPrompt,
                                )
                                result.success(null)
                            }
                        }
                    }
                    "stopPreview" -> {
                        previewPlayer.stop(emitIdle = true)
                        result.success(null)
                    }
                    else -> result.notImplemented()
                }
            }
    }

    override fun onPause() {
        super.onPause()
        if (::previewPlayer.isInitialized) {
            previewPlayer.stop(emitIdle = true)
        }
    }

    override fun onDestroy() {
        if (::previewPlayer.isInitialized) {
            previewPlayer.stop(emitIdle = false)
        }
        super.onDestroy()
    }

    private fun canOpen(intent: Intent): Boolean {
        val info = packageManager.resolveActivity(intent, android.content.pm.PackageManager.MATCH_DEFAULT_ONLY)
            ?.activityInfo ?: return false
        return info.exported && info.enabled
    }

    private fun openHyperOsBatterySettings(): Boolean {
        val candidates = listOf(
            Intent().apply {
                component = ComponentName(
                    "com.miui.powerkeeper",
                    "com.miui.powerkeeper.ui.HiddenAppsConfigActivity",
                )
                putExtra("package_name", packageName)
                putExtra("package_label", "Bellbird")
            },
            Intent("miui.intent.action.POWER_HIDE_MODE_APP_LIST"),
            Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS),
            appDetailsIntent(),
        )
        return launchFirstResolvable(candidates)
    }

    private fun autoStartIntents() = listOf(
        Intent().apply {
            component = ComponentName(
                "com.miui.securitycenter",
                "com.miui.permcenter.autostart.AutoStartManagementActivity",
            )
        },
        Intent("miui.intent.action.OP_AUTO_START"),
    )

    private fun appDetailsIntent(): Intent =
        Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
            data = Uri.fromParts("package", packageName, null)
        }

    private fun launchFirstResolvable(intents: List<Intent>): Boolean {
        for (intent in intents) {
            try {
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                startActivity(intent)
                return true
            } catch (_: Exception) {
                // Try next fallback intent
            }
        }
        return false
    }
}
