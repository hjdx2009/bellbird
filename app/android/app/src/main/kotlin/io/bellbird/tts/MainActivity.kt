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
                        previewPlayer.start(voiceId, text, rate, startProgress, requestId)
                        result.success(null)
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
