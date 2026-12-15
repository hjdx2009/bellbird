package io.bellbird.tts

import android.content.Context
import android.media.AudioFormat
import android.os.PowerManager
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import android.util.Log
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

/**
 * Pure-native Android System TTS Service (~180 lines).
 *
 * IRON RULE: Never starts FlutterEngine during background audiobook playback.
 * Streams 24kHz PCM16 Mono directly from Rust `libvoice_engine.so` via a reusable
 * 9.6KB DirectByteBuffer (200ms/chunk) with <20ms atomic `onStop()` cancellation.
 */
class BellbirdTtsService : TextToSpeechService() {
    companion object {
        private const val TAG = "BellbirdTtsService"
        private const val WAKE_LOCK_TIMEOUT_MS = 10 * 60 * 1000L // 10 min safety cap per utterance
    }

    private val cancelLock = Any()
    private val generation = AtomicInteger(0)

    @Volatile
    private var activeCancelToken: Long = 0L

    // Single reusable zero-copy DirectByteBuffer (9.6KB = 200ms @ 24kHz PCM16 Mono)
    private val directPcmBuffer: ByteBuffer = ByteBuffer.allocateDirect(EngineBridge.CHUNK_BYTES)
    private val transferBytes = ByteArray(EngineBridge.CHUNK_BYTES)
    private val metaBuf = IntArray(2)
    private val statusBuf = IntArray(1)

    override fun onCreate() {
        super.onCreate()
        // Warm up native engine + serialized optional prosody config off the Android main thread so binding
        // the TTS service (e.g. from Legado or system settings) never freezes the foreground UI.
        Thread({
            EngineBridge.ensureInitialized(applicationContext)
            ProsodyModelManager.syncFromPreferencesAsync(applicationContext)
        }, "BellbirdTtsInit").start()
    }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        val code = lang?.lowercase(Locale.ROOT) ?: return TextToSpeech.LANG_NOT_SUPPORTED
        return when {
            code == "zho" || code == "zh" || code == "cmn" -> TextToSpeech.LANG_COUNTRY_AVAILABLE
            code == "eng" || code == "en" -> TextToSpeech.LANG_COUNTRY_AVAILABLE
            else -> TextToSpeech.LANG_NOT_SUPPORTED
        }
    }

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        return onIsLanguageAvailable(lang, country, variant)
    }

    override fun onGetLanguage(): Array<String> = arrayOf("zho", "CHN", "")

    override fun onGetVoices(): MutableList<Voice> {
        val entries = EngineBridge.listVoices(applicationContext)
        return entries.map { entry ->
            Voice(
                entry.voiceId,
                Locale.forLanguageTag(entry.languageTag),
                Voice.QUALITY_VERY_HIGH,
                Voice.LATENCY_VERY_LOW,
                false,
                emptySet(),
            )
        }.toMutableList()
    }

    override fun onIsValidVoiceName(voiceName: String?): Int {
        if (voiceName.isNullOrBlank()) return TextToSpeech.ERROR
        val found = EngineBridge.listVoices(applicationContext).any { it.voiceId == voiceName }
        return if (found) TextToSpeech.SUCCESS else TextToSpeech.ERROR
    }

    override fun onLoadVoice(voiceName: String?): Int = onIsValidVoiceName(voiceName)

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String {
        val voices = EngineBridge.listVoices(applicationContext)
        if (voices.isEmpty()) return VoicePreferences.getDefaultVoiceId(applicationContext)

        val preferredId = VoicePreferences.getDefaultVoiceId(applicationContext)
        val code = lang?.lowercase(Locale.ROOT) ?: "zho"
        val isEnglish = code == "eng" || code == "en"

        val preferredVoice = voices.firstOrNull { it.voiceId == preferredId }
        if (preferredVoice != null) {
            val prefIsEn = preferredVoice.languageTag.startsWith("en", ignoreCase = true)
            if (prefIsEn == isEnglish) return preferredVoice.voiceId
        }

        val langMatch = voices.firstOrNull {
            it.languageTag.startsWith(if (isEnglish) "en" else "zh", ignoreCase = true)
        }
        return langMatch?.voiceId ?: voices.first().voiceId
    }

    override fun onSynthesizeText(request: SynthesisRequest?, callback: SynthesisCallback?) {
        if (request == null || callback == null) return
        val myGen = generation.incrementAndGet()
        val profile = Log.isLoggable("BellbirdPerf", Log.DEBUG)
        val started = if (profile) System.nanoTime() else 0L
        val text = spokenText(request.charSequenceText?.toString().orEmpty())
        if (text.isEmpty()) {
            callback.start(EngineBridge.SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, EngineBridge.CHANNELS)
            callback.done()
            return
        }

        if (!EngineBridge.ensureInitialized(applicationContext)) {
            callback.error()
            return
        }
        if (generation.get() != myGen) {
            callback.done()
            return
        }

        val voiceId = resolveVoiceId(request)
        val supportsStyleControl = EngineBridge.supportsStyleControl(applicationContext)
        val controlPrompt = if (supportsStyleControl) {
            VoicePreferences.resolveActiveControlPrompt(
                applicationContext,
                EngineBridge.listBuiltinStylePresets(),
            )
        } else {
            null
        }
        // Native style-control models (VoxCPM2) respect reader speeds cleanly in [0.5x, 1.5x]
        // via 3-zone adaptive TSM without altering user/role control prompts, while snapping
        // near-1.0x requests to exact 1.0f zero-DSP passthrough.
        val speechRate = resolveEffectiveSpeechRate(request.speechRate / 100f, supportsStyleControl)
        if (generation.get() != myGen) {
            callback.done()
            return
        }
        val cancelToken = EngineBridge.nativeCancelTokenNew()

        var stoppedEarly = false
        synchronized(cancelLock) {
            if (generation.get() != myGen) {
                stoppedEarly = true
            } else {
                activeCancelToken = cancelToken
            }
        }
        if (stoppedEarly) {
            if (cancelToken != 0L) {
                EngineBridge.nativeCancelTokenFree(cancelToken)
            }
            callback.done()
            return
        }

        var streamHandle = 0L
        var openedUs = -1L
        var firstReadUs = -1L
        var firstAcceptedUs = -1L
        var callbackNs = 0L
        var maxCallbackNs = 0L
        var acceptedBytes = 0L
        val measurement = Diagnostics.streams.begin(Route.SYSTEM)
        val wakeLock = acquireSynthesisWakeLock()
        try {
            if (generation.get() != myGen) {
                measurement.outcome = Outcome.CANCELLED
                callback.done()
                return
            }
            streamHandle = if (supportsStyleControl) {
                EngineBridge.nativeSynthesizeStreamWithIntent(
                    text,
                    voiceId,
                    speechRate,
                    EngineBridge.INTENT_FOLLOW_SETTINGS,
                    controlPrompt,
                    cancelToken,
                    statusBuf,
                )
            } else {
                EngineBridge.nativeSynthesizeStream(
                    text,
                    voiceId,
                    speechRate,
                    cancelToken,
                    statusBuf,
                )
            }
            if (profile) openedUs = (System.nanoTime() - started) / 1000
            if (statusBuf[0] == EngineBridge.STATUS_ERR_CANCELLED) {
                measurement.outcome = Outcome.CANCELLED
                callback.done()
                return
            }
            if (streamHandle == 0L || statusBuf[0] != EngineBridge.STATUS_OK) {
                Log.w(TAG, "synthesize_stream failed: status=${statusBuf[0]} voice=$voiceId")
                callback.error()
                return
            }

            measurement.outcome = Outcome.REJECTED
            if (callback.start(
                    EngineBridge.SAMPLE_RATE,
                    AudioFormat.ENCODING_PCM_16BIT,
                    EngineBridge.CHANNELS,
                ) != TextToSpeech.SUCCESS
            ) {
                return
            }

            val maxChunk = callback.maxBufferSize.coerceAtLeast(1024)
            while (true) {
                val readStatus = EngineBridge.nativeReadPcmInto(streamHandle, directPcmBuffer, metaBuf)
                if (readStatus == EngineBridge.STATUS_ERR_CANCELLED) {
                    measurement.outcome = Outcome.CANCELLED
                    callback.done()
                    return
                }
                if (readStatus != EngineBridge.STATUS_OK) {
                    measurement.outcome = Outcome.READ_FAILED
                    callback.error()
                    return
                }

                val bytesWritten = metaBuf[0]
                val isFinal = metaBuf[1] != 0

                if (bytesWritten > 0) {
                    if (profile && firstReadUs < 0) firstReadUs = (System.nanoTime() - started) / 1000
                    directPcmBuffer.position(0)
                    directPcmBuffer.get(transferBytes, 0, bytesWritten)
                    measurement.add(transferBytes, bytesWritten)

                    var offset = 0
                    while (offset < bytesWritten) {
                        val step = minOf(maxChunk, bytesWritten - offset)
                        val before = if (profile) System.nanoTime() else 0L
                        val result = callback.audioAvailable(transferBytes, offset, step)
                        if (profile) {
                            val now = System.nanoTime()
                            callbackNs += now - before
                            maxCallbackNs = maxOf(maxCallbackNs, now - before)
                            if (result == TextToSpeech.SUCCESS) {
                                if (firstAcceptedUs < 0) firstAcceptedUs = (now - started) / 1000
                                acceptedBytes += step
                            }
                        }
                        if (result != TextToSpeech.SUCCESS) {
                            measurement.outcome = Outcome.REJECTED
                            return
                        }
                        offset += step
                    }
                }

                if (isFinal) {
                    measurement.outcome = if (callback.done() == TextToSpeech.SUCCESS) Outcome.DONE else Outcome.REJECTED
                    return
                }
            }
        } catch (e: Exception) {
            measurement.outcome = Outcome.FAILED
            Log.e(TAG, "Synthesis error: ${e.message}")
            callback.error()
        } finally {
            synchronized(cancelLock) {
                if (activeCancelToken == cancelToken) {
                    activeCancelToken = 0L
                }
            }
            if (streamHandle != 0L) {
                measurement.capture(streamHandle)
                EngineBridge.nativeStreamFree(streamHandle)
            }
            if (cancelToken != 0L) {
                EngineBridge.nativeCancelTokenFree(cancelToken)
            }
            releaseWakeLock(wakeLock)
            measurement.finish(generation.get() != myGen)
            if (profile) {
                val outcome = when (measurement.outcome) {
                    Outcome.CANCELLED -> "cancel"
                    Outcome.REJECTED -> "rejected"
                    Outcome.DONE -> "done"
                    else -> "incomplete"
                }
                val elapsedUs = (System.nanoTime() - started) / 1000
                Log.d("BellbirdPerf", "chars=${text.codePointCount(0, text.length)} rate=$speechRate " +
                    "open_us=$openedUs read1_us=$firstReadUs accepted1_us=$firstAcceptedUs " +
                    "callback_us=${callbackNs / 1000} max_callback_us=${maxCallbackNs / 1000} " +
                    "bytes=$acceptedBytes total_us=$elapsedUs outcome=$outcome")
            }
        }
    }

    override fun onStop() {
        synchronized(cancelLock) {
            generation.incrementAndGet()
            // Keep the raw handle borrowed until the atomic native cancel returns.
            val token = activeCancelToken
            if (token != 0L) EngineBridge.nativeCancel(token)
        }
    }

    override fun onDestroy() {
        onStop()
        super.onDestroy()
    }

    private fun resolveVoiceId(request: SynthesisRequest): String {
        val voices = EngineBridge.listVoices(applicationContext)
        val requested = request.voiceName
        if (!requested.isNullOrBlank() && voices.any { it.voiceId == requested }) {
            return requested
        }
        return onGetDefaultVoiceNameFor(request.language, request.country, request.variant)
    }

    private fun acquireSynthesisWakeLock(): PowerManager.WakeLock? = try {
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
        pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Bellbird:TtsSynthesis")?.apply {
            setReferenceCounted(false)
            acquire(WAKE_LOCK_TIMEOUT_MS)
        }
    } catch (e: Exception) {
        Log.w(TAG, "WakeLock acquire skipped: ${e.message}")
        null
    }

    private fun releaseWakeLock(wakeLock: PowerManager.WakeLock?) {
        try {
            if (wakeLock?.isHeld == true) wakeLock.release()
        } catch (_: Exception) {}
    }
}
