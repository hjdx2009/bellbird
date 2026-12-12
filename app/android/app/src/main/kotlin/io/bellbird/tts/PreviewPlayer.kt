package io.bellbird.tts

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.util.Log
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicInteger

/**
 * In-app foreground preview player wired to the exact same Rust `EngineBridge` singleton.
 * Plays 24kHz PCM16 Mono via AudioTrack with <20ms cancel and live progress callbacks
 * so the Braun Vertical Glass Vernier needle moves in real sync with audio playback.
 */
class PreviewPlayer(
    private val context: Context,
    private val onEvent: (Map<String, Any>) -> Unit,
) {
    companion object {
        private const val TAG = "PreviewPlayer"
        private const val BYTES_PER_SECOND = EngineBridge.SAMPLE_RATE * 2
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val generation = AtomicInteger(0)
    private val stateLock = Any()

    @Volatile
    private var activeCancelToken: Long = 0L

    @Volatile
    private var activeTrack: AudioTrack? = null

    fun start(voiceId: String, text: String, speechRate: Float, startProgress: Double = 0.0) {
        stop(emitIdle = false)
        val myGen = generation.incrementAndGet()

        val cleanText = text.trim()
        if (cleanText.isEmpty()) {
            emitState(playing = false, progress = 0.0, elapsedMs = 0, totalMs = 0, completed = true)
            return
        }

        val clampedStart = startProgress.coerceIn(0.0, 0.92)
        val startIndex = ((cleanText.length * clampedStart).toInt()).coerceIn(0, (cleanText.length - 1).coerceAtLeast(0))
        val sliceText = cleanText.substring(startIndex).ifBlank { cleanText }

        // Estimate full duration matching Bellbird speech cadence (~180ms/char / rate)
        val nonWsFull = cleanText.count { !it.isWhitespace() }.coerceAtLeast(1)
        val rate = speechRate.coerceIn(0.5f, 2.5f)
        val estimatedTotalMs = ((nonWsFull * 180.0 / rate).toLong()).coerceIn(1_500L, 120_000L)
        val baseElapsedMs = (estimatedTotalMs * clampedStart).toLong()

        val thread = Thread({
            if (!EngineBridge.ensureInitialized(context)) {
                emitState(playing = false, progress = clampedStart, elapsedMs = baseElapsedMs, totalMs = estimatedTotalMs, completed = false)
                return@Thread
            }

            val cancelToken = EngineBridge.nativeCancelTokenNew()
            synchronized(stateLock) {
                if (generation.get() != myGen) {
                    EngineBridge.nativeCancelTokenFree(cancelToken)
                    return@Thread
                }
                activeCancelToken = cancelToken
            }

            val statusBuf = IntArray(1)
            val metaBuf = IntArray(2)
            val directBuf = ByteBuffer.allocateDirect(EngineBridge.CHUNK_BYTES)
            val pcmBytes = ByteArray(EngineBridge.CHUNK_BYTES)

            var streamHandle = 0L
            var track: AudioTrack? = null
            var completed = false
            val wakeLock = try {
                val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
                pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Bellbird:PreviewPlayback")?.apply {
                    setReferenceCounted(false)
                    acquire(10 * 60 * 1000L)
                }
            } catch (_: Exception) {
                null
            }

            try {
                streamHandle = EngineBridge.nativeSynthesizeStream(
                    sliceText,
                    voiceId,
                    rate,
                    cancelToken,
                    statusBuf,
                )
                if (streamHandle == 0L || statusBuf[0] != EngineBridge.STATUS_OK) {
                    Log.w(TAG, "Preview synthesize failed: status=${statusBuf[0]}")
                    return@Thread
                }

                val minBufSize = AudioTrack.getMinBufferSize(
                    EngineBridge.SAMPLE_RATE,
                    AudioFormat.CHANNEL_OUT_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                ).coerceAtLeast(EngineBridge.CHUNK_BYTES)

                track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setSampleRate(EngineBridge.SAMPLE_RATE)
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(maxOf(minBufSize * 4, EngineBridge.CHUNK_BYTES * 4))
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .build()

                synchronized(stateLock) {
                    if (generation.get() != myGen) {
                        track?.release()
                        return@Thread
                    }
                    activeTrack = track
                }

                emitState(
                    playing = true,
                    progress = clampedStart,
                    elapsedMs = baseElapsedMs,
                    totalMs = estimatedTotalMs,
                    completed = false,
                )

                var started = false
                val prefillBytes = EngineBridge.CHUNK_BYTES * 2L // 400ms prefill before AudioTrack.play()
                var totalWrittenBytes = 0L
                val remainingSpan = (1.0 - clampedStart).coerceAtLeast(0.05)

                while (generation.get() == myGen) {
                    val readStatus = EngineBridge.nativeReadPcmInto(streamHandle, directBuf, metaBuf)
                    if (readStatus == EngineBridge.STATUS_ERR_CANCELLED) {
                        break
                    }
                    if (readStatus != EngineBridge.STATUS_OK) {
                        break
                    }

                    val bytesWritten = metaBuf[0]
                    val isFinal = metaBuf[1] != 0

                    if (bytesWritten > 0) {
                        directBuf.position(0)
                        directBuf.get(pcmBytes, 0, bytesWritten)
                        val written = track.write(pcmBytes, 0, bytesWritten, AudioTrack.WRITE_BLOCKING)
                        if (written < 0) break
                        totalWrittenBytes += written

                        if (!started && (totalWrittenBytes >= prefillBytes || isFinal)) {
                            track.play()
                            started = true
                        }

                        val playedMs = (totalWrittenBytes * 1000L) / BYTES_PER_SECOND
                        val curElapsed = (baseElapsedMs + playedMs).coerceAtMost(estimatedTotalMs)
                        val progress = (clampedStart + (playedMs.toDouble() / (estimatedTotalMs * remainingSpan).coerceAtLeast(1.0)) * remainingSpan)
                            .coerceIn(0.0, 0.995)
                        val amplitude = computeRmsAmplitude(pcmBytes, bytesWritten)

                        if (generation.get() == myGen) {
                            emitState(
                                playing = true,
                                progress = progress,
                                elapsedMs = curElapsed,
                                totalMs = estimatedTotalMs,
                                completed = false,
                                amplitude = amplitude,
                            )
                        }
                    }

                    if (isFinal) {
                        if (!started && totalWrittenBytes > 0L) {
                            track.play()
                            started = true
                        }
                        completed = (generation.get() == myGen)
                        break
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Preview playback stopped: ${e.message}")
            } finally {
                synchronized(stateLock) {
                    if (activeCancelToken == cancelToken) activeCancelToken = 0L
                    if (activeTrack === track) activeTrack = null
                }
                try {
                    if (completed && track != null && track.playState == AudioTrack.PLAYSTATE_PLAYING) {
                        // Graceful drain on natural EOF so the final ~200-400ms tail is never truncated.
                        track.stop()
                    } else {
                        track?.pause()
                        track?.flush()
                    }
                    track?.release()
                } catch (_: Exception) {}
                if (streamHandle != 0L) EngineBridge.nativeStreamFree(streamHandle)
                if (cancelToken != 0L) EngineBridge.nativeCancelTokenFree(cancelToken)
                try {
                    if (wakeLock?.isHeld == true) wakeLock.release()
                } catch (_: Exception) {}

                if (generation.get() == myGen) {
                    emitState(
                        playing = false,
                        progress = if (completed) 1.0 else clampedStart,
                        elapsedMs = if (completed) estimatedTotalMs else baseElapsedMs,
                        totalMs = estimatedTotalMs,
                        completed = completed,
                    )
                }
            }
        }, "bellbird-preview-$myGen")
        thread.isDaemon = true
        thread.start()
    }

    fun stop(emitIdle: Boolean = true) {
        generation.incrementAndGet()
        val track: AudioTrack?
        synchronized(stateLock) {
            // The worker detaches under this same lock before freeing the handle.
            val token = activeCancelToken
            if (token != 0L) EngineBridge.nativeCancel(token)
            track = activeTrack
            activeCancelToken = 0L
            activeTrack = null
        }
        try {
            track?.pause()
            track?.flush()
        } catch (_: Exception) {}
        if (emitIdle) {
            emitState(playing = false, progress = -1.0, elapsedMs = -1, totalMs = -1, completed = false)
        }
    }

    private fun computeRmsAmplitude(pcm: ByteArray, length: Int): Double {
        val sampleCount = length / 2
        if (sampleCount <= 0) return 0.0
        var sumSq = 0.0
        var i = 0
        // Stride by 8 samples for ultra-low CPU overhead
        var counted = 0
        while (i + 1 < length) {
            val lo = pcm[i].toInt() and 0xFF
            val hi = pcm[i + 1].toInt()
            val sample = ((hi shl 8) or lo) / 32768.0
            sumSq += sample * sample
            counted++
            i += 16
        }
        if (counted == 0) return 0.0
        val rms = kotlin.math.sqrt(sumSq / counted)
        return (rms * 3.2).coerceIn(0.0, 1.0)
    }

    private fun emitState(
        playing: Boolean,
        progress: Double,
        elapsedMs: Long,
        totalMs: Long,
        completed: Boolean,
        amplitude: Double = 0.0,
    ) {
        val payload = hashMapOf<String, Any>(
            "playing" to playing,
            "progress" to progress,
            "elapsedMs" to elapsedMs,
            "totalMs" to totalMs,
            "completed" to completed,
            "amplitude" to amplitude,
        )
        mainHandler.post { onEvent(payload) }
    }
}
