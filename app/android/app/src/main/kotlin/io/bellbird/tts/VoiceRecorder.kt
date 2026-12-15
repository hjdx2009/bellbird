package io.bellbird.tts

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Thread-safe offline microphone recorder for custom voice enrollment (16 kHz mono PCM16).
 *
 * Enforces a hard [MAX_RECORD_SECONDS] cap (480 KB max), emits throttled live level/duration
 * updates on the main thread, and guarantees `AudioRecord` release on stop, cancel, or lifecycle
 * teardown.
 */
class VoiceRecorder(
    private val onEvent: (Map<String, Any>) -> Unit,
) {
    companion object {
        private const val TAG = "BellbirdVoiceRecorder"
        const val SAMPLE_RATE = 16_000
        const val MAX_RECORD_SECONDS = 15
        const val MAX_SAMPLES = SAMPLE_RATE * MAX_RECORD_SECONDS
        private const val PROGRESS_INTERVAL_MS = 64L
        private const val STOP_JOIN_TIMEOUT_MS = 2_000L
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val lock = Any()
    private val stopRequested = AtomicBoolean(false)
    private val cancelled = AtomicBoolean(false)

    private var activeThread: Thread? = null
    private var activeRecord: AudioRecord? = null
    private var capturedSamples: ShortArray = ShortArray(0)
    private var capturedLength: Int = 0
    private var recording = false

    fun isRecording(): Boolean = synchronized(lock) { recording }

    @SuppressLint("MissingPermission")
    fun start(): Result<Unit> {
        synchronized(lock) {
            if (recording) {
                return Result.failure(IllegalStateException("Recording is already in progress"))
            }
            val minBufBytes = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            )
            if (minBufBytes <= 0) {
                return Result.failure(IllegalStateException("Device microphone does not support 16kHz mono PCM"))
            }
            val bufferBytes = (minBufBytes * 2).coerceAtLeast(SAMPLE_RATE * 2 / 4) // >= 250ms
            val record = try {
                createAudioRecord(bufferBytes)
            } catch (e: Exception) {
                return Result.failure(e)
            } ?: return Result.failure(IllegalStateException("Failed to initialize AudioRecord"))

            stopRequested.set(false)
            cancelled.set(false)
            capturedSamples = ShortArray(SAMPLE_RATE * 6)
            capturedLength = 0
            activeRecord = record
            recording = true

            val worker = Thread({
                captureLoop(record)
            }, "BellbirdVoiceRecord")
            activeThread = worker
            try {
                worker.start()
            } catch (e: Throwable) {
                activeRecord = null
                activeThread = null
                recording = false
                capturedSamples = ShortArray(0)
                try {
                    record.release()
                } catch (_: Exception) {
                    // Best-effort cleanup
                }
                return Result.failure(
                    if (e is Exception) e else IllegalStateException("Failed to start capture thread", e),
                )
            }
            return Result.success(Unit)
        }
    }

    fun stop(): DecodedPcm? {
        val thread: Thread?
        synchronized(lock) {
            if (!recording && activeThread == null) {
                return if (!cancelled.get() && capturedLength > 0) {
                    val out = capturedSamples.copyOf(capturedLength)
                    capturedLength = 0
                    capturedSamples = ShortArray(0)
                    DecodedPcm(out, SAMPLE_RATE)
                } else {
                    capturedLength = 0
                    capturedSamples = ShortArray(0)
                    null
                }
            }
            stopRequested.set(true)
            thread = activeThread
            try {
                activeRecord?.stop()
            } catch (_: Exception) {
                // Capture loop will observe stopRequested and exit cleanly
            }
        }
        if (thread != null && thread !== Thread.currentThread()) {
            try {
                thread.join(STOP_JOIN_TIMEOUT_MS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        synchronized(lock) {
            if (cancelled.get() || capturedLength <= 0) {
                capturedLength = 0
                capturedSamples = ShortArray(0)
                return null
            }
            val out = capturedSamples.copyOf(capturedLength)
            capturedLength = 0
            capturedSamples = ShortArray(0)
            return DecodedPcm(out, SAMPLE_RATE)
        }
    }

    /**
     * Non-blocking cancellation safe to call from Android UI lifecycle callbacks (`onPause` /
     * `onDestroy`) without risking an ANR from joining the capture thread on the main thread.
     */
    fun cancelAsync() {
        val shouldEmit: Boolean
        synchronized(lock) {
            shouldEmit = recording || activeThread != null
            cancelled.set(true)
            stopRequested.set(true)
            try {
                activeRecord?.stop()
            } catch (_: Exception) {
                // Best-effort unblock of blocking AudioRecord.read
            }
            capturedLength = 0
            capturedSamples = ShortArray(0)
        }
        if (shouldEmit) {
            emit("cancelled", 0, -60.0, 0.0, false)
        }
    }

    fun cancel() {
        val thread: Thread?
        synchronized(lock) {
            cancelled.set(true)
            stopRequested.set(true)
            thread = activeThread
            try {
                activeRecord?.stop()
            } catch (_: Exception) {
                // Best-effort unblock of blocking AudioRecord.read
            }
        }
        if (thread != null && thread !== Thread.currentThread()) {
            try {
                thread.join(STOP_JOIN_TIMEOUT_MS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        synchronized(lock) {
            capturedLength = 0
            capturedSamples = ShortArray(0)
        }
        emit("cancelled", 0, -60.0, 0.0, false)
    }

    @SuppressLint("MissingPermission")
    private fun createAudioRecord(bufferBytes: Int): AudioRecord? {
        val sources = intArrayOf(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC,
        )
        for (source in sources) {
            var candidate: AudioRecord? = null
            try {
                candidate = AudioRecord(
                    source,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferBytes,
                )
                if (candidate.state == AudioRecord.STATE_INITIALIZED) {
                    return candidate
                }
                candidate.release()
            } catch (e: SecurityException) {
                candidate?.release()
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "AudioRecord init failed for source=$source: ${e.message}")
                candidate?.release()
            }
        }
        return null
    }

    private fun captureLoop(record: AudioRecord) {
        val readChunk = ShortArray(1024) // 64ms @ 16kHz
        var limitReached = false
        var lastProgressAt = 0L
        try {
            if (stopRequested.get()) {
                return
            }
            record.startRecording()
            emit("recording", 0, -60.0, 0.0, false)

            while (!stopRequested.get()) {
                val read = record.read(readChunk, 0, readChunk.size)
                if (read < 0) {
                    Log.w(TAG, "AudioRecord.read returned error $read")
                    break
                }
                if (read == 0) continue

                var sumSq = 0.0
                var peak = 0
                for (i in 0 until read) {
                    val v = readChunk[i].toInt()
                    val a = abs(v)
                    if (a > peak) peak = a
                    val f = v / 32768.0
                    sumSq += f * f
                }
                val rms = sqrt(sumSq / read.toDouble()).coerceAtLeast(1e-6)
                val rmsDb = (20.0 * log10(rms)).coerceIn(-60.0, 0.0)
                val peakNorm = (peak / 32768.0).coerceIn(0.0, 1.0)

                val currentLen: Int
                synchronized(lock) {
                    if (cancelled.get()) {
                        break
                    }
                    val spaceLeft = MAX_SAMPLES - capturedLength
                    val toCopy = read.coerceAtMost(spaceLeft)
                    if (toCopy > 0) {
                        if (capturedLength + toCopy > capturedSamples.size) {
                            val newCap = (capturedSamples.size * 2)
                                .coerceAtLeast(capturedLength + toCopy)
                                .coerceAtMost(MAX_SAMPLES)
                            capturedSamples = capturedSamples.copyOf(newCap)
                        }
                        System.arraycopy(readChunk, 0, capturedSamples, capturedLength, toCopy)
                        capturedLength += toCopy
                    }
                    currentLen = capturedLength
                    if (capturedLength >= MAX_SAMPLES) {
                        limitReached = true
                        stopRequested.set(true)
                    }
                }

                val now = System.currentTimeMillis()
                if (limitReached || now - lastProgressAt >= PROGRESS_INTERVAL_MS) {
                    lastProgressAt = now
                    val elapsedMs = (currentLen.toLong() * 1_000L / SAMPLE_RATE.toLong()).toInt()
                    emit(
                        state = if (limitReached) "limit_reached" else "recording",
                        elapsedMs = elapsedMs,
                        rmsDb = rmsDb,
                        peak = peakNorm,
                        limitReached = limitReached,
                    )
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Recording loop error: ${e.message}")
            if (!cancelled.get()) {
                emit("error", 0, -60.0, 0.0, false)
            }
        } finally {
            // Detach activeRecord under lock BEFORE calling stop()/release() so a concurrent
            // stop()/cancel() can never call activeRecord.stop() concurrently with release().
            val finalElapsedMs: Int
            synchronized(lock) {
                activeRecord = null
                activeThread = null
                recording = false
                finalElapsedMs = (capturedLength.toLong() * 1_000L / SAMPLE_RATE.toLong()).toInt()
            }
            try {
                if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    record.stop()
                }
            } catch (_: Exception) {
                // Ignore stop race
            }
            try {
                record.release()
            } catch (_: Exception) {
                // Best-effort cleanup
            }
            if (!cancelled.get() && !limitReached) {
                emit("stopped", finalElapsedMs, -60.0, 0.0, false)
            }
        }
    }

    private fun emit(
        state: String,
        elapsedMs: Int,
        rmsDb: Double,
        peak: Double,
        limitReached: Boolean,
    ) {
        val payload = mapOf<String, Any>(
            "state" to state,
            "elapsedMs" to elapsedMs,
            "maxDurationMs" to (MAX_RECORD_SECONDS * 1_000),
            "rmsDb" to rmsDb,
            "peak" to peak,
            "limitReached" to limitReached,
        )
        mainHandler.post { onEvent(payload) }
    }
}
