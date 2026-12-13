package io.bellbird.tts

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.sin

class BatchStreamSupportTest {

    // -------------------------------------------------------------------------
    // 1. SafeCancelToken concurrency & UAF elimination tests
    // -------------------------------------------------------------------------

    @Test
    fun safeCancelToken_preCancelledInstallFreesImmediately() {
        val cancelledTokens = mutableListOf<Long>()
        val freedTokens = mutableListOf<Long>()
        val guard = SafeCancelToken(
            cancelFn = { cancelledTokens.add(it) },
            freeFn = { freedTokens.add(it) },
        )

        assertTrue(guard.cancel())
        assertFalse(guard.cancel()) // idempotent
        assertFalse(guard.install(42L))
        assertEquals(emptyList<Long>(), cancelledTokens)
        assertEquals(listOf(42L), freedTokens)
    }

    @Test
    fun safeCancelToken_concurrentCancelAndReleaseNeverUseAfterFree() {
        val iterations = 400
        val uafDetected = AtomicBoolean(false)
        val doubleFreeDetected = AtomicBoolean(false)
        val pool = Executors.newFixedThreadPool(2)
        try {
            for (i in 1..iterations) {
                val live = ConcurrentHashMap<Long, Boolean>()
                val tokenPtr = i.toLong()
                live[tokenPtr] = true

                val guard = SafeCancelToken(
                    cancelFn = { tok ->
                        // Must ONLY be called while tok is still live!
                        if (live[tok] != true) {
                            uafDetected.set(true)
                        }
                    },
                    freeFn = { tok ->
                        val prev = live.remove(tok)
                        if (prev != true) {
                            doubleFreeDetected.set(true)
                        }
                    },
                )
                assertTrue(guard.install(tokenPtr))

                val start = CountDownLatch(1)
                val done = CountDownLatch(2)
                pool.execute {
                    start.await()
                    guard.cancel()
                    done.countDown()
                }
                pool.execute {
                    start.await()
                    guard.release(tokenPtr)
                    done.countDown()
                }
                start.countDown()
                assertTrue(done.await(5, TimeUnit.SECONDS))
                assertTrue("Token must be freed", live.isEmpty())
            }
        } finally {
            pool.shutdownNow()
        }

        assertFalse("Detected cancel() after free() (UAF)!", uafDetected.get())
        assertFalse("Detected double-free!", doubleFreeDetected.get())
    }

    // -------------------------------------------------------------------------
    // 2. PlaybackRunwayTracker tests
    // -------------------------------------------------------------------------

    @Test
    fun playbackRunwayTracker_computesExactRunwayAndReactstoFastPlayback() {
        val nowNs = AtomicLong(1_000_000_000L)
        val tracker = PlaybackRunwayTracker(
            sampleRate = 24_000,
            minB4RunwaySec = 6.0,
            clockNs = { nowNs.get() },
        )

        // Initially 0 runway
        assertEquals(0.0, tracker.bufferedSeconds(), 1e-6)
        assertFalse(tracker.hasRunwayForBatch4())

        // Produce 10 seconds of 24kHz audio (240,000 samples)
        tracker.onSamplesProduced(240_000L)
        // Client reports consumed=24,000 (1s) at 1.0x -> 9.0s remaining runway
        tracker.reportProgress(consumedSamples = 24_000L, playbackRate = 1.0f)
        assertEquals(9.0, tracker.bufferedSeconds(), 1e-6)
        assertTrue(tracker.hasRunwayForBatch4())

        // Client speeds up to 2.0x -> same 216,000 samples now equal only 4.5s wall time!
        tracker.reportProgress(consumedSamples = 24_000L, playbackRate = 2.0f)
        assertEquals(4.5, tracker.bufferedSeconds(), 1e-6)
        assertFalse("Must drop below 6.0s threshold at 2.0x speed", tracker.hasRunwayForBatch4())

        // Advance wall clock by 1.0s without a new report -> conservatively extrapolates 2.0x drain -> 3.5s
        nowNs.addAndGet(1_000_000_000L)
        assertEquals(3.5, tracker.bufferedSeconds(), 1e-3)
        assertFalse(tracker.hasRunwayForBatch4())

        // Client pauses (playbackRate = 0f) with unconsumed buffer -> safe for B=4
        tracker.reportProgress(consumedSamples = 100_000L, playbackRate = 0f)
        assertEquals(Double.POSITIVE_INFINITY, tracker.bufferedSeconds(), 0.0)
        assertTrue(tracker.hasRunwayForBatch4())
    }

    @Test
    fun playbackRunwayTracker_wallClockFallbackMeasuresAlreadyScaledPcmAtRealTime() {
        val nowNs = AtomicLong(10_000_000_000L)
        val tracker = PlaybackRunwayTracker(
            sampleRate = 24_000,
            minB4RunwaySec = 6.0,
            clockNs = { nowNs.get() },
        )

        // Emit 8.0s of already time-scaled 24kHz PCM -> 8.0s real wall-clock runway (no double division).
        tracker.onSamplesProduced(8L * 24_000L)
        assertEquals(8.0, tracker.bufferedSeconds(), 1e-6)
        assertTrue(tracker.hasRunwayForBatch4())

        // After 3.0s elapsed wall time -> 5.0s left -> drops below 6.0s threshold.
        nowNs.addAndGet(3_000_000_000L)
        assertEquals(5.0, tracker.bufferedSeconds(), 1e-3)
        assertFalse(tracker.hasRunwayForBatch4())
    }

    @Test
    fun resolveEffectiveSpeechRate_clampsAppliesDeadbandAndHandlesStyleControl() {
        // Style-control models (VoxCPM2): [0.5, 1.5] with ±0.03 deadband around 1.0.
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.2f, supportsStyleControl = true), 1e-6f)
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.5f, supportsStyleControl = true), 1e-6f)
        assertEquals(0.96f, resolveEffectiveSpeechRate(0.96f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(0.98f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(1.0f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(1.02f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.04f, resolveEffectiveSpeechRate(1.04f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.25f, resolveEffectiveSpeechRate(1.25f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.5f, resolveEffectiveSpeechRate(1.5f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.5f, resolveEffectiveSpeechRate(2.0f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.5f, resolveEffectiveSpeechRate(2.5f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.NaN, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.POSITIVE_INFINITY, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.NEGATIVE_INFINITY, supportsStyleControl = true), 1e-6f)

        // Non-style-control models (e.g. Qwen3): [0.5, fallbackMaxRate], no deadband snapping.
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.2f, supportsStyleControl = false), 1e-6f)
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.5f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.02f, resolveEffectiveSpeechRate(1.02f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.5f, resolveEffectiveSpeechRate(1.5f, supportsStyleControl = false), 1e-6f)
        assertEquals(2.0f, resolveEffectiveSpeechRate(2.0f, supportsStyleControl = false), 1e-6f)
        assertEquals(2.5f, resolveEffectiveSpeechRate(2.5f, supportsStyleControl = false), 1e-6f)
        assertEquals(2.5f, resolveEffectiveSpeechRate(3.0f, supportsStyleControl = false), 1e-6f)
        assertEquals(
            2.0f,
            resolveEffectiveSpeechRate(2.5f, supportsStyleControl = false, fallbackMaxRate = BatchStreamLimits.MAX_SPEECH_RATE),
            1e-6f,
        )
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.NaN, supportsStyleControl = false), 1e-6f)
    }

    // -------------------------------------------------------------------------
    // 3. Request validation, DoS caps, and per-item style wave grouping
    // -------------------------------------------------------------------------

    private val testPresets = mapOf(
        "natural" to "",
        "fast_crisp" to "语速很快，紧凑利落",
        "calm_warm" to "语气温和舒缓",
    )

    private fun simpleSpoken(text: String): String {
        val trimmed = text.trim()
        return if (trimmed.any { it.isLetterOrDigit() }) trimmed else ""
    }

    private fun baseRawRequest(
        items: List<RawBatchItem> = listOf(RawBatchItem(1, "t1", "你好世界。", "")),
        speechRate: Double = 1.0,
        stylePresetId: String = "",
        controlPrompt: String = "",
        batchMode: String = "auto",
        interItemPauseMs: Int = 0,
        detectPauses: Boolean = false,
    ) = RawBatchRequest(
        sessionId = "s1",
        voiceId = "voxcpm_default",
        speechRate = speechRate,
        stylePresetId = stylePresetId,
        controlPrompt = controlPrompt,
        interItemPauseMs = interItemPauseMs,
        detectPauses = detectPauses,
        batchMode = batchMode,
        legacyPreferBatch4 = null,
        warmupVoiceFirst = true,
        items = items,
    )

    @Test
    fun validator_enforcesDosCapsAndRejectsInvalidInputs() {
        // Empty items
        val emptyRes = BatchStreamValidator.validate(
            baseRawRequest(items = emptyList()),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(emptyRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (emptyRes as BatchValidationResult.Invalid).errorCode)

        // > 256 items
        val tooMany = List(257) { RawBatchItem(it + 1, "", "hi", "") }
        val tooManyRes = BatchStreamValidator.validate(
            baseRawRequest(items = tooMany),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(tooManyRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_TOO_MANY_ITEMS, (tooManyRes as BatchValidationResult.Invalid).errorCode)

        // > 2000 chars in a single item
        val longItem = listOf(RawBatchItem(1, "", "a".repeat(2001), ""))
        val longItemRes = BatchStreamValidator.validate(
            baseRawRequest(items = longItem),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(longItemRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (longItemRes as BatchValidationResult.Invalid).errorCode)

        // > 65536 total chars across items (33 * 2000 = 66000)
        val tooMuchText = List(33) { RawBatchItem(it + 1, "", "a".repeat(2000), "") }
        val totalRes = BatchStreamValidator.validate(
            baseRawRequest(items = tooMuchText),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(totalRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (totalRes as BatchValidationResult.Invalid).errorCode)

        // Non-finite speechRate
        for (badRate in listOf(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)) {
            val rateRes = BatchStreamValidator.validate(
                baseRawRequest(speechRate = badRate),
                testPresets,
                extractSpokenText = ::simpleSpoken,
            )
            assertTrue(rateRes is BatchValidationResult.Invalid)
            assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (rateRes as BatchValidationResult.Invalid).errorCode)
        }

        // Unknown stylePresetId rejected explicitly (never silent fallback)
        val badPresetRes = BatchStreamValidator.validate(
            baseRawRequest(stylePresetId = "does_not_exist"),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(badPresetRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (badPresetRes as BatchValidationResult.Invalid).errorCode)

        // Invalid batchMode rejected
        val badModeRes = BatchStreamValidator.validate(
            baseRawRequest(batchMode = "turbo_invalid"),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(badModeRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (badModeRes as BatchValidationResult.Invalid).errorCode)
    }

    @Test
    fun validator_honorsPerItemStyleAndSplitsBatch4WavesAtStyleAndEmptyBoundaries() {
        val raw = baseRawRequest(
            stylePresetId = "calm_warm",
            items = listOf(
                RawBatchItem(1, "a", "第一句", ""),              // inherits calm_warm
                RawBatchItem(2, "b", "第二句", ""),              // inherits calm_warm
                RawBatchItem(3, "c", "第三句", "fast_crisp"),    // overrides -> style boundary!
                RawBatchItem(4, "d", "第四句", "fast_crisp"),    // matches item 3
                RawBatchItem(5, "e", "...", "fast_crisp"),       // non-speakable -> wave stops!
                RawBatchItem(6, "f", "第六句", "低沉紧张"),       // custom control prompt
                RawBatchItem(7, "g", "第七句", "natural"),       // resets back to neutral null
            ),
            speechRate = 2.5, // clamped to 2.0
            interItemPauseMs = 5000, // clamped to 2000
        )

        val valid = (BatchStreamValidator.validate(
            raw,
            testPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request

        assertEquals(2.0f, valid.speechRate, 1e-6f)
        assertEquals(2000, valid.interItemPauseMs)
        assertFalse(valid.detectPauses)
        assertEquals("语气温和舒缓", valid.items[0].effectiveControl)
        assertEquals("语气温和舒缓", valid.items[1].effectiveControl)
        assertEquals("语速很快，紧凑利落", valid.items[2].effectiveControl)
        assertEquals("语速很快，紧凑利落", valid.items[3].effectiveControl)
        assertEquals("", valid.items[4].spokenText)
        assertEquals("低沉紧张", valid.items[5].effectiveControl)
        assertNull(valid.items[6].effectiveControl)

        // Wave 1 starts at 0 -> groups [0..1] only, stopping at style boundary index 2!
        assertEquals(0..1, BatchStreamValidator.planNextBatch4Wave(valid.items, 0, 4))
        // Wave 2 starts at 2 -> groups [2..3] only, stopping at empty item index 4!
        assertEquals(2..3, BatchStreamValidator.planNextBatch4Wave(valid.items, 2, 4))
        // Index 4 is non-speakable -> empty range (handled as 0-sample utterance)
        assertTrue(BatchStreamValidator.planNextBatch4Wave(valid.items, 4, 4).isEmpty())
        // Index 5 has custom control, index 6 is neutral -> single-item range [5..5]
        assertEquals(5..5, BatchStreamValidator.planNextBatch4Wave(valid.items, 5, 4))
    }

    // -------------------------------------------------------------------------
    // 4. RmsPauseScanner cross-chunk remainder carryover tests
    // -------------------------------------------------------------------------

    @Test
    fun rmsPauseScanner_crossChunkRemainderCarryoverMatchesContiguousBuffer() {
        // Build 600ms of PCM16 @ 24kHz:
        //   0..200ms: strong sine wave (speech)
        //   200..340ms: 140ms silence (7 windows >= 4 MIN_PAUSE_WINDOWS -> valley midpoint ~270ms)
        //   340..600ms: strong sine wave (speech)
        val totalSamples = (24_000 * 600) / 1000
        val pcm = ByteArray(totalSamples * 2)
        for (i in 0 until totalSamples) {
            val ms = i * 1000.0 / 24_000.0
            val amp = if (ms in 200.0..340.0) {
                0.0
            } else {
                0.35 * sin(2.0 * PI * 300.0 * i / 24_000.0)
            }
            val s = (amp * 32767.0).toInt().coerceIn(-32768, 32767)
            pcm[i * 2] = (s and 0xFF).toByte()
            pcm[i * 2 + 1] = ((s shr 8) and 0xFF).toByte()
        }

        // Reference: single contiguous feed
        val fullScanner = RmsPauseScanner(24_000)
        fullScanner.feed(pcm, 0, pcm.size)
        val fullPauses = fullScanner.finish()
        assertEquals(1, fullPauses.size)
        assertTrue("Expected pause near 270ms, got ${fullPauses[0]}", fullPauses[0] in 250..290)

        // Chunked with awkward unaligned sizes smaller than WINDOW_BYTES (960B): 333, 501, 111, 700...
        val chunkSizes = intArrayOf(333, 501, 111, 700, 959, 2, 417)
        val chunkedScanner = RmsPauseScanner(24_000)
        var offset = 0
        var cIdx = 0
        while (offset < pcm.size) {
            val step = minOf(chunkSizes[cIdx % chunkSizes.size], pcm.size - offset)
            chunkedScanner.feed(pcm, offset, step)
            offset += step
            cIdx++
        }
        val chunkedPauses = chunkedScanner.finish()

        assertArrayEquals(
            "Cross-chunk remainder carryover must match contiguous RMS scan exactly",
            fullPauses,
            chunkedPauses,
        )
    }
}
