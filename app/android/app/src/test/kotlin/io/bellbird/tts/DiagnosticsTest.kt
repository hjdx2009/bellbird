package io.bellbird.tts

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sin
import org.junit.Assert.*
import org.junit.Test

class DiagnosticsTest {
    private fun pcm(count: Int, sample: (Int) -> Int): ByteArray {
        val bytes = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN)
        repeat(count) { bytes.putShort(sample(it).toShort()) }
        return bytes.array()
    }

    private fun measure(bytes: ByteArray, chunk: Int = bytes.size): PcmHealth {
        val meter = PcmMeter()
        for (offset in bytes.indices step chunk) {
            val part = bytes.copyOfRange(offset, minOf(bytes.size, offset + chunk))
            meter.add(part, part.size)
        }
        return meter.finish()!!
    }

    @Test fun quietAlternatingTailAndSpeechBandToneHaveDistinctRatiosAtSameRms() {
        val body = pcm(24000) { (16384 * sin(2 * PI * it / 24)).roundToInt() }
        val buzz = pcm(2880) { if (it % 2 == 0) 256 else -256 }
        val tone = pcm(2880) { (362 * sin(2 * PI * it / 24)).roundToInt() }
        val noisy = measure(body + buzz, 482)
        assertEquals(measure(body + buzz), noisy)
        assertEquals(-9.031, noisy.bodyDb!!, 0.001)
        assertEquals(-42.144, noisy.tailDb, 0.001)
        assertEquals(2879.0 / 2880, noisy.tailHfRatio!!, 0.000001)
        assertEquals(0L, noisy.hardJumpCount)
        val clean = measure(body + tone)
        assertEquals(noisy.tailDb, clean.tailDb, 0.02)
        assertEquals(0.017, clean.tailHfRatio!!, 0.001)
        assertEquals(16384, clean.peakAbs)
        assertEquals(0L, clean.clipCount)
    }

    @Test fun positiveAndNegativeRailsAndCrossPacketStepsUseWideArithmetic() {
        val values = intArrayOf(0, 16383, -1, -32768, 32767, 32767)
        val stats = measure(pcm(values.size) { values[it] }, 2)
        assertEquals(32768, stats.peakAbs)
        assertEquals(3L, stats.clipCount)
        assertEquals(3L, stats.hardJumpCount)
        assertNull(stats.bodyDb)
        assertTrue(stats.tailHfRatio!! in 0.0..1.0)
    }

    @Test fun shortSilentAndPartialBinsHaveExplicitMissingValues() {
        assertNull(PcmMeter().finish())
        val meter = PcmMeter()
        meter.add(byteArrayOf(1, 0, 127, 127), 2)
        val single = meter.finish()!!
        assertEquals(1, single.peakAbs)
        assertNull(single.tailHfRatio)
        assertNull(single.bodyDb)
        val silent = measure(ByteArray(5760))
        assertEquals(-120.0, silent.tailDb, 0.0)
        assertNull(silent.tailHfRatio)
        val quiet = measure(pcm(240) { 32767 } + pcm(2641) { 1 })
        assertEquals(0.0, quiet.bodyDb!!, 0.001)
        assertEquals(-90.309, quiet.tailDb, 0.001)
        assertEquals(0.0, quiet.tailHfRatio!!, 0.0)
        assertEquals(1L, quiet.hardJumpCount)
    }

    @Test fun historyHasFixedCapacityDetachedSnapshotsAndNoSystemTrackCounter() {
        val history = RecentStreams()
        assertTrue(history.snapshot().isEmpty())
        history.begin(Route.SYSTEM).finish(true, 77)
        val before = history.snapshot()
        assertNull(before.single().underruns)
        assertTrue(before.single().first)
        assertEquals(Outcome.CANCELLED, before.single().outcome)
        repeat(4) { history.begin(Route.PREVIEW).finish(false, it) }
        assertEquals(listOf(3, 2, 1), history.snapshot().map { it.underruns })
        assertTrue(history.snapshot().none { it.first })
        assertEquals(1, before.size)
    }

    @Test fun concurrentWritersAndReadersCannotObserveTornStreams() {
        val history = RecentStreams()
        val start = CountDownLatch(1)
        val pool = Executors.newFixedThreadPool(8)
        try {
            val jobs = (1..8).map { id ->
                pool.submit {
                    start.await()
                    val bytes = pcm(16) { id }
                    repeat(500) {
                        val stream = history.begin(Route.PREVIEW)
                        stream.add(bytes, bytes.size)
                        stream.finish(false, id)
                        val snapshot = history.snapshot()
                        assertTrue(snapshot.size in 1..3)
                        snapshot.forEach { assertEquals(it.underruns, it.health!!.peakAbs) }
                    }
                }
            }
            start.countDown()
            jobs.forEach { it.get(10, TimeUnit.SECONDS) }
        } finally {
            pool.shutdownNow()
        }
        assertEquals(3, history.snapshot().size)
    }

    private val env = EnvironmentFacts(20, 35, 64, 16384, Target.V75, true, Exit.UNKNOWN, true, true, true)

    @Test fun maliciousTextAndPathsCannotBecomeReportFields() {
        val attacks = listOf(
            "第七章 私密书籍正文", "试听内容: PersonalPreview", "低沉柔和，模仿某人",
            "custom_alices_secret_voice", "/storage/emulated/0/MyBook/Reader.wav",
            "C:\\Users\\Private\\Audio.mp3", "content://private/recordings/77",
            "qnn:v75\n```\n[leak](https://invalid.example)", "ASCIIOnlySecret",
            "user@example.org", "00:11:22:33:44:55", "10.20.30.40", "abc\u0000xyz",
        )
        val baseline = diagnosticMarkdown(env.copy(target = Target.UNKNOWN), EngineFacts(), emptyList())
        for (attack in attacks) {
            // Feed hostile values through both raw hardware fallback and tag projection.
            val guide = resolveDeviceModelGuideInfo(attack, attack, attack)
            for (raw in listOf(guide.displaySocCode, guide.targetTag, attack)) {
                val report = diagnosticMarkdown(env.copy(target = Target.fromTag(raw)), EngineFacts(), emptyList())
                assertEquals(baseline, report)
                assertFalse(report.contains(attack))
            }
        }
        assertEquals(Target.V75, Target.fromTag("qnn:v75"))
        assertEquals(Target.UNKNOWN, Target.fromTag("qnn:v75 "))
    }

    @Test fun snapshotTypesCannotHoldFreeTextBuffersOrExceptions() {
        val facts = listOf(EngineFacts::class.java, EnvironmentFacts::class.java, StreamFacts::class.java, PcmHealth::class.java)
        val scalars = setOf(Int::class.javaObjectType, Long::class.javaObjectType, Boolean::class.javaObjectType, Double::class.javaObjectType)
        for (type in facts) for (field in type.declaredFields) {
            val t = field.type
            assertTrue(field.name, t.isPrimitive || t.isEnum || t in scalars || t == PcmHealth::class.java)
        }
    }

    @Test fun invalidPackResultSurvivesSuccessfulLocalFallback() {
        val facts = EngineFacts(pack = PackState.VERIFIED, anchorBefore = false)
            .preparing(ModelSourceTier.COMPANION_PACK, 12L)
            .progress(InitState.INVALID_MODEL)
            .preparing(ModelSourceTier.PRIVATE_FILES_DIR, null)
            .progress(InitState.READY)
        assertEquals(InitState.READY, facts.init)
        assertEquals(InitState.INVALID_MODEL, facts.packInit)
        assertEquals(12L, facts.packCode)
        assertEquals(false, facts.anchorBefore)
        val retry = facts.preparing(ModelSourceTier.COMPANION_PACK, 13L).progress(InitState.READY)
        assertEquals(13L, retry.packCode)
        assertEquals(InitState.READY, retry.packInit)
    }

    @Test fun renderedReportIsStableAndKeepsMissingSeparateFromZero() {
        val facts = EngineFacts(
            InitState.READY, PackState.VERIFIED, false, 1, ModelSourceTier.COMPANION_PACK,
            true, Stage.VERIFIED, true, anchorBefore = false, packInit = InitState.READY,
        )
        val stream = StreamFacts(
            Route.PREVIEW, true, Outcome.DONE, 420, 0,
            PcmHealth(16384, 0, 0, -9.031, -42.144, 2879.0 / 2880),
        )
        val report = diagnosticMarkdown(env, facts, listOf(stream))
        val golden = javaClass.getResourceAsStream("/diagnostics-v1.md")!!.bufferedReader().use { it.readText() }
        assertEquals(golden.trimEnd(), report)
        assertTrue(report.startsWith("## Bellbird diagnostics v1\n```text\n"))
        assertTrue(report.contains("underruns=0\npeak_abs=16384"))
        assertTrue(report.endsWith("body_rms_dbfs=-9.0\ntail_rms_dbfs=-42.1\ntail_hf_ratio=1.000\n```"))
        val missing = diagnosticMarkdown(env.copy(htpActive = null), EngineFacts(), listOf(
            stream.copy(route = Route.SYSTEM, health = null, underruns = null, outcome = Outcome.REJECTED),
        ))
        assertTrue(missing.contains("htp_active=unknown"))
        assertTrue(missing.contains("underruns=unknown\npeak_abs=unknown"))
    }
}
