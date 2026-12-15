package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

class BellbirdTtsMetadataTest {
    private val zhStory = VoiceEntry("zh_story_warm", "温润说书", "zh-CN", "")
    private val zhCalm = VoiceEntry("zh_narrator_calm", "沉稳旁白", "zh-CN", "")
    private val enStudio = VoiceEntry("en_narrator_studio", "Studio EN", "en-US", "")
    private val customZh = VoiceEntry("custom_18f0_00", "自定义朗读者", "zh-CN", "")
    private val customEn = VoiceEntry("custom_en_01", "Custom EN", "en-US", "")
    private val voxDefault = VoiceEntry("voxcpm_default", "默认", "zh-CN", "")

    private fun assertAospLanguageConsistency(
        voices: List<VoiceEntry>,
        preferred: String,
        lang: String?,
        expectedLanguagePrefix: String,
    ): String {
        val defaultName = TtsMetadataResolver.resolveDefaultVoiceName(voices, preferred, lang)
        assertTrue("default voice name for lang=$lang must not be blank", defaultName.isNotBlank())
        assertTrue(
            "onLoadVoice/onIsValidVoiceName must accept default voice '$defaultName' for lang=$lang",
            TtsMetadataResolver.isValidVoiceName(voices, preferred, defaultName),
        )
        val exposed = TtsMetadataResolver.resolveVoices(voices, preferred)
        val matchingEntry = exposed.firstOrNull { it.voiceId == defaultName }
        assertTrue(
            "onGetVoices must expose default voice '$defaultName' for lang=$lang (got ${exposed.map { it.voiceId }})",
            matchingEntry != null,
        )
        assertTrue(
            "voice '$defaultName' for lang=$lang should match '$expectedLanguagePrefix' (got ${matchingEntry!!.languageTag})",
            matchingEntry.languageTag.startsWith(expectedLanguagePrefix, ignoreCase = true),
        )
        return defaultName
    }

    @Test
    fun coldStartMetadata_handlesFreshLegacyCustomAndEnglishPreferencesWithoutFalseRejectsOrChinesePinning() {
        // 1. Fresh install default (`voxcpm_default`): ZH gets voxcpm_default, EN gets en_default.
        assertEquals("voxcpm_default", VoicePreferences.DEFAULT_VOICE_ID)
        assertEquals(
            "voxcpm_default",
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "zho", "zh"),
        )
        assertEquals(
            "voxcpm_default",
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "cmn", "zh"),
        )
        assertEquals(
            "voxcpm_default",
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, null, "zh"),
        )
        assertEquals(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "eng", "en"),
        )
        assertEquals(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "en", "en"),
        )

        // 2. Legacy Qwen3 saved default (`zh_story_warm`): MUST still accept `voxcpm_default` & custom_*
        //    and MUST NOT pin `zh_story_warm` onto English requests.
        assertEquals(
            "zh_story_warm",
            assertAospLanguageConsistency(emptyList(), "zh_story_warm", "zho", "zh"),
        )
        val legacyEn = assertAospLanguageConsistency(emptyList(), "zh_story_warm", "eng", "en")
        assertEquals(TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID, legacyEn)
        assertFalse(legacyEn.startsWith("zh"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "zh_story_warm", "voxcpm_default"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "zh_story_warm", "zh_story_warm"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "zh_story_warm", "custom_18f01234_00"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "zh_story_warm", "en_narrator_studio"))

        // 3. Saved custom voice preference (`custom_18f0_00`): accepted for ZH, never pinned for EN,
        //    and other valid custom_* voices are also accepted during cold start.
        assertEquals(
            "custom_18f0_00",
            assertAospLanguageConsistency(emptyList(), "custom_18f0_00", "zho", "zh"),
        )
        assertEquals(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), "custom_18f0_00", "eng", "en"),
        )
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "custom_18f0_00", "custom_18f0_00"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "custom_18f0_00", "custom_other_99"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "custom_18f0_00", "voxcpm_default"))

        // 4. Saved English preference (`en_narrator_studio`): honored for EN, never pinned for ZH.
        assertEquals(
            "en_narrator_studio",
            assertAospLanguageConsistency(emptyList(), "en_narrator_studio", "eng", "en"),
        )
        assertEquals(
            "voxcpm_default",
            assertAospLanguageConsistency(emptyList(), "en_narrator_studio", "zho", "zh"),
        )
        val enVoices = TtsMetadataResolver.resolveVoices(emptyList(), "en_narrator_studio")
        assertEquals(listOf("en_narrator_studio", "voxcpm_default"), enVoices.map { it.voiceId })
        assertEquals(Locale.US, Locale.forLanguageTag(enVoices[0].languageTag))
        assertEquals(Locale.SIMPLIFIED_CHINESE, Locale.forLanguageTag(enVoices[1].languageTag))

        // 5. Blank or hostile preference normalizes cleanly to `voxcpm_default`.
        for (badPref in listOf("", "   ", "../evil", "bad voice")) {
            assertEquals(
                "voxcpm_default",
                assertAospLanguageConsistency(emptyList(), badPref, "zho", "zh"),
            )
            assertEquals(
                TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                assertAospLanguageConsistency(emptyList(), badPref, "eng", "en"),
            )
        }

        // 6. Blank, unknown, and malformed voice names are rejected even during cold start.
        val rejected = listOf(
            null,
            "",
            "   ",
            "nonexistent_voice",
            "custom_",
            "custom_../escape",
            "custom_UPPER",
            "custom_with space",
            "../voxcpm_default",
            "voxcpm_default ",
            "a".repeat(49),
        )
        for (badName in rejected) {
            assertFalse(
                "cold-start must reject malformed/unknown voice '$badName'",
                TtsMetadataResolver.isValidVoiceName(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, badName),
            )
        }
    }

    @Test
    fun initializedMetadata_switchesToExactCatalogAndResolvesColdStartSynthesisHandoff() {
        val multiLangVoices = listOf(zhCalm, zhStory, enStudio, customZh)

        assertEquals(multiLangVoices, TtsMetadataResolver.resolveVoices(multiLangVoices, zhStory.voiceId))
        assertEquals(customZh.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, "zho"))
        assertEquals(customZh.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, "zh"))
        assertEquals(customZh.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, null))
        assertEquals(enStudio.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, "eng"))
        assertEquals(enStudio.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, "en"))
        assertEquals(enStudio.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, enStudio.voiceId, "eng"))
        assertEquals(zhCalm.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, enStudio.voiceId, "zho"))

        // Warm VoxCPM2 catalog honors active catalog entries AND engine-issued cold-start / legacy
        // built-in aliases (`en_default`, `zh_story_warm`) while strictly rejecting deleted custom
        // or unknown voice names.
        val voxVoices = listOf(voxDefault, customZh)
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, voxDefault.voiceId))
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, customZh.voiceId))
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, "zh_story_warm"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID))
        assertFalse(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, "custom_deleted"))
        assertFalse(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, "nonexistent_voice"))
        assertFalse(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, ""))
        assertFalse(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, null))

        // Cold -> warm transition: voices issued during cold start (`en_default`, legacy `zh_story_warm`)
        // remain accepted by `isValidVoiceName`/`onLoadVoice` after init completes and resolve cleanly
        // in synthesis (even when `request.language` is omitted).
        val coldIssuedEn = TtsMetadataResolver.resolveDefaultVoiceName(emptyList(), "zh_story_warm", "eng")
        val coldIssuedZh = TtsMetadataResolver.resolveDefaultVoiceName(emptyList(), "zh_story_warm", "zho")
        assertEquals(TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID, coldIssuedEn)
        assertEquals("zh_story_warm", coldIssuedZh)
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, "zh_story_warm", coldIssuedEn))
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, "zh_story_warm", coldIssuedZh))
        assertEquals(
            customEn.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = listOf(voxDefault, customZh, customEn),
                preferredVoiceId = "zh_story_warm",
                requestedVoiceName = coldIssuedEn,
                lang = null,
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = "zh_story_warm",
                requestedVoiceName = coldIssuedZh,
                lang = null,
            ),
        )

        // Post-init synthesis handoff: cold-start English placeholder (`en_default`) resolves cleanly
        // to the real English voice when available, or bilingual `voxcpm_default` otherwise.
        assertEquals(
            enStudio.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = multiLangVoices,
                preferredVoiceId = zhStory.voiceId,
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )
        assertEquals(
            customEn.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = listOf(voxDefault, customZh, customEn),
                preferredVoiceId = customZh.voiceId,
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = customZh.voiceId,
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )

        // Explicit custom voice accepted during cold start is honored once present, or falls back if deleted.
        assertEquals(
            customZh.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = voxDefault.voiceId,
                requestedVoiceName = customZh.voiceId,
                lang = "zho",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = voxDefault.voiceId,
                requestedVoiceName = "custom_deleted_01",
                lang = "zho",
            ),
        )
    }

    @Test
    fun engineInitGate_lockFreeReadsNeverBlockOnInitLockOrCatalogRefreshAndPublishBeforeInitialized() {
        val initEntered = CountDownLatch(1)
        val releaseInit = CountDownLatch(1)
        val initDone = CountDownLatch(1)
        val mutationEntered = CountDownLatch(1)
        val releaseMutation = CountDownLatch(1)
        val mutationDone = CountDownLatch(1)

        val loadCalls = AtomicInteger(0)
        val asyncLaunches = AtomicInteger(0)
        val blockNextLoad = AtomicBoolean(false)
        val observedInitializedDuringFirstLoad = AtomicBoolean(true)

        val initialVoices = listOf(voxDefault, enStudio, customZh)
        val mutatedVoices = listOf(voxDefault, enStudio, customZh, customEn)
        val nativeVoices = AtomicReference(initialVoices)

        lateinit var gate: EngineInitGate
        val catalog = VoiceCatalog {
            val call = loadCalls.incrementAndGet()
            if (call == 1) {
                // Must publish voices BEFORE `@Volatile initialized = true` is flipped.
                observedInitializedDuringFirstLoad.set(gate.initialized)
            }
            if (blockNextLoad.compareAndSet(true, false)) {
                mutationEntered.countDown()
                assertTrue("mutation load should be released", releaseMutation.await(5, TimeUnit.SECONDS))
            }
            nativeVoices.get()
        }
        gate = EngineInitGate(
            voices = catalog,
            launchAsync = {
                asyncLaunches.incrementAndGet()
                Thread(it, "TestAsyncInit").start()
            },
        )

        val initThread = Thread({
            assertTrue(
                gate.ensureInitialized {
                    initEntered.countDown()
                    // Hold real EngineInitGate.initLock to simulate slow ~10s Hexagon NPU cold start.
                    assertTrue(releaseInit.await(5, TimeUnit.SECONDS))
                    true
                },
            )
            initDone.countDown()
        }, "TestColdInit")
        initThread.start()

        try {
            assertTrue("init thread should acquire initLock", initEntered.await(2, TimeUnit.SECONDS))

            // Phase 1: While real initLock is held, Binder metadata reads complete immediately,
            // do not invoke VoiceCatalog.load(), and do not spawn duplicate async init threads.
            val startNs = System.nanoTime()
            val coldSnapshot = gate.readCachedVoicesOrTriggerInit {
                gate.ensureInitialized { true }
            }
            val coldDefaultEn = TtsMetadataResolver.resolveDefaultVoiceName(coldSnapshot, "zh_story_warm", "eng")
            val coldValidVox = TtsMetadataResolver.isValidVoiceName(coldSnapshot, "zh_story_warm", "voxcpm_default")
            val coldValidCustom = TtsMetadataResolver.isValidVoiceName(coldSnapshot, "zh_story_warm", customZh.voiceId)
            val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)

            assertTrue("cold-start read must not block on initLock (took ${elapsedMs}ms)", elapsedMs < 200)
            assertTrue(coldSnapshot.isEmpty())
            assertEquals(0, loadCalls.get())
            assertEquals(0, asyncLaunches.get())
            assertEquals(TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID, coldDefaultEn)
            assertTrue(coldValidVox)
            assertTrue(coldValidCustom)

            // Phase 2: Release initLock and verify exact publication ordering & 0-JNI warm reads.
            releaseInit.countDown()
            assertTrue("init thread should finish", initDone.await(2, TimeUnit.SECONDS))

            assertTrue(gate.initialized)
            assertFalse(
                "VoiceCatalog.refresh() must run BEFORE initialized=true is published",
                observedInitializedDuringFirstLoad.get(),
            )
            assertEquals(1, loadCalls.get())

            val warmSnapshot = gate.readCachedVoicesOrTriggerInit {
                error("already initialized; must never re-enter init")
            }
            assertEquals(initialVoices, warmSnapshot)
            assertEquals(
                "Binder metadata reads after init must read volatile snapshot without calling refresh()/JNI",
                1,
                loadCalls.get(),
            )
            assertEquals(
                enStudio.voiceId,
                TtsMetadataResolver.resolveDefaultVoiceName(warmSnapshot, customZh.voiceId, "eng"),
            )

            // Phase 3: While a custom-voice mutation holds VoiceCatalog's @Synchronized monitor,
            // Binder metadata reads MUST still return the last complete immutable snapshot without blocking.
            nativeVoices.set(mutatedVoices)
            blockNextLoad.set(true)
            val mutationThread = Thread({
                catalog.afterMutation(EngineBridge.STATUS_OK)
                mutationDone.countDown()
            }, "TestVoiceMutation")
            mutationThread.start()
            try {
                assertTrue("mutation should enter VoiceCatalog.refresh()", mutationEntered.await(2, TimeUnit.SECONDS))

                val readDuringMutationStartNs = System.nanoTime()
                val duringMutation = gate.readCachedVoicesOrTriggerInit {
                    error("already initialized")
                }
                val readDuringMutationMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - readDuringMutationStartNs)

                assertTrue(
                    "Binder read must not block on VoiceCatalog monitor (took ${readDuringMutationMs}ms)",
                    readDuringMutationMs < 200,
                )
                assertEquals(initialVoices, duringMutation)
                assertEquals(2, loadCalls.get())

                releaseMutation.countDown()
                assertTrue("mutation should complete", mutationDone.await(2, TimeUnit.SECONDS))

                val afterMutation = gate.listCachedVoices()
                assertEquals(mutatedVoices, afterMutation)
                assertEquals(2, loadCalls.get())
            } finally {
                releaseMutation.countDown()
                mutationThread.join(2_000)
            }
        } finally {
            releaseInit.countDown()
            initThread.join(2_000)
        }
    }

    @Test
    fun engineInitGate_failedColdStartAutoRecoversAfterCooldownWhenModelBecomesAvailable() {
        val fakeClockMs = AtomicLong(1_000L)
        val modelAvailable = AtomicBoolean(false)
        val launches = AtomicInteger(0)
        val firstAttemptDone = CountDownLatch(1)
        val secondAttemptDone = CountDownLatch(1)

        val catalog = VoiceCatalog {
            if (modelAvailable.get()) listOf(voxDefault, customZh) else emptyList()
        }
        val gate = EngineInitGate(
            voices = catalog,
            retryCooldownMs = 2_000L,
            clockMs = { fakeClockMs.get() },
            launchAsync = { task ->
                val attempt = launches.incrementAndGet()
                Thread({
                    task.run()
                    if (attempt == 1) firstAttemptDone.countDown() else secondAttemptDone.countDown()
                }, "TestRecoveryInit-$attempt").start()
            },
        )

        val runInit = {
            gate.ensureInitialized { modelAvailable.get() }
        }

        // First metadata callback kicks off async init #1, which fails because model-v1 isn't installed yet.
        assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        assertTrue("first async init should finish", firstAttemptDone.await(2, TimeUnit.SECONDS))
        assertEquals(1, launches.get())
        assertFalse(gate.initialized)
        assertTrue(gate.listCachedVoices().isEmpty())

        // Burst of metadata callbacks during retry cooldown does NOT hammer init.
        fakeClockMs.set(2_500L)
        repeat(5) {
            assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        }
        assertEquals(1, launches.get())

        // User installs model-v1 and cooldown elapses -> next metadata callback self-recovers.
        modelAvailable.set(true)
        fakeClockMs.set(3_000L)
        assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        assertTrue("second async init should finish", secondAttemptDone.await(2, TimeUnit.SECONDS))
        assertEquals(2, launches.get())
        assertTrue(gate.initialized)

        // Once ready, metadata callbacks immediately see the full voice list and never trigger init again.
        val recovered = gate.readCachedVoicesOrTriggerInit(runInit)
        assertEquals(listOf(voxDefault, customZh), recovered)
        assertEquals(2, launches.get())
    }

    @Test
    fun engineInitGate_directEnsureInitializedFailureAppliesCooldownToFollowupMetadataReads() {
        val fakeClockMs = AtomicLong(1_000L)
        val modelAvailable = AtomicBoolean(false)
        val launches = AtomicInteger(0)
        val recoveryDone = CountDownLatch(1)

        val catalog = VoiceCatalog {
            if (modelAvailable.get()) listOf(voxDefault) else emptyList()
        }
        val gate = EngineInitGate(
            voices = catalog,
            retryCooldownMs = 2_000L,
            clockMs = { fakeClockMs.get() },
            launchAsync = { task ->
                launches.incrementAndGet()
                Thread({
                    task.run()
                    recoveryDone.countDown()
                }, "TestDirectFailureRecovery").start()
            },
        )

        // Direct synchronous ensureInitialized() failure (e.g. from MainActivity or onSynthesizeText)
        // must record the failure timestamp so immediate metadata callbacks respect the cooldown.
        assertFalse(gate.ensureInitialized { modelAvailable.get() })
        assertFalse(gate.initialized)

        val runInit = { gate.ensureInitialized { modelAvailable.get() } }
        assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        fakeClockMs.set(2_999L)
        assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        assertEquals(0, launches.get())

        // Once cooldown elapses and the model is installed, the next metadata read recovers automatically.
        modelAvailable.set(true)
        fakeClockMs.set(3_000L)
        assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        assertTrue("recovery async init should complete", recoveryDone.await(2, TimeUnit.SECONDS))
        assertEquals(1, launches.get())
        assertTrue(gate.initialized)
        assertEquals(listOf(voxDefault), gate.listCachedVoices())
    }
}
