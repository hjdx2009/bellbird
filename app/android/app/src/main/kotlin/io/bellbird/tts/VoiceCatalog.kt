package io.bellbird.tts

/** Serialize native reads through publication so an older list cannot overwrite a
 * newer mutation. Binder only reads the last complete snapshot, without waiting. */
internal class VoiceCatalog(private val load: () -> List<VoiceEntry>?) {
    @Volatile
    var snapshot: List<VoiceEntry> = emptyList()
        private set

    @Synchronized
    fun refresh(): List<VoiceEntry> {
        load()?.let { snapshot = it.toList() }
        return snapshot
    }

    fun afterMutation(status: Int) {
        if (status == EngineBridge.STATUS_OK) refresh()
    }
}

/**
 * Thread-safe engine initialization gate and lock-free voice snapshot coordinator used by
 * [EngineBridge] and directly exercisable on the JVM without loading native libraries.
 *
 * Invariants:
 * - [listCachedVoices] is a single `@Volatile` snapshot read (`O(1)`, zero locks, zero JNI).
 * - [ensureInitialized] serializes initialization under [initLock] and publishes [voices] BEFORE
 *   setting `@Volatile initialized = true`.
 * - [triggerAsyncInit] coalesces concurrent callers, never blocks the caller, and auto-recovers
 *   after a failed cold start (e.g. model pack installed later) once [retryCooldownMs] elapses.
 */
internal class EngineInitGate(
    val voices: VoiceCatalog,
    private val retryCooldownMs: Long = DEFAULT_ASYNC_RETRY_COOLDOWN_MS,
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val launchAsync: (Runnable) -> Unit = { task ->
        Thread(task, "BellbirdAsyncInit").start()
    },
) {
    companion object {
        const val DEFAULT_ASYNC_RETRY_COOLDOWN_MS = 2_000L
    }

    private val initLock = Any()
    private val stateLock = Any()

    @Volatile
    var initialized: Boolean = false
        private set

    private var initInProgress: Boolean = false
    private var asyncInFlight: Boolean = false
    private var lastFailureAtMs: Long? = null

    fun listCachedVoices(): List<VoiceEntry> = voices.snapshot

    /**
     * Non-blocking snapshot read for Binder metadata callbacks: returns the last published
     * immutable voice list without acquiring [initLock] or calling [VoiceCatalog.refresh].
     * When uninitialized, triggers background init once (subject to [retryCooldownMs] after
     * a failed attempt) so a later model-pack install self-recovers.
     */
    fun readCachedVoicesOrTriggerInit(runInit: () -> Boolean): List<VoiceEntry> {
        if (!initialized) {
            triggerAsyncInit(runInit)
        }
        return voices.snapshot
    }

    fun ensureInitialized(initializeLocked: () -> Boolean): Boolean {
        if (initialized) return true
        synchronized(initLock) {
            if (initialized) return true
            synchronized(stateLock) {
                initInProgress = true
            }
            var ok = false
            try {
                ok = initializeLocked()
                if (ok) {
                    // Publish the voice snapshot BEFORE releasing `@Volatile initialized = true`
                    // so any thread observing `initialized == true` sees the complete catalog.
                    voices.refresh()
                    synchronized(stateLock) {
                        lastFailureAtMs = null
                    }
                    initialized = true
                }
                return ok
            } finally {
                synchronized(stateLock) {
                    if (!ok && !initialized) {
                        lastFailureAtMs = clockMs()
                    }
                    initInProgress = false
                }
            }
        }
    }

    fun triggerAsyncInit(runInit: () -> Boolean): Boolean {
        if (initialized) return false
        val shouldLaunch = synchronized(stateLock) {
            if (initialized || initInProgress || asyncInFlight) return@synchronized false
            val prevFailure = lastFailureAtMs
            if (prevFailure != null && clockMs() - prevFailure in 0 until retryCooldownMs) {
                return@synchronized false
            }
            asyncInFlight = true
            true
        }
        if (!shouldLaunch) return false
        var launched = false
        try {
            launchAsync(Runnable {
                var ok = false
                try {
                    ok = runInit()
                } finally {
                    synchronized(stateLock) {
                        if (!ok && !initialized) {
                            lastFailureAtMs = clockMs()
                        }
                        asyncInFlight = false
                    }
                }
            })
            launched = true
            return true
        } finally {
            if (!launched) {
                synchronized(stateLock) {
                    asyncInFlight = false
                }
            }
        }
    }
}

// Resolve the default against exactly the list published in engine info.
internal fun List<VoiceEntry>.resolveVoiceId(preferred: String, requested: String? = null): String {
    if (isEmpty()) return requested?.ifBlank { null } ?: VoicePreferences.DEFAULT_VOICE_ID
    if (!requested.isNullOrBlank() && any { it.voiceId == requested }) return requested
    return firstOrNull { it.voiceId == preferred }?.voiceId ?: first().voiceId
}
