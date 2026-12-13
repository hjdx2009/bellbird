package io.bellbird.tts.api;

/** Handle to an active Bellbird batch PCM synthesis stream. */
interface IBellbirdSession {
    /** Atomically cancels native synthesis (<20ms) and closes the PCM write pipe. */
    void cancel();

    /**
     * Reports the client's current audio playback head and playback rate so Bellbird can
     * compute real buffered playback runway:
     *   `bufferedSeconds = (producedSamples - consumedSamples) / (sampleRate * playbackRate)`
     * and dynamically gate Batch=4 burst-and-sleep waves vs low-latency Batch=1 replenishment.
     *
     * Pass `playbackRate <= 0` when playback is paused.
     */
    oneway void reportPlaybackProgress(long consumedSamples, float playbackRate);
}
