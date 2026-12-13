package io.bellbird.detect

internal data class StagePayload(
    val first: String,
    val second: String,
)

internal object NativeProbe {
    const val STAGE_BENCH = 1
    const val STAGE_FASTRPC_DLOPEN = 2
    const val STAGE_NNAPI = 3
    const val STAGE_VULKAN = 4

    init {
        System.loadLibrary("bellbird_detect")
    }

    @JvmStatic
    external fun probeKleidiBench(budgetMs: Int): String?

    @JvmStatic
    external fun probeFastRpcDlopen(): String?

    @JvmStatic
    external fun probeNnapi(sdkInt: Int): String?

    @JvmStatic
    external fun probeVulkan(): String?

    @JvmStatic
    external fun fallbackStage(stageId: Int, status: String): String?

    @JvmStatic
    external fun assembleReport(
        appVersion: String,
        benchJson: String,
        benchMd: String,
        dlopenStatus: String,
        dlopenErr: String,
        nnapiJson: String,
        nnapiMd: String,
        vulkanJson: String,
        vulkanMd: String,
        audioSampleRateHz: Int,
        audioFramesPerBuffer: Int,
    ): String?

    fun unpackStage(raw: String?): StagePayload {
        if (raw == null) return StagePayload("{\"status\": \"jni_error\"}", "jni_error")
        val idx = raw.indexOf('\u001f')
        return if (idx >= 0) {
            StagePayload(raw.substring(0, idx), raw.substring(idx + 1))
        } else {
            StagePayload(raw, raw)
        }
    }

    fun unpackReport(raw: String?): Pair<String, String> {
        if (raw == null) return "{\"error\": \"jni_error\"}" to "Report assembly failed (jni_error)"
        val idx = raw.indexOf('\u001f')
        return if (idx >= 0) {
            raw.substring(0, idx) to raw.substring(idx + 1)
        } else {
            raw to raw
        }
    }
}
