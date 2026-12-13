package io.bellbird.detect

internal data class StagePayload(
    val json: String,
    val mdPrimary: String,
    val mdSecondary: String,
)

internal object NativeProbe {
    const val STAGE_BENCH = 1
    const val STAGE_FASTRPC = 2
    const val STAGE_NNAPI = 3
    const val STAGE_VULKAN = 4

    init {
        System.loadLibrary("bellbird_detect")
    }

    @JvmStatic
    external fun probeKleidiBench(budgetMs: Int): String

    @JvmStatic
    external fun probeFastRpc(): String

    @JvmStatic
    external fun probeNnapi(sdkInt: Int): String

    @JvmStatic
    external fun probeVulkan(): String

    @JvmStatic
    external fun fallbackStage(stageId: Int, status: String): String

    @JvmStatic
    external fun assembleReport(
        appVersion: String,
        benchJson: String,
        benchMd: String,
        fastrpcJson: String,
        fastrpcMd: String,
        libsMd: String,
        nnapiJson: String,
        nnapiMd: String,
        vulkanJson: String,
        vulkanMd: String,
    ): String

    fun unpackStage(raw: String): StagePayload {
        val parts = raw.split('\u001f')
        return StagePayload(
            json = parts.getOrElse(0) { "{\"status\": \"other\"}" },
            mdPrimary = parts.getOrElse(1) { "other" },
            mdSecondary = parts.getOrElse(2) { "" },
        )
    }

    fun unpackReport(raw: String): Pair<String, String> {
        val idx = raw.indexOf('\u001f')
        return if (idx >= 0) {
            raw.substring(0, idx) to raw.substring(idx + 1)
        } else {
            raw to raw
        }
    }
}
