package io.bellbird.tts

import android.content.Context
import android.os.Build
import android.os.PowerManager
import android.system.Os
import android.util.Log
import org.json.JSONArray
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer

data class VoiceEntry(
    val voiceId: String,
    val displayName: String,
    val languageTag: String,
    val previewText: String,
)

/**
 * Singleton JNI bridge to the frozen 6-API Rust C-ABI (`libvoice_engine.so` via `libvoice_jni.so`).
 * Shared by both pure-native `BellbirdTtsService` (background, zero Flutter Engine) and foreground UI preview.
 */
object EngineBridge {
    private const val TAG = "BellbirdEngineBridge"

    private val PREFERRED_MODEL_NAMES = listOf(
        "model.qtts",
        "voxcpm2.qtts",
        "qwen3_1.7b_customvoice.qtts",
        "voxcpm_1.5.qtts",
    )

    const val SAMPLE_RATE = 24_000
    const val CHANNELS = 1
    const val CHUNK_BYTES = 9_600 // 200ms @ 24kHz PCM16 Mono

    const val STATUS_OK = 0
    const val STATUS_ERR_CANCELLED = 5

    @Volatile
    private var initialized = false

    @Volatile
    private var thermalRegistered = false

    @Volatile
    private var activeModelName: String = ""

    @Volatile
    private var lastInitError: String? = null

    private val initLock = Any()

    init {
        System.loadLibrary("voice_engine")
        System.loadLibrary("voice_jni")
    }

    @JvmStatic
    external fun nativeInitFromPath(modelPath: String, cacheDir: String): Int

    @JvmStatic
    external fun nativeInitFromFd(fd: Int, offset: Long, len: Long, cacheDir: String): Int

    @JvmStatic
    external fun nativeListVoicesJson(): String

    @JvmStatic
    external fun nativeCancelTokenNew(): Long

    @JvmStatic
    external fun nativeCancel(tokenPtr: Long)

    @JvmStatic
    external fun nativeCancelTokenFree(tokenPtr: Long)

    @JvmStatic
    external fun nativeSynthesizeStream(
        text: String,
        voiceId: String,
        speechRate: Float,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    /** Opt in on a newly opened preview handle only, before the first pull. */
    @JvmStatic
    external fun nativeEnableAudiobookBuffer(streamPtr: Long): Int

    @JvmStatic
    external fun nativeReadPcmInto(
        streamPtr: Long,
        directBuffer: ByteBuffer,
        outMeta: IntArray,
    ): Int

    @JvmStatic
    external fun nativeStreamFree(streamPtr: Long)

    @JvmStatic
    external fun nativeNotifyThermalStatus(level: Int)

    private fun sortModelCandidates(names: List<String>): List<String> {
        val sorted = names.sorted()
        val preferred = PREFERRED_MODEL_NAMES.filter { candidate ->
            sorted.any { it.equals(candidate, ignoreCase = true) }
        }.mapNotNull { candidate ->
            sorted.firstOrNull { it.equals(candidate, ignoreCase = true) }
        }
        val remaining = sorted.filter { name ->
            preferred.none { it.equals(name, ignoreCase = true) }
        }
        return preferred + remaining
    }

    /**
     * If the optional QNN HTP accelerator plugin is packaged in this APK's `nativeLibraryDir`,
     * stage any bundled `.onnx` subgraphs under `assets/htp/` into `cacheDir` and opt in via
     * `VOICE_ACCEL_PLUGIN_DIR`. Standard CPU builds without the plugin do nothing.
     */
    private fun configureOptionalHtpPlugin(appCtx: Context) {
        val nativeDir = appCtx.applicationInfo.nativeLibraryDir ?: return
        val pluginSo = File(nativeDir, "libvoice_plugin_qnn.so")
        if (!pluginSo.isFile) return

        val htpAssets = try {
            appCtx.assets.list("htp")
                ?.filter { it.endsWith(".onnx", ignoreCase = true) }
                .orEmpty()
        } catch (e: IOException) {
            Log.w(TAG, "Failed to list assets/htp: ${e.message}")
            emptyList()
        }
        for (name in htpAssets) {
            val dst = File(appCtx.cacheDir, name)
            val expectedLen = try {
                appCtx.assets.openFd("htp/$name").use { it.length }
            } catch (_: IOException) {
                -1L
            }
            if (dst.isFile && dst.length() > 0L && (expectedLen < 0L || dst.length() == expectedLen)) {
                continue
            }
            val tmp = File(appCtx.cacheDir, "$name.tmp")
            try {
                appCtx.assets.open("htp/$name").use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output, 1024 * 1024) }
                }
                if (dst.exists()) dst.delete()
                if (!tmp.renameTo(dst)) {
                    tmp.delete()
                    Log.w(TAG, "Failed to rename staged HTP graph $name")
                } else {
                    Log.i(TAG, "Staged HTP graph asset: ${dst.absolutePath} (${dst.length()} bytes)")
                }
            } catch (e: IOException) {
                tmp.delete()
                Log.w(TAG, "Failed to stage HTP graph $name: ${e.message}")
            }
        }
        try {
            Os.setenv("VOICE_ACCEL_PLUGIN_DIR", nativeDir, true)
            Log.i(TAG, "Opted in to optional QNN HTP plugin dir: $nativeDir")
        } catch (e: Exception) {
            Log.w(TAG, "Failed to set VOICE_ACCEL_PLUGIN_DIR: ${e.message}")
        }
    }

    fun ensureInitialized(context: Context): Boolean {
        if (initialized) return true
        synchronized(initLock) {
            if (initialized) return true
            val appCtx = context.applicationContext
            configureOptionalHtpPlugin(appCtx)
            val cacheDir = appCtx.cacheDir.absolutePath
            var firstFailure: String? = null

            // (a) Prefer zero-copy APK uncompressed assets/*.qtts via AssetFileDescriptor mmap.
            val assetCandidates = try {
                appCtx.assets.list("")
                    ?.filter { it.endsWith(".qtts", ignoreCase = true) }
                    .orEmpty()
                    .let(::sortModelCandidates)
            } catch (e: IOException) {
                Log.w(TAG, "Failed to enumerate APK assets: ${e.message}")
                emptyList()
            }

            for (assetName in assetCandidates) {
                try {
                    val status = appCtx.assets.openFd(assetName).use { afd ->
                        nativeInitFromFd(
                            afd.parcelFileDescriptor.fd,
                            afd.startOffset,
                            afd.length,
                            cacheDir,
                        )
                    }
                    if (status == STATUS_OK) {
                        initialized = true
                        activeModelName = assetName
                        lastInitError = null
                        registerThermalObserver(appCtx)
                        Log.i(TAG, "Bellbird native engine initialized from APK asset: $assetName")
                        return true
                    }
                    val err = "内置模型加载失败（$assetName，错误码 $status）"
                    Log.e(TAG, err)
                    if (firstFailure == null) firstFailure = err
                } catch (e: IOException) {
                    val err = "内置模型无法零拷贝打开（$assetName）：${e.message}"
                    Log.e(TAG, err)
                    if (firstFailure == null) firstFailure = err
                }
            }

            // (b) Fallback to app-private external storage: getExternalFilesDir("models")/*.qtts
            val externalModelsDir = appCtx.getExternalFilesDir("models")
            val externalCandidates: List<File> = externalModelsDir
                ?.takeIf { it.exists() && it.isDirectory }
                ?.listFiles()
                ?.filter { it.isFile && it.name.endsWith(".qtts", ignoreCase = true) }
                .orEmpty()
                .let { files ->
                    val byName = files.associateBy { it.name }
                    sortModelCandidates(files.map { it.name }).mapNotNull { byName[it] }
                }

            for (modelFile in externalCandidates) {
                val status = nativeInitFromPath(modelFile.absolutePath, cacheDir)
                if (status == STATUS_OK) {
                    initialized = true
                    activeModelName = modelFile.name
                    lastInitError = null
                    registerThermalObserver(appCtx)
                    Log.i(TAG, "Bellbird native engine initialized from external storage: ${modelFile.absolutePath}")
                    return true
                }
                val err = "外部模型加载失败（${modelFile.name}，错误码 $status）"
                Log.e(TAG, err)
                if (firstFailure == null) firstFailure = err
            }

            // (c) Neither asset nor external model found / initialized.
            activeModelName = ""
            lastInitError = firstFailure ?: "未找到内置模型文件（.qtts）"
            Log.w(TAG, "Bellbird native engine unavailable: $lastInitError")
            return false
        }
    }

    fun getEngineStatus(context: Context): Map<String, Any?> {
        ensureInitialized(context)
        return hashMapOf(
            "ready" to initialized,
            "modelName" to activeModelName,
            "error" to lastInitError,
        )
    }

    fun listVoicesJson(context: Context): String {
        if (!ensureInitialized(context)) return "[]"
        return nativeListVoicesJson()
    }

    fun listVoices(context: Context): List<VoiceEntry> {
        val raw = listVoicesJson(context)
        val result = mutableListOf<VoiceEntry>()
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                result.add(
                    VoiceEntry(
                        voiceId = obj.optString("voice_id"),
                        displayName = obj.optString("display_name"),
                        languageTag = obj.optString("language_tag", "zh-CN"),
                        previewText = obj.optString("preview_text"),
                    )
                )
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse voices JSON: ${e.message}")
        }
        return result
    }

    private fun registerThermalObserver(context: Context) {
        if (thermalRegistered || Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        try {
            val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
            nativeNotifyThermalStatus(mapThermalLevel(pm.currentThermalStatus))
            pm.addThermalStatusListener { status ->
                nativeNotifyThermalStatus(mapThermalLevel(status))
            }
            thermalRegistered = true
        } catch (e: Exception) {
            Log.w(TAG, "Thermal listener registration skipped: ${e.message}")
        }
    }

    private fun mapThermalLevel(androidStatus: Int): Int = when {
        androidStatus <= PowerManager.THERMAL_STATUS_NONE -> 0
        androidStatus == PowerManager.THERMAL_STATUS_LIGHT -> 1
        androidStatus == PowerManager.THERMAL_STATUS_MODERATE -> 2
        androidStatus == PowerManager.THERMAL_STATUS_SEVERE -> 3
        else -> 4
    }
}
