package io.bellbird.tts

import android.content.Context
import android.os.Build
import android.os.PowerManager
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

    private const val HTP_MANIFEST_NAME = ".htp_staged_manifest"

    @Suppress("DEPRECATION")
    private fun appInstallStamp(appCtx: Context): String {
        return try {
            val pkg = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                appCtx.packageManager.getPackageInfo(
                    appCtx.packageName,
                    android.content.pm.PackageManager.PackageInfoFlags.of(0L),
                )
            } else {
                appCtx.packageManager.getPackageInfo(appCtx.packageName, 0)
            }
            "${pkg.longVersionCode}:${pkg.lastUpdateTime}"
        } catch (e: Exception) {
            Log.w(TAG, "Failed to query PackageInfo for HTP stamp: ${e.message}")
            ""
        }
    }

    /**
     * Synchronize optional bundled HTP `.onnx` graphs under `assets/htp/` into `cacheDir`,
     * bound to the current APK `(longVersionCode, lastUpdateTime)` stamp.
     *
     * Always prunes orphaned `.onnx` / `.onnx.tmp` files left by previous APK versions (while
     * preserving `.repack`, `.c2wi8`, and content-addressed `.qnnctx` caches) so upgrades never
     * silently run stale precompiled HTP subgraphs.
     */
    private fun configureOptionalHtpPlugin(appCtx: Context) {
        val nativeDir = appCtx.applicationInfo.nativeLibraryDir
        val hasPlugin = nativeDir != null && File(nativeDir, "libvoice_plugin_qnn.so").isFile

        val htpAssets = if (hasPlugin) {
            try {
                appCtx.assets.list("htp")
                    ?.filter { it.endsWith(".onnx", ignoreCase = true) }
                    ?.sorted()
                    .orEmpty()
            } catch (e: IOException) {
                Log.w(TAG, "Failed to list assets/htp: ${e.message}")
                emptyList()
            }
        } else {
            emptyList()
        }
        val activeSet = htpAssets.toSet()

        // Remove stale/orphaned staged `.onnx` or temp files from earlier APK installs.
        appCtx.cacheDir.listFiles()?.forEach { file ->
            if (!file.isFile) return@forEach
            val n = file.name
            val isStagedGraph = n.endsWith(".onnx", ignoreCase = true) ||
                n.endsWith(".onnx.tmp", ignoreCase = true)
            if (isStagedGraph && n !in activeSet) {
                if (file.delete()) {
                    Log.i(TAG, "Pruned stale HTP graph asset: $n")
                }
            }
        }

        val manifestFile = File(appCtx.cacheDir, HTP_MANIFEST_NAME)
        if (htpAssets.isEmpty()) {
            if (manifestFile.exists()) manifestFile.delete()
            return
        }

        val currentStamp = appInstallStamp(appCtx)
        val previousStamp = try {
            if (manifestFile.isFile) manifestFile.readLines().firstOrNull().orEmpty() else ""
        } catch (_: IOException) {
            ""
        }
        val stampMatches = currentStamp.isNotEmpty() && currentStamp == previousStamp

        var allOk = true
        for (name in htpAssets) {
            val dst = File(appCtx.cacheDir, name)
            val expectedLen = try {
                appCtx.assets.openFd("htp/$name").use { it.length }
            } catch (_: IOException) {
                -1L
            }
            if (stampMatches && dst.isFile && expectedLen > 0L && dst.length() == expectedLen) {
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
                    allOk = false
                    Log.w(TAG, "Failed to rename staged HTP graph $name")
                } else {
                    Log.i(TAG, "Staged HTP graph asset: ${dst.absolutePath} (${dst.length()} bytes)")
                }
            } catch (e: IOException) {
                tmp.delete()
                allOk = false
                Log.w(TAG, "Failed to stage HTP graph $name: ${e.message}")
            }
        }

        if (allOk && currentStamp.isNotEmpty()) {
            val tmpManifest = File(appCtx.cacheDir, "$HTP_MANIFEST_NAME.tmp")
            try {
                tmpManifest.writeText((listOf(currentStamp) + htpAssets).joinToString("\n"))
                if (manifestFile.exists()) manifestFile.delete()
                if (!tmpManifest.renameTo(manifestFile)) {
                    tmpManifest.delete()
                }
            } catch (e: IOException) {
                tmpManifest.delete()
                Log.w(TAG, "Failed to write HTP manifest stamp: ${e.message}")
            }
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
