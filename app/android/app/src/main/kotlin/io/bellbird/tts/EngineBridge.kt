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

data class StylePresetEntry(
    val id: String,
    val displayName: String,
    val controlPrompt: String,
    val description: String = "",
    val isCustom: Boolean = false,
) {
    fun toMap(): Map<String, Any> = mapOf(
        "id" to id,
        "displayName" to displayName,
        "controlPrompt" to controlPrompt,
        "description" to description,
        "isCustom" to isCustom,
    )
}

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

    @Volatile
    private var cachedBuiltinStylePresets: List<StylePresetEntry>? = null

    private val initLock = Any()
    private val presetCacheLock = Any()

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
    external fun nativeListStylePresetsJson(): String

    @JvmStatic
    external fun nativeSupportsStyleControl(): Boolean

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

    @JvmStatic
    external fun nativeSynthesizeStreamWithControl(
        text: String,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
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
     * Synchronize optional bundled accelerator assets under `assets/accel/<backend>/` (with 100%
     * backward compatibility for legacy `assets/htp/` mapped to `qnn`) into `cacheDir/accel/<backend>/`,
     * bound to the current APK `(longVersionCode, lastUpdateTime)` stamp.
     *
     * Returns the effective cache directory to pass to native init (`cacheDir` on success, or an
     * isolated empty `cpu_fallback` directory with no `.accel_staged_manifest` on failure so
     * native init executes zero `dlopen`/`probe`).
     */
    private fun configureOptionalAccelPlugins(appCtx: Context): File? {
        val variantDeclaredBackends = BuildConfig.PACKAGED_ACCEL_BACKENDS
            .split(',')
            .map { it.trim() }
            .filter(::isValidBackendId)
            .toSet()
        val nativeDir = appCtx.applicationInfo.nativeLibraryDir
        val diskBackends: List<String> = if (nativeDir != null) {
            File(nativeDir)
                .listFiles()
                ?.mapNotNull { file ->
                    if (!file.isFile) return@mapNotNull null
                    val name = file.name
                    if (!name.startsWith("libvoice_plugin_") || !name.endsWith(".so")) {
                        return@mapNotNull null
                    }
                    val backendId = name.removePrefix("libvoice_plugin_").removeSuffix(".so")
                    if (isValidBackendId(backendId)) backendId else null
                }
                ?.distinct()
                ?.sorted()
                .orEmpty()
        } else {
            emptyList()
        }
        // Union variant-declared backends with actual APK-extracted `nativeLibraryDir` plugins so
        // AAR-contributed or generated JNI plugin libraries are never silently dropped.
        val bundledBackends: List<String> = (diskBackends + variantDeclaredBackends).distinct().sorted()

        val assetPrefixByBackend = mutableMapOf<String, String>()
        val backendAssets: Map<String, List<String>>? = if (bundledBackends.isEmpty()) {
            emptyMap()
        } else {
            try {
                val map = linkedMapOf<String, List<String>>()
                for (backend in bundledBackends) {
                    val accelPrefix = "accel/$backend"
                    val accelList = appCtx.assets.list(accelPrefix)
                        ?.filter(::isSafeManagedAssetName)
                        ?.sorted()
                        .orEmpty()
                    if (accelList.isNotEmpty()) {
                        assetPrefixByBackend[backend] = accelPrefix
                        map[backend] = accelList
                    } else if (backend == "qnn") {
                        // 100% backward compatibility with legacy `assets/htp/` layout.
                        val legacyList = appCtx.assets.list("htp")
                            ?.filter(::isSafeManagedAssetName)
                            ?.sorted()
                            .orEmpty()
                        if (legacyList.isNotEmpty()) {
                            assetPrefixByBackend[backend] = "htp"
                            map[backend] = legacyList
                        }
                    }
                }
                map
            } catch (e: IOException) {
                Log.w(TAG, "Failed to enumerate bundled accelerator assets: ${e.message}")
                null
            }
        }

        val ok = syncAccelAssets(
            cacheDir = appCtx.cacheDir,
            currentStamp = appInstallStamp(appCtx),
            backendAssets = backendAssets,
            expectedLength = { backend, name ->
                val prefix = assetPrefixByBackend[backend] ?: return@syncAccelAssets -1L
                try {
                    appCtx.assets.openFd("$prefix/$name").use { it.length }
                } catch (_: IOException) {
                    -1L
                }
            },
            copyAsset = { backend, name, tmp ->
                val prefix = assetPrefixByBackend[backend]
                    ?: throw IOException("missing asset prefix for backend $backend")
                appCtx.assets.open("$prefix/$name").use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output, 1024 * 1024) }
                }
            },
            logInfo = { Log.i(TAG, it) },
            logWarn = { Log.w(TAG, it) },
        )
        return try {
            resolveEffectiveCacheDir(appCtx.cacheDir, ok)
        } catch (e: IOException) {
            Log.e(TAG, "Unsafe cache directory state (${e.message}); aborting native init fail-closed")
            null
        }
    }

    fun ensureInitialized(context: Context): Boolean {
        if (initialized) return true
        synchronized(initLock) {
            if (initialized) return true
            val appCtx = context.applicationContext
            val safeCacheDir = configureOptionalAccelPlugins(appCtx) ?: return false
            val cacheDir = safeCacheDir.absolutePath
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
            "supportsStyleControl" to (initialized && nativeSupportsStyleControl()),
        )
    }

    fun supportsStyleControl(context: Context): Boolean {
        if (!ensureInitialized(context)) return false
        return nativeSupportsStyleControl()
    }

    /** Non-blocking check for callers already on the UI thread (e.g. initial duration estimate). */
    fun isStyleControlActiveIfInitialized(): Boolean =
        initialized && nativeSupportsStyleControl()

    fun listBuiltinStylePresetsJson(): String = nativeListStylePresetsJson()

    /**
     * Return curated built-in style presets from Rust (cached once per process; reads a static
     * constant array in native code with zero disk I/O and no model initialization).
     */
    fun listBuiltinStylePresets(): List<StylePresetEntry> {
        cachedBuiltinStylePresets?.let { return it }
        synchronized(presetCacheLock) {
            cachedBuiltinStylePresets?.let { return it }
            val raw = listBuiltinStylePresetsJson()
            val result = mutableListOf<StylePresetEntry>()
            try {
                val arr = JSONArray(raw)
                for (i in 0 until arr.length()) {
                    val obj = arr.getJSONObject(i)
                    val id = obj.optString("id").trim()
                    if (id.isEmpty()) continue
                    result.add(
                        StylePresetEntry(
                            id = id,
                            displayName = obj.optString("display_name", id),
                            controlPrompt = obj.optString("control_prompt", ""),
                            description = obj.optString("description", ""),
                            isCustom = false,
                        )
                    )
                }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to parse style presets JSON: ${e.message}")
            }
            if (result.isNotEmpty()) {
                val immutable = result.toList()
                cachedBuiltinStylePresets = immutable
                return immutable
            }
            return emptyList()
        }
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
