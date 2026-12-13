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

private const val HTP_MANIFEST_NAME = ".htp_staged_manifest"
private const val HTP_STAGE_TMP_SUFFIX = ".htp_stage.tmp"
private const val HTP_INCOMPLETE_STAMP = "INCOMPLETE"
private const val CPU_FALLBACK_CACHE_DIR = "cpu_fallback"

/**
 * Known Bellbird HTP graph filenames that earlier manifestless releases (e.g. `f2941be`) may have
 * staged directly into `cacheDir`. Used solely for safe legacy migration without claiming
 * ownership of unrelated `.onnx` files in `cacheDir`.
 */
private val LEGACY_MANAGED_HTP_GRAPHS: Set<String> = setOf(
    "voxcpm2.locdit.b1.onnx",
    "voxcpm2.locdit.b1.ctx.onnx",
    "voxcpm2.locdit.b4.onnx",
    "voxcpm2.locdit.b4.ctx.onnx",
    "voxcpm2.locenc.b1.onnx",
    "voxcpm2.locenc.b1.ctx.onnx",
    "voxcpm2.locenc.b4.onnx",
    "voxcpm2.locenc.b4.ctx.onnx",
    "voxcpm2.base_lm.p0.onnx",
    "voxcpm2.base_lm.p0.ctx.onnx",
    "voxcpm2.base_lm.p0.pf16.ctx.onnx",
    "voxcpm2.base_lm.p0.ctx_qnn.bin",
    "voxcpm2.base_lm.p1.onnx",
    "voxcpm2.base_lm.p1.ctx.onnx",
    "voxcpm2.base_lm.p1.pf16.ctx.onnx",
    "voxcpm2.base_lm.p1.ctx_qnn.bin",
    "voxcpm2.res_lm.onnx",
    "voxcpm2.res_lm.ctx.onnx",
    "voxcpm2.res_lm.pf16.ctx.onnx",
    "voxcpm2.res_lm.ctx_qnn.bin",
    "voxcpm15.locdit.b1.onnx",
    "voxcpm15.locdit.b1.ctx.onnx",
    "voxcpm15.locdit.b4.onnx",
    "voxcpm15.locdit.b4.ctx.onnx",
    "voxcpm15.locenc.b1.onnx",
    "voxcpm15.locenc.b1.ctx.onnx",
    "voxcpm15.locenc.b4.onnx",
    "voxcpm15.locenc.b4.ctx.onnx",
)

private fun isSafeManagedGraphName(name: String): Boolean {
    if (name.isBlank() || name.contains('/') || name.contains('\\') || name.contains("..")) {
        return false
    }
    return (name.endsWith(".onnx", ignoreCase = true) || name.endsWith(".bin", ignoreCase = true)) &&
        !name.startsWith('.')
}

private fun deleteIfExists(file: File): Boolean = !file.exists() || file.delete()

private fun writeManifestAtomic(
    cacheDir: File,
    manifestFile: File,
    stamp: String,
    managed: Collection<String>,
): Boolean {
    val tmpManifest = File(cacheDir, "$HTP_MANIFEST_NAME.tmp")
    return try {
        val lines = listOf(stamp) + managed.filter(::isSafeManagedGraphName).distinct().sorted()
        tmpManifest.writeText(lines.joinToString("\n"))
        if (manifestFile.exists() && !manifestFile.delete()) {
            tmpManifest.delete()
            return false
        }
        if (!tmpManifest.renameTo(manifestFile)) {
            tmpManifest.delete()
            return false
        }
        true
    } catch (_: IOException) {
        tmpManifest.delete()
        false
    }
}

/**
 * Pure fail-closed HTP asset synchronization operating ONLY on validated Bellbird-managed graph
 * basenames (`.htp_staged_manifest` entries, known legacy Bellbird graphs, and current `assets/htp/`).
 *
 * Guarantees:
 * 1. Unrelated `.onnx`, `.qnnctx`, `.repack`, and `.c2wi8` files in `cacheDir` are never deleted.
 * 2. Legacy manifestless installations (`f2941be`) cleanly prune obsolete Bellbird graphs on upgrade.
 * 3. Ownership inventory is persisted with an `INCOMPLETE` stamp before modifying active files so
 *    a process crash mid-publish recovers deterministically on next launch.
 * 4. On ANY enumeration, copy, rename, obsolete-deletion, or manifest failure, attempts fail-closed
 *    cleanup and returns `false`, instructing the caller to initialize native code in an isolated
 *    `cpu_fallback` directory with zero discoverable `.onnx` graphs.
 */
internal fun syncHtpAssets(
    cacheDir: File,
    currentStamp: String,
    htpAssets: List<String>?,
    expectedLength: (String) -> Long,
    copyAsset: (String, File) -> Unit,
    logInfo: (String) -> Unit = {},
    logWarn: (String) -> Unit = {},
): Boolean {
    val manifestFile = File(cacheDir, HTP_MANIFEST_NAME)
    val manifestLines = try {
        if (manifestFile.isFile) manifestFile.readLines() else emptyList()
    } catch (_: IOException) {
        emptyList()
    }
    val previousStamp = manifestLines.firstOrNull().orEmpty()
    val previousManaged = manifestLines
        .drop(1)
        .map { it.trim() }
        .filter(::isSafeManagedGraphName)
        .toSet()
    val knownManaged = previousManaged + LEGACY_MANAGED_HTP_GRAPHS

    fun failClosed(reason: String, touched: Set<String>): Boolean {
        logWarn(reason)
        val targets = (knownManaged + touched).filter(::isSafeManagedGraphName)
        val undeleted = mutableListOf<String>()
        for (name in targets) {
            File(cacheDir, "$name$HTP_STAGE_TMP_SUFFIX").delete()
            val f = File(cacheDir, name)
            if (!deleteIfExists(f)) {
                undeleted.add(name)
            }
        }
        File(cacheDir, "$HTP_MANIFEST_NAME.tmp").delete()
        if (undeleted.isEmpty()) {
            manifestFile.delete()
        } else {
            // Preserve ownership inventory for any graph that could not be unlinked.
            writeManifestAtomic(cacheDir, manifestFile, HTP_INCOMPLETE_STAMP, undeleted)
        }
        return false
    }

    // Distinguish asset enumeration failure (`null`) from a legitimate empty list (CPU build).
    if (htpAssets == null) {
        return failClosed(
            "HTP asset enumeration failed; failing closed to CPU",
            emptySet(),
        )
    }

    val sortedAssets = htpAssets.filter(::isSafeManagedGraphName).distinct().sorted()
    val activeSet = sortedAssets.toSet()

    if (sortedAssets.isEmpty()) {
        var allRemoved = true
        for (stale in knownManaged) {
            File(cacheDir, "$stale$HTP_STAGE_TMP_SUFFIX").delete()
            val f = File(cacheDir, stale)
            if (f.exists()) {
                if (f.delete()) {
                    logInfo("Pruned obsolete managed HTP graph: $stale")
                } else {
                    allRemoved = false
                }
            }
        }
        if (!allRemoved) {
            return failClosed("Failed to prune obsolete managed HTP graph(s); failing closed to CPU", emptySet())
        }
        manifestFile.delete()
        return true
    }

    val stampMatches = currentStamp.isNotEmpty() &&
        currentStamp != HTP_INCOMPLETE_STAMP &&
        currentStamp == previousStamp
    val obsoleteKnown = (knownManaged - activeSet).filter { File(cacheDir, it).exists() }
    if (stampMatches && previousManaged == activeSet && obsoleteKnown.isEmpty()) {
        val allIntact = sortedAssets.all { name ->
            val dst = File(cacheDir, name)
            val expectedLen = expectedLength(name)
            dst.isFile && expectedLen > 0L && dst.length() == expectedLen
        }
        if (allIntact) {
            return true
        }
    }

    // Record full ownership inventory with INCOMPLETE stamp before touching any destination so a
    // crash mid-publish can never leave untracked mixed-generation graphs behind.
    if (!writeManifestAtomic(cacheDir, manifestFile, HTP_INCOMPLETE_STAMP, previousManaged + activeSet)) {
        return failClosed("Failed to write INCOMPLETE HTP manifest; failing closed to CPU", activeSet)
    }

    // Phase 1: Stage every graph into a temporary file without modifying active destinations.
    val stagedTemps = mutableListOf<Pair<String, File>>()
    for (name in sortedAssets) {
        val tmp = File(cacheDir, "$name$HTP_STAGE_TMP_SUFFIX")
        try {
            if (!deleteIfExists(tmp)) {
                throw IOException("cannot remove stale temp file ${tmp.name}")
            }
            copyAsset(name, tmp)
            if (!tmp.isFile || tmp.length() <= 0L) {
                throw IOException("staged graph $name is empty")
            }
            stagedTemps.add(name to tmp)
        } catch (e: Exception) {
            return failClosed(
                "Failed to stage HTP graph $name (${e.message}); failing closed to CPU",
                activeSet,
            )
        }
    }

    // Phase 2: All copies succeeded; swap temporary files into final destinations.
    for ((name, tmp) in stagedTemps) {
        val dst = File(cacheDir, name)
        if (!deleteIfExists(dst)) {
            return failClosed(
                "Failed to replace old HTP graph $name; failing closed to CPU",
                activeSet,
            )
        }
        if (!tmp.renameTo(dst)) {
            return failClosed(
                "Failed to publish staged HTP graph $name; failing closed to CPU",
                activeSet,
            )
        }
        logInfo("Staged HTP graph asset: ${dst.absolutePath} (${dst.length()} bytes)")
    }

    // Phase 3: Prune any obsolete managed or legacy Bellbird graphs not in this APK.
    for (stale in knownManaged - activeSet) {
        File(cacheDir, "$stale$HTP_STAGE_TMP_SUFFIX").delete()
        val f = File(cacheDir, stale)
        if (f.exists()) {
            if (f.delete()) {
                logInfo("Pruned obsolete managed HTP graph: $stale")
            } else {
                return failClosed(
                    "Failed to remove obsolete HTP graph $stale; failing closed to CPU",
                    activeSet,
                )
            }
        }
    }

    // Phase 4: Commit final verified manifest; fail closed if inventory cannot be persisted.
    if (currentStamp.isEmpty() ||
        currentStamp == HTP_INCOMPLETE_STAMP ||
        !writeManifestAtomic(cacheDir, manifestFile, currentStamp, sortedAssets)
    ) {
        return failClosed("Failed to commit verified HTP manifest; failing closed to CPU", activeSet)
    }
    return true
}

/**
 * Resolve the cache directory to hand to native initialization after running fail-closed HTP sync.
 * When HTP staging or cleanup fails, returns a clean `cpu_fallback` subdirectory with zero `.onnx`
 * files so native init cannot discover stale or mixed-release graphs even if unlinking failed.
 */
internal fun resolveEffectiveCacheDir(baseCacheDir: File, htpSyncOk: Boolean): File {
    if (htpSyncOk) return baseCacheDir
    val fallback = File(baseCacheDir, CPU_FALLBACK_CACHE_DIR)
    fallback.mkdirs()
    return fallback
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
     * Returns the effective cache directory to pass to native init (`cacheDir` on success, or an
     * isolated empty `cpu_fallback` directory on failure so stale graphs can never be discovered).
     */
    private fun configureOptionalHtpPlugin(appCtx: Context): File {
        val nativeDir = appCtx.applicationInfo.nativeLibraryDir
        val hasPlugin = nativeDir != null && File(nativeDir, "libvoice_plugin_qnn.so").isFile

        val htpAssets: List<String>? = if (hasPlugin) {
            try {
                appCtx.assets.list("htp")
                    ?.filter {
                        it.endsWith(".onnx", ignoreCase = true) ||
                            it.endsWith(".bin", ignoreCase = true)
                    }
                    ?.sorted()
                    .orEmpty()
            } catch (e: IOException) {
                Log.w(TAG, "Failed to list assets/htp: ${e.message}")
                null
            }
        } else {
            emptyList()
        }

        val ok = syncHtpAssets(
            cacheDir = appCtx.cacheDir,
            currentStamp = appInstallStamp(appCtx),
            htpAssets = htpAssets,
            expectedLength = { name ->
                try {
                    appCtx.assets.openFd("htp/$name").use { it.length }
                } catch (_: IOException) {
                    -1L
                }
            },
            copyAsset = { name, tmp ->
                appCtx.assets.open("htp/$name").use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output, 1024 * 1024) }
                }
            },
            logInfo = { Log.i(TAG, it) },
            logWarn = { Log.w(TAG, it) },
        )
        return resolveEffectiveCacheDir(appCtx.cacheDir, ok)
    }

    fun ensureInitialized(context: Context): Boolean {
        if (initialized) return true
        synchronized(initLock) {
            if (initialized) return true
            val appCtx = context.applicationContext
            val cacheDir = configureOptionalHtpPlugin(appCtx).absolutePath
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
