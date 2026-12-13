package io.bellbird.tts

import java.io.File
import java.io.IOException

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

