package io.bellbird.tts

import java.io.File
import java.io.IOException
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

private const val LEGACY_HTP_MANIFEST_NAME = ".htp_staged_manifest"
private const val ACCEL_STAGED_MANIFEST_NAME = ".accel_staged_manifest"
private const val ACCEL_BACKEND_MANIFEST_NAME = ".accel_backend_manifest"
private const val ACCEL_SUBDIR_NAME = "accel"
private const val STAGE_TMP_SUFFIX = ".accel_stage.tmp"
private const val INCOMPLETE_STAMP = "INCOMPLETE"
private const val CPU_FALLBACK_CACHE_DIR = "cpu_fallback"

private val BACKEND_ID_REGEX = Regex("^[a-z0-9_]{1,23}$")
private val SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")
private val stagingLock = Any()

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

internal fun isValidBackendId(name: String): Boolean = BACKEND_ID_REGEX.matches(name)

internal fun isSafeManagedAssetName(name: String): Boolean {
    if (name.isBlank() ||
        name.length > 160 ||
        name.startsWith('.') ||
        name.contains('/') ||
        name.contains('\\') ||
        name.contains("..") ||
        name.contains('\n') ||
        name.contains('\r') ||
        name.contains('\t') ||
        name.contains('\u0000')
    ) {
        return false
    }
    return name.endsWith(".onnx", ignoreCase = true) ||
        name.endsWith(".bin", ignoreCase = true) ||
        name.endsWith(".json", ignoreCase = true)
}

private fun isSymlink(file: File): Boolean =
    try {
        Files.isSymbolicLink(file.toPath())
    } catch (_: Exception) {
        true
    }

private fun deleteIfExists(file: File): Boolean = !file.exists() || file.delete()

private fun atomicReplace(src: File, dst: File): Boolean {
    if (isSymlink(src) || isSymlink(dst)) {
        return false
    }
    return try {
        try {
            Files.move(
                src.toPath(),
                dst.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE,
            )
        } catch (_: AtomicMoveNotSupportedException) {
            Files.move(
                src.toPath(),
                dst.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
            )
        }
        true
    } catch (_: IOException) {
        false
    }
}

private fun sha256Hex(file: File): String? {
    if (!file.isFile || isSymlink(file)) return null
    return try {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(64 * 1024)
        file.inputStream().use { input ->
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        md.digest().joinToString("") { "%02x".format(it) }
    } catch (_: Exception) {
        null
    }
}

private data class StagedEntry(
    val name: String,
    val bytes: Long,
    val sha256: String,
)

private data class BackendManifest(
    val stamp: String,
    val entries: Map<String, StagedEntry>,
    val corrupted: Boolean,
)

private fun readBackendManifest(manifestFile: File): BackendManifest {
    if (!manifestFile.exists()) {
        return BackendManifest("", emptyMap(), corrupted = false)
    }
    if (!manifestFile.isFile || isSymlink(manifestFile)) {
        return BackendManifest("", emptyMap(), corrupted = true)
    }
    val lines = try {
        manifestFile.readLines()
    } catch (_: IOException) {
        return BackendManifest("", emptyMap(), corrupted = true)
    }
    if (lines.isEmpty()) {
        return BackendManifest("", emptyMap(), corrupted = true)
    }
    val stamp = lines.first().trim()
    val entries = linkedMapOf<String, StagedEntry>()
    var corrupted = stamp.isEmpty()
    for (raw in lines.drop(1)) {
        if (raw.isBlank()) continue
        val parts = raw.split('\t')
        if (parts.size != 3) {
            corrupted = true
            continue
        }
        val name = parts[0]
        val size = parts[1].toLongOrNull()
        val sha = parts[2]
        if (!isSafeManagedAssetName(name) || size == null || size <= 0L || !SHA256_HEX_REGEX.matches(sha)) {
            corrupted = true
            continue
        }
        entries[name] = StagedEntry(name, size, sha)
    }
    return BackendManifest(stamp, entries, corrupted)
}

private fun writeTextAtomic(dir: File, targetFile: File, tmpName: String, content: String): Boolean {
    if (!dir.isDirectory || isSymlink(dir)) return false
    val tmp = File(dir, tmpName)
    return try {
        if (isSymlink(tmp)) return false
        tmp.writeText(content)
        if (!atomicReplace(tmp, targetFile)) {
            tmp.delete()
            return false
        }
        true
    } catch (_: IOException) {
        tmp.delete()
        false
    }
}

private fun writeBackendManifestAtomic(
    backendDir: File,
    stamp: String,
    entries: Collection<StagedEntry>,
): Boolean {
    val lines = buildList {
        add(stamp)
        entries.sortedBy { it.name }.forEach { e ->
            add("${e.name}\t${e.bytes}\t${e.sha256}")
        }
    }
    return writeTextAtomic(
        backendDir,
        File(backendDir, ACCEL_BACKEND_MANIFEST_NAME),
        "$ACCEL_BACKEND_MANIFEST_NAME.tmp",
        lines.joinToString("\n") + "\n",
    )
}

private fun writeTopLevelManifestAtomic(
    cacheDir: File,
    stamp: String,
    activeBackends: List<String>,
): Boolean {
    val lines = listOf(stamp) + activeBackends.filter(::isValidBackendId).distinct().sorted()
    return writeTextAtomic(
        cacheDir,
        File(cacheDir, ACCEL_STAGED_MANIFEST_NAME),
        "$ACCEL_STAGED_MANIFEST_NAME.tmp",
        lines.joinToString("\n") + "\n",
    )
}

/**
 * Clean up legacy Bellbird-managed HTP graphs placed directly in `cacheDir` by pre-Stage-3 APKs
 * (`assets/htp/` or manifestless `f2941be`). Never deletes unrelated `.onnx`, `.repack`, `.c2wi8`,
 * or user files; if `.htp_staged_manifest` is corrupted, only prunes the explicit legacy whitelist.
 */
private fun pruneLegacyRootHtpFiles(
    cacheDir: File,
    logInfo: (String) -> Unit,
    logWarn: (String) -> Unit,
): Boolean {
    val legacyManifest = File(cacheDir, LEGACY_HTP_MANIFEST_NAME)
    val manifestEntries = mutableSetOf<String>()
    if (legacyManifest.exists()) {
        if (legacyManifest.isFile && !isSymlink(legacyManifest)) {
            val lines = try {
                legacyManifest.readLines()
            } catch (_: IOException) {
                null
            }
            if (lines != null && lines.isNotEmpty() && lines.first().trim().isNotEmpty()) {
                val parsed = lines.drop(1).map { it.trim() }.filter { it.isNotEmpty() }
                // Only trust entries if EVERY non-blank line in the legacy manifest is a valid managed name.
                if (parsed.all(::isSafeManagedAssetName)) {
                    manifestEntries.addAll(parsed)
                } else {
                    logWarn("Corrupted legacy .htp_staged_manifest; restricting root cleanup to explicit allowlist")
                }
            }
        }
    }

    val targets = (LEGACY_MANAGED_HTP_GRAPHS + manifestEntries).filter(::isSafeManagedAssetName)
    var allRemoved = true
    for (name in targets) {
        File(cacheDir, "$name.htp_stage.tmp").delete()
        val f = File(cacheDir, name)
        if (f.exists() && !isSymlink(f)) {
            if (f.delete()) {
                logInfo("Pruned legacy root HTP graph: $name")
            } else {
                allRemoved = false
            }
        }
    }
    File(cacheDir, "$LEGACY_HTP_MANIFEST_NAME.tmp").delete()
    if (allRemoved && legacyManifest.exists() && !isSymlink(legacyManifest)) {
        if (!legacyManifest.delete()) {
            allRemoved = false
        }
    }
    return allRemoved
}

private fun deleteBackendTreeManaged(backendDir: File): Boolean {
    if (!backendDir.exists()) return true
    if (isSymlink(backendDir) || !backendDir.isDirectory) return false
    var ok = true
    val manifestFile = File(backendDir, ACCEL_BACKEND_MANIFEST_NAME)
    val prev = readBackendManifest(manifestFile)
    val candidates = mutableSetOf<String>()
    candidates.addAll(LEGACY_MANAGED_HTP_GRAPHS)
    if (!prev.corrupted) {
        candidates.addAll(prev.entries.keys)
    }
    backendDir.listFiles()?.forEach { child ->
        if (child.name.endsWith(STAGE_TMP_SUFFIX) || child.name == "$ACCEL_BACKEND_MANIFEST_NAME.tmp") {
            if (!isSymlink(child)) child.delete()
        } else if (child.name in candidates && !isSymlink(child)) {
            if (!child.delete()) ok = false
        }
    }
    if (ok) {
        if (!deleteIfExists(manifestFile)) ok = false
        // Remove backend directory if now empty.
        if (backendDir.list()?.isEmpty() == true) {
            backendDir.delete()
        }
    }
    return ok
}

/**
 * Multi-backend fail-closed asset synchronization for `assets/accel/<backend>/` (and legacy
 * `assets/htp/` mapped to `"qnn"`).
 *
 * Guarantees:
 * 1. Serialized via `stagingLock`; rejects symlinks, path separators, newlines, and invalid names.
 * 2. Each backend is isolated under `cacheDir/accel/<backend>/` with its own atomic SHA-256
 *    manifest (`.accel_backend_manifest`), preventing cross-backend filename collisions.
 * 3. Top-level `cacheDir/.accel_staged_manifest` is committed atomically ONLY after every active
 *    backend succeeds; Rust auto-discovery requires this manifest and executes zero `dlopen`/`probe`
 *    without it.
 * 4. Atomic replacement (`Files.move` with `REPLACE_EXISTING`) never pre-deletes old manifests.
 * 5. Legacy `cacheDir` root HTP graphs are pruned safely without touching `.repack`, `.c2wi8`,
 *    or unrelated user `.onnx` files.
 * 6. On ANY failure, invalidates `.accel_staged_manifest` and returns `false` so the caller hands
 *    native init an isolated `cpu_fallback/` directory.
 */
internal fun syncAccelAssets(
    cacheDir: File,
    currentStamp: String,
    backendAssets: Map<String, List<String>>?,
    expectedLength: (backend: String, name: String) -> Long,
    copyAsset: (backend: String, name: String, tmpFile: File) -> Unit,
    logInfo: (String) -> Unit = {},
    logWarn: (String) -> Unit = {},
): Boolean = synchronized(stagingLock) {
    if (!cacheDir.isDirectory || isSymlink(cacheDir)) {
        logWarn("Invalid or symlink cacheDir; failing closed to CPU")
        return@synchronized false
    }

    val topManifest = File(cacheDir, ACCEL_STAGED_MANIFEST_NAME)
    val accelRoot = File(cacheDir, ACCEL_SUBDIR_NAME)

    fun failClosed(reason: String, touchedBackends: Set<String>): Boolean {
        logWarn(reason)
        if (!isSymlink(topManifest)) {
            topManifest.delete()
        }
        File(cacheDir, "$ACCEL_STAGED_MANIFEST_NAME.tmp").delete()
        for (b in touchedBackends) {
            if (isValidBackendId(b)) {
                val bDir = File(accelRoot, b)
                if (bDir.isDirectory && !isSymlink(bDir)) {
                    // Clean staged temp files and mark backend incomplete if files remain.
                    bDir.listFiles()?.forEach { child ->
                        if (child.name.endsWith(STAGE_TMP_SUFFIX) && !isSymlink(child)) {
                            child.delete()
                        }
                    }
                    val okClean = deleteBackendTreeManaged(bDir)
                    if (!okClean) {
                        val remaining = bDir.listFiles()
                            ?.filter { it.isFile && !isSymlink(it) && isSafeManagedAssetName(it.name) }
                            ?.mapNotNull { f ->
                                sha256Hex(f)?.let { sha -> StagedEntry(f.name, f.length().coerceAtLeast(1L), sha) }
                            }
                            .orEmpty()
                        writeBackendManifestAtomic(bDir, INCOMPLETE_STAMP, remaining)
                    }
                }
            }
        }
        return false
    }

    if (!pruneLegacyRootHtpFiles(cacheDir, logInfo, logWarn)) {
        return@synchronized failClosed(
            "Failed to prune legacy root HTP files; failing closed to CPU",
            emptySet(),
        )
    }

    // Distinguish enumeration failure (`null`) from legitimate empty map (CPU-only APK).
    if (backendAssets == null) {
        val existingBackends = if (accelRoot.isDirectory && !isSymlink(accelRoot)) {
            accelRoot.list()?.filter(::isValidBackendId)?.toSet().orEmpty()
        } else {
            emptySet()
        }
        return@synchronized failClosed(
            "Accelerator asset enumeration failed; failing closed to CPU",
            existingBackends,
        )
    }

    if (isSymlink(accelRoot)) {
        return@synchronized failClosed(
            "Refusing symlink accel cache directory; failing closed to CPU",
            emptySet(),
        )
    }

    // Validate all requested backend IDs and asset names upfront.
    val normalized = linkedMapOf<String, List<String>>()
    for ((backend, rawFiles) in backendAssets) {
        if (!isValidBackendId(backend)) {
            return@synchronized failClosed(
                "Invalid accelerator backend ID '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }
        val safeFiles = rawFiles.filter(::isSafeManagedAssetName).distinct().sorted()
        if (safeFiles.size != rawFiles.distinct().size) {
            return@synchronized failClosed(
                "Rejected unsafe asset filename(s) for backend '$backend'; failing closed to CPU",
                normalized.keys + backend,
            )
        }
        if (safeFiles.isNotEmpty()) {
            normalized[backend] = safeFiles
        }
    }

    // Prune any previously staged backend directories that are no longer bundled in this APK.
    val existingBackendDirs = if (accelRoot.isDirectory) {
        accelRoot.list()?.filter(::isValidBackendId)?.toSet().orEmpty()
    } else {
        emptySet()
    }
    for (staleBackend in existingBackendDirs - normalized.keys) {
        val staleDir = File(accelRoot, staleBackend)
        if (!deleteBackendTreeManaged(staleDir)) {
            return@synchronized failClosed(
                "Failed to prune obsolete backend directory '$staleBackend'; failing closed to CPU",
                existingBackendDirs,
            )
        }
        logInfo("Pruned obsolete accelerator backend dir: $staleBackend")
    }

    // Pure CPU APK (no active backend assets): remove top-level manifest and succeed cleanly.
    if (normalized.isEmpty()) {
        if (!isSymlink(topManifest)) {
            topManifest.delete()
        }
        if (accelRoot.isDirectory && accelRoot.list()?.isEmpty() == true) {
            accelRoot.delete()
        }
        return@synchronized true
    }

    if (currentStamp.isEmpty() || currentStamp == INCOMPLETE_STAMP) {
        return@synchronized failClosed(
            "Invalid APK install stamp '$currentStamp'; failing closed to CPU",
            normalized.keys,
        )
    }

    if (!accelRoot.exists() && !accelRoot.mkdirs()) {
        return@synchronized failClosed(
            "Failed to create accel cache root; failing closed to CPU",
            normalized.keys,
        )
    }

    val committedBackends = mutableListOf<String>()

    for ((backend, sortedAssets) in normalized) {
        val backendDir = File(accelRoot, backend)
        if (isSymlink(backendDir)) {
            return@synchronized failClosed(
                "Refusing symlink backend directory '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }
        if (!backendDir.exists() && !backendDir.mkdirs()) {
            return@synchronized failClosed(
                "Failed to create backend directory '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }

        val manifestFile = File(backendDir, ACCEL_BACKEND_MANIFEST_NAME)
        val prev = readBackendManifest(manifestFile)
        val activeSet = sortedAssets.toSet()

        // Fast-path cache hit: stamp matches, manifest intact, exact file set, length AND SHA-256 match!
        val stampMatches = !prev.corrupted && prev.stamp == currentStamp
        if (stampMatches && prev.entries.keys == activeSet) {
            val allVerified = sortedAssets.all { name ->
                val dst = File(backendDir, name)
                val rec = prev.entries[name] ?: return@all false
                val expLen = expectedLength(backend, name)
                dst.isFile &&
                    !isSymlink(dst) &&
                    dst.length() == rec.bytes &&
                    (expLen <= 0L || dst.length() == expLen) &&
                    sha256Hex(dst) == rec.sha256
            }
            if (allVerified) {
                committedBackends.add(backend)
                continue
            }
        }

        // Write INCOMPLETE ownership record before modifying active files in this backend dir.
        val inventoryEntries = linkedMapOf<String, StagedEntry>()
        if (!prev.corrupted) {
            inventoryEntries.putAll(prev.entries)
        }
        for (name in sortedAssets) {
            inventoryEntries.putIfAbsent(name, StagedEntry(name, 1L, "0".repeat(64)))
        }
        if (!writeBackendManifestAtomic(backendDir, INCOMPLETE_STAMP, inventoryEntries.values)) {
            return@synchronized failClosed(
                "Failed to write INCOMPLETE backend manifest for '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }

        // Phase 1: Stage every asset into a temp file + compute verified SHA-256.
        val staged = mutableListOf<Pair<StagedEntry, File>>()
        for (name in sortedAssets) {
            val tmp = File(backendDir, "$name$STAGE_TMP_SUFFIX")
            try {
                if (isSymlink(tmp)) {
                    throw IOException("temp path is a symlink: ${tmp.name}")
                }
                if (!deleteIfExists(tmp)) {
                    throw IOException("cannot remove stale temp file ${tmp.name}")
                }
                copyAsset(backend, name, tmp)
                if (!tmp.isFile || isSymlink(tmp) || tmp.length() <= 0L) {
                    throw IOException("staged asset $backend/$name is empty or invalid")
                }
                val expLen = expectedLength(backend, name)
                if (expLen > 0L && tmp.length() != expLen) {
                    throw IOException("staged asset $backend/$name length ${tmp.length()} != expected $expLen")
                }
                val sha = sha256Hex(tmp)
                    ?: throw IOException("failed to compute SHA-256 for $backend/$name")
                staged.add(StagedEntry(name, tmp.length(), sha) to tmp)
            } catch (e: Exception) {
                return@synchronized failClosed(
                    "Failed to stage $backend/$name (${e.message}); failing closed to CPU",
                    normalized.keys,
                )
            }
        }

        // Phase 2: Atomically replace each destination file from its verified temp file.
        for ((entry, tmp) in staged) {
            val dst = File(backendDir, entry.name)
            if (!atomicReplace(tmp, dst)) {
                tmp.delete()
                return@synchronized failClosed(
                    "Failed to publish staged asset $backend/${entry.name}; failing closed to CPU",
                    normalized.keys,
                )
            }
            logInfo("Staged accel asset: ${dst.absolutePath} (${entry.bytes} bytes)")
        }

        // Phase 3: Prune obsolete managed files inside this backend directory.
        val pruneTargets = (prev.entries.keys - activeSet).filter(::isSafeManagedAssetName)
        for (stale in pruneTargets) {
            File(backendDir, "$stale$STAGE_TMP_SUFFIX").delete()
            val f = File(backendDir, stale)
            if (f.exists() && !isSymlink(f) && !f.delete()) {
                return@synchronized failClosed(
                    "Failed to prune obsolete asset $backend/$stale; failing closed to CPU",
                    normalized.keys,
                )
            }
        }

        // Phase 4: Commit verified per-backend manifest with SHA-256 inventory.
        if (!writeBackendManifestAtomic(backendDir, currentStamp, staged.map { it.first })) {
            return@synchronized failClosed(
                "Failed to commit backend manifest for '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }
        committedBackends.add(backend)
    }

    // Commit top-level manifest atomically LAST so Rust sees an all-or-nothing consistent view.
    if (!writeTopLevelManifestAtomic(cacheDir, currentStamp, committedBackends)) {
        return@synchronized failClosed(
            "Failed to commit top-level .accel_staged_manifest; failing closed to CPU",
            normalized.keys,
        )
    }
    true
}

/**
 * Legacy single-backend QNN HTP synchronization wrapper delegating to [syncAccelAssets].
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
    val map = htpAssets?.let { if (it.isEmpty()) emptyMap() else mapOf("qnn" to it) }
    return syncAccelAssets(
        cacheDir = cacheDir,
        currentStamp = currentStamp,
        backendAssets = map,
        expectedLength = { _, name -> expectedLength(name) },
        copyAsset = { _, name, tmp -> copyAsset(name, tmp) },
        logInfo = logInfo,
        logWarn = logWarn,
    )
}

/**
 * Resolve the cache directory to hand to native initialization after running fail-closed accel sync.
 * When staging or cleanup fails, returns a clean `cpu_fallback` subdirectory with ZERO
 * `.accel_staged_manifest` so native init executes zero `dlopen`/`probe`.
 */
internal fun resolveEffectiveCacheDir(baseCacheDir: File, syncOk: Boolean): File {
    if (syncOk) return baseCacheDir
    val fallback = File(baseCacheDir, CPU_FALLBACK_CACHE_DIR)
    fallback.mkdirs()
    // Belt-and-suspenders: ensure no manifest can ever exist inside `cpu_fallback`.
    File(fallback, ACCEL_STAGED_MANIFEST_NAME).delete()
    return fallback
}
