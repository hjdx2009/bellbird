package io.bellbird.tts

import android.content.Context
import android.net.Uri
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import java.util.concurrent.Executors

data class ProsodyModelEntry(
    val path: String,
    val modelId: String,
    val displayName: String,
    val backbone: String,
    val quant: String,
    val fileSizeBytes: Long,
    val labelCount: Int,
    val removable: Boolean,
) {
    fun toMap(): Map<String, Any?> = mapOf(
        "path" to path,
        "modelId" to modelId,
        "displayName" to displayName,
        "backbone" to backbone,
        "quant" to quant,
        "fileSizeBytes" to fileSizeBytes,
        "labelCount" to labelCount,
        "removable" to removable,
    )
}

/**
 * Single coordinator for optional, swappable System 1 prosody models.
 *
 * Guarantees:
 * - Never executes file I/O or JNI load/unload inside UI thread or preference locks.
 * - Imports external SAF URIs into an isolated internal directory using bounded streaming copy,
 *   streaming SHA-256 + schema validation, and content-derived immutable filenames (no path
 *   traversal, no in-place overwrite of mmap'd inodes).
 * - Preserves Bellbird's background Iron Rule (pure Kotlin + JNI, zero FlutterEngine).
 */
object ProsodyModelManager {
    private const val TAG = "BellbirdProsody"
    private const val INTERNAL_DIR = "prosody_models"
    private const val MAX_IMPORT_BYTES = 1_200L * 1024L * 1024L // 1.2 GiB hard cap
    private const val MIN_FREE_SPACE_BYTES = 256L * 1024L * 1024L

    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "BellbirdProsodyCoord").apply { isDaemon = true }
    }

    private fun internalModelsDir(context: Context): File =
        File(context.applicationContext.filesDir, INTERNAL_DIR).apply { mkdirs() }

    private fun externalModelsDir(context: Context): File? =
        context.applicationContext.getExternalFilesDir(INTERNAL_DIR)

    /**
     * Header-only discovery of all valid `prosody_lm` `.qtts` packages (0 MB weight mmap).
     */
    fun listInstalledModels(context: Context): List<ProsodyModelEntry> {
        val appCtx = context.applicationContext
        val result = mutableListOf<ProsodyModelEntry>()
        val seenPaths = HashSet<String>()

        fun scanDir(dir: File?, removable: Boolean) {
            val files = dir?.takeIf { it.exists() && it.isDirectory }
                ?.listFiles()
                ?.filter { it.isFile && it.name.endsWith(".qtts", ignoreCase = true) && !it.name.startsWith(".tmp_") }
                ?.sortedBy { it.name }
                .orEmpty()
            for (f in files) {
                val canonical = try {
                    f.canonicalPath
                } catch (_: Exception) {
                    f.absolutePath
                }
                if (!seenPaths.add(canonical)) continue
                val raw = EngineBridge.nativeProsodyInspectJson(canonical)
                try {
                    val obj = JSONObject(raw)
                    if (!obj.optBoolean("ok", false)) continue
                    val m = obj.optJSONObject("model") ?: continue
                    result.add(
                        ProsodyModelEntry(
                            path = canonical,
                            modelId = m.optString("model_id", f.nameWithoutExtension),
                            displayName = m.optString("display_name", f.nameWithoutExtension),
                            backbone = m.optString("backbone", "qwen3"),
                            quant = m.optString("quant", "q8_0_g32"),
                            fileSizeBytes = m.optLong("file_size_bytes", f.length()),
                            labelCount = m.optInt("label_count", 6),
                            removable = removable,
                        )
                    )
                } catch (e: Exception) {
                    Log.w(TAG, "Skipping unreadable prosody file ${f.name}: ${e.message}")
                }
            }
        }

        scanDir(internalModelsDir(appCtx), removable = true)
        scanDir(externalModelsDir(appCtx), removable = true)
        return result
    }

    /**
     * Synchronize Rust `GLOBAL_PROSODY` state with persisted `VoicePreferences` asynchronously.
     * Safe to invoke from `BellbirdTtsService.onCreate()`, `onSynthesizeText()`, or Settings UI.
     */
    fun syncFromPreferencesAsync(context: Context, onComplete: ((Map<String, Any?>) -> Unit)? = null) {
        val appCtx = context.applicationContext
        executor.execute {
            val status = syncFromPreferencesBlocking(appCtx)
            onComplete?.invoke(status)
        }
    }

    fun syncFromPreferencesBlocking(context: Context): Map<String, Any?> {
        val appCtx = context.applicationContext
        val mode = VoicePreferences.getProsodyMode(appCtx)
        val intensity = VoicePreferences.getProsodyIntensity(appCtx)
        var savedPath = VoicePreferences.getProsodyModelPath(appCtx)

        EngineBridge.nativeProsodySetConfig(mode, intensity)

        if (mode == VoicePreferences.PROSODY_MODE_OFF) {
            EngineBridge.nativeProsodyUnload()
            return buildStatusPayload(appCtx)
        }
        if (mode == VoicePreferences.PROSODY_MODE_RULES_ONLY) {
            return buildStatusPayload(appCtx)
        }

        // AutoModel mode: pick saved path or auto-select first installed valid model
        val installed = listInstalledModels(appCtx)
        if (savedPath == null || !File(savedPath).isFile) {
            savedPath = installed.firstOrNull()?.path
            if (savedPath != null) {
                VoicePreferences.setProsodyModelPath(appCtx, savedPath)
            }
        }

        if (savedPath != null) {
            val rc = EngineBridge.nativeProsodyLoadPath(savedPath)
            if (rc != EngineBridge.STATUS_OK && rc != EngineBridge.STATUS_ERR_CANCELLED) {
                Log.w(TAG, "Failed to load prosody model (status=$rc)")
            }
        }
        return buildStatusPayload(appCtx)
    }

    /**
     * Atomically update preferences and synchronize native prosody state off the UI thread.
     * On failed model switch (`A -> B`), rolls back to previous valid path `A` if present.
     */
    fun updateConfigBlocking(
        context: Context,
        mode: Int,
        intensity: Int,
        modelPath: String?,
    ): Map<String, Any?> {
        val appCtx = context.applicationContext
        val prevPath = VoicePreferences.getProsodyModelPath(appCtx)
        val clampedMode = mode.coerceIn(0, 2)
        val clampedIntensity = intensity.coerceIn(0, 2)

        VoicePreferences.setProsodyMode(appCtx, clampedMode)
        VoicePreferences.setProsodyIntensity(appCtx, clampedIntensity)
        EngineBridge.nativeProsodySetConfig(clampedMode, clampedIntensity)

        if (clampedMode == VoicePreferences.PROSODY_MODE_OFF) {
            EngineBridge.nativeProsodyUnload()
            return buildStatusPayload(appCtx)
        }
        if (clampedMode == VoicePreferences.PROSODY_MODE_RULES_ONLY) {
            return buildStatusPayload(appCtx)
        }

        val targetPath = modelPath?.takeIf { it.isNotBlank() && File(it).isFile }
            ?: prevPath?.takeIf { File(it).isFile }
            ?: listInstalledModels(appCtx).firstOrNull()?.path

        if (targetPath != null) {
            val rc = EngineBridge.nativeProsodyLoadPath(targetPath)
            if (rc == EngineBridge.STATUS_OK) {
                VoicePreferences.setProsodyModelPath(appCtx, targetPath)
            } else if (rc != EngineBridge.STATUS_ERR_CANCELLED && prevPath != null && prevPath != targetPath && File(prevPath).isFile) {
                // Roll back to previously working model on load failure
                Log.w(TAG, "Switch failed (rc=$rc); rolling back to previous prosody model")
                EngineBridge.nativeProsodyLoadPath(prevPath)
            }
        }
        return buildStatusPayload(appCtx)
    }

    /**
     * Securely import a user-selected `.qtts` model from Android SAF [uri]:
     * bounded stream copy -> streaming SHA-256 + schema validation -> immutable content-named file.
     */
    fun importFromUriBlocking(context: Context, uri: Uri): Map<String, Any?> {
        val appCtx = context.applicationContext
        val dir = internalModelsDir(appCtx)
        if (dir.usableSpace < MIN_FREE_SPACE_BYTES) {
            return mapOf("ok" to false, "error" to "设备剩余存储空间不足，无法导入模型")
        }

        val tmpFile = File(dir, ".tmp_${UUID.randomUUID()}.qtts")
        try {
            val input = appCtx.contentResolver.openInputStream(uri)
                ?: return mapOf("ok" to false, "error" to "无法读取所选文件")
            var totalBytes = 0L
            input.use { src ->
                FileOutputStream(tmpFile).use { dst ->
                    val buf = ByteArray(256 * 1024)
                    while (true) {
                        val n = src.read(buf)
                        if (n <= 0) break
                        totalBytes += n
                        if (totalBytes > MAX_IMPORT_BYTES) {
                            tmpFile.delete()
                            return mapOf("ok" to false, "error" to "模型文件超过 1.2 GB 上限")
                        }
                        dst.write(buf, 0, n)
                    }
                    dst.fd.sync()
                }
            }

            // Streaming SHA-256 + QTTS prosody_lm schema validation (bounded 256 KiB heap, zero mmap)
            val valRaw = EngineBridge.nativeProsodyValidateFileJson(tmpFile.absolutePath)
            val valObj = JSONObject(valRaw)
            if (!valObj.optBoolean("ok", false)) {
                val err = valObj.optString("error", "无效的语气导演模型文件")
                tmpFile.delete()
                return mapOf("ok" to false, "error" to "模型校验失败：$err")
            }
            val modelObj = valObj.getJSONObject("model")
            val fpHex = modelObj.optString("fingerprint", "").take(16).ifEmpty {
                UUID.randomUUID().toString().replace("-", "").take(16)
            }
            val destFile = File(dir, "prosody_${fpHex}.qtts")
            if (destFile.exists()) {
                // Identical content already imported; discard duplicate temp without touching live inode
                tmpFile.delete()
            } else if (!tmpFile.renameTo(destFile)) {
                tmpFile.delete()
                return mapOf("ok" to false, "error" to "发布模型文件失败")
            }

            val finalPath = destFile.canonicalPath
            // Auto-select imported model; if AutoModel is active, hot-swap to it immediately
            VoicePreferences.setProsodyModelPath(appCtx, finalPath)
            if (VoicePreferences.getProsodyMode(appCtx) == VoicePreferences.PROSODY_MODE_AUTO_MODEL) {
                EngineBridge.nativeProsodyLoadPath(finalPath)
            }
            return mapOf(
                "ok" to true,
                "importedPath" to finalPath,
                "status" to buildStatusPayload(appCtx),
            )
        } catch (e: Exception) {
            tmpFile.delete()
            return mapOf("ok" to false, "error" to "导入失败：${e.message ?: "未知错误"}")
        }
    }

    /**
     * Safely delete an imported/external prosody model. If it is currently active, unloads it
     * first so the mmap'd inode is released cleanly.
     */
    fun deleteModelBlocking(context: Context, targetPath: String): Map<String, Any?> {
        val appCtx = context.applicationContext
        val file = File(targetPath)
        val canonical = try {
            file.canonicalPath
        } catch (_: Exception) {
            return mapOf("ok" to false, "error" to "无效路径")
        }
        val intRoot = internalModelsDir(appCtx).canonicalPath
        val extRoot = externalModelsDir(appCtx)?.canonicalPath
        val inAllowedDir = canonical.startsWith("$intRoot/") || (extRoot != null && canonical.startsWith("$extRoot/"))
        if (!inAllowedDir) {
            return mapOf("ok" to false, "error" to "仅允许删除应用目录下的导演模型")
        }

        val currentPath = VoicePreferences.getProsodyModelPath(appCtx)
        if (currentPath == canonical) {
            EngineBridge.nativeProsodyUnload()
            VoicePreferences.setProsodyModelPath(appCtx, null)
        }
        val deleted = file.delete()
        if (currentPath == canonical && VoicePreferences.getProsodyMode(appCtx) == VoicePreferences.PROSODY_MODE_AUTO_MODEL) {
            // Fall back to another installed model if one remains, else turn off AutoModel cleanly
            val next = listInstalledModels(appCtx).firstOrNull()?.path
            if (next != null) {
                VoicePreferences.setProsodyModelPath(appCtx, next)
                EngineBridge.nativeProsodyLoadPath(next)
            } else {
                VoicePreferences.setProsodyMode(appCtx, VoicePreferences.PROSODY_MODE_OFF)
                EngineBridge.nativeProsodySetConfig(VoicePreferences.PROSODY_MODE_OFF, VoicePreferences.getProsodyIntensity(appCtx))
            }
        }
        return mapOf(
            "ok" to deleted,
            "status" to buildStatusPayload(appCtx),
        )
    }

    fun buildStatusPayload(context: Context): Map<String, Any?> {
        val appCtx = context.applicationContext
        val nativeRaw = EngineBridge.nativeProsodyStatusJson()
        val nativeObj = try {
            JSONObject(nativeRaw)
        } catch (_: Exception) {
            JSONObject()
        }
        val models = listInstalledModels(appCtx)
        val savedPath = VoicePreferences.getProsodyModelPath(appCtx)
        return mapOf(
            "mode" to VoicePreferences.getProsodyMode(appCtx),
            "intensity" to VoicePreferences.getProsodyIntensity(appCtx),
            "selectedModelPath" to savedPath,
            "state" to nativeObj.optString("state", "off"),
            "activePath" to nativeObj.optString("active_path", "").takeIf { it.isNotEmpty() },
            "lastError" to nativeObj.optString("last_error", "").takeIf { it.isNotEmpty() },
            "autoHits" to nativeObj.optLong("auto_hits", 0L),
            "rulesHits" to nativeObj.optLong("rules_hits", 0L),
            "fallbacks" to nativeObj.optLong("fallbacks", 0L),
            "timeouts" to nativeObj.optLong("timeouts", 0L),
            "models" to models.map { it.toMap() },
        )
    }
}
