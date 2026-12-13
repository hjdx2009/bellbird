package io.bellbird.tts

import android.content.Context
import android.provider.Settings
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

/**
 * Lightweight SharedPreferences shared between foreground Flutter UI and background BellbirdTtsService.
 */
object VoicePreferences {
    private const val PREF_NAME = "bellbird_voice_prefs"
    private const val KEY_DEFAULT_VOICE_ID = "default_voice_id"
    private const val KEY_SPEECH_RATE = "speech_rate"
    private const val KEY_DEFAULT_STYLE_PRESET_ID = "default_style_preset_id"
    private const val KEY_CUSTOM_STYLE_PRESETS_JSON = "custom_style_presets_json"
    private const val KEY_PROSODY_MODE = "prosody_mode"
    private const val KEY_PROSODY_INTENSITY = "prosody_intensity"
    private const val KEY_PROSODY_MODEL_PATH = "prosody_model_path"
    private const val KEY_BUNDLED_PROSODY_SEEDED_STAMP = "bundled_prosody_seeded_stamp"
    private const val FALLBACK_VOICE_ID = "zh_story_warm"

    private const val BASE_VOX_VOICE = "voxcpm_default"

    const val PROSODY_MODE_OFF = 0
    const val PROSODY_MODE_RULES_ONLY = 1
    const val PROSODY_MODE_AUTO_MODEL = 2

    const val PROSODY_INTENSITY_SUBTLE = 0
    const val PROSODY_INTENSITY_STANDARD = 1
    const val PROSODY_INTENSITY_DRAMATIC = 2
    const val DEFAULT_STYLE_PRESET_ID = "natural"
    const val MAX_CONTROL_PROMPT_CHARS = 32
    const val MAX_CUSTOM_PRESETS = 24
    const val MAX_DISPLAY_NAME_CHARS = 24
    const val MAX_DESCRIPTION_CHARS = 48

    private val stylePrefsLock = Any()

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)

    fun getDefaultVoiceId(context: Context): String =
        prefs(context).getString(KEY_DEFAULT_VOICE_ID, FALLBACK_VOICE_ID) ?: FALLBACK_VOICE_ID

    fun setDefaultVoiceId(context: Context, voiceId: String) {
        prefs(context).edit().putString(KEY_DEFAULT_VOICE_ID, voiceId).apply()
    }

    fun getSpeechRate(context: Context): Float =
        prefs(context).getFloat(KEY_SPEECH_RATE, 1.0f).coerceIn(0.5f, 2.5f)

    fun setSpeechRate(context: Context, rate: Float) {
        prefs(context).edit().putFloat(KEY_SPEECH_RATE, rate.coerceIn(0.5f, 2.5f)).apply()
    }

    /**
     * Truncate a string by Unicode code points (never splitting a UTF-16 surrogate pair).
     */
    fun truncateCodePoints(raw: String, maxCodePoints: Int): String {
        if (maxCodePoints <= 0 || raw.isEmpty()) return ""
        val sb = StringBuilder(raw.length.coerceAtMost(maxCodePoints * 2))
        var count = 0
        var i = 0
        while (i < raw.length && count < maxCodePoints) {
            val cp = raw.codePointAt(i)
            i += Character.charCount(cp)
            sb.appendCodePoint(cp)
            count += 1
        }
        return sb.toString()
    }

    /**
     * Sanitize a semantic style/pace control instruction identically to Rust's
     * `voice_models::style::sanitize_control_prompt`:
     * - Strips ASCII/CJK parentheses (`(`, `)`, `（`, `）`), special-token delimiters (`<`, `>`, `|`),
     *   and ISO control characters.
     * - Collapses Unicode whitespace (including NBSP `\u00A0` via `isSpaceChar`) into single spaces.
     * - Caps at [MAX_CONTROL_PROMPT_CHARS] Unicode code points.
     */
    fun sanitizeControlPrompt(raw: String?): String {
        if (raw.isNullOrEmpty()) return ""
        val sb = StringBuilder(raw.length.coerceAtMost(MAX_CONTROL_PROMPT_CHARS * 2))
        var codePointsWritten = 0
        var pendingSpace = false
        var i = 0
        while (i < raw.length) {
            val cp = raw.codePointAt(i)
            i += Character.charCount(cp)
            val isForbidden = cp == '('.code || cp == ')'.code ||
                cp == '（'.code || cp == '）'.code ||
                cp == '<'.code || cp == '>'.code || cp == '|'.code
            val isControl = Character.isISOControl(cp)
            val isSpace = Character.isWhitespace(cp) || Character.isSpaceChar(cp)
            if (isForbidden || isControl || isSpace) {
                if (codePointsWritten > 0) {
                    pendingSpace = true
                }
                continue
            }
            if (pendingSpace) {
                if (codePointsWritten + 1 >= MAX_CONTROL_PROMPT_CHARS) break
                sb.append(' ')
                codePointsWritten += 1
                pendingSpace = false
            }
            if (codePointsWritten >= MAX_CONTROL_PROMPT_CHARS) break
            sb.appendCodePoint(cp)
            codePointsWritten += 1
        }
        return sb.toString()
    }

    private fun getDefaultStylePresetIdLocked(context: Context): String =
        prefs(context).getString(KEY_DEFAULT_STYLE_PRESET_ID, DEFAULT_STYLE_PRESET_ID)
            ?.takeIf { it.isNotBlank() }
            ?: DEFAULT_STYLE_PRESET_ID

    fun getDefaultStylePresetId(context: Context): String =
        synchronized(stylePrefsLock) { getDefaultStylePresetIdLocked(context) }

    fun getValidDefaultStylePresetId(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): String = synchronized(stylePrefsLock) {
        val saved = getDefaultStylePresetIdLocked(context)
        val all = listAllStylePresetsLocked(context, builtins)
        if (all.any { it.id == saved }) saved else DEFAULT_STYLE_PRESET_ID
    }

    fun setDefaultStylePresetId(context: Context, presetId: String) {
        val clean = presetId.trim().ifEmpty { DEFAULT_STYLE_PRESET_ID }
        synchronized(stylePrefsLock) {
            prefs(context).edit().putString(KEY_DEFAULT_STYLE_PRESET_ID, clean).apply()
        }
    }

    /**
     * Atomically validate that [presetId] exists in built-ins or saved custom presets and persist
     * it as the active default. Prevents TOCTOU races against concurrent [deleteCustomStylePreset].
     */
    fun setDefaultStylePresetIfExists(
        context: Context,
        presetId: String,
        builtins: List<StylePresetEntry>,
    ): Boolean {
        val clean = presetId.trim()
        if (clean.isEmpty()) return false
        return synchronized(stylePrefsLock) {
            val item = listAllStylePresetsLocked(context, builtins).firstOrNull { it.id == clean }
                ?: return@synchronized false
            prefs(context).edit().select(item).apply()
            true
        }
    }

    // Commit the source and its delivery together for background TTS.
    private fun android.content.SharedPreferences.Editor.select(item: StylePresetEntry) =
        putString(KEY_DEFAULT_STYLE_PRESET_ID, item.id)
            .putString(KEY_DEFAULT_VOICE_ID, item.sourceId.ifEmpty { BASE_VOX_VOICE })

    fun parseCustomStylePresetsJson(raw: String?): List<StylePresetEntry> {
        if (raw.isNullOrBlank()) return emptyList()
        val result = mutableListOf<StylePresetEntry>()
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val id = obj.optString("id").trim()
                val prompt = sanitizeControlPrompt(obj.optString("controlPrompt"))
                val source = obj.optString("sourceId").trim()
                if (id.isEmpty() || (prompt.isEmpty() && source.isEmpty())) continue
                val displayName = truncateCodePoints(obj.optString("displayName").trim(), MAX_DISPLAY_NAME_CHARS)
                    .ifEmpty { truncateCodePoints(prompt, 12) }
                val description = truncateCodePoints(obj.optString("description").trim(), MAX_DESCRIPTION_CHARS)
                result.add(
                    StylePresetEntry(
                        id = id,
                        displayName = displayName,
                        controlPrompt = prompt,
                        sourceId = source,
                        description = description,
                        isCustom = true,
                    )
                )
            }
        } catch (_: Exception) {
            return emptyList()
        }
        return result
    }

    fun serializeCustomStylePresetsJson(presets: List<StylePresetEntry>): String {
        val arr = JSONArray()
        for (p in presets) {
            val obj = JSONObject()
            obj.put("id", p.id)
            obj.put("displayName", p.displayName)
            obj.put("controlPrompt", p.controlPrompt)
            obj.put("description", p.description)
            obj.put("sourceId", p.sourceId)
            arr.put(obj)
        }
        return arr.toString()
    }

    private fun getCustomStylePresetsLocked(context: Context): List<StylePresetEntry> =
        parseCustomStylePresetsJson(prefs(context).getString(KEY_CUSTOM_STYLE_PRESETS_JSON, null))

    fun getCustomStylePresets(context: Context): List<StylePresetEntry> =
        synchronized(stylePrefsLock) { getCustomStylePresetsLocked(context) }

    /** A cloned voice may use neutral delivery. Never evict a user-created role. */
    fun saveCustomStylePreset(
        context: Context,
        displayName: String,
        controlPrompt: String,
        builtinIds: Set<String>,
        description: String = "",
        id: String? = null,
        setAsDefault: Boolean = false,
        sourceId: String = "",
    ): StylePresetEntry? {
        val cleanPrompt = sanitizeControlPrompt(controlPrompt)
        if (cleanPrompt.isEmpty() && sourceId.isBlank()) return null
        val cleanId = id?.trim()?.takeIf { it.isNotEmpty() }
            ?: "custom_${UUID.randomUUID().toString().replace("-", "").take(12)}"
        if (cleanId == DEFAULT_STYLE_PRESET_ID || cleanId in builtinIds) return null
        val cleanName = truncateCodePoints(displayName.trim(), MAX_DISPLAY_NAME_CHARS)
            .ifEmpty { truncateCodePoints(cleanPrompt, 12) }
        val cleanDesc = truncateCodePoints(description.trim(), MAX_DESCRIPTION_CHARS)

        return synchronized(stylePrefsLock) {
            val activeId = getDefaultStylePresetIdLocked(context)
            val current = getCustomStylePresetsLocked(context).toMutableList()
            val entry = StylePresetEntry(
                id = cleanId,
                displayName = cleanName,
                controlPrompt = cleanPrompt,
                sourceId = sourceId,
                description = cleanDesc,
                isCustom = true,
            )
            val index = current.indexOfFirst { it.id == cleanId }
            if (index < 0) {
                if (current.size >= MAX_CUSTOM_PRESETS) return@synchronized null
                current.add(entry)
            } else {
                current[index] = entry
            }
            val editor = prefs(context).edit()
                .putString(KEY_CUSTOM_STYLE_PRESETS_JSON, serializeCustomStylePresetsJson(current))
            if (setAsDefault || activeId == cleanId) editor.select(entry)
            editor.apply()
            entry
        }
    }

    /**
     * Atomically delete a user-defined style preset by ID. If it was active, resets default to
     * [DEFAULT_STYLE_PRESET_ID]. Returns `true` if a custom preset was removed.
     */
    fun deleteCustomStylePreset(context: Context, presetId: String): Boolean {
        return synchronized(stylePrefsLock) {
            val current = getCustomStylePresetsLocked(context)
            val updated = current.filterNot { it.id == presetId }
            if (updated.size == current.size) return@synchronized false

            val editor = prefs(context).edit()
                .putString(KEY_CUSTOM_STYLE_PRESETS_JSON, serializeCustomStylePresetsJson(updated))
            if (getDefaultStylePresetIdLocked(context) == presetId) {
                editor.putString(KEY_DEFAULT_STYLE_PRESET_ID, DEFAULT_STYLE_PRESET_ID)
                    .putString(KEY_DEFAULT_VOICE_ID, BASE_VOX_VOICE)
            }
            editor.apply()
            true
        }
    }

    private fun listAllStylePresetsLocked(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): List<StylePresetEntry> {
        val builtinIds = builtins.mapTo(HashSet()) { it.id }
        val customs = getCustomStylePresetsLocked(context).filterNot { it.id in builtinIds }
        return builtins + customs
    }

    fun listAllStylePresets(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): List<StylePresetEntry> = synchronized(stylePrefsLock) {
        listAllStylePresetsLocked(context, builtins)
    }

    /**
     * Look up [presetId] among built-ins and custom presets. Returns `null` if unknown, or the
     * matching [StylePresetEntry] (whose `controlPrompt` is `""` for neutral `"natural"`).
     */
    fun findStylePresetById(
        context: Context,
        presetId: String,
        builtins: List<StylePresetEntry>,
    ): StylePresetEntry? = synchronized(stylePrefsLock) {
        listAllStylePresetsLocked(context, builtins).firstOrNull { it.id == presetId }
    }

    /**
     * Resolve a preset ID to its sanitized semantic control prompt, or `null` for neutral/unknown.
     */
    fun resolveControlPromptById(
        context: Context,
        presetId: String,
        builtins: List<StylePresetEntry>,
    ): String? {
        val match = findStylePresetById(context, presetId, builtins) ?: return null
        return sanitizeControlPrompt(match.controlPrompt).takeIf { it.isNotEmpty() }
    }

    /**
     * Resolve the currently selected default style preset to its control prompt (`null` = neutral).
     */
    fun resolveActiveControlPrompt(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): String? = synchronized(stylePrefsLock) {
        val activeId = getDefaultStylePresetIdLocked(context)
        val match = listAllStylePresetsLocked(context, builtins).firstOrNull { it.id == activeId }
            ?: return@synchronized null
        sanitizeControlPrompt(match.controlPrompt).takeIf { it.isNotEmpty() }
    }

    fun hasOpenedSetup(context: Context): Boolean =
        prefs(context).getBoolean("opened_tts_setup", false)

    data class ProsodySettingsSnapshot(
        val mode: Int,
        val intensity: Int,
        val modelPath: String?,
    )

    private val prosodyPrefsLock = Any()

    fun getProsodySettings(context: Context): ProsodySettingsSnapshot = synchronized(prosodyPrefsLock) {
        val p = prefs(context)
        ProsodySettingsSnapshot(
            mode = p.getInt(KEY_PROSODY_MODE, PROSODY_MODE_OFF).coerceIn(0, 2),
            intensity = p.getInt(KEY_PROSODY_INTENSITY, PROSODY_INTENSITY_STANDARD).coerceIn(0, 2),
            modelPath = p.getString(KEY_PROSODY_MODEL_PATH, null)?.takeIf { it.isNotBlank() },
        )
    }

    /**
     * Atomically persist `(mode, intensity, modelPath)` in a single SharedPreferences edit.
     */
    fun setProsodySettings(context: Context, mode: Int, intensity: Int, modelPath: String?) {
        synchronized(prosodyPrefsLock) {
            val editor = prefs(context).edit()
                .putInt(KEY_PROSODY_MODE, mode.coerceIn(0, 2))
                .putInt(KEY_PROSODY_INTENSITY, intensity.coerceIn(0, 2))
            if (modelPath.isNullOrBlank()) {
                editor.remove(KEY_PROSODY_MODEL_PATH)
            } else {
                editor.putString(KEY_PROSODY_MODEL_PATH, modelPath)
            }
            editor.apply()
        }
    }

    fun getProsodyMode(context: Context): Int = getProsodySettings(context).mode

    fun setProsodyMode(context: Context, mode: Int) {
        synchronized(prosodyPrefsLock) {
            prefs(context).edit().putInt(KEY_PROSODY_MODE, mode.coerceIn(0, 2)).apply()
        }
    }

    fun getProsodyIntensity(context: Context): Int = getProsodySettings(context).intensity

    fun setProsodyIntensity(context: Context, intensity: Int) {
        synchronized(prosodyPrefsLock) {
            prefs(context).edit().putInt(KEY_PROSODY_INTENSITY, intensity.coerceIn(0, 2)).apply()
        }
    }

    fun getProsodyModelPath(context: Context): String? = getProsodySettings(context).modelPath

    fun setProsodyModelPath(context: Context, path: String?) {
        synchronized(prosodyPrefsLock) {
            val editor = prefs(context).edit()
            if (path.isNullOrBlank()) {
                editor.remove(KEY_PROSODY_MODEL_PATH)
            } else {
                editor.putString(KEY_PROSODY_MODEL_PATH, path)
            }
            editor.apply()
        }
    }

    fun hasExplicitProsodyConfig(context: Context): Boolean = synchronized(prosodyPrefsLock) {
        val p = prefs(context)
        p.contains(KEY_PROSODY_MODE) || p.contains(KEY_PROSODY_MODEL_PATH)
    }

    fun getBundledProsodySeededStamp(context: Context): String? = synchronized(prosodyPrefsLock) {
        prefs(context).getString(KEY_BUNDLED_PROSODY_SEEDED_STAMP, null)
    }

    fun setBundledProsodySeededStamp(context: Context, stamp: String) {
        synchronized(prosodyPrefsLock) {
            prefs(context).edit().putString(KEY_BUNDLED_PROSODY_SEEDED_STAMP, stamp).apply()
        }
    }

    fun markSetupOpened(context: Context) {
        prefs(context).edit().putBoolean("opened_tts_setup", true).apply()
    }

    fun isDefaultSystemTts(context: Context): Boolean? {
        return try {
            val defaultEngine = Settings.Secure.getString(
                context.contentResolver,
                "tts_default_synth",
            )
            defaultEngine?.takeIf { it.isNotBlank() }?.let { it == context.packageName }
        } catch (_: Exception) {
            null
        }
    }
}
