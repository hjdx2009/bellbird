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
    private const val FALLBACK_VOICE_ID = "zh_story_warm"

    const val DEFAULT_STYLE_PRESET_ID = "natural"
    const val MAX_CONTROL_PROMPT_CHARS = 32
    const val MAX_CUSTOM_PRESETS = 24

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
     * Sanitize a semantic style/pace control instruction identically to Rust's
     * `voice_models::style::sanitize_control_prompt`: strip ASCII/CJK parentheses and
     * control characters, collapse whitespace, and cap at [MAX_CONTROL_PROMPT_CHARS] code points.
     */
    fun sanitizeControlPrompt(raw: String?): String {
        if (raw.isNullOrEmpty()) return ""
        val sb = StringBuilder(raw.length.coerceAtMost(MAX_CONTROL_PROMPT_CHARS))
        var codePointsWritten = 0
        var pendingSpace = false
        var i = 0
        while (i < raw.length) {
            val cp = raw.codePointAt(i)
            i += Character.charCount(cp)
            val isBracket = cp == '('.code || cp == ')'.code || cp == '（'.code || cp == '）'.code
            val isControl = Character.isISOControl(cp)
            val isSpace = Character.isWhitespace(cp)
            if (isBracket || isControl || isSpace) {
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

    fun getDefaultStylePresetId(context: Context): String =
        prefs(context).getString(KEY_DEFAULT_STYLE_PRESET_ID, DEFAULT_STYLE_PRESET_ID)
            ?.takeIf { it.isNotBlank() }
            ?: DEFAULT_STYLE_PRESET_ID

    fun setDefaultStylePresetId(context: Context, presetId: String) {
        val clean = presetId.trim().ifEmpty { DEFAULT_STYLE_PRESET_ID }
        prefs(context).edit().putString(KEY_DEFAULT_STYLE_PRESET_ID, clean).apply()
    }

    fun parseCustomStylePresetsJson(raw: String?): List<StylePresetEntry> {
        if (raw.isNullOrBlank()) return emptyList()
        val result = mutableListOf<StylePresetEntry>()
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val id = obj.optString("id").trim()
                val prompt = sanitizeControlPrompt(obj.optString("controlPrompt"))
                if (id.isEmpty() || prompt.isEmpty()) continue
                val displayName = obj.optString("displayName").trim().ifEmpty { prompt }
                val description = obj.optString("description").trim()
                result.add(
                    StylePresetEntry(
                        id = id,
                        displayName = displayName,
                        controlPrompt = prompt,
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
            arr.put(obj)
        }
        return arr.toString()
    }

    fun getCustomStylePresets(context: Context): List<StylePresetEntry> =
        parseCustomStylePresetsJson(prefs(context).getString(KEY_CUSTOM_STYLE_PRESETS_JSON, null))

    /**
     * Create or update a user-defined style preset. Returns `null` if [controlPrompt] sanitizes
     * to empty or if [id] collides with a built-in preset ID.
     */
    fun saveCustomStylePreset(
        context: Context,
        displayName: String,
        controlPrompt: String,
        description: String = "",
        id: String? = null,
        builtinIds: Set<String> = emptySet(),
        setAsDefault: Boolean = false,
    ): StylePresetEntry? {
        val cleanPrompt = sanitizeControlPrompt(controlPrompt)
        if (cleanPrompt.isEmpty()) return null
        val cleanId = id?.trim()?.takeIf { it.isNotEmpty() }
            ?: "custom_${UUID.randomUUID().toString().replace("-", "").take(12)}"
        if (cleanId in builtinIds) return null
        val cleanName = displayName.trim().take(24).ifEmpty { cleanPrompt.take(12) }
        val cleanDesc = description.trim().take(48)

        val current = getCustomStylePresets(context).toMutableList()
        val entry = StylePresetEntry(
            id = cleanId,
            displayName = cleanName,
            controlPrompt = cleanPrompt,
            description = cleanDesc,
            isCustom = true,
        )
        val existingIdx = current.indexOfFirst { it.id == cleanId }
        if (existingIdx >= 0) {
            current[existingIdx] = entry
        } else {
            if (current.size >= MAX_CUSTOM_PRESETS) {
                current.removeAt(0)
            }
            current.add(entry)
        }

        val editor = prefs(context).edit()
            .putString(KEY_CUSTOM_STYLE_PRESETS_JSON, serializeCustomStylePresetsJson(current))
        if (setAsDefault) {
            editor.putString(KEY_DEFAULT_STYLE_PRESET_ID, cleanId)
        }
        editor.apply()
        return entry
    }

    /**
     * Delete a user-defined style preset by ID. If it was active, resets default to
     * [DEFAULT_STYLE_PRESET_ID]. Returns `true` if a custom preset was removed.
     */
    fun deleteCustomStylePreset(context: Context, presetId: String): Boolean {
        val current = getCustomStylePresets(context)
        val updated = current.filterNot { it.id == presetId }
        if (updated.size == current.size) return false

        val editor = prefs(context).edit()
            .putString(KEY_CUSTOM_STYLE_PRESETS_JSON, serializeCustomStylePresetsJson(updated))
        if (getDefaultStylePresetId(context) == presetId) {
            editor.putString(KEY_DEFAULT_STYLE_PRESET_ID, DEFAULT_STYLE_PRESET_ID)
        }
        editor.apply()
        return true
    }

    fun listAllStylePresets(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): List<StylePresetEntry> {
        val builtinIds = builtins.mapTo(HashSet()) { it.id }
        val customs = getCustomStylePresets(context).filterNot { it.id in builtinIds }
        return builtins + customs
    }

    /**
     * Resolve a preset ID to its sanitized semantic control prompt, or `null` for neutral delivery.
     */
    fun resolveControlPromptById(
        context: Context,
        presetId: String,
        builtins: List<StylePresetEntry>,
    ): String? {
        val match = listAllStylePresets(context, builtins).firstOrNull { it.id == presetId }
            ?: return null
        return sanitizeControlPrompt(match.controlPrompt).takeIf { it.isNotEmpty() }
    }

    /**
     * Resolve the currently selected default style preset to its control prompt (`null` = neutral).
     */
    fun resolveActiveControlPrompt(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): String? = resolveControlPromptById(context, getDefaultStylePresetId(context), builtins)

    fun hasOpenedSetup(context: Context): Boolean =
        prefs(context).getBoolean("opened_tts_setup", false)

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
