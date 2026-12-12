package io.bellbird.tts

import android.content.Context
import android.provider.Settings

/**
 * Lightweight SharedPreferences shared between foreground Flutter UI and background BellbirdTtsService.
 */
object VoicePreferences {
    private const val PREF_NAME = "bellbird_voice_prefs"
    private const val KEY_DEFAULT_VOICE_ID = "default_voice_id"
    private const val KEY_SPEECH_RATE = "speech_rate"
    private const val FALLBACK_VOICE_ID = "zh_story_warm"

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)

    fun getDefaultVoiceId(context: Context): String =
        prefs(context).getString(KEY_DEFAULT_VOICE_ID, FALLBACK_VOICE_ID) ?: FALLBACK_VOICE_ID

    fun setDefaultVoiceId(context: Context, voiceId: String) {
        prefs(context).edit().putString(KEY_DEFAULT_VOICE_ID, voiceId).apply()
    }

    fun getSpeechRate(context: Context): Float =
        prefs(context).getFloat(KEY_SPEECH_RATE, 1.25f).coerceIn(0.5f, 2.5f)

    fun setSpeechRate(context: Context, rate: Float) {
        prefs(context).edit().putFloat(KEY_SPEECH_RATE, rate.coerceIn(0.5f, 2.5f)).apply()
    }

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
