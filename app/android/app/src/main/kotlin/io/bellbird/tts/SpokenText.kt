package io.bellbird.tts

import android.icu.text.BreakIterator
import java.util.Locale

/**
 * Slices display/seek offsets safely at UTF-16 grapheme cluster boundaries and short-circuits
 * non-speakable requests before native engine initialization. All linguistic preprocessing
 * (emoji, invisible characters, URLs, Markdown, pause normalization, spoken forms) lives in
 * Rust `voice-models::text_frontend` so every platform stays consistent.
 */
internal fun spokenText(text: String, from: Int = 0): String {
    if (from >= text.length) return ""
    val start = if (from <= 0) {
        0
    } else if (text.all { it.code < 128 }) {
        from
    } else {
        val boundaries = BreakIterator.getCharacterInstance(Locale.ROOT)
        boundaries.setText(text)
        if (boundaries.isBoundary(from)) from else boundaries.following(from)
    }
    if (start == BreakIterator.DONE || start >= text.length) return ""
    val slice = text.substring(start).trim()
    if (slice.isEmpty() || !hasSpeakableCodePoint(slice)) return ""
    return slice
}

private fun hasSpeakableCodePoint(s: String): Boolean {
    var i = 0
    while (i < s.length) {
        val cp = s.codePointAt(i)
        if (Character.isLetterOrDigit(cp)) return true
        i += Character.charCount(cp)
    }
    return false
}
