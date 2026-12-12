package io.bellbird.tts

import android.icu.lang.UCharacter
import android.icu.lang.UProperty
import android.icu.text.BreakIterator
import java.util.Locale

/** Keep display/seek offsets in the original UTF-16 text. Filter only the speech copy. */
internal fun spokenText(text: String, from: Int = 0): String {
    if (from >= text.length) return ""
    // Ordinary ASCII needs no Unicode segmentation.
    if (text.all { it.code < 128 }) return text.substring(from).trim()

    val boundaries = BreakIterator.getCharacterInstance(Locale.ROOT)
    boundaries.setText(text)
    val out = StringBuilder(text.length - from)
    var gap = false
    var start = if (boundaries.isBoundary(from)) from else boundaries.following(from)
    while (start != BreakIterator.DONE && start < text.length) {
        val end = boundaries.next()
        val cp = text.codePointAt(start)
        if (isEmojiCluster(text, start, end, cp)) {
            gap = true
        } else {
            // Do not turn "one🙂two" or "1🙂2" into one word or number.
            if (gap && out.isNotEmpty() && out.last().isLetterOrDigit() &&
                Character.isLetterOrDigit(cp) && !Character.isIdeographic(cp) &&
                !Character.isIdeographic(out.codePointBefore(out.length))
            ) {
                out.append(' ')
            }
            out.append(text, start, end)
            gap = false
        }
        start = end
    }
    return out.toString().trim()
}

private fun isEmojiCluster(text: String, start: Int, end: Int, cp: Int): Boolean {
    // Unicode marks digits, # and * as emoji bases even outside keycap sequences.
    if (cp < 128) return text[end - 1] == '\u20E3'
    if (!UCharacter.hasBinaryProperty(cp, UProperty.EMOJI)) return false
    val next = start + Character.charCount(cp)
    if (next < end && text[next] == '\uFE0E') return false // explicit text presentation
    return UCharacter.hasBinaryProperty(cp, UProperty.EMOJI_PRESENTATION) ||
        cp > 0xFFFF || cp == '❤'.code || cp == '☺'.code ||
        (next < end && (text[next] == '\uFE0F' || text[next] == '\u200D' ||
            UCharacter.hasBinaryProperty(text.codePointAt(next), UProperty.EMOJI_MODIFIER)))
}
