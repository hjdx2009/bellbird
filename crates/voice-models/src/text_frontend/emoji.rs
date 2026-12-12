//! Pure-Rust UTS #51 emoji cluster detection with zero external dependencies.
//!
//! Preserves CJK ideographs (including Extension B+ such as `𠮷`), ordinary ASCII
//! digits/`#`/`*`, temperature symbols (`℃`/`°C`), and explicit text-presentation
//! characters followed by U+FE0E.

/// If `s` starts with an emoji grapheme cluster, returns its byte length in `s`.
pub(crate) fn match_emoji_cluster(s: &str) -> usize {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return 0;
    };

    // Fast path for ASCII: only keycap sequences `[0-9#*] \u{FE0F}? \u{20E3}` are emoji.
    if first.is_ascii() {
        if matches!(first, '0'..='9' | '#' | '*') {
            let rest = &s[1..];
            if rest.starts_with('\u{20E3}') {
                return 1 + '\u{20E3}'.len_utf8();
            }
            if let Some(after_vs) = rest.strip_prefix('\u{FE0F}') {
                if after_vs.starts_with('\u{20E3}') {
                    return 1 + '\u{FE0F}'.len_utf8() + '\u{20E3}'.len_utf8();
                }
            }
        }
        return 0;
    }

    // Regional indicator flag pairs (e.g. 🇨🇳, 🇺🇸).
    if is_regional_indicator(first) {
        let len1 = first.len_utf8();
        if let Some(second) = s[len1..].chars().next() {
            if is_regional_indicator(second) {
                return len1 + second.len_utf8();
            }
        }
        return len1;
    }

    // Subdivision tag flag sequence: U+1F3F4 + [U+E0020..=U+E007E]+ + U+E007F.
    if first == '\u{1F3F4}' {
        let mut idx = first.len_utf8();
        let mut saw_tag = false;
        for c in s[idx..].chars() {
            if ('\u{E0020}'..='\u{E007E}').contains(&c) {
                saw_tag = true;
                idx += c.len_utf8();
            } else if saw_tag && c == '\u{E007F}' {
                return idx + c.len_utf8();
            } else {
                break;
            }
        }
    }

    let Some(mut idx) = match_single_emoji_element(s) else {
        return 0;
    };

    // Follow ZWJ (U+200D) chains such as 👨‍👩‍👧‍👦, 👩‍💻, ❤️‍🔥, 🐻‍❄️.
    while let Some(after_zwj) = s[idx..].strip_prefix('\u{200D}') {
        if let Some(next_len) = match_single_emoji_element(after_zwj) {
            idx += '\u{200D}'.len_utf8() + next_len;
        } else {
            break;
        }
    }

    idx
}

fn match_single_emoji_element(s: &str) -> Option<usize> {
    let first = s.chars().next()?;
    let first_len = first.len_utf8();
    let rest = &s[first_len..];

    // Respect explicit text presentation selector U+FE0E.
    if rest.starts_with('\u{FE0E}') {
        return None;
    }

    let is_emoji = if is_default_emoji_presentation(first) {
        true
    } else if is_text_default_emoji_base(first) {
        rest.starts_with('\u{FE0F}')
            || rest.starts_with('\u{200D}')
            || rest.chars().next().is_some_and(is_skin_tone_modifier)
    } else {
        false
    };

    if !is_emoji {
        return None;
    }

    let mut idx = first_len;
    while let Some(c) = s[idx..].chars().next() {
        if c == '\u{FE0F}' || is_skin_tone_modifier(c) {
            idx += c.len_utf8();
        } else {
            break;
        }
    }
    Some(idx)
}

fn is_regional_indicator(c: char) -> bool {
    ('\u{1F1E6}'..='\u{1F1FF}').contains(&c)
}

fn is_skin_tone_modifier(c: char) -> bool {
    ('\u{1F3FB}'..='\u{1F3FF}').contains(&c)
}

/// Codepoints that render as emoji by default (UTS #51 Emoji_Presentation + SMP pictographs),
/// plus common BMP heart/smiley bases (`❤`, `☺`) matching Android `SpokenText.kt`.
fn is_default_emoji_presentation(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        // SMP Emoji & Pictographs (strictly below CJK Ext B U+20000)
        0x1F004
            | 0x1F0CF
            | 0x1F170..=0x1F171
            | 0x1F17E..=0x1F17F
            | 0x1F18E
            | 0x1F191..=0x1F19A
            | 0x1F201..=0x1F202
            | 0x1F21A
            | 0x1F22F
            | 0x1F232..=0x1F23A
            | 0x1F250..=0x1F251
            | 0x1F300..=0x1F5FF
            | 0x1F600..=0x1F64F
            | 0x1F680..=0x1F6FF
            | 0x1F7E0..=0x1F7FF
            | 0x1F900..=0x1F9FF
            | 0x1FA70..=0x1FAFF
            // BMP Emoji_Presentation blocks & high-frequency emoji symbols
            | 0x231A..=0x231B
            | 0x23E9..=0x23F3
            | 0x23F8..=0x23FA
            | 0x25AA..=0x25AB
            | 0x25B6
            | 0x25C0
            | 0x25FB..=0x25FE
            | 0x2600..=0x26FF
            | 0x2700..=0x27BF
            | 0x2934..=0x2935
            | 0x2B05..=0x2B07
            | 0x2B1B..=0x2B1C
            | 0x2B50
            | 0x2B55
            | 0x3030
            | 0x303D
            | 0x3297
            | 0x3299
    )
}

/// Codepoints that are text-default unless upgraded by U+FE0F / ZWJ / skin-tone modifier.
fn is_text_default_emoji_base(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x00A9 // ©
            | 0x00AE // ®
            | 0x203C // ‼
            | 0x2049 // ⁉
            | 0x2122 // ™
            | 0x2139 // ℹ
            | 0x2194..=0x2199
            | 0x21A9..=0x21AA
            | 0x2328
            | 0x23CF
            | 0x24C2
    )
}
