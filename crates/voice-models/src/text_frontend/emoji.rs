//! Standards-based emoji grapheme cluster detection backed by `unicode-segmentation` (UAX #29)
//! and `unicode-properties` (UTS #51).
//!
//! Preserves CJK ideographs (including Extension B+ such as `𠮷`), ordinary ASCII
//! digits/`#`/`*`, temperature symbols (`℃`/`°C`), and explicit text-presentation
//! characters followed by U+FE0E.

use unicode_properties::emoji::{
    is_emoji_presentation_selector, is_regional_indicator, is_text_presentation_selector, is_zwj,
    EmojiStatus, UnicodeEmoji,
};
use unicode_segmentation::UnicodeSegmentation;

/// If `s` starts with an emoji extended grapheme cluster (UAX #29 + UTS #51),
/// returns its byte length in `s`.
pub(crate) fn match_emoji_cluster(s: &str) -> usize {
    let Some(cluster) = s.graphemes(true).next() else {
        return 0;
    };
    if is_emoji_grapheme(cluster) {
        cluster.len()
    } else {
        0
    }
}

fn is_emoji_grapheme(cluster: &str) -> bool {
    let mut chars = cluster.chars();
    let Some(first) = chars.next() else {
        return false;
    };

    // ASCII digits, `#` and `*` carry Emoji=Yes in UTS #51 only as keycap bases (`1️⃣`, `#️⃣`, `*️⃣`).
    if first.is_ascii() {
        return cluster.ends_with('\u{20E3}');
    }

    if !first.is_emoji_char_or_emoji_component() {
        return false;
    }

    // Explicit text presentation selector (U+FE0E) keeps text unless joined by ZWJ.
    if cluster.chars().any(is_text_presentation_selector) && !cluster.chars().any(is_zwj) {
        return false;
    }

    match first.emoji_status() {
        EmojiStatus::EmojiPresentation
        | EmojiStatus::EmojiPresentationAndModifierBase
        | EmojiStatus::EmojiPresentationAndEmojiComponent
        | EmojiStatus::EmojiPresentationAndModifierAndEmojiComponent => true,
        EmojiStatus::EmojiModifierBase
        | EmojiStatus::EmojiOther
        | EmojiStatus::EmojiOtherAndEmojiComponent
        | EmojiStatus::NonEmojiButEmojiComponent => {
            // Mirrors Android SpokenText.kt: SMP emoji (> 0xFFFF), ❤, ☺, regional flag pairs,
            // or text-default emoji upgraded by VS16 (\uFE0F), ZWJ (\u200D), or skin-tone modifier.
            (first as u32) > 0xFFFF
                || matches!(first, '❤' | '☺')
                || is_regional_indicator(first)
                || cluster.chars().any(is_emoji_presentation_selector)
                || cluster.chars().any(is_zwj)
                || chars.any(|c| {
                    matches!(
                        c.emoji_status(),
                        EmojiStatus::EmojiPresentationAndModifierAndEmojiComponent
                    )
                })
        }
        EmojiStatus::NonEmoji | _ => false,
    }
}
