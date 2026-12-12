//! Audiobook-oriented text normalization with exact original UTF-8 byte-offset tracking.
//!
//! Standards-driven components:
//! - Unicode categories & whitespace/format detection: `unicode-properties` (UAX #44)
//! - Emoji grapheme cluster detection: `unicode-segmentation` (UAX #29) + `unicode-properties` (UTS #51)
//! - Canonical composition (NFC): `unicode-normalization` (UAX #15)
//! - Web URL scanning: `linkify` (RFC 3986 / RFC 3987 linear-time scanner)

use linkify::{LinkFinder, LinkKind};
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

use super::emoji::match_emoji_cluster;

/// Normalized text paired with a byte-level mapping back to the original input string.
pub(crate) struct MappedText {
    pub(crate) text: String,
    /// Length `text.len() + 1`: `byte_to_raw[i]` is the UTF-8 byte boundary in the
    /// original input corresponding to byte `i` of `text`, and `byte_to_raw[text.len()] = raw.len()`.
    byte_to_raw: Vec<usize>,
}

impl MappedText {
    pub(crate) fn raw_offset(&self, mapped_pos: usize) -> usize {
        self.byte_to_raw[mapped_pos]
    }

    fn with_capacity(raw_len: usize) -> Self {
        Self {
            text: String::with_capacity(raw_len),
            byte_to_raw: Vec::with_capacity(raw_len + 1),
        }
    }

    fn push_char(&mut self, c: char, orig_start: usize) {
        let len = c.len_utf8();
        self.text.push(c);
        for _ in 0..len {
            self.byte_to_raw.push(orig_start);
        }
    }

    fn finish(mut self, raw_len: usize) -> Self {
        self.byte_to_raw.push(raw_len);
        self
    }

    fn ends_with_double_newline(&self) -> bool {
        self.text.ends_with("\n\n")
    }

    fn ends_with_newline(&self) -> bool {
        self.text.ends_with('\n')
    }
}

pub(crate) fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x323AF
    )
}

pub(crate) fn is_cjk_punctuation(c: char) -> bool {
    matches!(
        c,
        '，' | '。'
            | '！'
            | '？'
            | '；'
            | '：'
            | '、'
            | '“'
            | '”'
            | '‘'
            | '’'
            | '（'
            | '）'
            | '《'
            | '》'
            | '【'
            | '】'
            | '「'
            | '」'
            | '『'
            | '』'
            | '—'
            | '…'
            | '·'
            | '・'
            | '～'
    )
}

pub(crate) fn is_horizontal_space(c: char) -> bool {
    c == '\t' || c.general_category() == GeneralCategory::SpaceSeparator
}

fn is_unicode_line_break(c: char) -> bool {
    matches!(
        c.general_category(),
        GeneralCategory::LineSeparator | GeneralCategory::ParagraphSeparator
    )
}

pub(crate) fn is_invisible_or_control(c: char) -> bool {
    if matches!(c, '\r' | '\n' | '\t') || is_unicode_line_break(c) {
        return false;
    }
    matches!(
        c.general_category(),
        GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::Surrogate
            | GeneralCategory::PrivateUse
            | GeneralCategory::Unassigned
    ) || matches!(c, '\u{FE0E}' | '\u{FE0F}' | '\u{FFFC}' | '\u{FFFD}')
}

fn is_decorative_symbol(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x2500..=0x259F // Box Drawing & Block Elements
            | 0x25A0..=0x25FF // Geometric Shapes (■□◆◇●○▲△▼▽▶▷◀◁▪▫)
            | 0x2022 // • bullet
            | 0x2023 // ‣ triangular bullet
            | 0x203B // ※ reference mark
            | 0x2043 // ⁃ hyphen bullet
            | 0x2720..=0x274B // ornamental stars/florettes (✦✧★☆ etc.)
            | 0x2756 // ❖
            | 0x2765..=0x2767 // ❥❦❧
    )
}

fn is_rule_char(c: char) -> bool {
    matches!(
        c,
        '=' | '-' | '*' | '_' | '~' | '～' | '—' | '─' | '━' | '═' | '·' | '•' | '#' | '+'
    ) || is_decorative_symbol(c)
}

fn is_non_cjk_alnum(c: char) -> bool {
    c.is_alphanumeric() && !is_cjk(c)
}

fn normalize_fullwidth_char(c: char, prev: Option<char>, next: Option<char>) -> char {
    match c {
        '０'..='９' => char::from_u32('0' as u32 + (c as u32 - '０' as u32)).unwrap_or(c),
        'Ａ'..='Ｚ' => char::from_u32('A' as u32 + (c as u32 - 'Ａ' as u32)).unwrap_or(c),
        'ａ'..='ｚ' => char::from_u32('a' as u32 + (c as u32 - 'ａ' as u32)).unwrap_or(c),
        '－' => '-',
        '％' => '%',
        '．' => {
            let prev_digit = prev.is_some_and(|p| p.is_ascii_digit() || ('０'..='９').contains(&p));
            let next_digit = next.is_some_and(|n| n.is_ascii_digit() || ('０'..='９').contains(&n));
            if prev_digit && next_digit {
                '.'
            } else {
                '。'
            }
        }
        _ => c,
    }
}

/// Returns the byte length of a line (excluding `\r`/`\n`) if it is purely a decorative
/// horizontal rule (e.g. `======`, `------`, `******`, `————`, `┌────┐`).
fn match_horizontal_rule_line(s: &str) -> Option<usize> {
    let line_end = s.find(['\r', '\n']).unwrap_or(s.len());
    let line = &s[..line_end];
    let mut rule_chars = 0usize;
    let mut has_box_drawing = false;
    for c in line.chars() {
        if is_horizontal_space(c) || is_invisible_or_control(c) {
            continue;
        }
        if !is_rule_char(c) {
            return None;
        }
        if ('\u{2500}'..='\u{259F}').contains(&c) {
            has_box_drawing = true;
        }
        rule_chars += 1;
    }
    if rule_chars >= 3 || (has_box_drawing && rule_chars >= 1) {
        Some(line_end)
    } else {
        None
    }
}

/// Strips Markdown line-start prefixes (`# `, `> `, `- `, `* `, `+ `, `• `) without touching
/// negative numbers such as `-3.05℃` or bold markers `**bold**`.
fn match_markdown_line_prefix(s: &str) -> usize {
    let mut pos = 0;
    loop {
        let rest = &s[pos..];
        let mut ws = 0;
        for c in rest.chars() {
            if is_horizontal_space(c) || is_invisible_or_control(c) {
                ws += c.len_utf8();
            } else {
                break;
            }
        }
        let after_ws = &rest[ws..];
        let Some(first) = after_ws.chars().next() else {
            break;
        };

        // Headings: `#{1,6}` followed by horizontal space.
        if first == '#' {
            let hashes = after_ws.bytes().take_while(|&b| b == b'#').count();
            if (1..=6).contains(&hashes) {
                if let Some(next) = after_ws[hashes..].chars().next() {
                    if is_horizontal_space(next) {
                        pos += ws + hashes + next.len_utf8();
                        continue;
                    }
                }
            }
            break;
        }

        // Blockquotes: `>` followed by optional horizontal space.
        if first == '>' {
            let mut step = ws + 1;
            if let Some(next) = after_ws[1..].chars().next() {
                if is_horizontal_space(next) {
                    step += next.len_utf8();
                }
            }
            pos += step;
            continue;
        }

        // Unordered list markers: `- `, `* `, `+ `, `• ` (must be followed by space).
        if matches!(first, '-' | '*' | '+' | '•' | '▪' | '◦' | '●' | '◆' | '◇' | '▶' | '▸') {
            let first_len = first.len_utf8();
            if let Some(next) = after_ws[first_len..].chars().next() {
                if is_horizontal_space(next) {
                    pos += ws + first_len + next.len_utf8();
                    continue;
                }
            }
        }

        break;
    }
    pos
}

/// Matches a same-line Markdown image `![alt](url)` and returns its total byte length.
fn match_markdown_image(s: &str) -> Option<usize> {
    let rest = s.strip_prefix("![")?;
    let line_end = rest.find(['\r', '\n']).unwrap_or(rest.len());
    let line = &rest[..line_end];
    let close_bracket = line.find("](")?;
    let after_open = &line[close_bracket + 2..];
    let close_paren = after_open.find(')')?;
    let target = after_open[..close_paren].trim();
    if target.is_empty() || target.chars().any(char::is_whitespace) {
        return None;
    }
    Some(2 + close_bracket + 2 + close_paren + 1)
}

/// Matches a same-line Markdown link `[label](url)` where `url` looks like a link/path,
/// returning `(label_start_rel, label_end_rel, total_len)`.
fn match_markdown_link(s: &str) -> Option<(usize, usize, usize)> {
    let rest = s.strip_prefix('[')?;
    let line_end = rest.find(['\r', '\n']).unwrap_or(rest.len());
    let line = &rest[..line_end];
    let close_bracket = line.find("](")?;
    if close_bracket == 0 {
        return None;
    }
    let after_open = &line[close_bracket + 2..];
    let close_paren = after_open.find(')')?;
    let target = after_open[..close_paren].trim();
    if target.is_empty() || target.chars().any(char::is_whitespace) {
        return None;
    }
    let looks_like_url = target.starts_with("http://")
        || target.starts_with("https://")
        || target.starts_with("www.")
        || target.starts_with('/')
        || target.starts_with('#')
        || target.starts_with("mailto:");
    if !looks_like_url {
        return None;
    }
    Some((1, 1 + close_bracket, 1 + close_bracket + 2 + close_paren + 1))
}

const WEB_TLDS: &[&str] = &[
    "com", "cn", "net", "org", "cc", "la", "xyz", "vip", "info", "top", "tv", "me", "io", "gov",
    "edu", "co", "app", "dev", "site", "online", "club", "icu", "wang", "xin", "ren", "biz",
];

/// Uses `linkify` (RFC 3986/3987 linear-time scanner) on each non-CJK run in `raw` so URLs
/// glued directly to Chinese text (`请访问a.example.net继续`) are detected cleanly without ever
/// swallowing surrounding Chinese prose, while preserving code/file names (`Node.js`, `main.rs`).
fn find_web_url_spans(raw: &str) -> Vec<(usize, usize)> {
    let mut finder = LinkFinder::new();
    finder.kinds(&[LinkKind::Url]);
    finder.url_must_have_scheme(false);

    let mut spans = Vec::new();
    let mut seg_start = 0usize;
    let mut pos = 0usize;
    while pos <= raw.len() {
        let is_boundary = if pos == raw.len() {
            true
        } else {
            let c = raw[pos..].chars().next().unwrap();
            is_cjk(c) || is_cjk_punctuation(c)
        };
        if is_boundary {
            if seg_start < pos {
                let seg = &raw[seg_start..pos];
                for link in finder.links(seg) {
                    let s = link
                        .as_str()
                        .trim_end_matches(['.', '!', '?', ';', ':', '\'', ',']);
                    if !s.is_empty() && is_audiobook_web_url(s) {
                        let start = seg_start + link.start();
                        spans.push((start, start + s.len()));
                    }
                }
            }
            if pos == raw.len() {
                break;
            }
            let c = raw[pos..].chars().next().unwrap();
            pos += c.len_utf8();
            seg_start = pos;
        } else {
            let c = raw[pos..].chars().next().unwrap();
            pos += c.len_utf8();
        }
    }
    spans
}

fn is_audiobook_web_url(s: &str) -> bool {
    let lower_prefix = |p: &str| s.get(..p.len()).is_some_and(|x| x.eq_ignore_ascii_case(p));
    if lower_prefix("http://") || lower_prefix("https://") || lower_prefix("ftp://") {
        return s.len() > s.find("://").unwrap_or(0) + 3;
    }
    if lower_prefix("www.") {
        return s.len() > 4;
    }
    // For scheme-less bare domains, require a common web TLD so `Node.js` / `main.rs` stay intact.
    let host = s.split(['/', '?', '#']).next().unwrap_or("");
    let host = host.split(':').next().unwrap_or(host);
    host.rsplit_once('.').is_some_and(|(left, tld)| {
        !left.is_empty()
            && left.bytes().any(|b| b.is_ascii_alphabetic())
            && WEB_TLDS.iter().any(|&w| tld.eq_ignore_ascii_case(w))
    })
}

/// Matches an inline repeated decorative symbol run (3+ identical chars like `====`, `~~~~`, `****`, `----`, `····`).
fn match_inline_decorative_run(s: &str) -> usize {
    let Some(first) = s.chars().next() else {
        return 0;
    };
    if !matches!(first, '=' | '~' | '～' | '_' | '*' | '#' | '·' | '•' | '-') {
        return 0;
    }
    let mut count = 0usize;
    let mut len = 0usize;
    for c in s.chars() {
        if c == first {
            count += 1;
            len += c.len_utf8();
        } else {
            break;
        }
    }
    if count >= 3 {
        len
    } else {
        0
    }
}

fn maybe_insert_gap_space(mapped: &mut MappedText, next_str: &str, orig_start: usize) {
    let Some(prev) = mapped.text.chars().next_back() else {
        return;
    };
    let Some(next) = next_str.chars().next() else {
        return;
    };
    let next_norm = normalize_fullwidth_char(next, Some(prev), None);
    if is_non_cjk_alnum(prev) && is_non_cjk_alnum(next_norm) {
        mapped.push_char(' ', orig_start);
    }
}

fn push_inline_cleaned(mapped: &mut MappedText, slice: &str, base_offset: usize) {
    let mut i = 0;
    while i < slice.len() {
        let rest = &slice[i..];
        let emoji_len = match_emoji_cluster(rest);
        if emoji_len > 0 {
            maybe_insert_gap_space(mapped, &rest[emoji_len..], base_offset + i);
            i += emoji_len;
            continue;
        }
        let c = rest.chars().next().unwrap();
        let clen = c.len_utf8();
        if is_invisible_or_control(c) || is_decorative_symbol(c) {
            maybe_insert_gap_space(mapped, &rest[clen..], base_offset + i);
            i += clen;
            continue;
        }
        if is_horizontal_space(c) {
            mapped.push_char(' ', base_offset + i);
            i += clen;
            continue;
        }
        let prev = slice[..i].chars().next_back();
        let next = rest[clen..].chars().next();
        let norm = normalize_fullwidth_char(c, prev, next);
        mapped.push_char(norm, base_offset + i);
        i += clen;
    }
}

/// Pass 1: clean raw audiobook text while keeping exact original UTF-8 byte offsets.
pub(crate) fn preclean(raw: &str) -> MappedText {
    let url_spans = find_web_url_spans(raw);
    let mut url_idx = 0usize;
    let mut mapped = MappedText::with_capacity(raw.len());
    let mut pos = 0usize;
    let mut at_line_start = true;

    while pos < raw.len() {
        while url_idx < url_spans.len() && url_spans[url_idx].1 <= pos {
            url_idx += 1;
        }
        let s = &raw[pos..];

        // Normalize CRLF / CR / LF / Unicode Line & Paragraph Separators.
        if s.starts_with("\r\n") {
            mapped.push_char('\n', pos);
            pos += 2;
            at_line_start = true;
            continue;
        }
        if let Some(first) = s.chars().next() {
            if matches!(first, '\r' | '\n') || is_unicode_line_break(first) {
                mapped.push_char('\n', pos);
                pos += first.len_utf8();
                at_line_start = true;
                continue;
            }
        }

        if at_line_start {
            // Pure decorative horizontal rule line -> treat as paragraph separator.
            if let Some(rule_len) = match_horizontal_rule_line(s) {
                if !mapped.text.is_empty() && !mapped.ends_with_double_newline() {
                    if !mapped.ends_with_newline() {
                        mapped.push_char('\n', pos);
                    }
                    mapped.push_char('\n', pos);
                }
                pos += rule_len;
                at_line_start = false;
                continue;
            }

            // Strip Markdown heading/quote/bullet line prefixes.
            let prefix_len = match_markdown_line_prefix(s);
            if prefix_len > 0 {
                pos += prefix_len;
                at_line_start = false;
                continue;
            }
        }

        // Emoji grapheme cluster (UAX #29 + UTS #51).
        let emoji_len = match_emoji_cluster(s);
        if emoji_len > 0 {
            maybe_insert_gap_space(&mut mapped, &s[emoji_len..], pos);
            pos += emoji_len;
            continue;
        }

        // Markdown image `![alt](url)` -> skip completely.
        if let Some(img_len) = match_markdown_image(s) {
            maybe_insert_gap_space(&mut mapped, &s[img_len..], pos);
            pos += img_len;
            at_line_start = false;
            continue;
        }

        // Markdown link `[label](url)` -> keep label only.
        if let Some((l_start, l_end, total_len)) = match_markdown_link(s) {
            push_inline_cleaned(&mut mapped, &s[l_start..l_end], pos + l_start);
            pos += total_len;
            at_line_start = false;
            continue;
        }

        // Web URLs discovered by `linkify` -> skip in audiobook reading.
        if let Some(&(u_start, u_end)) = url_spans.get(url_idx) {
            if u_start == pos && u_end > pos {
                maybe_insert_gap_space(&mut mapped, &raw[u_end..], pos);
                pos = u_end;
                url_idx += 1;
                at_line_start = false;
                continue;
            }
        }

        // Inline repeated decorative runs (`====`, `----`, `****`, `~~~~`, `····`).
        let run_len = match_inline_decorative_run(s);
        if run_len > 0 {
            maybe_insert_gap_space(&mut mapped, &s[run_len..], pos);
            pos += run_len;
            at_line_start = false;
            continue;
        }

        let prev_raw = raw[..pos].chars().next_back();
        let c = s.chars().next().unwrap();
        let clen = c.len_utf8();

        if is_invisible_or_control(c) {
            pos += clen;
            continue;
        }

        if is_decorative_symbol(c) {
            maybe_insert_gap_space(&mut mapped, &s[clen..], pos);
            pos += clen;
            continue;
        }

        if is_horizontal_space(c) {
            mapped.push_char(' ', pos);
            pos += clen;
            continue;
        }

        let next_raw = s[clen..].chars().next();
        let norm = normalize_fullwidth_char(c, prev_raw, next_raw);
        mapped.push_char(norm, pos);
        pos += clen;
        at_line_start = false;
    }

    mapped.finish(raw.len())
}

/// Unwrap conservative inline Markdown emphasis/code (`**bold**`, `~~strike~~`, `` `code` ``, `__italic__`)
/// without harming arithmetic (`2 * 3 * 4`) or identifiers (`foo__bar`).
fn unwrap_inline_markdown(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        let rest = &s[i..];
        let prev = s[..i].chars().next_back();

        if let Some(inner_and_tail) = rest.strip_prefix("**") {
            if let Some(close) = find_inline_closer(inner_and_tail, "**", true) {
                out.push_str(&unwrap_inline_markdown(&inner_and_tail[..close]));
                i += 2 + close + 2;
                continue;
            }
        }
        if let Some(inner_and_tail) = rest.strip_prefix("~~") {
            if let Some(close) = find_inline_closer(inner_and_tail, "~~", true) {
                out.push_str(&unwrap_inline_markdown(&inner_and_tail[..close]));
                i += 2 + close + 2;
                continue;
            }
        }
        if let Some(inner_and_tail) = rest.strip_prefix("__") {
            let left_ok = !prev.is_some_and(|p| p.is_ascii_alphanumeric() || p == '_');
            if left_ok {
                if let Some(close) = find_inline_closer(inner_and_tail, "__", true) {
                    let after = inner_and_tail[close + 2..].chars().next();
                    let right_ok = !after.is_some_and(|n| n.is_ascii_alphanumeric() || n == '_');
                    if right_ok {
                        out.push_str(&unwrap_inline_markdown(&inner_and_tail[..close]));
                        i += 2 + close + 2;
                        continue;
                    }
                }
            }
        }
        if let Some(inner_and_tail) = rest.strip_prefix('`') {
            if let Some(close) = find_inline_closer(inner_and_tail, "`", false) {
                out.push_str(&inner_and_tail[..close]);
                i += 1 + close + 1;
                continue;
            }
        }

        let c = rest.chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out
}

fn find_inline_closer(rest: &str, delim: &str, forbid_edge_space: bool) -> Option<usize> {
    let line_end = rest.find('\n').unwrap_or(rest.len());
    let line = &rest[..line_end];
    let close = line.find(delim)?;
    let inner = &line[..close];
    if inner.is_empty() {
        return None;
    }
    if forbid_edge_space {
        let first = inner.chars().next()?;
        let last = inner.chars().next_back()?;
        if first.is_whitespace() || last.is_whitespace() {
            return None;
        }
    }
    Some(close)
}

/// Normalize whitespace & single newlines inside a single sentence chunk.
///
/// Distinguishes fixed-width TXT hard wraps (long unpunctuated line >= 28 chars followed by CJK,
/// joined directly at L0) from short unpunctuated lines (poems/titles/lists, joined with `，` at L1).
fn clean_whitespace_and_newlines(raw: &str) -> String {
    const HARD_WRAP_LINE_CHARS: usize = 28;

    let mut out = String::with_capacity(raw.len() + 3);
    let mut pending_space = false;
    let mut pending_newline = false;
    let mut line_chars = 0usize;
    let mut prev_line_chars = 0usize;

    for c in raw.trim().chars() {
        if c == '\n' {
            if !pending_newline {
                prev_line_chars = line_chars;
            }
            line_chars = 0;
            pending_newline = true;
            pending_space = false;
            continue;
        }
        if c == ' ' {
            if !out.is_empty() && !pending_newline {
                pending_space = true;
            }
            continue;
        }

        if pending_newline {
            pending_newline = false;
            pending_space = false;
            let hard_wrap = prev_line_chars >= HARD_WRAP_LINE_CHARS
                && out.ends_with(is_cjk)
                && is_cjk(c);
            if hard_wrap {
                // L0: fixed-width hard line wrap inside a Chinese phrase -> glue without comma.
            } else if is_cjk(c)
                || is_cjk_punctuation(c)
                || out.ends_with(|p| is_cjk(p) || is_cjk_punctuation(p))
            {
                if !out.ends_with([
                    '，', '。', '！', '？', '；', '：', '、', ',', '.', '!', '?', ';', ':', '—',
                    '―', '…', '”', '’', '」', '』', '》', '）', '】',
                ]) {
                    out.push('，');
                }
            } else if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
        } else if pending_space {
            pending_space = false;
            let prev = out.chars().next_back();
            let drop_space = prev.is_some_and(|p| {
                (is_cjk(p) && is_cjk(c)) || is_cjk_punctuation(p) || is_cjk_punctuation(c)
            });
            if !drop_space && !out.ends_with(' ') {
                out.push(' ');
            }
        }

        out.push(c);
        line_chars += 1;
    }

    out
}

fn is_exclam_or_quest(c: char) -> bool {
    matches!(c, '！' | '!' | '？' | '?')
}

fn is_sentence_closer(c: char) -> bool {
    matches!(c, '”' | '’' | '」' | '』' | '》' | '）' | '】' | '"' | '\'' | ')')
}

/// Checks if the remaining slice after a pause-prone symbol (`……`, `——`, `～`) has no more
/// speakable content (only closing quotes/brackets or whitespace), meaning it sits at sentence end.
fn is_at_sentence_end(rest: &[char]) -> bool {
    rest.iter().all(|&c| c.is_whitespace() || is_sentence_closer(c))
}

/// Checks if `out` has no speakable content yet (e.g. start of sentence or right after opening quote).
fn is_at_sentence_start(out: &str) -> bool {
    !has_speakable_char(out)
}

/// Unwrap web-novel square brackets `【系统提示】任务完成` -> `系统提示，任务完成`
/// (adding a light pause only when `【...】` introduces a sentence before more content).
fn unwrap_lenticular_brackets(s: &str) -> String {
    if !s.contains('【') {
        return s.to_string();
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '【' {
            if let Some(rel_close) = chars[i + 1..].iter().position(|&c| c == '】') {
                let close = i + 1 + rel_close;
                let inner: String = chars[i + 1..close].iter().collect();
                let inner_trimmed = inner.trim();
                let at_start = is_at_sentence_start(&out);
                if !inner_trimmed.is_empty() {
                    out.push_str(inner_trimmed);
                    let next = chars.get(close + 1).copied();
                    let next_is_particle_or_punct = next.is_none()
                        || next.is_some_and(|n| {
                            matches!(
                                n,
                                '的' | '地'
                                    | '得'
                                    | '，'
                                    | '。'
                                    | '！'
                                    | '？'
                                    | '；'
                                    | '：'
                                    | '、'
                                    | ','
                                    | '.'
                                    | '!'
                                    | '?'
                            ) || is_sentence_closer(n)
                        });
                    if at_start
                        && !next_is_particle_or_punct
                        && !inner_trimmed.ends_with(['，', '。', '！', '？', '；', '：', '、'])
                    {
                        out.push('，');
                    }
                }
                i = close + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Fold compatibility punctuation, repeated punctuation bursts, and audiobook long-pause symbols:
/// - L0: leading `——` stripped; numeric range `3~5` / `10～20` -> `3到5` / `10到20`
/// - L1: mid-sentence `……` / `——` / `～` -> `，` (smooth breath, prevents 1–2s neural TTS silence)
/// - L2: sentence-final `……` / `——` / `～` -> `。` (unless already preceded by terminal punctuation)
fn normalize_punctuation(s: &str, chinese: bool) -> String {
    // Step 1: expand compatibility punctuation into canonical characters.
    let mut expanded = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '‼' => expanded.push('！'),
            '⁉' => expanded.push_str("！？"),
            '⁈' => expanded.push_str("？！"),
            '⁇' | '﹖' => expanded.push('？'),
            '﹗' => expanded.push('！'),
            '﹐' => expanded.push('，'),
            '｡' => expanded.push('。'),
            '､' => expanded.push('、'),
            '―' => expanded.push('—'),
            _ => expanded.push(c),
        }
    }

    // Step 2: fold repeated runs and downgrade long-pause symbols in Chinese audiobooks.
    let chars: Vec<char> = expanded.chars().collect();
    let mut out = String::with_capacity(expanded.len());
    let mut i = 0usize;

    let push_downgraded_pause = |out: &mut String, rest: &[char]| {
        if is_at_sentence_start(out) {
            // L0: leading `——` / `……` before any speech -> drop to avoid dead air at start.
        } else if is_at_sentence_end(rest) {
            if !out.ends_with(['。', '！', '？', '!', '?']) {
                out.push('。');
            }
        } else if !out.ends_with(['，', '。', '！', '？', '；', '：', '、', ',', '.', '!', '?']) {
            out.push('，');
        }
    };

    while i < chars.len() {
        let c = chars[i];

        // Exclamation / question bursts (`！！！`, `？？？`, `？！？！`, `?!`).
        if is_exclam_or_quest(c) {
            let start = i;
            let mut has_q = false;
            let mut has_e = false;
            let mut has_fullwidth = false;
            while i < chars.len() && is_exclam_or_quest(chars[i]) {
                if matches!(chars[i], '？' | '?') {
                    has_q = true;
                } else {
                    has_e = true;
                }
                if matches!(chars[i], '！' | '？') {
                    has_fullwidth = true;
                }
                i += 1;
            }
            let use_full = has_fullwidth || chinese;
            let q = if use_full { '？' } else { '?' };
            let e = if use_full { '！' } else { '!' };
            match (has_q, has_e) {
                (true, true) => {
                    if matches!(chars[start], '？' | '?') {
                        out.push(q);
                        out.push(e);
                    } else {
                        out.push(e);
                        out.push(q);
                    }
                }
                (true, false) => out.push(q),
                (false, true) => out.push(e),
                (false, false) => {}
            }
            continue;
        }

        // Ellipsis runs: `…` (1+) -> downgraded L1/L2 in Chinese, `…` in English.
        if c == '…' {
            while i < chars.len() && chars[i] == '…' {
                i += 1;
            }
            if chinese {
                push_downgraded_pause(&mut out, &chars[i..]);
            } else {
                out.push('…');
            }
            continue;
        }

        // Repeated fullwidth periods `。。` / `。。。` -> downgraded L1/L2 in Chinese.
        if c == '。' {
            let start = i;
            while i < chars.len() && chars[i] == '。' {
                i += 1;
            }
            if i - start >= 2 && chinese {
                push_downgraded_pause(&mut out, &chars[i..]);
            } else {
                out.push('。');
            }
            continue;
        }

        // Repeated ASCII dots `...` / `......` -> downgraded L1/L2 in Chinese, `...` in English.
        if c == '.' {
            let start = i;
            while i < chars.len() && chars[i] == '.' {
                i += 1;
            }
            let count = i - start;
            if count >= 3 {
                if chinese {
                    push_downgraded_pause(&mut out, &chars[i..]);
                } else {
                    out.push_str("...");
                }
            } else {
                for _ in 0..count {
                    out.push('.');
                }
            }
            continue;
        }

        // Em-dash runs `——` / `————` -> downgraded L0/L1/L2 in Chinese.
        if c == '—' {
            let start = i;
            while i < chars.len() && chars[i] == '—' {
                i += 1;
            }
            if chinese {
                push_downgraded_pause(&mut out, &chars[i..]);
            } else if i - start >= 2 {
                out.push_str("——");
            } else {
                out.push('—');
            }
            continue;
        }

        // Tilde runs `～` / `~`: numeric range `3~5` -> `3到5`; otherwise L1/L2 in Chinese.
        if matches!(c, '~' | '～') {
            let prev_digit = out.chars().next_back().is_some_and(|p| p.is_ascii_digit());
            while i < chars.len() && matches!(chars[i], '~' | '～') {
                i += 1;
            }
            let next_digit = chars.get(i).is_some_and(|n| n.is_ascii_digit());
            if chinese {
                if prev_digit && next_digit {
                    out.push('到');
                } else {
                    push_downgraded_pause(&mut out, &chars[i..]);
                }
            } else {
                out.push('~');
            }
            continue;
        }

        // Repeated pause punctuation (`，，`, `、、`, `；；`, `：：`, `,,`, `;;`, `::`).
        if matches!(c, '，' | ',' | '、' | '；' | ';' | '：' | ':') {
            while i < chars.len() && chars[i] == c {
                i += 1;
            }
            out.push(c);
            continue;
        }

        out.push(c);
        i += 1;
    }

    // Step 3: resolve adjacent pause-punctuation collisions (e.g. `：，` -> `，`, `，。` -> `。`).
    let mut cleaned = String::with_capacity(out.len());
    for c in out.chars() {
        let is_pause = matches!(c, '，' | ',' | '、' | '；' | ';' | '：' | ':');
        let is_term = matches!(c, '。' | '！' | '？' | '!' | '?');
        if is_pause || is_term {
            while cleaned.ends_with(['，', ',', '、', '；', ';', '：', ':']) {
                cleaned.pop();
            }
        }
        cleaned.push(c);
    }

    cleaned
}

const PAIRED_SHELLS: &[(char, char)] = &[
    ('(', ')'),
    ('（', '）'),
    ('[', ']'),
    ('【', '】'),
    ('{', '}'),
    ('《', '》'),
    ('<', '>'),
    ('"', '"'),
    ('“', '”'),
    ('\'', '\''),
    ('‘', '’'),
    ('「', '」'),
    ('『', '』'),
];

/// Strip empty (or punctuation/whitespace-only) paired brackets & quotes such as `（）`, `【】`, `“”`.
fn strip_empty_pairs(s: &str) -> String {
    let mut cur = s.to_string();
    loop {
        let chars: Vec<char> = cur.chars().collect();
        let mut next = String::with_capacity(cur.len());
        let mut i = 0usize;
        let mut changed = false;

        while i < chars.len() {
            let c = chars[i];
            if let Some(&(_, close)) = PAIRED_SHELLS.iter().find(|&&(open, _)| open == c) {
                let mut j = i + 1;
                while j < chars.len()
                    && chars[j] != close
                    && (chars[j].is_whitespace()
                        || matches!(chars[j], '，' | ',' | '、' | '；' | ';' | '：' | ':' | '。' | '.'))
                {
                    j += 1;
                }
                if j < chars.len() && chars[j] == close {
                    i = j + 1;
                    changed = true;
                    continue;
                }
            }
            next.push(c);
            i += 1;
        }

        if !changed {
            return next;
        }
        cur = next;
    }
}

/// Returns true iff `s` contains at least one speakable Unicode Letter or Number (UAX #44).
/// Prevents pure-punctuation / pure-symbol strings (`……`, `——`, `？！`) from reaching TTS models.
pub(crate) fn has_speakable_char(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c.general_category_group(),
            GeneralCategoryGroup::Letter | GeneralCategoryGroup::Number
        )
    })
}

/// Pass 3: finalize a segmented sentence chunk into clean NFC spoken text for Qwen3 / VoxCPM.
pub(crate) fn finalize_spoken(raw: &str) -> String {
    let nfc: String = raw.nfc().collect();
    let unwrapped = unwrap_inline_markdown(&nfc);
    let compact = clean_whitespace_and_newlines(&unwrapped);
    if compact.is_empty() {
        return String::new();
    }
    let chinese = compact.chars().any(is_cjk);
    let shells = strip_empty_pairs(&compact);
    let unbracketed = if chinese {
        unwrap_lenticular_brackets(&shells)
    } else {
        shells
    };
    let punct = normalize_punctuation(&unbracketed, chinese);
    let shells = strip_empty_pairs(&punct);
    // Clean any space/pause left behind by stripped empty shells.
    let trimmed = shells
        .trim()
        .trim_start_matches(['，', ',', '、', '；', ';', '：', ':'])
        .trim();
    if !has_speakable_char(trimmed) {
        return String::new();
    }
    let mut out = trimmed.to_string();
    if out.ends_with(is_cjk) {
        out.push('。');
    }
    out
}
