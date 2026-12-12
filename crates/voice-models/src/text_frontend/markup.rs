//! Bounded Markdown and web URL recognition for audiobook preprocessing.
//!
//! All scanners are strictly single-line and bounded in lookahead so malformed or adversarial
//! input runs in linear time and never deletes ordinary prose.

use linkify::{LinkFinder, LinkKind};

use super::preclean::{
    is_cjk, is_cjk_punctuation, is_horizontal_space, is_invisible_or_control, is_unicode_line_break,
};

const MAX_MD_LABEL_BYTES: usize = 256;
const MAX_MD_DEST_BYTES: usize = 512;
const MAX_INLINE_MD_BYTES: usize = 256;

const WEB_TLDS: &[&str] = &[
    "com", "cn", "net", "org", "cc", "la", "xyz", "vip", "info", "top", "tv", "me", "io", "gov",
    "edu", "co", "app", "dev", "site", "online", "club", "icu", "wang", "xin", "ren", "biz",
];

/// Strips Markdown line-start prefixes (`# `, `> `, `- `, `* `, `+ `, `• `) without touching
/// negative numbers (`-3.05℃`) or inline emphasis (`**bold**`).
pub(crate) fn match_markdown_line_prefix(s: &str) -> usize {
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

/// Parses a strict, bounded same-line `[label](dest)` starting right after the opening `[`.
/// Rejects nested `[` inside `label` and requires `(` immediately after the first `]`,
/// preventing `Stop![1] text [Map](map.png)` from ever consuming intervening prose.
fn parse_bracket_dest(after_open_bracket: &str, allow_empty_label: bool) -> Option<(usize, usize)> {
    let mut label_end = None;
    for (idx, c) in after_open_bracket.char_indices() {
        if idx > MAX_MD_LABEL_BYTES {
            return None;
        }
        if matches!(c, '\r' | '\n' | '[') || is_unicode_line_break(c) {
            return None;
        }
        if c == ']' {
            label_end = Some(idx);
            break;
        }
    }
    let label_end = label_end?;
    if !allow_empty_label && label_end == 0 {
        return None;
    }

    let after_close_bracket = &after_open_bracket[label_end + 1..];
    let dest_area = after_close_bracket.strip_prefix('(')?;

    let mut depth = 1usize;
    let mut dest_end = None;
    for (idx, c) in dest_area.char_indices() {
        if idx > MAX_MD_DEST_BYTES {
            return None;
        }
        if c.is_whitespace() {
            return None;
        }
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    dest_end = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let dest_end = dest_end?;
    let target = &dest_area[..dest_end];
    if target.is_empty() || !looks_like_link_target(target) {
        return None;
    }
    // Total bytes consumed after opening `[`: label + `]` + `(` + dest + `)`.
    Some((label_end, label_end + 1 + 1 + dest_end + 1))
}

fn looks_like_link_target(target: &str) -> bool {
    let lower_prefix = |p: &str| {
        target
            .get(..p.len())
            .is_some_and(|x| x.eq_ignore_ascii_case(p))
    };
    if lower_prefix("http://")
        || lower_prefix("https://")
        || lower_prefix("www.")
        || lower_prefix("mailto:")
        || target.starts_with('/')
        || target.starts_with("./")
        || target.starts_with("../")
        || target.starts_with('#')
    {
        return true;
    }
    // Relative filenames such as `map.png` or `chapter.md`: require alphabetic stem & extension
    // so numeric annotations like `[评分](9.75)` or `[版本](1.23)` are never mistaken for links.
    target.rsplit_once('.').is_some_and(|(stem, ext)| {
        stem.bytes().any(|b| b.is_ascii_alphabetic())
            && (2..=5).contains(&ext.len())
            && ext.bytes().all(|b| b.is_ascii_alphabetic())
    })
}

/// Matches a strict same-line Markdown image `![alt](url)` and returns its total byte length.
pub(crate) fn match_markdown_image(s: &str) -> Option<usize> {
    let after_open = s.strip_prefix("![")?;
    let (_, consumed) = parse_bracket_dest(after_open, true)?;
    Some(2 + consumed)
}

/// Matches a strict same-line Markdown link `[label](url)` and returns
/// `(label_start_rel, label_end_rel, total_len)`.
pub(crate) fn match_markdown_link(s: &str) -> Option<(usize, usize, usize)> {
    let after_open = s.strip_prefix('[')?;
    let (label_end, consumed) = parse_bracket_dest(after_open, false)?;
    Some((1, 1 + label_end, 1 + consumed))
}

/// Uses `linkify` (RFC 3986/3987 linear-time scanner) on each non-CJK run in `raw` so URLs
/// glued directly to Chinese text (`请访问a.example.net继续`) are detected cleanly without
/// swallowing surrounding Chinese prose, while preserving `Node.js`, `ASP.NET`, `VB.NET`, `main.rs`.
pub(crate) fn find_web_url_spans(raw: &str) -> Vec<(usize, usize)> {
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
    // For scheme-less bare domains, require lowercase host + common web TLD so technical
    // acronyms/identifiers (`ASP.NET`, `VB.NET`, `Node.js`, `main.rs`) stay untouched.
    let host = s.split(['/', '?', '#']).next().unwrap_or("");
    let host = host.split(':').next().unwrap_or(host);
    if host.bytes().any(|b| b.is_ascii_uppercase()) {
        return false;
    }
    host.rsplit_once('.').is_some_and(|(left, tld)| {
        !left.is_empty()
            && left.bytes().any(|b| b.is_ascii_alphabetic())
            && WEB_TLDS.contains(&tld)
    })
}

/// Unwrap conservative inline Markdown emphasis/code (`**bold**`, `~~strike~~`, `` `code` ``, `__italic__`)
/// with bounded lookahead so unmatched markers stay O(n) and never harm `2 * 3 * 4` or `foo__bar`.
pub(crate) fn unwrap_inline_markdown(s: &str) -> String {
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
    let bounded = &rest[..floor_char_boundary(rest, MAX_INLINE_MD_BYTES)];
    let limit = bounded.find('\n').unwrap_or(bounded.len());
    let window = &bounded[..limit];
    let close = window.find(delim)?;
    let inner = &window[..close];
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

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    let mut idx = max_bytes.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}
