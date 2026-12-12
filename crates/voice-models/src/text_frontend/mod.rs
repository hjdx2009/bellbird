//! Shared audiobook text preprocessing and segmentation.
//!
//! Pipeline:
//! 1. Pre-cleaning (`normalize::preclean`): strips invisible/control characters, UTS #51 emoji
//!    clusters, decorative rules/symbols, Markdown chrome/links, and web URLs while normalizing
//!    fullwidth ASCII and whitespace — preserving an exact UTF-8 byte map back to the original text.
//! 2. Segmentation & conservative spoken-form expansion (`split_with_ranges`): splits on blank
//!    lines, dialogue line endings, and sentence punctuation while expanding high-confidence
//!    audiobook forms (chapters, dates, clocks, temperatures, percentages) and protecting decimals
//!    and version numbers.
//! 3. Sentence finalization (`normalize::finalize_spoken`): unwraps inline Markdown, cleans CJK
//!    spaces and single newlines, folds repeated punctuation, removes empty shells, and drops
//!    pure-symbol/unpronounceable chunks to prevent TTS hallucinations.

mod emoji;
mod normalize;

#[cfg(test)]
mod tests;

use std::ops::Range;

use normalize::{finalize_spoken, is_cjk, preclean};

#[derive(Debug, PartialEq)]
pub(crate) struct Sentence {
    /// Half-open UTF-8 byte range in the original request, including consumed whitespace.
    pub(crate) source: Range<usize>,
    pub(crate) spoken: String,
}

pub(crate) fn split_sentences(text: &str) -> Vec<String> {
    split_with_ranges(text)
        .into_iter()
        .map(|s| s.spoken)
        .collect()
}

const DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

fn spelled(digits: &str) -> String {
    digits
        .bytes()
        .map(|b| DIGITS[(b - b'0') as usize])
        .collect()
}

/// Only called with a validated value below 10,000.
fn number(mut n: usize) -> String {
    if n == 0 {
        return "零".into();
    }
    let mut out = String::new();
    let mut zero = false;
    for (place, unit) in [(1000, "千"), (100, "百"), (10, "十"), (1, "")] {
        let d = n / place;
        n %= place;
        if d == 0 {
            zero |= !out.is_empty();
            continue;
        }
        if zero {
            out.push('零');
            zero = false;
        }
        if !(place == 10 && d == 1 && out.is_empty()) {
            out.push(DIGITS[d]);
        }
        out.push_str(unit);
    }
    out
}

fn digits(s: &str) -> &str {
    &s[..s.bytes().take_while(u8::is_ascii_digit).count()]
}

fn date(s: &str) -> Option<(usize, String)> {
    let year = digits(s);
    let y = year.parse::<usize>().ok()?;
    if year.len() != 4 || y == 0 {
        return None;
    }
    let tail = s[4..].strip_prefix('年')?;
    let month = digits(tail);
    let m = month.parse::<usize>().ok()?;
    let tail = tail[month.len()..].strip_prefix('月')?;
    let day = digits(tail);
    let d = day.parse::<usize>().ok()?;
    let suffix = tail[day.len()..].chars().next()?;
    let limit = match m {
        2 if y % 400 == 0 || (y % 4 == 0 && y % 100 != 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    if month.len() > 2
        || day.len() > 2
        || !(1..=limit).contains(&d)
        || !matches!(suffix, '日' | '号')
    {
        return None;
    }
    Some((
        s.len() - tail.len() + day.len() + suffix.len_utf8(),
        format!("{}年{}月{}{suffix}", spelled(year), number(m), number(d)),
    ))
}

fn clock(s: &str) -> Option<(usize, String)> {
    let hour = digits(s);
    let h = hour.parse::<usize>().ok()?;
    let sep = s[hour.len()..].chars().next()?;
    if h > 23 || hour.len() > 2 || !matches!(sep, ':' | '：' | '点' | '时') {
        return None;
    }
    let tail = &s[hour.len() + sep.len_utf8()..];
    let minute = digits(tail);
    let m = minute.parse::<usize>().ok()?;
    if minute.len() != 2 || m > 59 {
        return None;
    }
    let rest = &tail[2..];
    let mut len = s.len() - rest.len();
    if rest.starts_with('分') {
        len += '分'.len_utf8();
    } else if matches!(sep, '点' | '时')
        || rest.starts_with([':', '：', '秒', '%'])
        || rest.starts_with(|c: char| c.is_ascii_alphanumeric())
    {
        return None;
    }
    let unit = if sep == '时' { "时" } else { "点" };
    let minutes = match m {
        0 => "整".into(),
        1..=9 => format!("零{}分", number(m)),
        _ => format!("{}分", number(m)),
    };
    Some((len, format!("{}{unit}{minutes}", number(h))))
}

fn temperature(s: &str) -> Option<(usize, String)> {
    let unsigned = s.strip_prefix(['-', '−']).unwrap_or(s);
    let whole = digits(unsigned);
    if whole.is_empty() || whole.len() > 3 {
        return None;
    }
    let mut tail = &unsigned[whole.len()..];
    let mut value = number(whole.parse().ok()?);
    if let Some(after) = tail.strip_prefix('.') {
        let fraction = digits(after);
        if fraction.is_empty() || fraction.len() > 2 {
            return None;
        }
        value.push('点');
        value.push_str(&spelled(fraction));
        tail = &after[fraction.len()..];
    }
    let tail = tail.strip_prefix("℃").or_else(|| tail.strip_prefix("°C"))?;
    let sign = if unsigned.len() == s.len() {
        ""
    } else {
        "零下"
    };
    Some((s.len() - tail.len(), format!("{sign}{value}摄氏度")))
}

fn percentage(s: &str) -> Option<(usize, String)> {
    let unsigned = s.strip_prefix(['-', '−']).unwrap_or(s);
    let whole = digits(unsigned);
    if whole.is_empty() || whole.len() > 4 {
        return None;
    }
    let mut tail = &unsigned[whole.len()..];
    let mut value = number(whole.parse().ok()?);
    if let Some(after) = tail.strip_prefix('.') {
        let fraction = digits(after);
        if fraction.is_empty() || fraction.len() > 2 {
            return None;
        }
        value.push('点');
        value.push_str(&spelled(fraction));
        tail = &after[fraction.len()..];
    }
    let tail = tail.strip_prefix('%')?;
    let sign = if unsigned.len() == s.len() {
        ""
    } else {
        "负"
    };
    Some((s.len() - tail.len(), format!("{sign}百分之{value}")))
}

fn is_chinese_numeral(c: char) -> bool {
    matches!(
        c,
        '零' | '〇' | '一' | '二' | '两' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十'
            | '百' | '千'
    )
}

fn chapter(s: &str) -> Option<(usize, String)> {
    let tail = s.strip_prefix('第')?;
    let n = digits(tail);
    let (num_bytes, spoken_num) = if !n.is_empty() && n.len() <= 4 {
        (n.len(), number(n.parse().ok()?))
    } else {
        let cn_bytes: usize = tail
            .chars()
            .take(5)
            .take_while(|&c| is_chinese_numeral(c))
            .map(char::len_utf8)
            .sum();
        if cn_bytes == 0 {
            return None;
        }
        (cn_bytes, tail[..cn_bytes].to_string())
    };
    let after_num = &tail[num_bytes..];
    let unit = after_num.chars().next()?;
    if !matches!(unit, '章' | '节' | '回' | '卷') {
        return None;
    }
    let after_unit = &after_num[unit.len_utf8()..];
    let spaces = after_unit.bytes().take_while(|&b| b == b' ').count();
    let title_starts_cjk = spaces > 0 && after_unit[spaces..].chars().next().is_some_and(is_cjk);

    // Only rewrite Chinese-numeral chapters when a title breath comma is needed (`第一章 初遇`).
    if n.is_empty() && !title_starts_cjk {
        return None;
    }

    let consumed = '第'.len_utf8() + num_bytes + unit.len_utf8() + if title_starts_cjk { spaces } else { 0 };
    let comma = if title_starts_cjk { "，" } else { "" };
    Some((consumed, format!("第{spoken_num}{unit}{comma}")))
}

/// Protect dotted versions (`v1.2.3`), decimals (`3.1415`), and dotted identifiers (`Node.js`,
/// `Mr.Smith`) from being cut across `.` during sentence splitting.
fn protected(s: &str) -> usize {
    // Version numbers and decimals: `v1.2.3`, `3.1415`.
    let version = s.strip_prefix(['v', 'V']).unwrap_or(s);
    let first = digits(version);
    if !first.is_empty() {
        let mut tail = &version[first.len()..];
        let mut dotted = false;
        while let Some(after) = tail.strip_prefix('.') {
            let part = digits(after);
            if part.is_empty() {
                break;
            }
            dotted = true;
            tail = &after[part.len()..];
        }
        if dotted {
            return s.len() - tail.len();
        }
    }

    // Dotted ASCII identifiers (`Node.js`, `Mr.Smith`, `main.rs`).
    let first_word = s.bytes().take_while(u8::is_ascii_alphanumeric).count();
    if first_word > 0 {
        let mut tail = &s[first_word..];
        let mut dotted = false;
        while let Some(after) = tail.strip_prefix('.') {
            let seg = after.bytes().take_while(u8::is_ascii_alphanumeric).count();
            if seg == 0 {
                break;
            }
            dotted = true;
            tail = &after[seg..];
        }
        if dotted {
            return s.len() - tail.len();
        }
    }

    0
}

fn is_closing_punct(c: char) -> bool {
    matches!(
        c,
        '。' | '；' | '”' | '’' | '」' | '』' | '》' | '）' | '"' | '\'' | '！' | '？' | '!' | '?'
    )
}

/// If `s` (starting at `'\n'`) contains a blank line (`\n[spaces]*\n+`), returns the byte length
/// of the entire blank-line run.
fn match_blank_line_run(s: &str) -> Option<usize> {
    if !s.starts_with('\n') {
        return None;
    }
    let mut pos = 1usize;
    let mut newlines = 1usize;
    while pos < s.len() {
        let b = s.as_bytes()[pos];
        if b == b'\n' {
            newlines += 1;
            pos += 1;
        } else if b == b' ' {
            pos += 1;
        } else {
            break;
        }
    }
    if newlines >= 2 {
        // Leave trailing spaces that belong to the indentation of the next non-blank line
        // unless they precede a newline.
        while pos > 0 && s.as_bytes()[pos - 1] == b' ' {
            pos -= 1;
        }
        Some(pos)
    } else {
        None
    }
}

pub(crate) fn split_with_ranges(raw_text: &str) -> Vec<Sentence> {
    const HARD_WRAP_LINE_CHARS: usize = 28;

    let mapped = preclean(raw_text);
    let text = mapped.text.as_str();
    let mut out = Vec::new();
    let mut buf = String::new();
    let (mut start, mut pos, mut count, mut line_chars) = (0usize, 0usize, 0usize, 0usize);
    let chinese = text.chars().any(is_cjk);

    let emit = |out: &mut Vec<Sentence>, buf: &mut String, mapped_start: usize, mapped_end: usize| {
        let spoken = finalize_spoken(buf);
        if !spoken.is_empty() {
            let raw_start = if mapped_start == 0 {
                0
            } else {
                mapped.raw_offset(mapped_start)
            };
            let raw_end = mapped.raw_offset(mapped_end);
            out.push(Sentence {
                source: raw_start..raw_end,
                spoken,
            });
        }
        buf.clear();
    };

    while pos < text.len() {
        let s = &text[pos..];

        // L3: explicit blank-line paragraph break always emits current chunk regardless of length.
        if let Some(blank_len) = match_blank_line_run(s) {
            pos += blank_len;
            if !buf.is_empty() {
                emit(&mut out, &mut buf, start, pos);
                count = 0;
            }
            line_chars = 0;
            start = pos;
            continue;
        }

        let c = s.chars().next().unwrap();
        let prev = text[..pos].chars().next_back();
        let boundary = !prev.is_some_and(|p| {
            p.is_ascii_alphanumeric()
                || matches!(p, '.' | '_' | '-' | '−')
                || (matches!(p, ':' | '：')
                    && text[..pos]
                        .chars()
                        .rev()
                        .nth(1)
                        .is_some_and(|x| x.is_ascii_digit()))
        });
        let prefix = &text[..pos];
        let ratio =
            prefix.ends_with("比分") || prefix.ends_with("比例") || prefix.ends_with("比值");
        let reading = match c {
            '第' => chapter(s),
            '0'..='9' if boundary => date(s)
                .or_else(|| temperature(s))
                .or_else(|| chinese.then(|| percentage(s)).flatten())
                .or_else(|| (chinese && !ratio).then(|| clock(s)).flatten()),
            '-' | '−' if boundary => temperature(s)
                .or_else(|| chinese.then(|| percentage(s)).flatten()),
            _ => None,
        };
        let len = match &reading {
            Some((len, _)) => *len,
            None if c.is_ascii_alphanumeric()
                && !prev.is_some_and(|p| p.is_ascii_alphanumeric() || p == '.') =>
            {
                protected(s).max(1)
            }
            None => c.len_utf8(),
        };
        let width = s[..len].chars().count();
        // A protected token can exceed the normal limit. Never cut through its middle.
        if count > 0 && count + width > 64 {
            emit(&mut out, &mut buf, start, pos);
            start = pos;
            count = 0;
            line_chars = 0;
        }
        let is_hard_wrap_nl = c == '\n'
            && line_chars >= HARD_WRAP_LINE_CHARS
            && buf.ends_with(is_cjk)
            && text[pos + len..]
                .trim_start_matches(' ')
                .chars()
                .next()
                .is_some_and(is_cjk);
        if let Some((_, spoken)) = reading {
            buf.push_str(&spoken);
        } else {
            buf.push_str(&s[..len]);
        }
        count += width;
        pos += len;
        if c == '\n' {
            line_chars = 0;
        } else {
            line_chars += width;
        }
        let split_on_nl = c == '\n' && !is_hard_wrap_nl;
        if count >= 64
            || (count >= 10
                && (matches!(c, '。' | '！' | '？' | '；' | '.' | '!' | '?') || split_on_nl))
            || (count >= 42 && matches!(c, '，' | ',' | '：' | ':'))
        {
            while let Some(close) = text[pos..].chars().next().filter(|&ch| is_closing_punct(ch)) {
                buf.push(close);
                pos += close.len_utf8();
            }
            emit(&mut out, &mut buf, start, pos);
            start = pos;
            count = 0;
            line_chars = 0;
        }
    }
    emit(&mut out, &mut buf, start, pos);
    out
}
