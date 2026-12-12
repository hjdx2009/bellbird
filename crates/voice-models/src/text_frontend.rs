//! Shared audiobook segmentation. Boundaries are measured before spoken-form expansion.
use std::ops::Range;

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

fn cjk(c: char) -> bool {
    ('一'..='鿿').contains(&c)
}

fn clean(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 3);
    let mut newline = false;
    for c in raw.trim().chars() {
        if matches!(c, '\r' | '\n') {
            newline = true;
            continue;
        }
        if newline {
            newline = false;
            if cjk(c) || out.ends_with(cjk) {
                if !out.ends_with(['，', '。', '！', '？', '；', '：', ',', '.', '!', '?']) {
                    out.push('，');
                }
            } else if !out.ends_with(' ') {
                out.push(' ');
            }
        }
        out.push(c);
    }
    if out.ends_with(cjk) {
        out.push('。');
    }
    out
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

fn chapter(s: &str) -> Option<(usize, String)> {
    let tail = s.strip_prefix('第')?;
    let n = digits(tail);
    let unit = tail[n.len()..].chars().next()?;
    if n.len() > 4 || !matches!(unit, '章' | '节' | '回' | '卷') {
        return None;
    }
    Some((
        '第'.len_utf8() + n.len() + unit.len_utf8(),
        format!("第{}{unit}", number(n.parse().ok()?)),
    ))
}

/// Recognize ASCII web links, dotted versions and decimals at token starts.
/// Leave sentence-final punctuation outside the protected span.
fn protected(s: &str) -> usize {
    // Bound speculative host lookahead, even on long hyphenated input.
    let host_len = s
        .bytes()
        .take(254)
        .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'))
        .count();
    let host = s[..host_len].trim_end_matches('.');
    let domain = host.rsplit_once('.').is_some_and(|(left, tld)| {
        !left.is_empty()
            && left
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'))
            && tld.len() >= 2
            && tld.bytes().all(|b| b.is_ascii_alphabetic())
    });
    if domain
        || s.get(..7)
            .is_some_and(|x| x.eq_ignore_ascii_case("http://"))
        || s.get(..8)
            .is_some_and(|x| x.eq_ignore_ascii_case("https://"))
    {
        let token = s
            .split(|c: char| {
                !c.is_ascii_graphic() || matches!(c, '"' | '<' | '>' | '(' | ')' | '[' | ']' | ',')
            })
            .next()
            .unwrap_or("");
        let token = token.trim_end_matches(['.', '!', '?', ';', '\'']);
        return token.len();
    }
    let version = s.strip_prefix(['v', 'V']).unwrap_or(s);
    let first = digits(version);
    if first.is_empty() {
        return 0;
    }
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
        s.len() - tail.len()
    } else {
        0
    }
}

pub(crate) fn split_with_ranges(text: &str) -> Vec<Sentence> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let (mut start, mut pos, mut count) = (0, 0, 0);
    let chinese = text.contains(cjk);
    let emit = |out: &mut Vec<Sentence>, buf: &mut String, source| {
        let spoken = clean(buf);
        if !spoken.is_empty() {
            out.push(Sentence { source, spoken });
        }
        buf.clear();
    };
    while pos < text.len() {
        let s = &text[pos..];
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
                .or_else(|| (chinese && !ratio).then(|| clock(s)).flatten()),
            '-' | '−' if boundary => temperature(s),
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
            emit(&mut out, &mut buf, start..pos);
            start = pos;
            count = 0;
        }
        if let Some((_, spoken)) = reading {
            buf.push_str(&spoken);
        } else {
            buf.push_str(&s[..len]);
        }
        count += width;
        pos += len;
        if count >= 64
            || (count >= 10 && matches!(c, '。' | '！' | '？' | '；' | '.' | '!' | '?' | '\n'))
            || (count >= 42 && matches!(c, '，' | ',' | '：' | ':'))
        {
            while let Some(
                close @ ('。' | '；' | '”' | '’' | '」' | '』' | '》' | '）' | '"' | '\'' | '！'
                | '？' | '!' | '?'),
            ) = text[pos..].chars().next()
            {
                buf.push(close);
                pos += close.len_utf8();
            }
            emit(&mut out, &mut buf, start..pos);
            start = pos;
            count = 0;
        }
    }
    emit(&mut out, &mut buf, start..pos);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_prose_and_lyrics() {
        assert!(split_sentences(" \r\n ").is_empty());
        assert_eq!(split_sentences("山风\r\n明月"), ["山风，明月。"]);
        assert_eq!(split_sentences("abc\ndef"), ["abc def"]);
        assert_eq!(
            split_sentences("夜色如墨，风穿过青石长街。远处的灯笼在雨雾里轻轻摇晃！"),
            ["夜色如墨，风穿过青石长街。", "远处的灯笼在雨雾里轻轻摇晃！"]
        );
        assert_eq!(
            split_sentences(&"山".repeat(65)),
            [format!("{}。", "山".repeat(64)), "山。".into()]
        );
    }

    #[test]
    fn keeps_closing_quotes() {
        assert_eq!(
            split_sentences("“老板，最后一班车几点开？！”少年问。"),
            ["“老板，最后一班车几点开？！”", "少年问。"]
        );
    }

    #[test]
    fn protects_dots_and_links() {
        let exact = format!("{}3.14。", "甲".repeat(60));
        assert_eq!(split_sentences(&exact), [exact]);
        for token in [
            "3.1415",
            "v1.2.3",
            "https://example.org/v2.3?q=1.2&k=4",
            "www.example.com/path",
            "a.example.net",
        ] {
            let text = format!("{}{}，再见。", "甲".repeat(62), token);
            let parts = split_sentences(&text);
            assert!(parts.iter().any(|s| s.contains(token)), "{parts:?}");
        }
        assert_eq!(
            split_sentences("请访问https://example.org/a?x=1.2.下一句。"),
            ["请访问https://example.org/a?x=1.2.", "下一句。"]
        );
    }

    #[test]
    fn spoken_forms() {
        assert_eq!(
            split_sentences("今天是2026年12月12日，上午8点05分。"),
            ["今天是二零二六年十二月十二日，上午八点零五分。"]
        );
        assert_eq!(
            split_sentences("第1010章，08:00气温：-3.05℃。"),
            ["第一千零一十章，八点整气温：零下三点零五摄氏度。"]
        );
        assert_eq!(
            split_sentences("时间：23:59，气温36.5°C。"),
            ["时间：二十三点五十九分，气温三十六点五摄氏度。"]
        );
        assert_eq!(
            split_sentences("切到1.5倍速，再听第12章的第3段。"),
            ["切到1.5倍速，再听第十二章的第3段。"]
        );
    }

    #[test]
    fn ambiguous_and_invalid_numbers() {
        for text in [
            "2023年2月29日。",
            "1900年2月29日。",
            "时间25:99。",
            "比分12:15。",
            "时间12:30:45。",
            "B2层A区007。",
            "At 08:05.",
            "第12345章。",
        ] {
            assert_eq!(split_sentences(text), [text]);
        }
    }

    #[test]
    fn original_byte_ranges_survive_expansion() {
        let first = " 🏔“日期是2000年02月29日。”";
        let second = "第12节";
        let input = format!("{first}{second}");
        let parts = split_with_ranges(&input);
        assert_eq!(parts.len(), 2);
        assert_eq!(&input[parts[0].source.clone()], first);
        assert_eq!(&input[parts[1].source.clone()], second);
        assert_eq!(parts[0].spoken, "🏔“日期是二零零零年二月二十九日。”");
        assert_eq!(parts[1].spoken, "第十二节。");
    }
}
