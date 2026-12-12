//! Conservative spoken-form normalization (chapters, dates, clocks, ranges, temperatures,
//! percentages) and protected non-splitting tokens (decimals, versions, identifiers, English titles).

use super::preclean::is_cjk;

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

/// Parses an optional-sign decimal (`[-−]?<whole>(.<frac>)?`) up to `max_whole_digits`.
/// Returns `(consumed_bytes, is_negative, spoken_value)`.
fn parse_signed_decimal(s: &str, max_whole_digits: usize) -> Option<(usize, bool, String)> {
    let unsigned = s.strip_prefix(['-', '−']).unwrap_or(s);
    let is_neg = unsigned.len() != s.len();
    let whole = digits(unsigned);
    if whole.is_empty() || whole.len() > max_whole_digits {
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
    Some((s.len() - tail.len(), is_neg, value))
}

fn strip_temp_unit(s: &str) -> Option<&str> {
    s.strip_prefix("℃").or_else(|| s.strip_prefix("°C"))
}

fn strip_range_sep(s: &str) -> Option<&str> {
    s.strip_prefix('～').or_else(|| s.strip_prefix('~'))
}

/// Recognizes complete temperature and percentage ranges (`10～20℃`, `-5～10℃`, `10℃～20℃`,
/// `10%～20%`, `10～20%`) BEFORE individual numeric tokens so the range meaning (`到`) is preserved.
pub(crate) fn numeric_range(s: &str) -> Option<(usize, String)> {
    let (lhs_len, lhs_neg, lhs_val) = parse_signed_decimal(s, 4)?;
    let after_lhs = &s[lhs_len..];

    // Temperature range: `10～20℃`, `-5～10℃`, `10℃～20℃`.
    let (lhs_has_temp, after_lhs_unit) = match strip_temp_unit(after_lhs) {
        Some(rest) => (true, rest),
        None => (false, after_lhs),
    };
    if let Some(after_sep) = strip_range_sep(after_lhs_unit) {
        if let Some((rhs_len, rhs_neg, rhs_val)) = parse_signed_decimal(after_sep, 3) {
            if let Some(tail) = strip_temp_unit(&after_sep[rhs_len..]) {
                let lhs_sign = if lhs_neg { "零下" } else { "" };
                let rhs_sign = if rhs_neg { "零下" } else { "" };
                let lhs_unit = if lhs_has_temp { "摄氏度" } else { "" };
                return Some((
                    s.len() - tail.len(),
                    format!("{lhs_sign}{lhs_val}{lhs_unit}到{rhs_sign}{rhs_val}摄氏度"),
                ));
            }
        }
    }

    // Percentage range: `10%～20%`, `10～20%`, `-5%～5%`.
    let after_lhs_pct = after_lhs.strip_prefix('%').unwrap_or(after_lhs);
    if let Some(after_sep) = strip_range_sep(after_lhs_pct) {
        if let Some((rhs_len, rhs_neg, rhs_val)) = parse_signed_decimal(after_sep, 4) {
            if let Some(tail) = after_sep[rhs_len..].strip_prefix('%') {
                let lhs_sign = if lhs_neg { "负" } else { "" };
                let rhs_sign = if rhs_neg { "负" } else { "" };
                return Some((
                    s.len() - tail.len(),
                    format!("{lhs_sign}百分之{lhs_val}到{rhs_sign}百分之{rhs_val}"),
                ));
            }
        }
    }

    None
}

pub(crate) fn date(s: &str) -> Option<(usize, String)> {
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

pub(crate) fn clock(s: &str) -> Option<(usize, String)> {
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

pub(crate) fn temperature(s: &str) -> Option<(usize, String)> {
    let (num_len, is_neg, value) = parse_signed_decimal(s, 3)?;
    let tail = strip_temp_unit(&s[num_len..])?;
    let sign = if is_neg { "零下" } else { "" };
    Some((s.len() - tail.len(), format!("{sign}{value}摄氏度")))
}

pub(crate) fn percentage(s: &str) -> Option<(usize, String)> {
    let (num_len, is_neg, value) = parse_signed_decimal(s, 4)?;
    let tail = s[num_len..].strip_prefix('%')?;
    let sign = if is_neg { "负" } else { "" };
    Some((s.len() - tail.len(), format!("{sign}百分之{value}")))
}

fn is_chinese_numeral(c: char) -> bool {
    matches!(
        c,
        '零' | '〇'
            | '一'
            | '二'
            | '两'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
            | '万'
    )
}

/// Up to 12 Chinese numeral characters covers headings such as `第一千二百三十四章 初遇`.
const MAX_CN_CHAPTER_NUMERAL_CHARS: usize = 12;

pub(crate) fn chapter(s: &str) -> Option<(usize, String)> {
    let tail = s.strip_prefix('第')?;
    let n = digits(tail);
    let (num_bytes, spoken_num) = if !n.is_empty() && n.len() <= 4 {
        (n.len(), number(n.parse().ok()?))
    } else {
        let cn_bytes: usize = tail
            .chars()
            .take(MAX_CN_CHAPTER_NUMERAL_CHARS)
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

    let consumed =
        '第'.len_utf8() + num_bytes + unit.len_utf8() + if title_starts_cjk { spaces } else { 0 };
    let comma = if title_starts_cjk { "，" } else { "" };
    Some((consumed, format!("第{spoken_num}{unit}{comma}")))
}

const ENGLISH_TITLES: &[&str] = &[
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "St.", "Rev.", "Gen.", "Capt.", "Lt.",
    "vs.", "etc.", "e.g.", "i.e.",
];

/// Protects decimals (`3.1415`), versions (`v1.2.3`), dotted identifiers (`Node.js`, `ASP.NET`),
/// and common English titles/abbreviations (`Dr. Smith`, `Mr. Darcy`, `e.g.`) from splitting at `.`.
pub(crate) fn protected(s: &str) -> usize {
    for &title in ENGLISH_TITLES {
        if let Some(rest) = s.strip_prefix(title) {
            if rest.is_empty() || rest.starts_with(' ') {
                return title.len();
            }
        }
    }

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

    // Dotted ASCII identifiers (`Node.js`, `ASP.NET`, `main.rs`, `U.S.A.`).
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
