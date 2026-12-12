"""Reference-based metrics. Blind recognition is completed before alignment."""

import math
import re
import unicodedata

import cn2an
import numpy as np
from pypinyin import lazy_pinyin


def normalize(text, numbers="zh"):
    text = unicodedata.normalize("NFKC", text).casefold()
    if numbers == "zh":
        # Year and zero-padded identifiers are read digit by digit.
        def spoken(match):
            value = match[0]
            if "." not in value and (
                value.startswith("0")
                or (len(value) == 4 and text[match.end() :].startswith("年"))
                or len(value) > 16
            ):
                return "".join("零一二三四五六七八九"[int(d)] for d in value)
            return cn2an.an2cn(value)

        text = re.sub(r"[0-9]+(?:\.[0-9]+)?", spoken, text).replace("〇", "零")
    elif numbers == "arabic":
        text = cn2an.transform(text, "cn2an")
    elif numbers != "keep":
        raise ValueError(numbers)
    return "".join(ch for ch in text if ch.isalnum())


def sentences(text, numbers="zh"):
    # Human sentence boundaries, including bare lines. Keep decimal points.
    parts = re.split(r"[。；！？!?;\r\n]+|(?<!\d)\.|\.(?!\d)", text)
    return [s for p in parts if (s := normalize(p, numbers))]


def align(ref, hyp):
    """Unit-cost Levenshtein. Backtrack diagonals first, then deletions."""
    cost = [list(range(len(hyp) + 1))]
    for i, a in enumerate(ref, 1):
        prev = cost[-1]
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(prev[j - 1] + (a != b), prev[j] + 1, row[-1] + 1))
        cost.append(row)
    i, j = len(ref), len(hyp)
    ops = []
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            ops.append(("=" if ref[i] == hyp[j] else "S", i, j))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            ops.append(("D", i, j))
        else:
            j -= 1
            ops.append(("I", i, j))
    return ops[::-1]


def phonemes(text):
    # pypinyin leaves English runs untouched. Split them into individual characters.
    result = lazy_pinyin(text, errors=list)
    if len(result) != len(text):
        raise ValueError(f"unaligned pinyin for {text!r}")
    return result


def rate(count, n):
    return count / n if n else None


def score_text(ref, hyp, numbers="zh"):
    parts = sentences(ref, numbers)
    a, b = "".join(parts), normalize(hyp, numbers)
    if not a:
        raise ValueError("empty reference")
    ops = align(a, b)
    deleted = {i for op, i, j in ops if op == "D"}
    sub = sum(op == "S" for op, i, j in ops)
    ins = sum(op == "I" for op, i, j in ops)
    diff = []
    for op, i, j in ops:
        if op == "=":
            diff.append(a[i])
        elif op == "D":
            diff.append(f"[-{a[i]}]")
        elif op == "I":
            diff.append(f"[+{b[j]}]")
        else:
            diff.append(f"[{a[i]}→{b[j]}]")
    pa, pb = phonemes(a), phonemes(b)
    p_ops = align(pa, pb)
    missing = [
        {"index": i, "char": a[i], "syllable": pa[i], "hyp_boundary": j}
        for op, i, j in p_ops
        if op == "D"
    ]
    n = len(a)
    p_errors = sum(op != "=" for op, i, j in p_ops)
    out = {
        "reference": a,
        "hypothesis": b,
        "ref_count": n,
        "del_count": len(deleted),
        "del_rate": len(deleted) / n,
        "sub_count": sub,
        "ins_count": ins,
        "raw_cer": (len(deleted) + sub + ins) / n,
        "diff": "".join(diff),
        "pinyin_del_count": len(missing),
        "pinyin_del_rate": len(missing) / n,
        "pinyin_error_count": p_errors,
        "pinyin_ser": p_errors / n,
        "missing_syllables": missing,
    }
    heads, tails = set(), set()
    start = 0
    for s in parts:
        end = start + len(s)
        heads.update(range(start, min(start + 3, end)))
        tails.update(range(max(start, end - 3), end))
        start = end
    for key, positions in (
        ("head", heads),
        ("tail", tails),
        ("s1", set(range(len(parts[0])))),
        ("s2n", set(range(len(parts[0]), n))),
    ):
        d = len(positions & deleted)
        out[key + "_count"] = len(positions)
        out[key + "_del_count"] = d
        out[key + "_del"] = rate(d, len(positions))
    return out


def waveform(samples, sr, clips=None):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not len(x) or sr <= 0 or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty mono audio")
    peak = float(np.max(np.abs(x)))
    active = np.flatnonzero(np.abs(x) > 10 ** (-50 / 20))
    first, last = (int(active[0]), int(active[-1]) + 1) if active.size else (len(x), 0)
    changes = np.diff(np.r_[False, x == 0, False].astype(np.int8))
    gaps = [
        {
            "start_ms": round(int(i) * 1000 / sr, 3),
            "duration_ms": round(int(j - i) * 1000 / sr, 3),
        }
        for i, j in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
        if i >= first and j <= last and int(j - i) * 1000 > 350 * sr
    ]
    # Isolated impulses with opposite large steps on both sides.
    dx = np.diff(x)
    clicks = (dx[:-1] * dx[1:] < 0) & (np.minimum(abs(dx[:-1]), abs(dx[1:])) > 0.5)
    return {
        "duration_sec": len(x) / sr,
        "leading_silence_ms": first * 1000 / sr,
        "trailing_silence_ms": (len(x) - last) * 1000 / sr,
        "internal_dropouts": len(gaps),
        "dropout_intervals": gaps,
        "peak_dbfs": 20 * math.log10(peak) if peak else None,
        "clip_count": int(np.count_nonzero((x >= 32767 / 32768) | (x <= -1)))
        if clips is None
        else clips,
        "click_count": int(clicks.sum()),
    }


def summarize(rows):
    if not rows:
        raise ValueError("no scored samples")
    out = {
        key: sum(row[key] for row in rows)
        for key in rows[0]
        if (key.endswith("_count") and not key.startswith("delta_"))
        or key == "internal_dropouts"
    }
    for prefix in ("head", "tail", "s1", "s2n"):
        out[prefix + "_del"] = rate(out[prefix + "_del_count"], out[prefix + "_count"])
    n = out["ref_count"]
    out["del_rate"] = out["del_count"] / n
    out["pinyin_del_rate"] = out["pinyin_del_count"] / n
    out["pinyin_ser"] = out["pinyin_error_count"] / n
    out["raw_cer"] = (out["del_count"] + out["sub_count"] + out["ins_count"]) / n
    out["audio_gate"] = all(
        (
            out["pinyin_del_rate"] <= 0.005,
            out["head_del"] == 0,
            out["s1_del"] <= 0.005,
            out["internal_dropouts"] == 0,
            out["clip_count"] == 0,
        )
    )
    return out
