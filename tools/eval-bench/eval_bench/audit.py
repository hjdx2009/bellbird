"""WAV manifests, paired deltas and reports shared with device ablation."""

import json
import re
from pathlib import Path

from . import ROOT, corpus, report
from .asr import MODEL, BlindASR, read_wav
from .metrics import score_text, summarize, waveform

HISTORY = {
    **{
        f"{version}_{key}_{speed}x.wav": {
            "id": identifier,
            "rate": speed / 100,
            "group": version,
        }
        for version in ("repro", "fixed", "m72")
        for key, identifier in (("autumn", "autumn_letter"), ("rainy", "rainy_alley"))
        if key == "autumn" or version == "fixed"
        for speed in ((100, 125) if version == "repro" else (125, 150))
    },
    "xiaomi15_m7_final_qwen3.wav": {
        "id": "multi_sentence_asym_2",
        "rate": 1,
        "group": "m7_qwen3",
    },
    "xiaomi15_m7_final_voxcpm.wav": {
        "id": "multi_sentence_asym_3",
        "rate": 1,
        "group": "m7_voxcpm",
    },
}


def files(paths):
    if not paths:
        return [ROOT / "target" / name for name in HISTORY]
    return [
        wav
        for path in paths
        for wav in (sorted(path.glob("*.wav")) if path.is_dir() else [path])
    ]


def reference(path, manifest):
    if path.name in manifest:
        obj = manifest[path.name]
        return {"text": obj, "id": path.stem} if isinstance(obj, str) else obj
    if path.name in HISTORY:
        return HISTORY[path.name]
    if path.with_suffix(".txt").is_file():
        return {"text": path.with_suffix(".txt").read_text(), "id": path.stem}
    match = re.fullmatch(r"(.+?)_(\d{3})x", path.stem)
    if match:
        return {"id": match[1], "rate": int(match[2]) / 100}
    return {"id": path.stem}


def score_wav(path, asr, text, numbers="zh"):
    x, sr, clips = read_wav(path)
    blind = asr.recognize(x, sr)
    return dict(
        path=str(path),
        sample_rate=sr,
        asr=blind,
        text=text,
        **score_text(text, blind["text"], numbers),
        **waveform(x, sr, clips),
    )


def pair(rows):
    def key(r):
        return r["id"], r["group"], r["text"]

    bases = {key(r): r for r in rows if r["rate"] == 1}
    for r in rows:
        base = bases.get(key(r))
        r["duration_ratio"] = (
            r["duration_sec"] * r["rate"] / base["duration_sec"] if base else None
        )
        for metric in ("del_count", "del_rate", "pinyin_del_rate"):
            r["delta_" + metric] = r[metric] - base[metric] if base else None


def fmt(v, pattern=".2%"):
    return format(v, pattern) if v is not None else "—"


def table(rows):
    lines = [
        "|样本|配置|倍速|秒|时长比|DEL/N|ΔDEL|头/尾 D|S1 / 后续 D|CER|拼音 D / SER|断裂/削波/点击|模拟欠载|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"|{Path(r['path']).name}|{r['group']}|{r['rate']:.2f}|{r['duration_sec']:.3f}|"
            f"{fmt(r['duration_ratio'], '.3f')}|{r['del_count']}/{r['ref_count']}|{fmt(r['delta_del_count'], '+d')}|"
            f"{r['head_del_count']}/{r['tail_del_count']}|{r['s1_del_count']}/{r['s2n_del_count']}|"
            f"{fmt(r['raw_cer'])}|{r['pinyin_del_count']} / {fmt(r['pinyin_ser'])}|"
            f"{r['internal_dropouts']}/{r['clip_count']}/{r['click_count']}|{r.get('underruns', '—')}|"
        )
    return lines


def summary_line(s):
    return (
        f"DEL {s['del_count']}/{s['ref_count']}，CER {fmt(s['raw_cer'])}，"
        f"PINYIN_DEL {s['pinyin_del_count']} ({fmt(s['pinyin_del_rate'])})，SER {fmt(s['pinyin_ser'])}，"
        f"HEAD {fmt(s['head_del'])}，TAIL {fmt(s['tail_del'])}，"
        f"S1 {fmt(s['s1_del'])}，S2…N {fmt(s['s2n_del'])}，"
        f"断裂 {s['internal_dropouts']}，削波 {s['clip_count']}，离线门禁 {'PASS' if s['audio_gate'] else 'FAIL'}。"
    )


def audit(args):
    recognizer = BlindASR()
    mapping = json.loads(args.manifest.read_text()) if args.manifest else {}
    refs = {row["id"]: row["text"] for row in corpus()}
    rows = []
    for path in files(args.paths):
        meta = reference(path, mapping)
        idx = meta.get("id", path.stem)
        text = meta.get("text", refs.get(idx))
        if not text:
            raise ValueError(
                f"missing reference for {path.name}, use --manifest or a .txt sidecar"
            )
        row = score_wav(path, recognizer, text, args.numbers)
        row.update(
            id=idx,
            group=meta.get("group", str(path.parent)),
            rate=float(meta.get("rate", 1)),
        )
        rows.append(row)
        print(path.name, row["diff"], flush=True)
    pair(rows)
    s = summarize(rows)
    print(summary_line(s))
    lines = [
        "# 历史 WAV 盲测",
        "",
        summary_line(s),
        "",
        "缺少同版本、同文 1× 时 Δ 和时长比留空。仅评估文件内的音频。",
        "",
        *table(rows),
    ]
    for r in rows:
        lines.extend(
            [
                "",
                f"### {Path(r['path']).name}",
                "",
                r["diff"],
                "",
                f"拼音缺失候选 {r['missing_syllables']}",
            ]
        )
    report(
        "wav_audit",
        {"asr": MODEL, "numbers": args.numbers, "summary": s, "rows": rows},
        lines,
    )
    return int(not s["audio_gate"])
