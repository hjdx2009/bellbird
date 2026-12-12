"""Playback windows. Parse saved logs without starting any process."""

import datetime
import json
import re
import subprocess

from . import REPORTS, report

PACKAGES = ("io.bellbird.tts", "io.legado.app.release")
LINE = re.compile(
    r"^(?P<ts>\d{9,}\.\d+|\d\d-\d\d\s+\d\d:\d\d:\d\d\.\d+)\s+(?P<pid>\d+)\s+\d+\s+[VDIWEF]\s+(?P<tag>[^:]+):\s*(?P<body>.*)"
)
ACTION = re.compile(r"\b(start|pause|flush|stop|play)\b", re.IGNORECASE)
TRACK = re.compile(r"\b(?:track(?:id)?|portId)\s*[#:= ]+\s*(\d+)\b", re.IGNORECASE)
GAIN = re.compile(r"\bgain\s*[:= ]\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
STALL = re.compile(
    r"(?:duration|stall|underrun|for|gap|time)[^\d]{0,16}(\d+(?:\.\d+)?)\s*ms\b",
    re.IGNORECASE,
)


def millis(stamp):
    if ":" in stamp:
        dt = datetime.datetime.strptime("2000-" + stamp, "%Y-%m-%d %H:%M:%S.%f")
        return round((dt - datetime.datetime(2000, 1, 1)).total_seconds() * 1000)
    return round(float(stamp) * 1000)


def parse(lines, pids=None):
    owners = dict(pids or {})
    active = {}
    windows = []
    ambiguous = 0
    for line in lines:
        m = LINE.match(line.strip())
        if not m:
            continue
        ts = millis(m["ts"])
        pid = int(m["pid"])
        tag, body = m["tag"].strip(), m["body"]
        package = next((name for name in PACKAGES if name in body), None)
        if tag == "ActivityManager" and package:
            started = re.search(r"Start proc (\d+):", body)
            if started:
                owners[int(started[1])] = package
        track = TRACK.search(body)
        track = track[1] if track else None
        if tag == "AudioTrack":
            package = package or owners.get(pid)
            event = ACTION.search(body)
            if not package or not event:
                continue
            owners[pid] = package
            action = event[1].lower()
            key = (pid, track)
            if action in {"start", "play"}:
                w = {
                    "package": package,
                    "pid": pid,
                    "track": track,
                    "start_ms": ts,
                    "end_ms": None,
                    "events": [],
                    "underruns": 0,
                    "flinger_visible": False,
                    "known_stall_ms": 0,
                    "unknown_stalls": 0,
                    "zero_gain": False,
                    "startup_ms": None,
                    "first_gain": None,
                    "early_play_suspected": False,
                }
                windows.append(w)
                active[key] = w
            else:
                possible = [
                    k
                    for k in active
                    if k[0] == pid and (track is None or k[1] in (None, track))
                ]
                if len(possible) != 1:
                    # pause often immediately precedes flush/stop
                    for old in reversed(windows):
                        if (
                            old["pid"] == pid
                            and old["end_ms"]
                            and ts - old["end_ms"] < 1000
                            and track in (None, old["track"])
                        ):
                            old["events"].append([ts, action])
                            break
                    continue
                w = active.pop(possible[0])
                w["end_ms"] = ts
            w["events"].append([ts, action])
            continue

        under = tag.startswith("AudioFlinger") and re.search(
            r"\bACTIVE\s+underrun\b", body, re.IGNORECASE
        )
        gain = tag.startswith("AHAL_StreamOut_MI") and GAIN.search(body)
        if not (tag.startswith("AudioFlinger") or gain) or not active:
            continue
        matches = [
            w
            for w in active.values()
            if (not package or package == w["package"])
            and (not track or w["track"] in (None, track))
        ]
        if len(matches) != 1:
            if matches and (under or gain):
                ambiguous += 1
            continue
        w = matches[0]
        if tag.startswith("AudioFlinger"):
            w["flinger_visible"] = True
        if under:
            w["underruns"] += 1
            duration = STALL.search(body)
            ms = float(duration[1]) if duration else None
            if ms is None:
                w["unknown_stalls"] += 1
            else:
                w["known_stall_ms"] += ms
            w["events"].append([ts, "underrun", ms])
        elif gain:
            value = float(gain[1])
            w["events"].append([ts, "gain", value])
            if w["first_gain"] is None:
                w["first_gain"] = value
            if value == 0:
                w["zero_gain"] = True
            if value > 0 and w["startup_ms"] is None:
                w["startup_ms"] = ts - w["start_ms"]
    for w in windows:
        w["stall_ms"] = None if w["unknown_stalls"] else w["known_stall_ms"]
        # A zero gain and an underrun may be logged in either order.
        if w["first_gain"] == 0:
            w["early_play_suspected"] = any(
                e[1] == "underrun"
                and (w["startup_ms"] is None or e[0] - w["start_ms"] <= w["startup_ms"])
                for e in w["events"]
            )
        w["fade_in"] = w["first_gain"] == 0 and w["startup_ms"] is not None
    count = sum(w["underruns"] for w in windows)
    visible = bool(windows) and all(w["flinger_visible"] for w in windows)
    complete = (
        visible and all(w["end_ms"] is not None for w in windows) and not ambiguous
    )
    return {
        "windows": windows,
        "flinger_visible": visible,
        "ambiguous": ambiguous,
        "underruns": count,
        "gate": "FAIL" if count else "PASS" if complete else "UNKNOWN",
    }


def snapshot(cmd):
    ps = subprocess.check_output(
        [*cmd, "shell", "ps", "-A", "-o", "PID,NAME"], text=True
    )
    return {
        int(fields[0]): pkg
        for line in ps.splitlines()
        if len(fields := line.split()) == 2 and fields[0].isdigit()
        for pkg in PACKAGES
        if fields[1].split(":")[0] == pkg
    }


def capture(cmd, seconds):
    if seconds <= 0:
        raise ValueError("live capture duration must be positive")
    REPORTS.mkdir(parents=True, exist_ok=True)
    owners = snapshot(cmd)
    print(
        f"请在 {seconds}s 内分别播放 Bellbird 和阅读，完整播放后停止。请勿并发播放。",
        flush=True,
    )
    path = REPORTS / "playback.log"
    with (
        path.open("wb") as dest,
        subprocess.Popen(
            [
                *cmd,
                "logcat",
                "-T",
                "1",
                "-v",
                "epoch",
                "AudioTrack:V",
                "AudioFlinger:V",
                "AHAL_StreamOut_MI:V",
                "ActivityManager:I",
                "*:S",
            ],
            stdout=dest,
        ) as proc,
    ):
        try:
            proc.wait(seconds)
            raise RuntimeError(f"logcat ended early ({proc.returncode})")
        except subprocess.TimeoutExpired:
            pass
        finally:
            proc.terminate()
    owners.update(snapshot(cmd))
    # Keep a replayable PID mapping and only audio-related lines.
    lines = [
        line
        for line in path.read_text(errors="replace").splitlines()
        if "ActivityManager" not in line or any(p in line for p in PACKAGES)
    ]
    path.with_suffix(".pids.json").write_text(json.dumps(owners))
    path.write_text("\n".join(lines) + "\n")
    return parse(lines, owners)


def save(result):
    lines = [
        "# 实时播放审计",
        "",
        f"ACTIVE underrun {result['underruns']} · {result['gate']} · 歧义事件 {result['ambiguous']}",
        "",
        f"窗口内可见 AudioFlinger 日志 {result['flinger_visible']}。缺少时长字段的欠载不估算总毫秒数。",
        "",
        "|包名|PID|起播到正增益 ms|从零淡入|疑似提前 play|欠载次数|总断流 ms|",
        "|---|---:|---:|---|---|---:|---:|",
    ]
    for w in result["windows"]:
        lines.append(
            f"|{w['package']}|{w['pid']}|{w['startup_ms']}|{w['fade_in']}|{w['early_play_suspected']}|{w['underruns']}|{w['stall_ms']}|"
        )
    report("logcat_audit", result, lines)
    print(lines[2])
