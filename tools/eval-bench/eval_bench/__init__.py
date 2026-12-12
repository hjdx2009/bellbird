"""Local blind speech evaluation. All generated data stays under target/."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "target/eval-reports"
MODELS = ROOT / "target/models"
QWEN = "qwen3_tts_1.7b_customvoice.qtts"
VOX = "voxcpm_1.5.qtts"


def corpus():
    return json.loads(
        Path(__file__).with_name("corpus.json").read_text(encoding="utf8")
    )


def report(name, data, lines):
    REPORTS.mkdir(parents=True, exist_ok=True)
    for ext, content in (
        ("json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)),
        ("md", "\n".join(lines)),
    ):
        dest = REPORTS / f"{name}.{ext}"
        temp = dest.with_suffix(f".{ext}.tmp")
        temp.write_text(content + "\n", encoding="utf8")
        temp.replace(dest)
        print(dest)
