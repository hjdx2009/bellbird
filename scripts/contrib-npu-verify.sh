#!/usr/bin/env bash
set -euo pipefail

# Level 1 Community NPU Verification Script (`scripts/contrib-npu-verify.sh`).
#
# Runs on a connected Android arm64-v8a device over ADB and produces a reproducible
# PR-ready verification summary comparing CPU baseline vs NPU plugin on a fixed corpus:
#   - Hardware & sandbox probe report (`voice-cli probe-device`)
#   - TTFA, RTF, Peak RSS (CPU vs NPU)
#   - Waveform SNR (dB) between NPU and CPU baseline
#   - Optional SenseVoice ASR CER (when `tools/eval-bench` + ASR weights are available)
#
# Usage:
#   scripts/contrib-npu-verify.sh \
#     --qtts /path/to/voxcpm2.qtts \
#     --plugin-dir /path/to/plugin_and_graphs_dir \
#     [--adb-serial <serial>] \
#     [--out-dir ./npu-verify-out] \
#     [--skip-asr]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

QTTS_PATH=""
PLUGIN_DIR=""
ADB_SERIAL=""
OUT_DIR="${REPO_ROOT}/target/contrib-npu-verify"
SKIP_ASR=0
REMOTE_DIR="/data/local/tmp/bellbird-contrib-verify"
FIXED_TEXT="夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。他停下脚步，抬头望向黑沉沉的屋檐，心里忽然升起一丝不安。"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --qtts) QTTS_PATH="$2"; shift 2 ;;
        --plugin-dir) PLUGIN_DIR="$2"; shift 2 ;;
        --adb-serial) ADB_SERIAL="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --skip-asr) SKIP_ASR=1; shift ;;
        -h|--help)
            sed -n '3,22p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${QTTS_PATH}" || ! -f "${QTTS_PATH}" ]]; then
    echo "ERROR: --qtts <file.qtts> is required and must exist." >&2
    exit 2
fi
if [[ -z "${PLUGIN_DIR}" || ! -d "${PLUGIN_DIR}" ]]; then
    echo "ERROR: --plugin-dir <dir> is required and must be a directory." >&2
    exit 2
fi

ADB=(adb)
if [[ -n "${ADB_SERIAL}" ]]; then
    ADB=(adb -s "${ADB_SERIAL}")
fi

if [[ "$("${ADB[@]}" get-state 2>/dev/null || true)" != "device" ]]; then
    echo "ERROR: No authorized ADB device found. Specify --adb-serial if multiple devices are attached." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
CLI_BIN="${REPO_ROOT}/target/android-dist/arm64-v8a/voice-cli"
if [[ ! -x "${CLI_BIN}" ]]; then
    echo "==> Building Android arm64-v8a voice-cli (kleidiai-backend)..."
    VOICE_BACKEND=kleidiai-backend bash "${REPO_ROOT}/scripts/build-android.sh"
fi

echo "==> [1/5] Pushing voice-cli, model, and plugin bundle to ${REMOTE_DIR}"
"${ADB[@]}" shell "mkdir -p '${REMOTE_DIR}/repack' '${REMOTE_DIR}/plugin'"
"${ADB[@]}" push "${CLI_BIN}" "${REMOTE_DIR}/voice-cli" >/dev/null
"${ADB[@]}" shell "chmod 755 '${REMOTE_DIR}/voice-cli'"

MODEL_NAME="$(basename "${QTTS_PATH}")"
LOCAL_SHA="$(sha256sum "${QTTS_PATH}" | awk '{print $1}')"
REMOTE_SHA="$("${ADB[@]}" shell "if [ -f '${REMOTE_DIR}/${MODEL_NAME}' ]; then sha256sum '${REMOTE_DIR}/${MODEL_NAME}' | awk '{print \$1}'; fi" | tr -d '\r')"
if [[ "${REMOTE_SHA}" != "${LOCAL_SHA}" ]]; then
    "${ADB[@]}" push "${QTTS_PATH}" "${REMOTE_DIR}/${MODEL_NAME}.part" >/dev/null
    "${ADB[@]}" shell "mv '${REMOTE_DIR}/${MODEL_NAME}.part' '${REMOTE_DIR}/${MODEL_NAME}'"
fi

"${ADB[@]}" push "${PLUGIN_DIR}/." "${REMOTE_DIR}/plugin/" >/dev/null

echo "==> [2/5] Collecting device hardware report (shell)"
"${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' probe-device --json" > "${OUT_DIR}/device-report-shell.json"
"${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' probe-device --markdown --skip-bench" > "${OUT_DIR}/device-report-shell.md"

echo "==> [3/5] Running CPU baseline on fixed corpus"
"${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' synth \
    --qtts '${REMOTE_DIR}/${MODEL_NAME}' \
    --repack-dir '${REMOTE_DIR}/repack' \
    --text '${FIXED_TEXT}' \
    --out '${REMOTE_DIR}/cpu.wav'" | tee "${OUT_DIR}/cpu.log"
"${ADB[@]}" pull "${REMOTE_DIR}/cpu.wav" "${OUT_DIR}/cpu.wav" >/dev/null

echo "==> [4/5] Running NPU plugin on fixed corpus"
"${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' synth \
    --qtts '${REMOTE_DIR}/${MODEL_NAME}' \
    --repack-dir '${REMOTE_DIR}/repack' \
    --plugin-dir '${REMOTE_DIR}/plugin' \
    --text '${FIXED_TEXT}' \
    --out '${REMOTE_DIR}/npu.wav'" | tee "${OUT_DIR}/npu.log"
"${ADB[@]}" pull "${REMOTE_DIR}/npu.wav" "${OUT_DIR}/npu.wav" >/dev/null

echo "==> [5/5] Computing SNR vs CPU & optional SenseVoice CER"
python3 - "${OUT_DIR}" "${FIXED_TEXT}" "${SKIP_ASR}" "${REPO_ROOT}/tools/eval-bench" <<'PY'
import json
import math
import re
import struct
import sys
import wave
from pathlib import Path

out_dir = Path(sys.argv[1])
ref_text = sys.argv[2]
skip_asr = int(sys.argv[3]) != 0
eval_bench_dir = Path(sys.argv[4])

def read_wav_f32(path: Path) -> list[float]:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    n = len(raw) // 2
    samples = struct.unpack(f"<{n}h", raw)
    return [s / 32768.0 for s in samples]

def compute_snr_db(ref: list[float], cand: list[float]) -> float | None:
    n = min(len(ref), len(cand))
    if n == 0:
        return None
    sig = sum(x * x for x in ref[:n])
    err = sum((ref[i] - cand[i]) ** 2 for i in range(n))
    if sig <= 1e-12:
        return None
    if err <= 1e-15:
        return 120.0
    return 10.0 * math.log10(sig / err)

def parse_metrics(log_text: str) -> dict[str, str]:
    out = {}
    for key in ("ttfa_ms", "rtf", "peak_rss_mb", "wall_ms", "audio_sec"):
        m = re.search(rf"{key}=([0-9.]+)", log_text)
        if m:
            out[key] = m.group(1)
    return out

cpu_log = (out_dir / "cpu.log").read_text(encoding="utf-8", errors="replace")
npu_log = (out_dir / "npu.log").read_text(encoding="utf-8", errors="replace")
cpu_m = parse_metrics(cpu_log)
npu_m = parse_metrics(npu_log)
snr_db = compute_snr_db(read_wav_f32(out_dir / "cpu.wav"), read_wav_f32(out_dir / "npu.wav"))

cer_cpu = "skipped"
cer_npu = "skipped"
if not skip_asr and (eval_bench_dir / "eval_bench" / "asr.py").is_file():
    try:
        sys.path.insert(0, str(eval_bench_dir))
        from eval_bench.asr import compute_cer, transcribe_wav  # type: ignore
        cer_cpu = f"{compute_cer(ref_text, transcribe_wav(out_dir / 'cpu.wav')):.4f}"
        cer_npu = f"{compute_cer(ref_text, transcribe_wav(out_dir / 'npu.wav')):.4f}"
    except Exception as exc:
        cer_cpu = f"unavailable ({type(exc).__name__})"
        cer_npu = f"unavailable ({type(exc).__name__})"

summary = {
    "cpu": cpu_m,
    "npu": npu_m,
    "snr_vs_cpu_db": round(snr_db, 2) if snr_db is not None else None,
    "sensevoice_cer_cpu": cer_cpu,
    "sensevoice_cer_npu": cer_npu,
}
(out_dir / "verify-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

md = f"""### Bellbird Level 1 NPU Verification Summary

| Metric | CPU Baseline | NPU Plugin |
| :--- | :---: | :---: |
| TTFA (ms) | {cpu_m.get('ttfa_ms', 'N/A')} | {npu_m.get('ttfa_ms', 'N/A')} |
| RTF | {cpu_m.get('rtf', 'N/A')} | {npu_m.get('rtf', 'N/A')} |
| Peak RSS (MB) | {cpu_m.get('peak_rss_mb', 'N/A')} | {npu_m.get('peak_rss_mb', 'N/A')} |
| SenseVoice CER | {cer_cpu} | {cer_npu} |
| Waveform SNR vs CPU (dB) | — | {summary['snr_vs_cpu_db']} |
"""
(out_dir / "verify-summary.md").write_text(md, encoding="utf-8")
print(md)
PY

echo "==> Done. Artifacts written to ${OUT_DIR}"
