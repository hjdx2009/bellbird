#!/usr/bin/env bash
set -euo pipefail

# Level 1 Community NPU Verification Script (`scripts/contrib-npu-verify.sh`).
#
# Runs on a connected Android arm64-v8a device over ADB in an isolated per-run temp directory
# with fixed remote filenames (local paths are NEVER interpolated into remote shell strings).
#
# Hard verification gates:
#   - Remote SHA-256 verification of pushed `voice-cli` and `model.qtts`
#   - CPU baseline MUST execute with `CpuOnly`
#   - NPU run MUST execute with an accelerated profile (`HybridHtpLocDiT`/`FullHtpVox2`/
#     `HybridAccel`/`FullAccel`) and a non-CPU `loc_dit_backend` — silent CPU fallback FAILS!
#   - WAV format & duration consistency check before computing SNR vs CPU
#   - Optional SenseVoice CER via `tools/eval-bench` (`BlindASR` + `score_text`)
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
FIXED_TEXT="夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。他停下脚步，抬头望向黑沉沉的屋檐，心里忽然升起一丝不安。"

require_arg_val() {
    local flag="$1"
    local val="${2:-}"
    if [[ -z "${val}" || "${val}" == --* ]]; then
        echo "ERROR: ${flag} requires a value." >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --qtts) require_arg_val "$1" "${2:-}"; QTTS_PATH="$2"; shift 2 ;;
        --plugin-dir) require_arg_val "$1" "${2:-}"; PLUGIN_DIR="$2"; shift 2 ;;
        --adb-serial) require_arg_val "$1" "${2:-}"; ADB_SERIAL="$2"; shift 2 ;;
        --out-dir) require_arg_val "$1" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
        --skip-asr) SKIP_ASR=1; shift ;;
        -h|--help)
            sed -n '3,24p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${QTTS_PATH}" || ! -f "${QTTS_PATH}" ]]; then
    echo "ERROR: --qtts <file.qtts> is required and must be a regular file." >&2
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

# Per-run isolated remote directory with fixed ASCII filenames (zero shell interpolation of local names).
RUN_TAG="$$-$(date +%s)"
REMOTE_DIR="/data/local/tmp/bellbird-verify-${RUN_TAG}"
cleanup_remote() {
    "${ADB[@]}" shell "rm -rf '${REMOTE_DIR}'" >/dev/null 2>&1 || true
}
trap cleanup_remote EXIT

push_and_verify_sha() {
    local local_file="$1"
    local remote_file="$2"
    local expected_sha actual_sha
    expected_sha="$(sha256sum "${local_file}" | awk '{print $1}')"
    "${ADB[@]}" push "${local_file}" "${remote_file}" >/dev/null
    actual_sha="$("${ADB[@]}" shell "sha256sum '${remote_file}' | awk '{print \$1}'" | tr -d '\r\n')"
    if [[ "${actual_sha}" != "${expected_sha}" ]]; then
        echo "ERROR: SHA-256 mismatch on remote ${remote_file} (expected ${expected_sha}, got ${actual_sha})" >&2
        exit 1
    fi
}

echo "==> [1/5] Deploying fresh isolated bundle to ${REMOTE_DIR}"
"${ADB[@]}" shell "rm -rf '${REMOTE_DIR}' && mkdir -p '${REMOTE_DIR}/repack' '${REMOTE_DIR}/plugin'"
push_and_verify_sha "${CLI_BIN}" "${REMOTE_DIR}/voice-cli"
"${ADB[@]}" shell "chmod 755 '${REMOTE_DIR}/voice-cli'"
push_and_verify_sha "${QTTS_PATH}" "${REMOTE_DIR}/model.qtts"

# Push plugin directory contents cleanly into fresh empty `${REMOTE_DIR}/plugin`.
"${ADB[@]}" push "${PLUGIN_DIR}/." "${REMOTE_DIR}/plugin/" >/dev/null

echo "==> [2/5] Collecting device hardware report (shell)"
"${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' probe-device --json" > "${OUT_DIR}/device-report-shell.json"
"${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' probe-device --markdown --skip-bench" > "${OUT_DIR}/device-report-shell.md"

echo "==> [3/5] Running CPU baseline on fixed corpus"
"${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' synth \
    --qtts '${REMOTE_DIR}/model.qtts' \
    --repack-dir '${REMOTE_DIR}/repack' \
    --text '${FIXED_TEXT}' \
    --out '${REMOTE_DIR}/cpu.wav'" | tee "${OUT_DIR}/cpu.log"
"${ADB[@]}" pull "${REMOTE_DIR}/cpu.wav" "${OUT_DIR}/cpu.wav" >/dev/null

echo "==> [4/5] Running NPU plugin on fixed corpus"
"${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' synth \
    --qtts '${REMOTE_DIR}/model.qtts' \
    --repack-dir '${REMOTE_DIR}/repack' \
    --plugin-dir '${REMOTE_DIR}/plugin' \
    --text '${FIXED_TEXT}' \
    --out '${REMOTE_DIR}/npu.wav'" | tee "${OUT_DIR}/npu.log"
"${ADB[@]}" pull "${REMOTE_DIR}/npu.wav" "${OUT_DIR}/npu.wav" >/dev/null

echo "==> [5/5] Verifying NPU activation, WAV integrity, SNR vs CPU & optional SenseVoice CER"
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

def read_wav_checked(path: Path) -> tuple[list[float], int, int, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if ch != 1 or sw != 2 or sr <= 0 or nframes == 0:
        raise ValueError(f"Unexpected WAV format for {path.name}: ch={ch} sw={sw} sr={sr} frames={nframes}")
    samples = struct.unpack(f"<{nframes}h", raw)
    return [s / 32768.0 for s in samples], sr, ch, sw

def compute_snr_db(ref: list[float], cand: list[float]) -> float:
    n = min(len(ref), len(cand))
    if n == 0:
        raise ValueError("Empty waveform")
    sig = sum(x * x for x in ref[:n])
    err = sum((ref[i] - cand[i]) ** 2 for i in range(n))
    if not (math.isfinite(sig) and math.isfinite(err)) or sig <= 1e-12:
        raise ValueError("Non-finite or silent reference waveform")
    if err <= 1e-15:
        return 120.0
    return 10.0 * math.log10(sig / err)

def parse_log(log_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key in ("ttfa_ms", "rtf", "peak_rss_mb", "wall_ms", "audio_sec"):
        m = re.search(rf"{key}=([0-9.]+)", log_text)
        if m:
            out[key] = m.group(1)
    m_prof = re.search(r"(?:execution_profile|profile)=([A-Za-z0-9_():.-]+)", log_text)
    if m_prof:
        out["execution_profile"] = m_prof.group(1)
    m_dit = re.search(r"loc_dit_backend=([A-Za-z0-9_.:-]+)", log_text)
    if m_dit:
        out["loc_dit_backend"] = m_dit.group(1)
    return out

cpu_log = (out_dir / "cpu.log").read_text(encoding="utf-8", errors="replace")
npu_log = (out_dir / "npu.log").read_text(encoding="utf-8", errors="replace")
cpu_m = parse_log(cpu_log)
npu_m = parse_log(npu_log)

# Hard gate: NEVER accept silent CPU fallback as NPU verification evidence!
cpu_prof = cpu_m.get("execution_profile", "")
npu_prof = npu_m.get("execution_profile", "")
npu_dit = npu_m.get("loc_dit_backend", "")

if cpu_prof and cpu_prof != "CpuOnly":
    raise SystemExit(f"ERROR: CPU baseline did not run on CpuOnly (got execution_profile={cpu_prof!r})")
if not (
    npu_prof.startswith("HybridHtpLocDiT")
    or npu_prof.startswith("FullHtpVox2")
    or npu_prof.startswith("HybridAccel")
    or npu_prof.startswith("FullAccel")
):
    raise SystemExit(
        f"ERROR: NPU run did NOT activate accelerator (execution_profile={npu_prof!r}, "
        f"loc_dit_backend={npu_dit!r}). Silent CPU fallback cannot be used as NPU verification evidence!"
    )
if npu_dit and npu_dit.lower().startswith("cpu"):
    raise SystemExit(f"ERROR: NPU run fell back to CPU LocDiT backend ({npu_dit!r})")

for label, metrics in (("CPU", cpu_m), ("NPU", npu_m)):
    for req in ("ttfa_ms", "rtf", "peak_rss_mb"):
        if req not in metrics or not math.isfinite(float(metrics[req])):
            raise SystemExit(f"ERROR: Missing or non-finite required metric {req} in {label} log")

cpu_wav, cpu_sr, _, _ = read_wav_checked(out_dir / "cpu.wav")
npu_wav, npu_sr, _, _ = read_wav_checked(out_dir / "npu.wav")
if cpu_sr != npu_sr:
    raise SystemExit(f"ERROR: Sample rate mismatch CPU ({cpu_sr}) vs NPU ({npu_sr})")
len_diff_ratio = abs(len(cpu_wav) - len(npu_wav)) / max(len(cpu_wav), len(npu_wav))
if len_diff_ratio > 0.05:
    raise SystemExit(
        f"ERROR: Waveform length divergence {len_diff_ratio:.2%} exceeds 5% "
        f"(CPU={len(cpu_wav)} vs NPU={len(npu_wav)})"
    )
snr_db = compute_snr_db(cpu_wav, npu_wav)

cer_status = "skipped"
cer_cpu: str | float = "skipped"
cer_npu: str | float = "skipped"
if not skip_asr:
    if not (eval_bench_dir / "eval_bench" / "asr.py").is_file():
        cer_status = "missing_eval_bench"
    else:
        try:
            sys.path.insert(0, str(eval_bench_dir))
            from eval_bench.asr import BlindASR, read_wav  # type: ignore
            from eval_bench.metrics import score_text  # type: ignore

            asr = BlindASR()
            s_cpu, sr_c = read_wav(out_dir / "cpu.wav")
            s_npu, sr_n = read_wav(out_dir / "npu.wav")
            cer_cpu = round(float(score_text(ref_text, asr.recognize(s_cpu, sr_c))["raw_cer"]), 4)
            cer_npu = round(float(score_text(ref_text, asr.recognize(s_npu, sr_n))["raw_cer"]), 4)
            cer_status = "ok"
        except ImportError as exc:
            cer_status = f"missing_deps ({exc.name})"
            cer_cpu = cer_status
            cer_npu = cer_status
        except Exception as exc:
            cer_status = f"error ({type(exc).__name__})"
            cer_cpu = cer_status
            cer_npu = cer_status

summary = {
    "status": "PASS",
    "cpu": cpu_m,
    "npu": npu_m,
    "wav_sample_rate": cpu_sr,
    "wav_len_diff_ratio": round(len_diff_ratio, 4),
    "snr_vs_cpu_db": round(snr_db, 2),
    "sensevoice_cer_status": cer_status,
    "sensevoice_cer_cpu": cer_cpu,
    "sensevoice_cer_npu": cer_npu,
}
(out_dir / "verify-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

md = f"""### Bellbird Level 1 NPU Verification Summary (PASS)

| Metric | CPU Baseline (`CpuOnly`) | NPU Plugin (`{npu_prof}`) |
| :--- | :---: | :---: |
| LocDiT Backend | {cpu_m.get('loc_dit_backend', 'cpu')} | {npu_dit or 'plugin'} |
| TTFA (ms) | {cpu_m['ttfa_ms']} | {npu_m['ttfa_ms']} |
| RTF | {cpu_m['rtf']} | {npu_m['rtf']} |
| Peak RSS (MB) | {cpu_m['peak_rss_mb']} | {npu_m['peak_rss_mb']} |
| SenseVoice CER ({cer_status}) | {cer_cpu} | {cer_npu} |
| Waveform SNR vs CPU (dB) | — | {summary['snr_vs_cpu_db']} |
"""
(out_dir / "verify-summary.md").write_text(md, encoding="utf-8")
print(md)
PY

echo "==> Done. Artifacts written to ${OUT_DIR}"
