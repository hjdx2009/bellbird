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

mkdir -p "${OUT_DIR}"
# Invalidate any stale PASS artifacts from previous runs immediately before preflight checks.
rm -f "${OUT_DIR}/verify-summary.json" "${OUT_DIR}/verify-summary.md" "${OUT_DIR}/cpu.log" "${OUT_DIR}/npu.log" "${OUT_DIR}/cpu.wav" "${OUT_DIR}/npu.wav"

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
    expected_sha="$(sha256sum < "${local_file}" | awk '{print $1}')"
    "${ADB[@]}" push "${local_file}" "${remote_file}" >/dev/null
    actual_sha="$("${ADB[@]}" shell "sha256sum < '${remote_file}' | awk '{print \$1}'" | tr -d '\r\n')"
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
python3 "${SCRIPT_DIR}/verify_npu_summary.py" "${OUT_DIR}" "${FIXED_TEXT}" "${SKIP_ASR}" "${REPO_ROOT}/tools/eval-bench"

echo "==> Done. Artifacts written to ${OUT_DIR}"
