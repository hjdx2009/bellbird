#!/usr/bin/env bash
set -euo pipefail

# AI-friendly, strictly sanitized ADB helper for Bellbird device onboarding.
#
# Subcommands:
#   check [--adb-serial <id>]
#       Check whether `adb` is installed and inspect connected device state.
#   install-detect <Bellbird-Detect.apk> [--adb-serial <id>]
#       Install `Bellbird-Detect.apk` and launch `io.bellbird.detect/.MainActivity`.
#       If OEM blocks USB install (`INSTALL_FAILED_USER_RESTRICTED`), pushes the APK
#       to `/sdcard/Download/Bellbird-Detect.apk` for manual tap-to-install without
#       bypassing any OS/OEM restriction.
#   quick-info [--adb-serial <id>]
#       Collect strictly whitelisted, zero-PII device/SoC/FastRPC pre-check fields
#       over `adb shell` (never reads IMEI, Android ID, serial, or MAC).
#   run-cli-probe [--adb-serial <id>] [--json] [--cli <path/to/voice-cli>]
#       Push Android arm64-v8a `voice-cli` to an isolated `/data/local/tmp/bellbird-probe-*`
#       directory, run `probe-device`, and clean up automatically on exit.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    sed -n '4,19p' "$0" | sed 's/^# \{0,1\}//'
}

require_arg_val() {
    local flag="$1"
    local val="${2:-}"
    if [[ -z "${val}" || "${val}" == --* ]]; then
        echo "ERROR: ${flag} requires a value." >&2
        exit 2
    fi
}

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

SUBCMD="$1"
shift

case "${SUBCMD}" in
    -h|--help|help)
        usage
        exit 0
        ;;
esac

ADB_SERIAL=""
APK_PATH=""
CLI_BIN="${REPO_ROOT}/target/android-dist/arm64-v8a/voice-cli"
OUTPUT_JSON=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --adb-serial)
            require_arg_val "$1" "${2:-}"
            ADB_SERIAL="$2"
            shift 2
            ;;
        --cli)
            require_arg_val "$1" "${2:-}"
            CLI_BIN="$2"
            shift 2
            ;;
        --json)
            OUTPUT_JSON=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --*)
            echo "ERROR: Unknown option: $1" >&2
            exit 2
            ;;
        *)
            if [[ "${SUBCMD}" == "install-detect" && -z "${APK_PATH}" ]]; then
                APK_PATH="$1"
                shift
            else
                echo "ERROR: Unexpected argument: $1" >&2
                exit 2
            fi
            ;;
    esac
done

if ! command -v adb >/dev/null 2>&1; then
    echo "STATUS=ADB_MISSING"
    echo "HINT=Install Android platform-tools (macOS: brew install android-platform-tools | Ubuntu: sudo apt install android-tools-adb | Windows: winget install Google.PlatformTools)"
    exit 1
fi

ADB=(adb)
if [[ -n "${ADB_SERIAL}" ]]; then
    ADB=(adb -s "${ADB_SERIAL}")
fi

check_device_state() {
    if [[ -n "${ADB_SERIAL}" ]]; then
        local st
        st="$("${ADB[@]}" get-state 2>/dev/null || true)"
        if [[ "${st}" == "device" ]]; then
            echo "STATUS=READY"
            return 0
        fi
        echo "STATUS=NOT_READY"
        echo "STATE=${st:-missing}"
        return 1
    fi

    local lines
    lines="$(adb devices | tail -n +2 | sed '/^[[:space:]]*$/d')"
    if [[ -z "${lines}" ]]; then
        echo "STATUS=NO_DEVICE"
        echo "HINT=Connect phone with a data USB cable, enable USB Debugging, and select File Transfer."
        return 1
    fi

    local ready_count=0
    local unauth_count=0
    local offline_count=0
    local ready_serials=()

    while IFS=$'\t ' read -r ser state _; do
        [[ -z "${ser}" ]] && continue
        case "${state}" in
            device)
                ready_count=$((ready_count + 1))
                ready_serials+=("${ser}")
                ;;
            unauthorized)
                unauth_count=$((unauth_count + 1))
                ;;
            offline)
                offline_count=$((offline_count + 1))
                ;;
        esac
    done <<< "${lines}"

    if [[ "${ready_count}" -eq 1 && "${unauth_count}" -eq 0 && "${offline_count}" -eq 0 ]]; then
        echo "STATUS=READY"
        return 0
    fi
    if [[ "${ready_count}" -gt 1 ]]; then
        echo "STATUS=MULTIPLE_DEVICES"
        echo "READY_COUNT=${ready_count}"
        echo "HINT=Re-run with --adb-serial <serial> after confirming which device to target (do not paste serial numbers into public Issues)."
        printf 'SERIALS=%s\n' "${ready_serials[*]}"
        return 1
    fi
    if [[ "${unauth_count}" -gt 0 ]]; then
        echo "STATUS=UNAUTHORIZED"
        echo "HINT=Unlock the phone screen and tap Allow on the USB Debugging prompt."
        return 1
    fi
    if [[ "${offline_count}" -gt 0 ]]; then
        echo "STATUS=OFFLINE"
        echo "HINT=Unplug and replug the USB cable, or toggle USB Debugging off and back on."
        return 1
    fi

    echo "STATUS=UNKNOWN"
    return 1
}

ensure_ready() {
    local out
    if ! out="$(check_device_state)"; then
        printf '%s\n' "${out}" >&2
        exit 1
    fi
}

case "${SUBCMD}" in
    check)
        check_device_state
        ;;

    install-detect)
        if [[ -z "${APK_PATH}" ]]; then
            APK_PATH="${REPO_ROOT}/target/detect-dist/Bellbird-Detect.apk"
        fi
        if [[ ! -f "${APK_PATH}" ]]; then
            echo "ERROR: APK file not found: ${APK_PATH}" >&2
            exit 2
        fi
        ensure_ready
        install_log="$(mktemp)"
        trap 'rm -f "${install_log}"' EXIT
        if "${ADB[@]}" install -r "${APK_PATH}" >"${install_log}" 2>&1; then
            "${ADB[@]}" shell am start -n io.bellbird.detect/.MainActivity >/dev/null
            echo "STATUS=INSTALLED_AND_LAUNCHED"
            echo "NEXT=Tap 'Run Hardware Detect' on the phone, then tap 'Copy MD' (or 'Save JSON')."
        else
            if grep -q "INSTALL_FAILED_USER_RESTRICTED" "${install_log}"; then
                "${ADB[@]}" push "${APK_PATH}" /sdcard/Download/Bellbird-Detect.apk >/dev/null
                echo "STATUS=PUSHED_TO_DOWNLOAD"
                echo "REMOTE_PATH=/sdcard/Download/Bellbird-Detect.apk"
                echo "NEXT=OEM blocked silent USB install. Open Files -> Download on the phone, tap Bellbird-Detect.apk to install, then run detection and tap 'Copy MD'."
            else
                echo "STATUS=INSTALL_FAILED" >&2
                cat "${install_log}" >&2
                exit 1
            fi
        fi
        ;;

    quick-info)
        ensure_ready
        # Strict zero-PII whitelist only: never query serial, IMEI, Android ID, or MAC.
        "${ADB[@]}" shell '
            echo "brand=$(getprop ro.product.brand)"
            echo "manufacturer=$(getprop ro.product.manufacturer)"
            echo "model=$(getprop ro.product.model)"
            echo "android_release=$(getprop ro.build.version.release)"
            echo "sdk_int=$(getprop ro.build.version.sdk)"
            echo "abi=$(getprop ro.product.cpu.abi)"
            echo "ro.soc.model=$(getprop ro.soc.model)"
            echo "ro.soc.manufacturer=$(getprop ro.soc.manufacturer)"
            echo "ro.board.platform=$(getprop ro.board.platform)"
            echo "soc0.machine=$(cat /sys/devices/soc0/machine 2>/dev/null || echo N/A)"
            echo "soc0.soc_id=$(cat /sys/devices/soc0/soc_id 2>/dev/null || echo N/A)"
            echo "fastrpc_nodes=$(ls /dev/*rpc* 2>/dev/null | tr "\n" " ")"
            echo "public_libs=$(grep -hE "cdsp|adsp|sdsp|SNPE|OpenCL|Qnn" /vendor/etc/public.libraries*.txt 2>/dev/null | sort -u | tr "\n" " ")"
        ' | tr -d '\r'
        ;;

    run-cli-probe)
        if [[ ! -x "${CLI_BIN}" ]]; then
            echo "ERROR: Android voice-cli binary not found or not executable: ${CLI_BIN}" >&2
            echo "HINT: Build it with: VOICE_BACKEND=kleidiai-backend bash scripts/build-android.sh" >&2
            exit 2
        fi
        ensure_ready
        RUN_TAG="$$-$(date +%s)"
        REMOTE_DIR="/data/local/tmp/bellbird-probe-${RUN_TAG}"
        cleanup_remote() {
            "${ADB[@]}" shell "rm -rf '${REMOTE_DIR}'" >/dev/null 2>&1 || true
        }
        trap cleanup_remote EXIT

        "${ADB[@]}" shell "rm -rf '${REMOTE_DIR}' && mkdir -p '${REMOTE_DIR}'"
        "${ADB[@]}" push "${CLI_BIN}" "${REMOTE_DIR}/voice-cli" >/dev/null
        "${ADB[@]}" shell "chmod 755 '${REMOTE_DIR}/voice-cli'"
        if [[ "${OUTPUT_JSON}" -eq 1 ]]; then
            "${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' probe-device --json" | tr -d '\r'
        else
            "${ADB[@]}" shell "'${REMOTE_DIR}/voice-cli' probe-device --markdown" | tr -d '\r'
        fi
        ;;

    *)
        echo "ERROR: Unknown subcommand: ${SUBCMD}" >&2
        usage >&2
        exit 2
        ;;
esac
