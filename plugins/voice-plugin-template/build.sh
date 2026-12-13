#!/usr/bin/env bash
set -euo pipefail

# Build `libvoice_plugin_template.so` for Linux host or Android arm64-v8a (16 KB aligned, -Werror).
#
# Usage:
#   ./plugins/voice-plugin-template/build.sh [--target host|android] [--out-dir <dir>]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

TARGET="host"
OUT_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="${2:-}"; shift 2 ;;
        --out-dir) OUT_DIR="${2:-}"; shift 2 ;;
        -h|--help)
            sed -n '3,8p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

case "${TARGET}" in
    host)
        CXX="${CXX:-g++}"
        NM="${NM:-nm}"
        READELF="${READELF:-readelf}"
        OUT_DIR="${OUT_DIR:-${REPO_ROOT}/target/plugins/host}"
        EXTRA_LDFLAGS=("-Wl,-z,max-page-size=16384" "-Wl,-z,common-page-size=16384")
        ;;
    android)
        NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
        ANDROID_API="${ANDROID_API:-31}"
        TOOLCHAIN="${NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
        CXX="${TOOLCHAIN}/aarch64-linux-android${ANDROID_API}-clang++"
        NM="${TOOLCHAIN}/llvm-nm"
        READELF="${TOOLCHAIN}/llvm-readelf"
        OUT_DIR="${OUT_DIR:-${REPO_ROOT}/target/plugins/arm64-v8a}"
        EXTRA_LDFLAGS=("-static-libstdc++" "-Wl,-z,max-page-size=16384" "-Wl,-z,common-page-size=16384" "-Wl,--exclude-libs,ALL")
        ;;
    *)
        echo "ERROR: --target must be 'host' or 'android' (got '${TARGET}')" >&2
        exit 2
        ;;
esac

mkdir -p "${OUT_DIR}"
OUT_SO="${OUT_DIR}/libvoice_plugin_template.so"

echo "[build] Compiling ${OUT_SO} (target=${TARGET}, -Werror, 16KB aligned)..."
"${CXX}" \
    -std=c++17 \
    -O2 \
    -fPIC \
    -fvisibility=hidden \
    -fvisibility-inlines-hidden \
    -Wall -Wextra -Werror \
    -I"${REPO_ROOT}/crates/voice-hal/include" \
    -shared \
    -Wl,-soname,libvoice_plugin_template.so \
    "${EXTRA_LDFLAGS[@]}" \
    "${SCRIPT_DIR}/voice_plugin_template.cpp" \
    -lm \
    -o "${OUT_SO}"

echo "[verify] Checking exported ABI v3 symbols..."
EXPORTED="$("${NM}" -D --defined-only "${OUT_SO}" | awk '{print $3}')"
for req in voice_accel_probe_v3 voice_accel_open_v3 voice_accel_run_v3 voice_accel_close_v3 voice_accel_last_error_v3; do
    if ! grep -qx "${req}" <<< "${EXPORTED}"; then
        echo "ERROR: Missing required ABI v3 symbol: ${req}" >&2
        exit 1
    fi
done

echo "[verify] Checking 16 KB PT_LOAD alignment..."
LOAD_LINES="$("${READELF}" -l -W "${OUT_SO}" | awk '$1 == "LOAD"')"
[[ -n "${LOAD_LINES}" ]] || { echo "ERROR: No PT_LOAD segments found" >&2; exit 1; }
while read -r align; do
    [[ -z "${align}" ]] && continue
    if (( align < 0x4000 )); then
        echo "ERROR: LOAD alignment ${align} < 0x4000 (16 KB)" >&2
        exit 1
    fi
done < <(echo "${LOAD_LINES}" | awk '{print $NF}')

echo "[ok] Built & verified: ${OUT_SO}"
