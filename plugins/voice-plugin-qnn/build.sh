#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
ANDROID_API="${ANDROID_API:-31}"
ORT_HEADERS="${ORT_HEADERS_DIR:-/tmp/k60-htp-exp/headers}"
ORT_LIBS="${ORT_LIBS_DIR:-/tmp/k60-htp-exp/libs}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/target/plugins/arm64-v8a}"
OUT_SO="${OUT_DIR}/libvoice_plugin_qnn.so"

TOOLCHAIN="${NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
CXX="${TOOLCHAIN}/aarch64-linux-android${ANDROID_API}-clang++"
READELF="${TOOLCHAIN}/llvm-readelf"
NM="${TOOLCHAIN}/llvm-nm"
STRIP="${TOOLCHAIN}/llvm-strip"

mkdir -p "${OUT_DIR}"

echo "[build] Compiling ${OUT_SO} (API ${ANDROID_API}, 16KB page aligned)..."
"${CXX}" \
    -std=c++17 \
    -O3 \
    -fPIC \
    -fvisibility=hidden \
    -fvisibility-inlines-hidden \
    -Wall -Wextra -Wno-unused-parameter \
    -I"${REPO_ROOT}/crates/voice-hal/include" \
    -I"${ORT_HEADERS}" \
    -shared \
    -static-libstdc++ \
    -Wl,-soname,libvoice_plugin_qnn.so \
    -Wl,-z,max-page-size=16384 \
    -Wl,-z,common-page-size=16384 \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,--exclude-libs,ALL \
    -L"${ORT_LIBS}" \
    "${SCRIPT_DIR}/voice_plugin_qnn.cpp" \
    -lonnxruntime \
    -llog \
    -ldl \
    -lm \
    -o "${OUT_SO}"

"${STRIP}" --strip-unneeded "${OUT_SO}"

echo ""
echo "[verify] File size:"
ls -lh "${OUT_SO}"

echo ""
echo "[verify] Exported dynamic symbols (nm -D --defined-only):"
"${NM}" -D --defined-only "${OUT_SO}"

echo ""
echo "[verify] Dynamic dependencies (NEEDED / SONAME / RUNPATH):"
"${READELF}" -d "${OUT_SO}" | grep -E "NEEDED|SONAME|RUNPATH|RPATH" || true

echo ""
echo "[verify] Program headers (16KB / 0x4000 LOAD alignment check):"
"${READELF}" -l "${OUT_SO}" | grep -E "Type|LOAD"
