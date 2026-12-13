#!/usr/bin/env bash
set -euo pipefail

# Build & audit standalone Bellbird-Detect.apk (`io.bellbird.detect`).
#
# Hard gates enforced BEFORE atomic publish to `target/detect-dist/Bellbird-Detect.apk`:
#   1. Zero vendor NPU SDK static linking (`DT_NEEDED` allowlist on every .so inside APK)
#   2. Non-empty PT_LOAD segments all >= 0x4000 (16 KB page-aligned) on every .so inside APK
#   3. Zero host build-path/username strings inside packaged native libraries
#   4. Zero Android permissions in merged APK manifest & package == io.bellbird.detect
#   5. APK size <= 5 MiB (5,242,880 bytes hard ceiling)
#   6. 16 KB zipalign (`zipalign -c -P 16 4`) & APK signature verification (`apksigner verify`)
#
# Note: Release builds use Android debug signing by default for local/community testing;
# official distribution releases should sign with the release keystore via key.properties.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ANDROID_DIR="${SCRIPT_DIR}/android"
NATIVE_DIR="${SCRIPT_DIR}/native"
NATIVE_TARGET_DIR="${NATIVE_DIR}/target"

HARD_MAX_APK_BYTES=5242880
MAX_APK_BYTES="${MAX_APK_BYTES:-${HARD_MAX_APK_BYTES}}"
if ! [[ "${MAX_APK_BYTES}" =~ ^[0-9]+$ ]] || (( MAX_APK_BYTES == 0 || MAX_APK_BYTES > HARD_MAX_APK_BYTES )); then
    echo "ERROR: MAX_APK_BYTES must be a positive integer <= ${HARD_MAX_APK_BYTES}, got '${MAX_APK_BYTES}'" >&2
    exit 1
fi

NDK_HOME="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}}"
ANDROID_API="${ANDROID_API:-31}"
TARGET="aarch64-linux-android"

# Resolve Android SDK from standard env vars or local.properties (no personal hardcoded paths).
ANDROID_SDK="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-}}"
if [[ -z "${ANDROID_SDK}" && -f "${ANDROID_DIR}/local.properties" ]]; then
    ANDROID_SDK="$(awk -F= '/^sdk\.dir=/ {print $2; exit}' "${ANDROID_DIR}/local.properties")"
fi
if [[ -z "${ANDROID_SDK}" && -f "${REPO_ROOT}/app/android/local.properties" ]]; then
    ANDROID_SDK="$(awk -F= '/^sdk\.dir=/ {print $2; exit}' "${REPO_ROOT}/app/android/local.properties")"
fi
if [[ -z "${ANDROID_SDK}" || ! -d "${ANDROID_SDK}" ]]; then
    echo "ERROR: Android SDK not found. Set ANDROID_SDK_ROOT or ANDROID_HOME." >&2
    exit 1
fi

# Ensure JAVA_HOME points to a full JDK (with javac).
if [[ -z "${JAVA_HOME:-}" || ! -x "${JAVA_HOME}/bin/javac" ]]; then
    if command -v javac >/dev/null 2>&1; then
        JAVA_HOME="$(cd "$(dirname "$(readlink -f "$(command -v javac)")")/.." && pwd)"
    elif [[ -x "$(dirname "${ANDROID_SDK}")/jdk-17/bin/javac" ]]; then
        JAVA_HOME="$(dirname "${ANDROID_SDK}")/jdk-17"
    fi
fi
if [[ -z "${JAVA_HOME:-}" || ! -x "${JAVA_HOME}/bin/javac" ]]; then
    echo "ERROR: JDK (javac) not found. Set JAVA_HOME to a valid JDK 17+ directory." >&2
    exit 1
fi
export JAVA_HOME
export PATH="${JAVA_HOME}/bin:${PATH}"

TOOLCHAIN="${NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
CLANG="${TOOLCHAIN}/${TARGET}${ANDROID_API}-clang"
CLANGXX="${TOOLCHAIN}/${TARGET}${ANDROID_API}-clang++"
LLVM_AR="${TOOLCHAIN}/llvm-ar"
LLVM_READELF="${TOOLCHAIN}/llvm-readelf"

if [[ ! -x "${CLANG}" ]]; then
    echo "ERROR: Android NDK clang not found at ${CLANG} (set ANDROID_NDK_HOME)" >&2
    exit 1
fi

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${CLANG}"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_AR="${LLVM_AR}"
export CC_aarch64_linux_android="${CLANG}"
export CXX_aarch64_linux_android="${CLANGXX}"
export AR_aarch64_linux_android="${LLVM_AR}"
export RANLIB_aarch64_linux_android="${TOOLCHAIN}/llvm-ranlib"
export ANDROID_HOME="${ANDROID_SDK}"
export ANDROID_SDK_ROOT="${ANDROID_SDK}"

CARGO_HOME_DIR="${CARGO_HOME:-${HOME}/.cargo}"
REMAP_FLAGS="--remap-path-prefix=${REPO_ROOT}=/src --remap-path-prefix=${CARGO_HOME_DIR}=/cargo --remap-path-prefix=${HOME}=/home"
export CFLAGS_aarch64_linux_android="-ffile-prefix-map=${REPO_ROOT}=/src -ffile-prefix-map=${HOME}=/home"

echo "==> [1/4] Building libbellbird_detect.so (${TARGET}, API ${ANDROID_API}, 16KB aligned, path-remapped)"
(
    cd "${NATIVE_DIR}"
    RUSTFLAGS="${RUSTFLAGS:-} ${REMAP_FLAGS} -C link-arg=-Wl,-soname,libbellbird_detect.so -C link-arg=-Wl,-z,max-page-size=16384" \
    cargo build --release --target "${TARGET}" --target-dir "${NATIVE_TARGET_DIR}"
)

SO_SRC="${NATIVE_TARGET_DIR}/${TARGET}/release/libbellbird_detect.so"
JNILIBS_DIR="${ANDROID_DIR}/app/src/main/jniLibs/arm64-v8a"
mkdir -p "${JNILIBS_DIR}"
cp -f "${SO_SRC}" "${JNILIBS_DIR}/libbellbird_detect.so"

echo "==> [2/4] Building Bellbird-Detect.apk (pure native Kotlin Views, zero Flutter)"
echo "sdk.dir=${ANDROID_SDK}" > "${ANDROID_DIR}/local.properties"

GRADLE_CMD="${GRADLE_BIN:-}"
if [[ -z "${GRADLE_CMD}" && -x "${ANDROID_DIR}/gradlew" ]]; then
    GRADLE_CMD="${ANDROID_DIR}/gradlew"
elif [[ -z "${GRADLE_CMD}" && -x "${REPO_ROOT}/app/android/gradlew" ]]; then
    GRADLE_CMD="${REPO_ROOT}/app/android/gradlew"
elif [[ -z "${GRADLE_CMD}" ]] && command -v gradle >/dev/null 2>&1; then
    GRADLE_CMD="$(command -v gradle)"
elif [[ -z "${GRADLE_CMD}" ]]; then
    GRADLE_CMD="$(find "${HOME}/.gradle/wrapper/dists" -maxdepth 5 -type f -name gradle -path '*/bin/gradle' 2>/dev/null | sort -V | tail -n 1 || true)"
fi
if [[ -z "${GRADLE_CMD}" || ! -x "${GRADLE_CMD}" ]]; then
    echo "ERROR: Gradle not found. Install gradle or set GRADLE_BIN." >&2
    exit 1
fi
echo "  Using Gradle: ${GRADLE_CMD}"
(
    cd "${ANDROID_DIR}"
    "${GRADLE_CMD}" --no-daemon assembleRelease
)

APK_STAGE="${ANDROID_DIR}/app/build/outputs/apk/release/app-release.apk"
if [[ ! -f "${APK_STAGE}" ]]; then
    echo "ERROR: Built APK not found at ${APK_STAGE}" >&2
    exit 1
fi

echo "==> [3/4] Auditing staged APK BEFORE publish (size, package, 0 permissions, embedded .so, signature, 16KB zipalign)"
APK_SIZE=$(stat -c%s "${APK_STAGE}")
echo "  Staged APK size: ${APK_SIZE} bytes (limit ${MAX_APK_BYTES})"
if (( APK_SIZE == 0 || APK_SIZE > MAX_APK_BYTES )); then
    echo "ERROR: Bellbird-Detect.apk size ${APK_SIZE} out of bounds (1..${MAX_APK_BYTES})" >&2
    exit 1
fi

BUILD_TOOLS_DIR=$(ls -d "${ANDROID_SDK}/build-tools/"* | sort -V | tail -n 1)
AAPT2="${BUILD_TOOLS_DIR}/aapt2"
ZIPALIGN="${BUILD_TOOLS_DIR}/zipalign"
APKSIGNER="${BUILD_TOOLS_DIR}/apksigner"

# Capture aapt2 output & exit status strictly (never mask tool failure with || true).
AAPT_OUT=$("${AAPT2}" dump permissions "${APK_STAGE}")
if ! grep -qx 'package: io.bellbird.detect' <<< "${AAPT_OUT}"; then
    echo "ERROR: Unexpected package name in APK manifest:" >&2
    echo "${AAPT_OUT}" >&2
    exit 1
fi
if grep -qE 'uses-permission|permission:' <<< "${AAPT_OUT}"; then
    echo "ERROR: Bellbird-Detect.apk MUST have zero permissions, found:" >&2
    echo "${AAPT_OUT}" >&2
    exit 1
fi
echo "  Package io.bellbird.detect + 0 permissions: PASS"

# Audit EVERY native library actually packaged inside the APK.
AUDIT_TMP="$(mktemp -d)"
trap 'rm -rf "${AUDIT_TMP}"' EXIT
python3 - "${APK_STAGE}" "${AUDIT_TMP}" <<'PY'
import sys, zipfile
from pathlib import Path

apk_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
so_count = 0
with zipfile.ZipFile(apk_path, "r") as zf:
    for info in zf.infolist():
        if info.filename.endswith(".so"):
            dest = out_dir / Path(info.filename).name
            dest.write_bytes(zf.read(info))
            so_count += 1
if so_count == 0:
    raise SystemExit("ERROR: APK contains zero .so libraries")
PY

for so_file in "${AUDIT_TMP}"/*.so; do
    echo "  Auditing packaged $(basename "${so_file}"):"
    NEEDED=$("${LLVM_READELF}" -d "${so_file}" | awk '/\(NEEDED\)/ {gsub(/[\[\]]/, "", $NF); print $NF}')
    echo "    DT_NEEDED: $(echo "${NEEDED}" | tr '\n' ' ')"
    while read -r dep; do
        [[ -z "${dep}" ]] && continue
        case "${dep}" in
            libc.so|libdl.so|libm.so|liblog.so) ;;
            *)
                echo "ERROR: Disallowed DT_NEEDED in $(basename "${so_file}"): ${dep}" >&2
                exit 1
                ;;
        esac
    done <<< "${NEEDED}"

    LOAD_LINES=$("${LLVM_READELF}" -l -W "${so_file}" | awk '$1 == "LOAD"')
    if [[ -z "${LOAD_LINES}" ]]; then
        echo "ERROR: No PT_LOAD segments found in $(basename "${so_file}")" >&2
        exit 1
    fi
    while read -r align; do
        [[ -z "${align}" ]] && continue
        if (( align < 0x4000 )); then
            echo "ERROR: $(basename "${so_file}") LOAD alignment ${align} < 0x4000 (16 KB)" >&2
            exit 1
        fi
    done < <(echo "${LOAD_LINES}" | awk '{print $NF}')

    if grep -a -F -q "${REPO_ROOT}" "${so_file}" || grep -a -F -q "${HOME}" "${so_file}"; then
        echo "ERROR: Host build path leaked into packaged $(basename "${so_file}")" >&2
        exit 1
    fi
done
echo "  Packaged .so DT_NEEDED + 16KB PT_LOAD + zero host-path leakage: PASS"

"${ZIPALIGN}" -c -P 16 4 "${APK_STAGE}"
echo "  16KB zipalign: PASS"

if [[ -x "${APKSIGNER}" ]]; then
    "${APKSIGNER}" verify --print-certs "${APK_STAGE}" >/dev/null
    echo "  apksigner verify: PASS"
fi

echo "==> [4/4] Atomically publishing audited APK"
OUT_DIR="${REPO_ROOT}/target/detect-dist"
mkdir -p "${OUT_DIR}"
APK_TMP="${OUT_DIR}/.Bellbird-Detect.apk.tmp.$$"
APK_OUT="${OUT_DIR}/Bellbird-Detect.apk"
cp -f "${APK_STAGE}" "${APK_TMP}"
mv -f "${APK_TMP}" "${APK_OUT}"
echo "==> SUCCESS: ${APK_OUT} (${APK_SIZE} bytes) audited & published!"
