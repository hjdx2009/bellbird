#!/usr/bin/env bash
set -euo pipefail

# Build & audit standalone Bellbird-Detect.apk (`io.bellbird.detect`).
#
# Hard gates enforced by this script:
#   1. Zero vendor NPU SDK static linking (`DT_NEEDED` allowlist: Bionic/system libs only)
#   2. Non-empty PT_LOAD segments all >= 0x4000 (16 KB page-aligned)
#   3. Zero Android permissions in merged APK manifest (`aapt2 dump permissions`)
#   4. APK size <= 5 MB (5,242,880 bytes)
#   5. 16 KB zipalign verification (`zipalign -c -P 16 4`)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ANDROID_DIR="${SCRIPT_DIR}/android"
NATIVE_DIR="${SCRIPT_DIR}/native"

NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
ANDROID_SDK="${ANDROID_SDK_ROOT:-/mnt/data2/kenji/qwen-tts-toolchains/android-sdk}"
ANDROID_API="${ANDROID_API:-31}"
TARGET="aarch64-linux-android"
MAX_APK_BYTES="${MAX_APK_BYTES:-5242880}"

TOOLCHAIN="${NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
CLANG="${TOOLCHAIN}/${TARGET}${ANDROID_API}-clang"
CLANGXX="${TOOLCHAIN}/${TARGET}${ANDROID_API}-clang++"
LLVM_AR="${TOOLCHAIN}/llvm-ar"
LLVM_READELF="${TOOLCHAIN}/llvm-readelf"

if [[ ! -x "${CLANG}" ]]; then
    echo "ERROR: Android NDK clang not found at ${CLANG}" >&2
    exit 1
fi
if [[ ! -d "${ANDROID_SDK}" ]]; then
    echo "ERROR: Android SDK not found at ${ANDROID_SDK} (set ANDROID_SDK_ROOT)" >&2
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
if [[ -z "${JAVA_HOME:-}" || ! -x "${JAVA_HOME}/bin/javac" ]]; then
    if [[ -x "/mnt/data2/kenji/qwen-tts-toolchains/jdk-17/bin/javac" ]]; then
        export JAVA_HOME="/mnt/data2/kenji/qwen-tts-toolchains/jdk-17"
        export PATH="${JAVA_HOME}/bin:${PATH}"
    fi
fi

echo "==> [1/4] Building libbellbird_detect.so (${TARGET}, API ${ANDROID_API}, 16KB aligned)"
(
    cd "${NATIVE_DIR}"
    RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-soname,libbellbird_detect.so -C link-arg=-Wl,-z,max-page-size=16384" \
    cargo build --release --target "${TARGET}"
)

SO_SRC="${NATIVE_DIR}/target/${TARGET}/release/libbellbird_detect.so"
JNILIBS_DIR="${ANDROID_DIR}/app/src/main/jniLibs/arm64-v8a"
mkdir -p "${JNILIBS_DIR}"
cp -f "${SO_SRC}" "${JNILIBS_DIR}/libbellbird_detect.so"

echo "==> [2/4] Auditing libbellbird_detect.so (DT_NEEDED + 16KB PT_LOAD)"
ls -lh "${JNILIBS_DIR}/libbellbird_detect.so"
NEEDED=$("${LLVM_READELF}" -d "${JNILIBS_DIR}/libbellbird_detect.so" | awk '/\(NEEDED\)/ {gsub(/[\[\]]/, "", $NF); print $NF}')
echo "  DT_NEEDED: $(echo "${NEEDED}" | tr '\n' ' ')"
while read -r dep; do
    [[ -z "${dep}" ]] && continue
    case "${dep}" in
        libc.so|libdl.so|libm.so|liblog.so) ;;
        *)
            echo "ERROR: Disallowed DT_NEEDED in libbellbird_detect.so: ${dep}" >&2
            exit 1
            ;;
    esac
done <<< "${NEEDED}"

LOAD_LINES=$("${LLVM_READELF}" -l -W "${JNILIBS_DIR}/libbellbird_detect.so" | awk '$1 == "LOAD"')
if [[ -z "${LOAD_LINES}" ]]; then
    echo "ERROR: No PT_LOAD segments found in libbellbird_detect.so" >&2
    exit 1
fi
while read -r align; do
    [[ -z "${align}" ]] && continue
    if (( align < 0x4000 )); then
        echo "ERROR: libbellbird_detect.so LOAD alignment ${align} < 0x4000 (16 KB)" >&2
        exit 1
    fi
done < <(echo "${LOAD_LINES}" | awk '{print $NF}')
echo "  16KB PT_LOAD alignment: PASS"

echo "==> [3/4] Building Bellbird-Detect.apk (pure native Kotlin Views, zero Flutter)"
if [[ ! -f "${ANDROID_DIR}/local.properties" ]]; then
    echo "sdk.dir=${ANDROID_SDK}" > "${ANDROID_DIR}/local.properties"
fi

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

APK_IN="${ANDROID_DIR}/app/build/outputs/apk/release/app-release.apk"
OUT_DIR="${REPO_ROOT}/target/detect-dist"
mkdir -p "${OUT_DIR}"
APK_OUT="${OUT_DIR}/Bellbird-Detect.apk"
cp -f "${APK_IN}" "${APK_OUT}"

echo "==> [4/4] Auditing Bellbird-Detect.apk (size <= 5MB, 0 permissions, 16KB zipalign)"
APK_SIZE=$(stat -c%s "${APK_OUT}")
echo "  APK: ${APK_OUT} (${APK_SIZE} bytes)"
if (( APK_SIZE > MAX_APK_BYTES )); then
    echo "ERROR: Bellbird-Detect.apk exceeds 5 MB limit (${APK_SIZE} > ${MAX_APK_BYTES})" >&2
    exit 1
fi

BUILD_TOOLS_DIR=$(ls -d "${ANDROID_SDK}/build-tools/"* | sort -V | tail -n 1)
AAPT2="${BUILD_TOOLS_DIR}/aapt2"
ZIPALIGN="${BUILD_TOOLS_DIR}/zipalign"

PERMS=$("${AAPT2}" dump permissions "${APK_OUT}" | grep -E 'uses-permission|permission:' || true)
if [[ -n "${PERMS}" ]]; then
    echo "ERROR: Bellbird-Detect.apk MUST have zero permissions, found:" >&2
    echo "${PERMS}" >&2
    exit 1
fi
echo "  Merged manifest permissions: 0 (PASS)"

"${ZIPALIGN}" -c -P 16 4 "${APK_OUT}"
echo "  16KB zipalign: PASS"
echo "==> SUCCESS: ${APK_OUT} ready!"
