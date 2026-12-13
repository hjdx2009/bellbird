#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NDK="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
ANDROID_API="${ANDROID_API:-31}"
VOICE_BACKEND="${VOICE_BACKEND:-kleidiai-backend}"
TOOLCHAIN="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
CLANG="$TOOLCHAIN/aarch64-linux-android${ANDROID_API}-clang"
CLANGXX="$TOOLCHAIN/aarch64-linux-android${ANDROID_API}-clang++"
AR="$TOOLCHAIN/llvm-ar"
RANLIB="$TOOLCHAIN/llvm-ranlib"
READELF="$TOOLCHAIN/llvm-readelf"

JNILIBS_DIR="$REPO_ROOT/app/android/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$JNILIBS_DIR"

echo "==> [1/2] Building Rust libvoice_engine.so (aarch64-linux-android, backend=${VOICE_BACKEND}, 16KB aligned)..."
cd "$REPO_ROOT"
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG" \
CARGO_TARGET_AARCH64_LINUX_ANDROID_AR="$AR" \
CC_aarch64_linux_android="$CLANG" \
CXX_aarch64_linux_android="$CLANGXX" \
AR_aarch64_linux_android="$AR" \
RANLIB_aarch64_linux_android="$RANLIB" \
ANDROID_NDK_HOME="$NDK" \
ANDROID_API="$ANDROID_API" \
RUSTFLAGS="-C link-arg=-Wl,-soname,libvoice_engine.so -C link-arg=-Wl,-z,max-page-size=16384" \
cargo build --release --target aarch64-linux-android -p voice-service --no-default-features --features "$VOICE_BACKEND"

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
cp -f "$TARGET_DIR/aarch64-linux-android/release/libvoice_engine.so" "$JNILIBS_DIR/libvoice_engine.so"

echo "==> [2/2] Building C JNI bridge libvoice_jni.so (aarch64-linux-android, 16KB aligned)..."
"$CLANG" -shared -fPIC -O2 -Wall -Wextra \
  -I"$REPO_ROOT/crates/voice-contract/include" \
  "$REPO_ROOT/app/android/app/src/main/cpp/voice_jni.c" \
  -L"$JNILIBS_DIR" -lvoice_engine -llog \
  -Wl,-z,max-page-size=16384 \
  -Wl,-z,defs -Wl,-soname,libvoice_jni.so \
  -o "$JNILIBS_DIR/libvoice_jni.so"

echo "==> Verifying 16KB alignment and symbols..."
"$READELF" -lW "$JNILIBS_DIR/libvoice_jni.so" | grep -E "LOAD|Align"
"$READELF" --dyn-syms -W "$JNILIBS_DIR/libvoice_jni.so" | grep "Java_io_bellbird_tts_EngineBridge_" | awk '{print $NF}' | sort
for jni_sym in \
  Java_io_bellbird_tts_EngineBridge_nativeEnableAudiobookBuffer \
  Java_io_bellbird_tts_EngineBridge_nativeListStylePresetsJson \
  Java_io_bellbird_tts_EngineBridge_nativeSupportsStyleControl \
  Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStreamWithControl \
  Java_io_bellbird_tts_EngineBridge_nativeSetVoicesDir \
  Java_io_bellbird_tts_EngineBridge_nativeSupportsVoiceCloning \
  Java_io_bellbird_tts_EngineBridge_nativeListCustomVoicesJson \
  Java_io_bellbird_tts_EngineBridge_nativeCreateVoiceFromPcm \
  Java_io_bellbird_tts_EngineBridge_nativeDeleteCustomVoice \
  Java_io_bellbird_tts_EngineBridge_nativeRenameCustomVoice \
  Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStreamWithIntent \
  Java_io_bellbird_tts_EngineBridge_nativeProsodySetConfig \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyLoadPath \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyLoadFd \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyUnload \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyStatusJson \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyInspectJson \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyValidateFileJson; do
  "$TOOLCHAIN/llvm-nm" -D --defined-only "$JNILIBS_DIR/libvoice_jni.so" |
    awk '{print $3}' | grep -x "$jni_sym"
done
ls -lh "$JNILIBS_DIR"
