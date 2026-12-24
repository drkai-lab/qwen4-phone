#!/usr/bin/env bash
# Host build, Linux x86_64. Does not require adb or any model weights.
set -euo pipefail
cd "$(dirname "$0")/.."
NDK=${NDK:-${ANDROID_NDK_HOME:-"$HOME/Android/Sdk/ndk/27.2.12479018"}}
bin="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
mkdir -p phone/runtime
make -C engine/nord android-note10plus NDK="$NDK"
cp engine/nord/nord-android-note10plus phone/runtime/
"$bin/aarch64-linux-android29-clang" -O2 -static -o phone/runtime/nordchat engine/chat/nordchat.c
"$bin/llvm-strip" phone/runtime/nordchat phone/runtime/nord-android-note10plus
(cd phone/runtime && sha256sum nordchat nord-android-note10plus > SHA256SUMS)
