#!/bin/sh
# Build Qwen4 Voice APK without Gradle (see android-ggml-app skill recipe).
# Toolchain expected under $ANDROID_TOOLS (default ~/workspace/android-tools):
#   jdk/ (17), bt/android-15/ (build-tools 35), plat/android-35/android.jar,
#   kotlinc/, sherpa/ (extracted sherpa-onnx AAR), dl/commons-compress.jar
set -eu
cd "$(dirname "$0")"
TOOLS="${ANDROID_TOOLS:-$HOME/workspace/android-tools}"
export JAVA_HOME="$TOOLS/jdk"
BT="$TOOLS/bt/android-15"
AJAR="$TOOLS/plat/android-35/android.jar"
SHERPA_JAR="$TOOLS/sherpa/classes.jar"
CC_JAR="$TOOLS/dl/commons-compress.jar"
KOTLINC="$TOOLS/kotlinc/bin/kotlinc"
OUT=build
mkdir -p "$OUT/classes"

# 1. Compile Kotlin sources against android.jar + sherpa + commons-compress
"$KOTLINC" -cp "$AJAR:$SHERPA_JAR:$CC_JAR" -d "$OUT/classes" \
  app/src/jp/kai/qwenvoice/Logic.kt \
  app/src/jp/kai/qwenvoice/Models.kt \
  app/src/jp/kai/qwenvoice/Llm.kt \
  app/src/jp/kai/qwenvoice/MainActivity.kt

# 2. Dex: app classes + sherpa API + commons-compress + kotlin-stdlib
"$BT/d8" --release --lib "$AJAR" --output "$OUT" \
  $(find "$OUT/classes" -name '*.class') \
  "$SHERPA_JAR" "$CC_JAR" "$TOOLS/kotlinc/lib/kotlin-stdlib.jar"

# 3. Resources + manifest -> unsigned APK
"$BT/aapt2" compile --dir res -o "$OUT/res.zip"
"$BT/aapt2" link -I "$AJAR" --manifest AndroidManifest.xml \
  -o "$OUT/unsigned.apk" "$OUT/res.zip"

# 4. Add dex + arm64 native libs (sherpa-onnx prebuilt .so)
mkdir -p "$OUT/lib/arm64-v8a"
cp "$TOOLS"/sherpa/jni/arm64-v8a/*.so "$OUT/lib/arm64-v8a/"
(cd "$OUT" && zip -q unsigned.apk classes.dex lib/arm64-v8a/*.so)

# 5. Fail if any bundled .so NEEDs an unbundled library
for so in "$OUT"/lib/arm64-v8a/*.so; do
  for need in $(readelf -d "$so" | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p'); do
    case "$need" in
      libc.so|libm.so|libdl.so|liblog.so|libandroid.so|libz.so|libstdc++.so) ;;
      *) [ -f "$OUT/lib/arm64-v8a/$need" ] || { echo "UNBUNDLED NEEDED: $so -> $need"; exit 1; } ;;
    esac
  done
done

# 6. Align + sign with the fixed keystore (same key => updates overwrite)
KEYSTORE="${VOICE_KEYSTORE:-$HOME/workspace/qwen4-note10plus/voice-signing.keystore}"
if [ ! -f "$KEYSTORE" ]; then
  "$JAVA_HOME/bin/keytool" -genkeypair -keystore "$KEYSTORE" -alias qwenvoice \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -storepass qwenvoice -keypass qwenvoice \
    -dname "CN=Qwen4 Voice, O=AppWizz Kai"
fi
"$BT/zipalign" -f 4 "$OUT/unsigned.apk" "$OUT/aligned.apk"
"$BT/apksigner" sign --ks "$KEYSTORE" --ks-pass pass:qwenvoice \
  --key-pass pass:qwenvoice --out "$OUT/qwen4-voice.apk" "$OUT/aligned.apk"
"$BT/apksigner" verify "$OUT/qwen4-voice.apk"
"$BT/aapt2" dump badging "$OUT/qwen4-voice.apk" | head -8
ls -la "$OUT/qwen4-voice.apk"
sha256sum "$OUT/qwen4-voice.apk"
