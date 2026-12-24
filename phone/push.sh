#!/usr/bin/env bash
# Push the model pack to the phone (resumable, 1 GB chunks, sha256 checked on the phone), then the chat files.
# usage: phone/push.sh devices/<id>.yaml PACK_DIR      (CTX=16384 phone/push.sh ... for a smaller context, more experts in RAM)
set -eu
cd "$(dirname "$0")/.."
S=$(awk '/^adb_serial:/{print $2}' "$1"); P=$2; D=/data/local/tmp/nord
if [ "$(awk '/^model:/{print $2}' "$1")" = SCV45 ]; then
  exec python3 phone/scv45.py --serial "$S" install --profile "$1" --pack "$P"
fi
W=$(awk '/^wifi_ip:/{print $2}' "$1"); W=${W:+$W:5555}   # Wi-Fi fallback for this phone only
adb -s "$S" shell "mkdir -p $D /data/local/tmp/chat" </dev/null
for f in $(python3 -c "import json;m=json.load(open('pack/manifest.json'));print(' '.join(x['name'] for x in m['sha256']))"); do
  want=$(python3 -c "import json;m=json.load(open('pack/manifest.json'));print([x['sha256'] for x in m['sha256'] if x['name']=='$f'][0])")
  have=$(adb -s "$S" shell "sha256sum $D/$f 2>/dev/null" </dev/null | cut -d' ' -f1)
  [ "$have" = "$want" ] && { echo "ok   $f"; continue; }
  echo "push $f"; ADB_SERIAL=$S WIFI_SERIAL=$W phone/push_chunked.sh "$P/$f" $D
done
adb -s "$S" shell "chmod 755 $D/nord-*" </dev/null
# pictures: the chat server looks for the vision files next to itself
adb -s "$S" shell "cd /data/local/tmp/chat && ln -sf $D/mmproj-qwen4.gguf mmproj-qwen4.gguf && ln -sf $D/vocab-qwen4.gguf vocab-qwen4.gguf && cp $D/nordvis-android nordvis && chmod 755 nordvis" </dev/null
for f in chat.sh engine.sh nordchat index.html tok.js vocab.json.gz; do [ -f phone/chat/$f ] && adb -s "$S" push phone/chat/$f /data/local/tmp/chat/ >/dev/null; done
python3 phone/mkargs.py "$1" ${CTX:+--ctx $CTX} > /tmp/engine.args && adb -s "$S" push /tmp/engine.args /data/local/tmp/chat/engine.args >/dev/null
cat /tmp/engine.args
