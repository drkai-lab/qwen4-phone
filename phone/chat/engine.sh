#!/system/bin/sh
# Runs the nord engine for nordchat. Edit ARGS to change the decode config.
#   engine.sh PROMPTFILE MAX   one-shot: load, prefill, decode, print tokens, exit
#   engine.sh --serve          resident mode (needs a nord built with --serve)
MODEL=/data/local/tmp/q4/nord-v0-e192.gguf
cd /data/local/tmp/nord || exit 1
EXP=$(ls -t exp-*.gguf 2>/dev/null | head -1)   # newest requantised experts file, if any
ARGS="${EXP:+--experts $EXP} --mtp nord-mtp-q4.gguf --vocab nord-draft-vocab.bin --cpus 7,6,0,1,2,3,4,5 --batch 16 --ctx 32768 --stop 248046"
SWEEP="4:1:3"    # K:mtpk:ngmin  (n-gram drafts 4, else MTP chain 1)
[ -f /data/local/tmp/chat/engine.args ] && . /data/local/tmp/chat/engine.args
# CTX (tokens of context, written by phone/mkargs.py from the phone's RAM) is the one setting: it wins over any --ctx in ARGS,
# and chat.sh starts nordchat with the same value. Without a CTX line, the --ctx already in ARGS stays.
CTX=${CTX:-$(echo "$ARGS" | sed -n 's/.*--ctx \([0-9][0-9]*\).*/\1/p')}
ARGS=$(echo "$ARGS" | sed "s/--ctx [0-9]*/--ctx ${CTX:-32768}/")
# busy if another nord runs or holds hugepages (whatever count this phone has, or none)
HF=$(grep HugePages_Free /proc/meminfo | tr -dc 0-9); HT=$(grep HugePages_Total /proc/meminfo | tr -dc 0-9)
if pidof nord >/dev/null || [ "${HF:-0}" -lt "${HT:-0}" ]; then echo "E engine busy: another nord run is active (benchmark?). Try again when it finishes."; exit 3; fi
# engine stderr (model line incl. "experts N/256", arena) goes to engine.log: nordchat's pipe
# protocol is stdout-only and would otherwise swallow the verification line the sweep gate needs
if [ "$1" = "--serve" ]; then exec ./nord -m $MODEL $ARGS --sweep $SWEEP --serve 2>>/data/local/tmp/chat/engine.log; fi
exec ./nord -m $MODEL $ARGS --prompt "$1" --bench "$2" --sweep $SWEEP 2>>/data/local/tmp/chat/engine.log
