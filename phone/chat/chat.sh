#!/system/bin/sh
# On the phone (root):  sh /data/local/tmp/chat/chat.sh start|stop|status|ui|open
D=/data/local/tmp/chat
# A PID saved before a reboot can now belong to a different Android service.
server_running() {
  [ -f "$D/server.pid" ] || return 1
  SP=$(cat "$D/server.pid")
  case "$SP" in ''|*[!0-9]*) return 1 ;; esac
  [ "$(cat "/proc/$SP/comm" 2>/dev/null)" = nordchat ] && kill -0 "$SP" 2>/dev/null
}
case "$1" in
start)
  server_running && { echo "already running"; exit 0; }
  # chat.sh start [lan]: lan = listen on 0.0.0.0:8080 and :1234 (Off Grid AI's network scan finds it on 1234)
  if [ "$2" = lan ]; then OPTS="-H 0.0.0.0 -p 8080,1234"; else OPTS="-p 8080"; fi
  [ ! -w /sys/fs/cgroup/cgroup.procs ] || echo $$ > /sys/fs/cgroup/cgroup.procs 2>/dev/null   # leave adbd's cgroup: survive adbd restarts (adb tcpip/usb, replug)
  export NORDVIS_CPUS=${NORDVIS_CPUS:-6-7} NORDVIS_THREADS=${NORDVIS_THREADS:-2} NORD_IMG_TOKENS=${NORD_IMG_TOKENS:-144}   # pictures: vision tower on the two big cores (the engine is idle while it runs), 144 tokens a picture
  # context in tokens: the CTX line of engine.args (phone/mkargs.py), else its --ctx, else 32768; engine.sh uses the same value
  CTX=$(sed -n 's/^CTX=\([0-9][0-9]*\).*/\1/p' $D/engine.args 2>/dev/null | tail -1)
  [ -z "$CTX" ] && CTX=$(grep -o -- '--ctx [0-9][0-9]*' $D/engine.args 2>/dev/null | tail -1 | cut -d' ' -f2)
  setsid $D/nordchat $OPTS --ctx ${CTX:-32768} -d $D > $D/server.log 2>&1 < /dev/null &
  echo $! > $D/server.pid; echo "nordchat pid $!" ;;
stop)
  # only engines nordchat started (their parent is the nordchat process); never anyone else's runs
  if server_running; then
    for p in $(pidof nord); do [ "$(cut -d' ' -f4 /proc/$p/stat)" = "$SP" ] && kill $p; done
    kill $SP 2>/dev/null
  fi
  rm -f $D/server.pid
  echo stopped ;;
status)
  server_running && echo "server up" || echo "server down"
  for p in $(pidof nord); do tr '\0' ' ' < /proc/$p/cmdline; echo; done
  grep -E "MemAvailable|HugePages_Free" /proc/meminfo ;;
ui)      # bring the Android UI back (if stopped), then open the page
  [ "$(getprop init.svc.zygote)" = running ] || start
  n=0; while ! pidof com.android.systemui >/dev/null && [ $n -lt 120 ]; do sleep 1; n=$((n+1)); done
  sleep 5; sh $0 open ;;
server)  # headless Wi-Fi server, Android framework kept (option A): free RAM, screen off, Wi-Fi awake
  sh $0 stop >/dev/null
  for p in $(pm list packages -3 | cut -d: -f2) org.lineageos.jelly com.android.deskclock; do am force-stop $p; done
  am kill-all
  svc wifi enable
  dumpsys deviceidle disable >/dev/null          # no Doze: keep Wi-Fi + sockets alive with the screen off
  svc power stayon false; input keyevent KEYCODE_SLEEP
  sh $0 start lan
  echo "wlan0: $(ip -4 addr show wlan0 | grep -o 'inet [0-9.]*' | cut -d' ' -f2)"
  grep MemAvailable /proc/meminfo ;;
open)
  input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard 2>/dev/null
  am start -a android.intent.action.VIEW -d http://127.0.0.1:8080/ ;;
esac
