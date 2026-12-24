#!/system/bin/sh
# Magisk service.d: install as /data/adb/service.d/nordchat.sh (chmod 755).
# Keeps nordchat serving on LAN across screen-off; watchdog restarts it if
# the process dies. Does NOT reboot the phone: on the SCV45 a normal reboot
# loses Magisk (recovery-mode install), so this only helps after a
# Magisk-combo boot. Tune is the gentle variant measured 2026-12-24:
# core_ctl min_cpus only, stock schedutil (all-max overheats, 4.06 tok/s).
D=/data/local/tmp/chat
LOG=/data/local/tmp/nordchat-service.log
(
  while [ "$(getprop sys.boot_completed)" != "1" ]; do sleep 5; done
  sleep 10
  for c in /sys/devices/system/cpu/cpu*/core_ctl; do
    [ -w "$c/min_cpus" ] && [ -r "$c/max_cpus" ] || continue
    count=$(cat "$c/max_cpus")
    case "$count" in [1-8]) echo "$count" > "$c/min_cpus" ;; esac
  done
  dumpsys deviceidle disable >/dev/null 2>&1
  while true; do
    if ! sh $D/chat.sh status 2>/dev/null | grep -q "server up"; then
      echo "$(date) starting nordchat" >> $LOG
      sh $D/chat.sh start lan >> $LOG 2>&1
    fi
    sleep 60
  done
) &
