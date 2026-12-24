#!/system/bin/sh
# Qwen4-only tuning. Run as root. Idempotent; every write is guarded, so a node a given phone
# does not have is a silent no-op. Written for the OnePlus Nord (SM7250) and generalized for the
# Galaxy Note10+ (Snapdragon 855: clusters cpu0/cpu4; Exynos 9825: clusters cpu0/cpu4/cpu6).
# Thermal protection is never touched: no thermal_zone, cooling_device or hotplug-thermal writes.
# scaling_min_freq is raised only to the policy's own scaling_max_freq, and the kernel's thermal
# caps still apply on top of that.
SOC=$(getprop ro.soc.model 2>/dev/null); [ -n "$SOC" ] || SOC=$(getprop ro.board.platform 2>/dev/null)

# SCV45 overheated with pinned clocks. core_ctl clusters need not match
# cpufreq policies (4+3+1). Keep the governor, swap and thermal limits intact.
if [ "$(getprop ro.product.model)" = SCV45 ]; then
  for c in /sys/devices/system/cpu/cpu*/core_ctl; do
    [ -w "$c/min_cpus" ] && [ -r "$c/max_cpus" ] || continue
    count=$(cat "$c/max_cpus")
    case "$count" in [1-8]) echo "$count" > "$c/min_cpus" || exit 1 ;; esac
  done
  echo "SCV45: core_ctl only, clocks and swap unchanged"
  exit 0
fi

# all CPU clusters, whatever they are: Nord policy0/policy6/policy7, SD855 policy0/policy4,
# Exynos 9825 policy0/policy4/policy6
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -w "$p/scaling_governor" ] && echo performance > "$p/scaling_governor" 2>/dev/null
  [ -w "$p/scaling_min_freq" ] && cat "$p/scaling_max_freq" > "$p/scaling_min_freq" 2>/dev/null
done

# memory/interconnect bandwidth: Qualcomm devfreq nodes on the Nord/SD855, Samsung MIF/INT on Exynos
for d in /sys/class/devfreq/*cpu*-ddr-bw /sys/class/devfreq/*cpu-cpu-llcc-bw /sys/class/devfreq/*llcc* \
         /sys/class/devfreq/*mif* /sys/class/devfreq/*int*; do
  [ -w "$d/governor" ] && echo performance > "$d/governor" 2>/dev/null
done

# keep every core online: the engine pins threads to named cores, so a hotplugged core stalls it.
# core_ctl (Qualcomm) isolates cores when idle; min_cpus = the cluster size keeps the whole cluster up
# (Nord: cpu0 cluster of 6, as before; SD855: cpu0 and cpu4 clusters of 4). Exynos has no core_ctl.
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  n=${c##*cpu}
  [ -w "$c/online" ] && echo 1 > "$c/online" 2>/dev/null
  if [ -w "$c/core_ctl/min_cpus" ]; then
    rel=$(cat "/sys/devices/system/cpu/cpufreq/policy$n/related_cpus" 2>/dev/null)
    if [ -n "$rel" ]; then set -- $rel; echo $# > "$c/core_ctl/min_cpus" 2>/dev/null; fi
  fi
done

swapoff /dev/block/zram0 2>/dev/null
echo 1 > /proc/sys/vm/swappiness 2>/dev/null
echo 0 > /proc/sys/kernel/sched_schedstats 2>/dev/null
# Note10+ (SD855/Exynos 9825) only, Nord unchanged: keep the page cache that holds cold experts and
# the PLE table instead of letting OneUI's working set evict it between tokens.
case "$SOC" in *8150*|*9825*|*exynos9825*)
  echo 50 > /proc/sys/vm/vfs_cache_pressure 2>/dev/null ;;
esac
# RA_KB overrides the flash readahead window (default 32, the Nord value) for sweep A/Bs: cold expert
# blobs are ~0.28 MB per matrix, so a wider window may or may not pay on UFS 3.0.
for q in /sys/block/sd*/queue /sys/block/mmcblk*/queue; do
  [ -w "$q/read_ahead_kb" ] && echo "${RA_KB:-32}" > "$q/read_ahead_kb" 2>/dev/null
  [ -w "$q/scheduler" ] && echo none > "$q/scheduler" 2>/dev/null
done

# Optional OneUI debloat (aggressive profile only; NOT run by default): DEBLOAT=1 disables a short
# list of Samsung/carrier background packages for the current user, DEBLOAT=0 re-enables the same
# list. Reversible, no uninstall, packages that are absent are skipped. Frees RAM/CPU for hot
# experts; expect Bixby, Samsung account sync, carrier apps etc. to stop working while disabled.
# Review the list before first use on a phone that is also a daily driver.
if [ -n "$DEBLOAT" ]; then
  for pkg in com.samsung.android.bixby.agent com.samsung.android.bixby.wakeup \
             com.samsung.android.app.spage com.samsung.android.game.gamehome \
             com.samsung.android.game.gametools com.samsung.android.voc \
             com.samsung.android.spay com.samsung.android.spayfw \
             com.samsung.android.themestore com.samsung.android.themecenter \
             com.samsung.android.app.tips com.samsung.android.arzone \
             com.samsung.android.visionintelligence com.samsung.android.mobileservice \
             com.microsoft.skydrive com.microsoft.office.officehubrow \
             com.facebook.katana com.facebook.system com.facebook.appmanager \
             com.netflix.mediaclient com.spotify.music; do
    if [ "$DEBLOAT" = 1 ]; then pm disable-user --user 0 "$pkg" >/dev/null 2>&1
    else pm enable --user 0 "$pkg" >/dev/null 2>&1; fi
  done
  echo "debloat=$DEBLOAT applied (reverse with DEBLOAT=$([ "$DEBLOAT" = 1 ] && echo 0 || echo 1) sh tune.sh)"
fi

echo "tuned ($SOC): $(for p in /sys/devices/system/cpu/cpufreq/policy*; do echo "$(basename $p)=$(cat $p/scaling_cur_freq 2>/dev/null)/$(cat $p/scaling_governor 2>/dev/null)"; done | tr '\n' ' ')"
