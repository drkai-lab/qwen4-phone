#!/system/bin/sh
# Qwen4-only tuning. Run as root. Idempotent; every write is guarded, so a node a given phone
# does not have is a silent no-op. Written for the OnePlus Nord (SM7250) and generalized for the
# Galaxy Note10+ (Snapdragon 855: clusters cpu0/cpu4; Exynos 9825: clusters cpu0/cpu4/cpu6).
# Thermal protection is never touched: no thermal_zone, cooling_device or hotplug-thermal writes.
# scaling_min_freq is raised only to the policy's own scaling_max_freq, and the kernel's thermal
# caps still apply on top of that.
SOC=$(getprop ro.soc.model 2>/dev/null); [ -n "$SOC" ] || SOC=$(getprop ro.board.platform 2>/dev/null)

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
for q in /sys/block/sd*/queue /sys/block/mmcblk*/queue; do
  [ -w "$q/read_ahead_kb" ] && echo 32 > "$q/read_ahead_kb" 2>/dev/null
  [ -w "$q/scheduler" ] && echo none > "$q/scheduler" 2>/dev/null
done

echo "tuned ($SOC): $(for p in /sys/devices/system/cpu/cpufreq/policy*; do echo "$(basename $p)=$(cat $p/scaling_cur_freq 2>/dev/null)/$(cat $p/scaling_governor 2>/dev/null)"; done | tr '\n' ' ')"
