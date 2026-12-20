#!/usr/bin/env bash
# Galaxy Note10+ 8-expert sweep: find the decode config that holds >=10 tok/s on code, min over runs.
# usage: gate/note10plus_sweep.sh devices/galaxy-note10plus-sd855.yaml [--unrooted] [--quick]
#   --unrooted  no tune.sh, no su: measures what stock OneUI gives before anyone wipes for root
#   --quick     screening pass (1 code prompt x 2 runs per config); the acceptance run is the full pass
# Stages, in order, each keeping the previous winner: core sets, then hot experts, then NORD_MINU.
# Every config: NORD_TOPK=8 verified in the engine log, gate code prompts (256 tokens), 3 runs,
# skin temperature recorded, pause above 42 C, hard stop above 46 C (same as gate/srv_gate.sh).
# Results land in gate/out-note10plus/results.tsv; the verdict uses the MINIMUM tok/s, not the mean.
set -u
cd "$(dirname "$0")/.."
P=$1; shift; UNROOTED=0; QUICK=0
for a in "$@"; do case $a in --unrooted) UNROOTED=1;; --quick) QUICK=1;; *) echo "unknown flag $a"; exit 2;; esac; done
D=$(awk '/^adb_serial:/{print $2}' $P); IP=$(awk '/^wifi_ip:/{print $2}' $P); SK=$(awk '/^skin_sensor:/{print $2}' $P)
U=http://$IP:8080; O=gate/out-note10plus; mkdir -p $O
PR="code1 g1 g3"; RUNS=3; [ $QUICK = 1 ] && { PR="code1"; RUNS=2; }
TSV=$O/results.tsv; echo -e "stage\tconfig\tcpus\thot\tminu\tmin_toks\tmean_toks\tstart_skin_c\tend_skin_c\tfreq_before\tfreq_after" > $TSV

skin() { k=$(adb -s $D shell cat $SK/temp </dev/null 2>/dev/null | tr -dc 0-9); echo ${k:-0}; }
freq() { adb -s $D shell 'cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq 2>/dev/null || cat /sys/devices/system/cpu/cpufreq/policy7/scaling_cur_freq 2>/dev/null' </dev/null | tr -dc 0-9; }
cool() { for i in $(seq 1 90); do [ "$(skin)" -lt 38000 ] && return; sleep 20; done; }
guard() { # pause >42C until <39C, stop >46C
  sk=$(skin)
  if [ "$sk" -gt 42000 ]; then echo "  pause: skin $((sk/1000))C > 42C"; for i in $(seq 1 60); do [ "$(skin)" -lt 39000 ] && break; sleep 20; done; fi
  sk=$(skin); [ "$sk" -gt 46000 ] && { echo "STOP: skin $((sk/1000))C > 46C, let it cool and rerun"; exit 3; }
}

run_config() { # stage label cpus hot minu
  local stage=$1 label=$2 cpus=$3 hot=$4 minu=$5
  cool; guard
  python3 phone/mkargs.py $P --topk 8 --cpus $cpus --hot $hot > $O/engine.args.$label
  echo "export NORD_MINU=$minu" >> $O/engine.args.$label
  adb -s $D push $O/engine.args.$label /data/local/tmp/chat/engine.args >/dev/null
  if [ $UNROOTED = 0 ]; then adb -s $D shell "su -c 'sh /data/local/tmp/nord/tune.sh'" </dev/null >/dev/null 2>&1; fi
  adb -s $D shell 'sh /data/local/tmp/chat/chat.sh stop; sh /data/local/tmp/chat/chat.sh start lan' </dev/null >/dev/null
  sleep 5; curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @gate/rl/hi.json > /dev/null
  # the whole point: 8 experts actually in use, read back from the engine's own log line
  log=$(adb -s $D shell 'grep -h "experts" /data/local/tmp/chat/server.log | tail -1' </dev/null | tr -d '\r')
  echo "### $stage $label cpus=$cpus hot=$hot minu=$minu | $log"
  case "$log" in *"experts 8/"*) ;; *) echo "FAIL: engine log does not show experts 8/... (got: $log)"; exit 4;; esac
  local t0=$(skin) f0=$(freq) vals=""
  for r in $(seq 1 $RUNS); do for p in $PR; do
    guard
    curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @gate/rl/$p.json > $O/$label-r$r-$p.json
    v=$(python3 -c "import json;print(json.load(open('$O/$label-r$r-$p.json'))['timings']['predicted_per_second'])")
    echo "  $p r$r $v tok/s skin $(( $(skin) / 1000 ))C"; vals="$vals $v"
  done; done
  python3 - $TSV $stage $label $cpus $hot $minu $t0 $(skin) ${f0:-0} $(freq) $vals <<'PY'
import sys
tsv, stage, label, cpus, hot, minu, t0, t1, f0, f1 = sys.argv[1:11]
vals = [float(x) for x in sys.argv[11:]]
row = [stage, label, cpus, hot, minu, f"{min(vals):.2f}", f"{sum(vals)/len(vals):.2f}",
       f"{int(t0)/1000:.1f}", f"{int(t1)/1000:.1f}", f0, f1]
open(tsv, 'a').write('\t'.join(row) + '\n')
print(f"  -> min {min(vals):.2f} tok/s, mean {sum(vals)/len(vals):.2f} (freq {f0} -> {f1} kHz)")
PY
}
best() { python3 -c "
import csv,sys
rows=[r for r in csv.DictReader(open('$TSV'),delimiter='\t') if r['stage']==sys.argv[1]]
print(max(rows,key=lambda r:float(r['min_toks']))[sys.argv[2]])" $1 $2; }

# stage 1: core sets (hot 192, minu 2). all-8 assumes screen-off server mode, UI cores join decode.
run_config cores cpus-4big2little 7,4,5,6,0,1 192 2
run_config cores cpus-all8        7,4,5,6,0,1,2,3 192 2
run_config cores cpus-bigonly     7,4,5,6 192 2
CPUS=$(best cores cpus); echo "winner cores: $CPUS"
# stage 2: hot experts, only as far as RAM allows (mkargs warns in engine.args if over budget)
run_config hot hot-208 $CPUS 208 2
run_config hot hot-224 $CPUS 224 2
HOT=$(python3 -c "
import csv
rows=[r for r in csv.DictReader(open('$TSV'),delimiter='\t') if r['stage'] in ('cores','hot') and r['cpus']=='$CPUS']
print(max(rows,key=lambda r:float(r['min_toks']))['hot'])"); echo "winner hot: $HOT"
# stage 3: work-unit granularity (A55 tail vs big-core utilisation)
run_config minu minu-1 $CPUS $HOT 1
run_config minu minu-3 $CPUS $HOT 3

echo; column -t -s$'\t' $TSV
python3 - <<'PY'
import csv
rows = list(csv.DictReader(open('gate/out-note10plus/results.tsv'), delimiter='\t'))
b = max(rows, key=lambda r: float(r['min_toks']))
print(f"\nbest: {b['label']} cpus={b['cpus']} hot={b['hot']} minu={b['minu']} "
      f"min {b['min_toks']} tok/s (mean {b['mean_toks']}), skin {b['start_skin_c']}->{b['end_skin_c']}C")
print("ACCEPT: >=10 tok/s min at 8 experts" if float(b['min_toks']) >= 10
      else "NOT YET: min below 10 tok/s; see docs/NOTE10PLUS.md for the next lever")
PY
