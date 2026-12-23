#!/usr/bin/env bash
# Galaxy Note10+ 8-expert sweep: maximize decode speed, acceptance = MINIMUM >= 11 tok/s on code.
# usage: gate/note10plus_sweep.sh devices/galaxy-note10plus-sd855.yaml [--unrooted] [--quick] [--airplane]
#   --unrooted  no tune.sh, no su: measures what stock OneUI gives before anyone wipes for root
#   --quick     screening pass (1 code prompt x 2 runs per config); the acceptance run is the full pass
#   --airplane  bench conditions: screen off + airplane mode (radios off), HTTP over adb USB forward
#               instead of Wi-Fi; restores radios on exit. Needs USB adb, not Wi-Fi adb.
# Stages, in order, each keeping the previous winner: core sets, hot experts, MTP drafting
# (chain length / stop probability via draft.cfg), work-unit granularity, then single-knob A/Bs
# (FFN_PAR off, HCCH 32, pool spin, SCHED_FIFO, flash readahead). Drafting is exact speculative
# decoding: it changes speed, never answers. Every config: NORD_TOPK=8 verified in the engine log,
# gate code prompts (256 tokens), 3 runs, skin temperature recorded, pause above 42 C, hard stop
# above 46 C (same as gate/srv_gate.sh). Results: gate/out-note10plus/results.tsv; the verdict
# (gate/sweep_verdict.py) uses the MINIMUM tok/s, not the mean. Full pass is ~14 configs, roughly
# 1.5-2 h with cooling; --quick screens in about a third of that.
set -u
cd "$(dirname "$0")/.."
P=$1; shift; UNROOTED=0; QUICK=0; AIRPLANE=0
for a in "$@"; do case $a in --unrooted) UNROOTED=1;; --quick) QUICK=1;; --airplane) AIRPLANE=1;; *) echo "unknown flag $a"; exit 2;; esac; done
D=$(awk '/^adb_serial:/{print $2}' $P); IP=$(awk '/^wifi_ip:/{print $2}' $P); SK=$(awk '/^skin_sensor:/{print $2}' $P)
U=http://$IP:8080; O=gate/out-note10plus; mkdir -p $O
PR="code1 g1 g3"; RUNS=3; [ $QUICK = 1 ] && { PR="code1"; RUNS=2; }
TSV=$O/results.tsv
echo -e "stage\tlabel\tcpus\thot\tdraft\tminu\tffnpar\tspin\thcch\tra_kb\trt_prio\tadapt\txp\tsuffix\tstack\tphrase\tdq8\tdynk\tmin_toks\tmean_toks\tstart_skin_c\tend_skin_c\tfreq_before\tfreq_after" > $TSV

if [ $AIRPLANE = 1 ]; then
  adb -s $D forward tcp:18080 tcp:8080 >/dev/null && U=http://127.0.0.1:18080
  adb -s $D shell 'cmd connectivity airplane-mode enable 2>/dev/null || settings put global airplane_mode_on 1; svc wifi disable; svc data disable; input keyevent KEYCODE_SLEEP' </dev/null >/dev/null 2>&1
  trap 'adb -s $D shell "cmd connectivity airplane-mode disable 2>/dev/null || settings put global airplane_mode_on 0; svc wifi enable" </dev/null >/dev/null 2>&1; adb -s $D forward --remove tcp:18080 >/dev/null 2>&1' EXIT
  echo "bench conditions: airplane mode + screen off, HTTP via adb forward ($U)"
fi

skin() { k=$(adb -s $D shell cat $SK/temp </dev/null 2>/dev/null | tr -dc 0-9); echo ${k:-0}; }
freq() { adb -s $D shell 'cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq 2>/dev/null || cat /sys/devices/system/cpu/cpufreq/policy7/scaling_cur_freq 2>/dev/null' </dev/null | tr -dc 0-9; }
cool() { for i in $(seq 1 90); do [ "$(skin)" -lt 38000 ] && return; sleep 20; done; }
guard() { # pause >42C until <39C, stop >46C
  sk=$(skin)
  if [ "$sk" -gt 42000 ]; then echo "  pause: skin $((sk/1000))C > 42C"; for i in $(seq 1 60); do [ "$(skin)" -lt 39000 ] && break; sleep 20; done; fi
  sk=$(skin); [ "$sk" -gt 46000 ] && { echo "STOP: skin $((sk/1000))C > 46C, let it cool and rerun"; exit 3; }
}

# current winner state, updated stage by stage
CPUS=7,4,5,6,0,1; HOT=200; DRAFT=0:10:1:0:0.9; MINU=2; FFNPAR=1; SPIN=200000; HCCH=64; RA=32; RT=0; ADAPT=0; XP=0; SUFFIX=0; STACK=0; PHRASE=0; DQ8=0; DYNK=off
run_config() { # stage label -- uses the winner-state globals; caller sets the knob under test first
  local stage=$1 label=$2
  cool; guard
  python3 phone/mkargs.py $P --topk 8 --cpus $CPUS --hot $HOT --draft $DRAFT > $O/engine.args.$label
  { echo "export NORD_MINU=$MINU"; echo "export NORD_FFN_PAR=$FFNPAR"; echo "export NORD_SPIN=$SPIN"
    echo "export NORD_HCCH=$HCCH"; [ "$RT" != 0 ] && echo "export NORD_RT_PRIO=$RT"
    [ "$ADAPT" != 0 ] && echo "export NORD_ADAPT_DRAFT=$ADAPT"
    [ "$XP" != 0 ] && echo "export NORD_XPREFETCH=$XP"
    [ "$SUFFIX" != 0 ] && echo "export NORD_SUFFIX=$SUFFIX"
    [ "$STACK" != 0 ] && echo "export NORD_DRAFT_STACK=1"
    [ "$PHRASE" != 0 ] && echo "export NORD_PHRASE=1"
    [ "$DQ8" != 0 ] && echo "export NORD_DENSE_Q8=1"
    [ "$DYNK" != off ] && echo "export NORD_DYNK=$DYNK"; } >> $O/engine.args.$label
  adb -s $D push $O/engine.args.$label /data/local/tmp/chat/engine.args >/dev/null
  # the server re-reads draft.cfg per request; a stale one silently overrides engine.args SWEEP
  adb -s $D shell "echo $DRAFT > /data/local/tmp/chat/draft.cfg" </dev/null >/dev/null
  if [ $UNROOTED = 0 ]; then adb -s $D shell "su -c 'RA_KB=$RA sh /data/local/tmp/nord/tune.sh'" </dev/null >/dev/null 2>&1; fi
  adb -s $D shell 'sh /data/local/tmp/chat/chat.sh stop; sh /data/local/tmp/chat/chat.sh start lan' </dev/null >/dev/null
  sleep 5; curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @gate/rl/hi.json > /dev/null
  log=$(adb -s $D shell 'grep -hE "experts [0-9]+/" /data/local/tmp/chat/engine.log 2>/dev/null | tail -1' </dev/null | tr -d '\r')
  echo "### $stage $label cpus=$CPUS hot=$HOT draft=$DRAFT minu=$MINU ffnpar=$FFNPAR spin=$SPIN hcch=$HCCH ra=$RA rt=$RT adapt=$ADAPT xp=$XP suffix=$SUFFIX stack=$STACK phrase=$PHRASE dq8=$DQ8 dynk=$DYNK | $log"
  case "$log" in *"experts 8/"*) ;; *) echo "FAIL: engine log does not show experts 8/... (got: $log)"; exit 4;; esac
  local t0=$(skin) f0=$(freq) vals=""
  for r in $(seq 1 $RUNS); do for p in $PR; do
    guard
    curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @gate/rl/$p.json > $O/$label-r$r-$p.json
    v=$(python3 -c "import json;print(json.load(open('$O/$label-r$r-$p.json'))['timings']['predicted_per_second'])")
    echo "  $p r$r $v tok/s skin $(( $(skin) / 1000 ))C"; vals="$vals $v"
  done; done
  python3 - $TSV $stage $label $CPUS $HOT $DRAFT $MINU $FFNPAR $SPIN $HCCH $RA $RT $ADAPT $XP $SUFFIX $STACK $PHRASE $DQ8 $DYNK $t0 $(skin) ${f0:-0} $(freq) $vals <<'PY'
import sys
tsv, stage, label, cpus, hot, draft, minu, ffnpar, spin, hcch, ra, rt, adapt, xp, suffix, stack, phrase, dq8, dynk, t0, t1, f0, f1 = sys.argv[1:24]
vals = [float(x) for x in sys.argv[24:]]
row = [stage, label, cpus, hot, draft, minu, ffnpar, spin, hcch, ra, rt, adapt, xp, suffix, stack, phrase, dq8, dynk,
       f"{min(vals):.2f}", f"{sum(vals)/len(vals):.2f}",
       f"{int(t0)/1000:.1f}", f"{int(t1)/1000:.1f}", f0, f1]
open(tsv, 'a').write('\t'.join(row) + '\n')
print(f"  -> min {min(vals):.2f} tok/s, mean {sum(vals)/len(vals):.2f} (freq {f0} -> {f1} kHz)")
PY
}
best() { python3 -c "
import csv,sys
rows=[r for r in csv.DictReader(open('$TSV'),delimiter='\t') if r['stage']==sys.argv[1]]
print(max(rows,key=lambda r:float(r['min_toks']))[sys.argv[2]])" $1 $2; }
# PREV = best min_toks so far; a challenger stage keeps its knob only if it beats PREV
PREV=0; WINNER=
keep() { # stage field default -> sets WINNER, updates PREV (no $(): that would lose PREV in a subshell)
  local m=$(best $1 min_toks)
  if python3 -c "import sys; sys.exit(0 if float('$m') > float('$PREV') else 1)"; then PREV=$m; WINNER=$(best $1 $2); else WINNER=$3; fi
}

# stage 1: core sets (hot 200, draft 10/0.9). all-8 assumes screen-off server mode, UI cores join decode.
CPUS=7,4,5,6,0,1;        run_config cores cpus-4big2little
CPUS=7,4,5,6,0,1,2,3;    run_config cores cpus-all8
CPUS=7,4,5,6;            run_config cores cpus-bigonly
keep cores cpus $CPUS; CPUS=$WINNER; echo "winner cores: $CPUS"
# stage 2: hot experts, only as far as RAM allows (mkargs warns in engine.args if over budget)
HOT=208; run_config hot hot-208
HOT=224; run_config hot hot-224
keep hot hot 200; HOT=$WINNER; echo "winner hot: $HOT"
# stage 3: MTP drafting depth / stop probability (exact speculative decoding; speed only)
for d in 0:10:1:0:0.9 0:7:1:0:0.9 0:10:1:0:0.8 0:12:1:0:0.9; do
  DRAFT=$d; run_config draft draft-$(echo $d | tr ':.' '--')
done
keep draft draft $DRAFT; DRAFT=$WINNER; echo "winner draft: $DRAFT"
# stage 4: work-unit granularity (A55 tail vs big-core utilisation)
MINU=1; run_config minu minu-1
MINU=3; run_config minu minu-3
keep minu minu 2; MINU=$WINNER; echo "winner minu: $MINU"
# stage 5: single-knob A/Bs against the running winner; keep each only if it wins its stage
FFNPAR=0; run_config ffnpar ffnpar-off
keep ffnpar ffnpar 1; FFNPAR=$WINNER; echo "winner ffnpar: $FFNPAR"
HCCH=32; run_config hcch hcch-32
keep hcch hcch 64; HCCH=$WINNER; echo "winner hcch: $HCCH"
SPIN=20000; run_config spin spin-20k
keep spin spin 200000; SPIN=$WINNER; echo "winner spin: $SPIN"
if [ $UNROOTED = 0 ]; then
  RT=10; run_config rt rt-fifo10
  keep rt rt_prio 0; RT=$WINNER; echo "winner rt_prio: $RT"
  RA=128; run_config ra ra-128
  keep ra ra_kb 32; RA=$WINNER; echo "winner ra_kb: $RA"
fi
# stage 6: exact "revolution" prototypes (docs/REVOLUTION.md); keep only if they beat PREV
ADAPT=0.25:0.35:0.1; run_config adapt adapt-draft
keep adapt adapt 0; ADAPT=$WINNER; echo "winner adapt: $ADAPT"
XP=24; run_config xp xprefetch-24
keep xp xp 0; XP=$WINNER; echo "winner xp: $XP"
# stage 8: wave-2 exact prototypes (docs/REVOLUTION.md). Retrieval drafting needs K>0 in the
# draft config (K = retrieval cap, mtpk = MTP chain); stack = MTP first, retrieval extends.
# Phrase memoization needs repeated requests to learn, so it is measured last and its first
# run is warm-up by construction (RUNS>=2 in full pass).
DRAFT_SAVE=$DRAFT
SUFFIX=3:16; DRAFT=12:10:3:0:0.9; run_config suffix suffix-retrieval
keep suffix suffix 0; SUFFIX=$WINNER; echo "winner suffix: $SUFFIX"
if [ "$SUFFIX" = 0 ]; then DRAFT=$DRAFT_SAVE; fi
STACK=1; DRAFT=15:10:3:0:0.9; run_config stack draft-stack
keep stack stack 0; STACK=$WINNER; echo "winner stack: $STACK"
if [ "$STACK" = 0 ]; then DRAFT=$DRAFT_SAVE; [ "$SUFFIX" != 0 ] && DRAFT=12:10:3:0:0.9; fi
PHRASE=1; run_config phrase phrase-memo
keep phrase phrase 0; PHRASE=$WINNER; echo "winner phrase: $PHRASE"
# dense Q8 expansion trades RAM for unpack: if it OOMs or forces hot down, the run fails
# loudly (engine log check) rather than silently -- that is the measurement.
DQ8=1; run_config dq8 dense-q8
keep dq8 dq8 0; DQ8=$WINNER; echo "winner dq8: $DQ8"
# stage 9 (wave 3, exact): longer draft cap + full exact stack. accept_sim says the cap
# binds only once acceptance rises; measuring K=16 now prices that headroom. The combo
# run stacks every exact winner at once (adapt+suffix+stack+phrase+dq8 as won above).
DRAFT_SAVE9=$DRAFT; DRAFT=16:14:3:0:0.9; run_config draft16 draft-k16
keep draft16 draft $DRAFT_SAVE9; DRAFT=$WINNER; echo "winner draft16: $DRAFT"
ADAPT=0.25:0.35:0.1; SUFFIX=3:16; STACK=1; PHRASE=1; DRAFT=16:14:3:0:0.9
run_config combo combo-exact-stack
echo "combo is informational (all exact knobs on); winner state unchanged"
# aggressive stage (quality-changing, breaks strict 8-expert): measured for information,
# never part of the default-profile verdict; sweep_verdict.py reports it separately
DYNK=0.8:4; run_config agg agg-dynk-0.8-4
DYNK=off

echo; column -t -s$'\t' $TSV
# leave the phone on the winning draft config
adb -s $D shell "echo $DRAFT > /data/local/tmp/chat/draft.cfg" </dev/null >/dev/null
python3 gate/sweep_verdict.py $TSV 11
