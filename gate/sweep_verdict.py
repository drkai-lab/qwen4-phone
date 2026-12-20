#!/usr/bin/env python3
"""Verdict for gate/note10plus_sweep.sh results.tsv: best config by MINIMUM tok/s, bar 11 at 8 experts.
usage: gate/sweep_verdict.py [results.tsv] [bar]
Prints the best row (every knob, so the config is reproducible) and ACCEPT / NOT YET.
Exit 0 on accept, 1 below the bar, 2 on no rows."""
import csv, sys

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'gate/out-note10plus/results.tsv'
    bar = float(sys.argv[2]) if len(sys.argv) > 2 else 11.0
    rows = list(csv.DictReader(open(path), delimiter='\t'))
    if not rows:
        print(f"no rows in {path}"); return 2
    exact = [r for r in rows if not r['stage'].startswith('agg')] or rows
    b = max(exact, key=lambda r: float(r['min_toks']))
    knobs = ' '.join(f"{k}={b[k]}" for k in
                     ('cpus', 'hot', 'draft', 'minu', 'ffnpar', 'spin', 'hcch', 'ra_kb', 'adapt', 'xp', 'suffix', 'stack', 'phrase', 'dq8') if b.get(k))
    print(f"\nbest: {b['label']} {knobs} min {b['min_toks']} tok/s (mean {b['mean_toks']}), "
          f"skin {b['start_skin_c']}->{b['end_skin_c']}C")
    agg = [r for r in rows if r['stage'].startswith('agg')]
    for r in agg:
        print(f"AGGRESSIVE (quality-changing, not strict 8-expert): {r['label']} dynk={r.get('dynk','?')} "
              f"min {r['min_toks']} tok/s (mean {r['mean_toks']}) -- separate verdict, never the default")
    ok = float(b['min_toks']) >= bar
    print(f"ACCEPT: >={bar:g} tok/s min at 8 experts" if ok
          else f"NOT YET: min below {bar:g} tok/s; see docs/NOTE10PLUS.md for the next lever")
    return 0 if ok else 1

if __name__ == '__main__':
    sys.exit(main())
