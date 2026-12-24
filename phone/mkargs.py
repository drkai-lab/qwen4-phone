#!/usr/bin/env python3
"""Write the phone's engine.args from its device profile and the model pack manifest.
usage: phone/mkargs.py devices/<id>.yaml [pack/manifest.json] [--ctx N] [--topk N] [--hot N] [--cpus a,b,c] [--draft K:mtpk:ngmin:pskip:pth] > engine.args

What depends on the phone, and how it is chosen:
- RAM left after the fixed part of the pack and Android (fixed_gb, measured on the OnePlus Nord; a profile may
  override it with its own 'fixed_gb:' line when its Android is heavier, e.g. OneUI) is split between hot
  experts and context:
  - hot experts kept in RAM (--nvq-hot): up to hot_target per layer (192, what the Nord's ~12 tok/s on code needs;
    a profile may override with 'hot_target:'). The rest are read from flash when the router picks them, so fewer
    hot experts cost speed, not quality. --hot N forces the count (bench sweeps); context gets what is left, and
    if N does not fit the budget the file says so in a comment instead of silently shrinking it.
  - context (--ctx, CTX): every byte left after the hot experts, at ctx_bytes_per_token, up to the model's ctx_max
    (Qwen4: 1M tokens), at least ctx_min. A full conversation touches all of it, so it is budgeted in full.
  --ctx N picks the context instead and gives the hot experts what is left: a longer context costs speed, a shorter
  one buys it back. A profile 'ctx:' line does the same when --ctx is absent (the aggressive max profile).
- experts per token (NORD_TOPK): --topk wins, then the profile's 'topk:' line, then the pack manifest's env.
  The manifest currently ships NORD_TOPK=4 (the fast mode) even though the README calls 8 the default, so a
  profile that wants 8 must say so itself (the Galaxy Note10+ templates do); when the chosen value differs from
  the manifest's, engine.args carries a comment saying which one won.
- cores (--cpus): fastest cluster first, then the slow cluster; the two highest-numbered slow cores stay free for the
  phone's UI (on the Nord that is 7,6,0,1,2,3) and join only the prompt prefill (NORD_PREFILL_CPUS, 4,5 on the Nord).
  --cpus a,b,c pins decode to exactly those cores instead (bench sweeps, e.g. all 8 cores screen-off, or big cores
  only); every core not listed joins the prefill.
- drafting (SWEEP): --draft wins, then the profile's 'draft:' line, then the manifest draft. Format
  K:mtpk:ngmin:pskip:pth (MTP chain length and stop probability are the speed knobs; drafting is exact
  speculative decoding, so it changes speed, never answers). Note the server re-reads draft.cfg per
  request when that file exists, so a stale draft.cfg silently overrides this line (docs/HISTORY.md).
- profile 'ffn_par: 1' exports NORD_FFN_PAR=1 (parallel MoE epilogue, bit-identical; SD855 profile);
  'mlock: 1' exports NORD_MLOCK=1 (lock anonymous arena/state so zram never swaps per-token data).
"""
import json, os, re, sys

def yaml_min(path):   # the profile is flat key: value plus a 'cores' list; no yaml dependency
    d, cores = {}, []
    for line in open(path):
        line = line.split('#', 1)[0].rstrip()
        m = re.match(r'\s+- \[(\d+),\s*(\d+)\]', line)
        if m: cores.append((int(m.group(1)), int(m.group(2)))); continue
        m = re.match(r'([a-z_]+):\s*(.*)$', line)
        if m: d[m.group(1)] = m.group(2).strip()
    d['cores'] = cores
    return d

def opt(argv, name):   # pull '--name value' out of argv, or None
    if name not in argv: return None
    i = argv.index(name)
    if i + 1 >= len(argv): sys.exit(f"{name} needs a value")
    v = argv[i + 1]; del argv[i:i + 2]; return v

def main():
    argv = sys.argv[1:]
    ctx = opt(argv, '--ctx');   ctx = int(ctx) if ctx is not None else None
    topk = opt(argv, '--topk'); topk = int(topk) if topk is not None else None
    hot_forced = opt(argv, '--hot'); hot_forced = int(hot_forced) if hot_forced is not None else None
    cpus_forced = opt(argv, '--cpus')
    draft_forced = opt(argv, '--draft')
    if not argv: sys.exit(__doc__.splitlines()[1])
    prof = yaml_min(argv[0])
    # A fresh probe of the au unit must keep the measured settings. Explicit
    # profile and command-line values still take priority.
    scv45 = prof.get('model') == 'SCV45'
    if scv45:
        for key, value in {'topk': '8', 'ctx': '16384', 'ffn_par': '1', 'mlock': '1'}.items():
            prof.setdefault(key, value)
    man = json.load(open(argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'pack', 'manifest.json')))
    if 'dotprod' not in prof.get('isa', ''):
        sys.exit(f"{prof.get('soc')} has no ARMv8.2 dot-product instructions; the engine's kernels need them (see AGENTS.md, older phones)")
    if ctx is None and prof.get('ctx'): ctx = int(prof['ctx'])
    ram_gb = int(prof['ram_kb']) * 1024 / 1e9
    slot_gb = man['expert_bytes'] * man['layers'] / 1e9            # one more hot expert in every layer
    bpt = man['ctx_bytes_per_token'] / 1e9                          # GB per token of context
    cmin, cmax = man['ctx_min'], man['ctx_max']
    fixed_gb = float(prof['fixed_gb']) if prof.get('fixed_gb') else man['fixed_gb']
    hot_target = int(prof['hot_target']) if prof.get('hot_target') else man['hot_target']
    budget = ram_gb - fixed_gb                                      # for hot experts + context
    over_gb = 0.0
    if hot_forced is not None:
        if not 0 <= hot_forced <= man['experts']:
            sys.exit(f"--hot {hot_forced}: pick 0 to {man['experts']} experts per layer")
        hot = hot_forced
        if ctx is None:
            ctx = min(cmax, int((budget - hot * slot_gb) / bpt) // 1024 * 1024)
        elif not cmin <= ctx <= cmax:
            sys.exit(f"--ctx {ctx}: pick {cmin} to {cmax} tokens")
        over_gb = hot * slot_gb + max(ctx, cmin) * bpt - budget     # >0: forced past the budget, on purpose (sweep)
    elif ctx is None:                                               # hot experts for the target speed, the rest to context
        hot = min(hot_target, man['experts'], int((budget - cmin * bpt) / slot_gb) // 8 * 8)
        hot = max(0, hot)
        ctx = min(cmax, int((budget - hot * slot_gb) / bpt) // 1024 * 1024)
    else:                                                           # context as asked, hot experts get the rest
        if not cmin <= ctx <= cmax:
            sys.exit(f"--ctx {ctx}: pick {cmin} to {cmax} tokens")
        hot = max(0, min(man['experts'], int((budget - ctx * bpt) / slot_gb) // 8 * 8))
    ctx = max(cmin, ctx)
    ctx_gb = ctx * bpt
    # experts that don't fit stay on flash and are read when the router picks them, so small RAM costs speed, not quality
    if ram_gb < man['min_ram_gb']:
        sys.exit(f"{ram_gb:.1f} GB RAM: below the {man['min_ram_gb']} GB the dense part and Android need")

    # experts per token: --topk, then the profile, then the manifest env (which ships the 4-expert fast mode)
    man_topk = man.get('env', {}).get('NORD_TOPK')
    topk_src = '--topk' if topk is not None else ('profile topk' if prof.get('topk') else None)
    if topk is None and prof.get('topk'): topk = int(prof['topk'])
    if topk is not None and not 1 <= topk <= man['experts']:
        sys.exit(f"--topk {topk}: pick 1 to {man['experts']} experts per token")

    cores = sorted(prof['cores'], key=lambda c: (-c[1], c[0]))
    if cpus_forced is not None:
        try: picked = [int(c) for c in cpus_forced.split(',') if c != '']
        except ValueError: sys.exit(f"--cpus {cpus_forced}: comma-separated core ids, e.g. --cpus 7,4,5,6,0,1")
        known = {c for c, _ in cores}
        if not picked or len(set(picked)) != len(picked) or not set(picked) <= known:
            sys.exit(f"--cpus {cpus_forced}: pick distinct cores from {sorted(known)}")
        cpus = ','.join(str(c) for c in picked)
        ui = sorted(known - set(picked))                            # cores left out of decode join the prefill
    else:
        slow = min(f for _, f in cores)
        fast = [c for c, f in cores if f > slow]
        little = sorted(c for c, f in cores if f == slow)
        ui = little[-2:] if len(cores) >= 8 else []
        if ui: little = little[:-2]                                 # leave two little cores to the UI while it decodes
        cpus = ','.join(str(c) for c in fast + little)

    P = man['files']
    args = (f"--experts {P['experts']} --nvq-rank {P['rank']} --nvq-hot {hot} "
            f"--mtp {P['mtp']} --mtp-experts {P['mtp_experts']} --dense {','.join(P['dense'])} "
            f"--vocab {P['draft_vocab']} --cpus {cpus} --batch 64 --ctx {ctx} --stop {man['stop_token']}")
    print(f"# written by phone/mkargs.py for {prof.get('id')} ({prof.get('model')}), pack {man['name']}")
    print(f"# {ram_gb:.1f} GB RAM -> {hot} of {man['experts']} experts per layer in RAM, the rest read from flash"
          f" ({prof.get('storage_read_mbs', '?')} MB/s); cores {cpus}")
    print(f"# context {ctx} tokens ({ctx_gb:.2f} GB at full length); phone/mkargs.py --ctx N trades hot experts for context")
    if over_gb > 0:
        print(f"# WARNING: --hot {hot} plus this context is {over_gb:.2f} GB over the {budget:.2f} GB budget"
              f" ({ram_gb:.1f} GB RAM - {fixed_gb:.2f} GB fixed); kept as asked for the sweep, watch MemAvailable")
    if topk is not None and str(topk) != str(man_topk):
        print(f"# experts per token: NORD_TOPK={topk} from {topk_src}, overriding the pack manifest's {man_topk}")
    print(f"CTX={ctx}")
    print(f"MODEL={P['trunk']}")
    print(f'ARGS="{args}"')
    draft = draft_forced or prof.get('draft') or man['draft']
    if not re.fullmatch(r'\d+:\d+:\d+:[0-9.]+:[0-9.]+', draft):
        sys.exit(f"--draft {draft}: want K:mtpk:ngmin:pskip:pth, e.g. 0:10:1:0:0.9")
    draft_src = '--draft' if draft_forced else ('profile draft' if prof.get('draft') else 'manifest draft')
    print(f'SWEEP="{draft}"   # drafting K:mtp_chain:ngram_min:pskip:pth ({draft_src})')
    engine = 'nord-android-note10plus' if scv45 else man['engine']
    print(f"ln -sf {engine} nord")
    env = dict(man.get('env', {}))
    if topk is not None: env['NORD_TOPK'] = str(topk)
    for k, v in env.items():
        print(f"export {k}={v}")
    if ui:   # the UI's two little cores join the prompt prefill only (the UI is idle while a prompt is read)
        print(f"export NORD_PREFILL_CPUS={','.join(map(str, ui))}")
    if prof.get('ffn_par') and prof['ffn_par'] != '0':
        print("export NORD_FFN_PAR=1   # parallel MoE epilogue (bit-identical; profile ffn_par)")
    if prof.get('mlock') and prof['mlock'] != '0':
        print("export NORD_MLOCK=1   # lock arena/state in RAM (profile mlock)")
    print("export NORD_CACHE_LIVE=1   # reuse the previous reply's state when the next request extends it")

main()
