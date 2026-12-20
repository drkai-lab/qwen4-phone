#!/usr/bin/env python3
"""Unit tests for phone/mkargs.py. Run: python3 tests/test_mkargs.py"""
import os, subprocess, sys, tempfile

ROOT = os.path.join(os.path.dirname(__file__), '..')
fails = []

def run(profile, *extra):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'phone/mkargs.py'),
                        os.path.join(ROOT, 'devices', profile), *extra],
                       capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr

def check(name, cond, detail=''):
    print(('ok  ' if cond else 'FAIL') + ' ' + name + ('' if cond else '  ' + detail))
    if not cond: fails.append(name)

# Nord: unchanged from before --topk/--hot/--cpus existed (manifest env, 192 hot, cores 7,6,0,1,2,3)
rc, out, _ = run('nord.yaml')
check('nord rc', rc == 0)
check('nord hot/cpus/ctx', '--nvq-hot 192' in out and '--cpus 7,6,0,1,2,3' in out and 'CTX=16384' in out, out)
check('nord topk from manifest', 'export NORD_TOPK=4' in out and 'overriding' not in out, out)
check('nord prefill ui cores', 'export NORD_PREFILL_CPUS=4,5' in out, out)

# Note10+ templates: profile topk=8 must beat the manifest's 4, never silently inherit the fast mode
for prof, cpus, hot in [('galaxy-note10plus-sd855.yaml', '7,4,5,6,0,1', 200),
                        ('galaxy-note10plus-exynos9825.yaml', '6,7,4,5,0,1', 192)]:
    rc, out, _ = run(prof)
    check(prof + ' rc', rc == 0)
    check(prof + ' topk=8', 'export NORD_TOPK=8' in out and 'overriding the pack manifest' in out, out)
    check(prof + ' cpus', f'--cpus {cpus}' in out, out)
    check(prof + f' hot={hot}', f'--nvq-hot {hot}' in out, out)

# SD855 default profile: hot 200 paid with context, draft + ffn_par + mlock exported
rc, out, _ = run('galaxy-note10plus-sd855.yaml')
check('sd855 ctx tradeoff', 'CTX=10240' in out, out)
check('sd855 draft from profile', 'SWEEP="0:10:1:0:0.9"' in out and 'profile draft' in out, out)
check('sd855 ffn_par+mlock', 'export NORD_FFN_PAR=1' in out and 'export NORD_MLOCK=1' in out, out)
check('nord no ffn_par/mlock', 'NORD_FFN_PAR' not in run('nord.yaml')[1] and 'NORD_MLOCK' not in run('nord.yaml')[1])

# aggressive max profile: labeled tradeoffs, still topk 8, never the default
rc, out, _ = run('galaxy-note10plus-sd855-max.yaml')
check('max profile hot/ctx/topk', '--nvq-hot 216' in out and 'CTX=8192' in out and 'export NORD_TOPK=8' in out, out)

# --draft beats profile and manifest; bad draft rejected
rc, out, _ = run('galaxy-note10plus-sd855.yaml', '--draft', '0:7:1:0:0.9')
check('--draft override', 'SWEEP="0:7:1:0:0.9"' in out and '(--draft)' in out, out)
rc, _, err = run('galaxy-note10plus-sd855.yaml', '--draft', 'banana')
check('bad draft rejected', rc != 0, err)

# --topk beats the profile, and beats the manifest on the Nord too
rc, out, _ = run('galaxy-note10plus-sd855.yaml', '--topk', '4')
check('--topk 4 over profile', 'export NORD_TOPK=4' in out, out)
rc, out, _ = run('nord.yaml', '--topk', '8')
check('--topk 8 on nord', 'export NORD_TOPK=8' in out and 'from --topk' in out, out)

# --hot forces the count; over-budget is kept but called out (sweep), in-budget stays quiet
rc, out, _ = run('galaxy-note10plus-sd855.yaml', '--hot', '224')
check('--hot 224 kept + warned', '--nvq-hot 224' in out and 'WARNING' in out and 'over the' in out, out)
rc, out, _ = run('galaxy-note10plus-sd855.yaml', '--hot', '160')
check('--hot 160 quiet, ctx grows', '--nvq-hot 160' in out and 'WARNING' not in out, out)

# --cpus pins decode; unlisted cores join prefill, all-8 leaves no prefill line
rc, out, _ = run('galaxy-note10plus-sd855.yaml', '--cpus', '7,4,5,6,0,1,2,3')
check('--cpus all 8', '--cpus 7,4,5,6,0,1,2,3' in out and 'NORD_PREFILL_CPUS' not in out, out)
rc, out, _ = run('galaxy-note10plus-sd855.yaml', '--cpus', '7,4,5,6')
check('--cpus big only', '--cpus 7,4,5,6 ' in out and 'export NORD_PREFILL_CPUS=0,1,2,3' in out, out)

# invalid overrides fail loudly instead of writing a broken engine.args
for name, extra in [('bad cpus id', ('--cpus', '7,9')), ('dup cpus', ('--cpus', '7,7')),
                    ('bad topk', ('--topk', '0')), ('bad hot', ('--hot', '257'))]:
    rc, _, err = run('galaxy-note10plus-sd855.yaml', *extra)
    check(name + ' rejected', rc != 0, err)

# a heavier Android (OneUI) can raise fixed_gb in the profile; hot experts give way, topk does not
with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
    f.write(open(os.path.join(ROOT, 'devices/galaxy-note10plus-sd855.yaml')).read() + 'fixed_gb: 5.6\n')
    heavy = f.name
r = subprocess.run([sys.executable, os.path.join(ROOT, 'phone/mkargs.py'), heavy],
                   capture_output=True, text=True)
check('fixed_gb override shrinks hot', '--nvq-hot 176' in r.stdout and 'export NORD_TOPK=8' in r.stdout, r.stdout)
os.unlink(heavy)

print(f"\n{len(fails)} failures" if fails else "\nall ok")
sys.exit(1 if fails else 0)
