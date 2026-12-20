#!/usr/bin/env python3
"""Synthetic-data tests for gate/sweep_verdict.py. Run: python3 tests/test_sweep_verdict.py"""
import os, subprocess, sys, tempfile
ROOT = os.path.join(os.path.dirname(__file__), '..')
HDR = "stage\tlabel\tcpus\thot\tdraft\tminu\tffnpar\tspin\thcch\tra_kb\trt_prio\tadapt\txp\tdynk\tmin_toks\tmean_toks\tstart_skin_c\tend_skin_c\tfreq_before\tfreq_after\n"
def row(stage,label,mn,mean): return f"{stage}\t{label}\t7,4,5,6,0,1\t200\t0:10:1:0:0.9\t2\t1\t200000\t64\t32\t0\t0\t0\toff\t{mn}\t{mean}\t35.0\t40.0\t2419200\t2419200\n"
fails=[]
def check(name,cond,detail=''):
    print(('ok  ' if cond else 'FAIL')+' '+name+('' if cond else '  '+detail))
    if not cond: fails.append(name)
def verdict(rows,bar='11'):
    with tempfile.NamedTemporaryFile('w',suffix='.tsv',delete=False) as f:
        f.write(HDR+''.join(rows)); path=f.name
    r=subprocess.run([sys.executable,os.path.join(ROOT,'gate/sweep_verdict.py'),path,bar],capture_output=True,text=True)
    os.unlink(path); return r.returncode,r.stdout
rc,out=verdict([row('cores','a','10.50','11.90'),row('draft','b','11.20','11.40')])
check('accept at min>=11, best by min not mean',rc==0 and 'best: b' in out and 'ACCEPT' in out,out)
rc,out=verdict([row('cores','a','10.99','12.50')])
check('mean above bar but min below: NOT YET',rc==1 and 'NOT YET' in out,out)
rc,out=verdict([])
check('no rows: rc 2',rc==2,out)
rc,out=verdict([row('cores','a','10.50','11.90'),row('agg','agg-dynk-0.8-4','13.00','13.50')])
check('aggressive row never wins default verdict',rc==1 and 'best: a' in out and 'AGGRESSIVE' in out,out)
print(f"\n{len(fails)} failures" if fails else "\nall ok"); sys.exit(1 if fails else 0)
