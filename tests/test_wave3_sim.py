#!/usr/bin/env python3
"""Tests for tools/accept_sim.py (wave-3 acceptance/pass-time simulator).

Synthetic inputs for the fit/parsers; the real upstream logs are only checked
for parse counts and the DFlash-vs-MTP AL ordering, never for exact speeds
(those are estimates). Run: python3 tests/test_wave3_sim.py
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location(
    "accept_sim", os.path.join(ROOT, "tools", "accept_sim.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)

fails = []


def check(name, cond, detail=""):
    print(("ok  " if cond else "FAIL") + " " + name + ("" if cond else "  " + str(detail)))
    if not cond:
        fails.append(name)


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


# --- geometric tokens/pass -------------------------------------------------
check("T(p=0)=1 (bonus only)", sim.tokens_per_pass(0.0, 10) == 1.0)
check("T(K=0)=1", sim.tokens_per_pass(0.9, 0) == 1.0)
check("T(p=0.5,K=60)~2", close(sim.tokens_per_pass(0.5, 60), 2.0, 1e-9))
check("T formula (1-p^(K+1))/(1-p)",
      close(sim.tokens_per_pass(0.56, 10), (1 - 0.56 ** 11) / 0.44, 1e-12))
check("T <= K+1", sim.tokens_per_pass(0.99, 7) <= 8.0)
check("decay lowers T at same p",
      sim.tokens_per_pass(0.8, 10, decay=0.92) < sim.tokens_per_pass(0.8, 10))
check("implied_p inverts T",
      close(sim.implied_p(sim.tokens_per_pass(0.72, 16), 16), 0.72, 1e-6))
check("wave2: T=2.25 needs p~0.56", close(sim.implied_p(2.25, 16), 0.556, 0.005),
      sim.implied_p(2.25, 16))
check("wave2: T=3.5 needs p~0.72", close(sim.implied_p(3.5, 16), 0.715, 0.01),
      sim.implied_p(3.5, 16))

# --- drafted / rows ---------------------------------------------------------
d = sim.expected_drafted(0.56, 10)
check("adaptive drafted = T - S_K", close(d, sim.tokens_per_pass(0.56, 10) - 0.56 ** 10))
check("adaptive drafted ~= T (prof_r9: drafted/pass ~= tok/pass)", abs(d - 2.27) < 0.01, d)
check("fixed mode drafted=K", sim.expected_drafted(0.56, 7, mode="fixed") == 7.0)
check("waste interpolates drafted",
      d < sim.expected_drafted(0.56, 10, waste=0.5) < 10.0)

# --- calibration + monotonicity ---------------------------------------------
base = sim.Params()
anchor = base.predict(0.56, 10)
check("anchor p=0.56 K=10 -> ~11.5 tok/s", close(anchor["tok_s"], 11.5, 0.05), anchor)
check("anchor pass ~197ms", close(anchor["pass_ms"], 197, 3), anchor["pass_ms"])
check("rows = drafted+1", close(anchor["rows"], anchor["drafted"] + 1))
grid = [sim.optimal_k(base, p)[0]["tok_s"] for p in (0.4, 0.56, 0.7, 0.85)]
check("tok/s monotonic in p", grid == sorted(grid) and len(set(grid)) == 4, grid)
check("kernel speedup raises tok/s",
      sim.Params(kernel_speedup=1.3).predict(0.56, 10)["tok_s"] > anchor["tok_s"])
check("thermal derate lowers tok/s",
      sim.Params(thermal_derate=0.9).predict(0.56, 10)["tok_s"] < anchor["tok_s"])
check("thermal 0.9 scales tok/s by 0.9",
      close(sim.Params(thermal_derate=0.9).predict(0.56, 10)["tok_s"],
            0.9 * anchor["tok_s"], 1e-9))
check("waste lowers tok/s",
      sim.Params(draft_waste=0.15).predict(0.7, 10)["tok_s"]
      < base.predict(0.7, 10)["tok_s"])
check("union term lowers tok/s",
      sim.Params(union_ms=2.0).predict(0.7, 10)["tok_s"] < base.predict(0.7, 10)["tok_s"])
check("decay lowers tok/s at same p (no recalibration)",
      sim.Params(decay=0.92).predict(0.7, 10)["tok_s"] < base.predict(0.7, 10)["tok_s"])
best, _ = sim.optimal_k(base, 0.7)
check("optimal K in 3..16", 3 <= best["K"] <= 16, best)
best_w, _ = sim.optimal_k(sim.Params(draft_waste=0.15), 0.7)
check("waste moves Kopt inside range", best_w["K"] < 16, best_w)
best_f, _ = sim.optimal_k(sim.Params(draft_mode="fixed"), 0.56)
check("fixed drafting: small Kopt, far below anchor speed",
      best_f["K"] <= 5 and best_f["tok_s"] < 11.5, best_f)

# --- p needed ---------------------------------------------------------------
need = {t: sim.p_needed(base, t) for t in (15, 17, 18, 19, 20)}
check("15 tok/s needs p~0.72", close(need[15]["p_needed"], 0.715, 0.02), need[15])
check("20 tok/s needs p>0.8 under defaults", need[20]["p_needed"] > 0.8, need[20])
check("p_needed increasing in target",
      [need[t]["p_needed"] for t in (15, 17, 18, 19, 20)]
      == sorted(need[t]["p_needed"] for t in (15, 17, 18, 19, 20)))
check("kernel 1.3 lowers p needed for 20",
      sim.p_needed(sim.Params(kernel_speedup=1.3), 20)["p_needed"]
      < need[20]["p_needed"] - 0.08)
check("thermal 0.9 raises p needed for 20",
      sim.p_needed(sim.Params(thermal_derate=0.9), 20)["p_needed"]
      > need[20]["p_needed"] + 0.03)
check("unreachable target reported, not extrapolated",
      sim.p_needed(base, 100)["p_needed"] is None)
fit_shape = sim.Params(shape="fit")
check("fit shape: 20 unreachable at any p (per-row dominated)",
      sim.p_needed(fit_shape, 20)["p_needed"] is None,
      sim.p_needed(fit_shape, 20))

# --- OLS fit on synthetic data ----------------------------------------------
pts = [{"rows": r, "pass_ms": 100.0 + 30.0 * r} for r in (2, 3, 4, 5, 6)]
f = sim.ols(pts)
check("OLS recovers exact line",
      close(f["fixed_ms"], 100, 1e-6) and close(f["per_row_ms"], 30, 1e-6)
      and close(f["r2"], 1.0, 1e-9) and f["rmse_ms"] < 1e-6, f)
pts_u = [{"rows": r, "pass_ms": 50.0 + 10.0 * r + 4.0 * (8 * r ** 0.76 - 8)}
         for r in (1.5, 2.5, 3.5, 4.5, 5.5, 6.5)]
fu = sim.ols(pts_u, union=True)
check("OLS+union recovers synthetic coefficients",
      close(fu["fixed_ms"], 50, 1e-4) and close(fu["per_row_ms"], 10, 1e-4)
      and close(fu["union_ms_per_expert"], 4, 1e-4), fu)
noisy = [{"rows": r, "pass_ms": 100 + 30 * r + e}
         for r, e in zip((2, 3, 4, 5, 6), (5, -8, 3, -2, 6))]
fn = sim.ols(noisy)
check("noisy fit: residuals reported, R2<1, RMSE>0",
      fn["r2"] < 1 and fn["rmse_ms"] > 0 and len(fn["residuals"]) == 5
      and close(sum(r["resid_ms"] for r in fn["residuals"]), 0, 0.1), fn)

# --- parsers on synthetic logs ----------------------------------------------
with tempfile.TemporaryDirectory() as td:
    prof = os.path.join(td, "prof.log")
    open(prof, "w").write(
        "PROF ngot 128 passes 40 tg_ms_tok 100.00 | verify 90.00 [ embed 1.00 ] "
        "vargmax 0.95 | ngram 0.00 | mtp 9.00 [catchup 4.00 (40 calls) "
        "chain 5.00 (80 steps) | eh 1.00] | obs+commit 0.10 | rest 0.00\n"
        "[K=0 mtp=7 ngmin=1 pskip=0.00 pth=0.80] 128 tok in 12.80s = 10.00 tok/s | "
        "40 passes, 3.20 tok/pass | drafted 120 accepted 84 (70%) | Nhist 4:40 dsteps 120 "
        "| accepted by depth: 30/40 20/30\n"
        "[K=0 mtp=7 ngmin=1 pskip=0.00 pth=0.80] 128 tok in 12.80s = 10.00 tok/s | "
        "40 passes, 3.20 tok/pass | drafted 120 accepted 84 (70%)\n")
    runs, standalone = sim.parse_prof(prof)
    check("prof parser pairs PROF+run, counts standalone",
          len(runs) == 1 and standalone == 1, (runs, standalone))
    r = runs[0]
    check("prof derived rows/pass_ms/draft costs",
          close(r["rows"], 4.0) and close(r["pass_ms"], 320.0)
          and close(r["chain_ms_step"], 8.0) and close(r["catchup_ms_call"], 12.8), r)
    cfg = os.path.join(td, "cfg.log")
    open(cfg, "w").write("### 0:7:1:0:0.8 r1 | bat 69% skin 34908\n"
                         "  code1 9.34 tok/s 3.88 tok/pass drafted 255\n")
    crows = sim.parse_cfg_gate(cfg)
    check("cfg parser rows/pass_ms",
          len(crows) == 1 and close(crows[0]["rows"], 255 * 3.88 / 256 + 1, 1e-9)
          and close(crows[0]["pass_ms"], 1000 * 3.88 / 9.34, 1e-9), crows)
    df = os.path.join(td, "bench-x.out")
    open(df, "w").write(
        '{"label": "x", "n_max": 7, "task": "code", "name": "n", "predicted_n": 96,'
        ' "draft_n": 140, "accepted": 60, "passes": 20, "AL": 4.0, "tok_s": 1, "wall": 9}\n'
        '{"label": "x", "n_max": 7, "block": 8, "AL_by_task": {"code": 4.0},'
        ' "AL_all": 4.0, "summary": true}\n')
    per_task, summaries = sim.parse_dflash([df])
    check("dflash parser AL incl bonus + implied p",
          len(per_task) == 1 and len(summaries) == 1
          and close(per_task[0]["AL_check"], 4.0)
          and close(per_task[0]["rows"], 8.0)
          and close(sim.tokens_per_pass(per_task[0]["implied_p"], 7), 4.0, 1e-6),
          per_task)

# --- real upstream logs (counts / ordering only) -----------------------------
prof_path = os.path.join(ROOT, "results/spec/prof_r9.log")
cfg_path = os.path.join(ROOT, "results/spec/cfg_gate_r9.log")
if os.path.exists(prof_path) and os.path.exists(cfg_path):
    runs, standalone = sim.parse_prof(prof_path)
    crows = sim.parse_cfg_gate(cfg_path)
    check("real prof_r9: 9 paired runs", len(runs) == 9, len(runs))
    check("real cfg_gate_r9: 48 rows", len(crows) == 48, len(crows))
    f = sim.ols(runs + crows)
    check("real combined fit is per-row dominated (intercept << per_row*rows)",
          f["fixed_ms"] < 60 and 70 < f["per_row_ms"] < 90 and f["r2"] > 0.85, f)
    check("real draft costs near calibration constants",
          close(sum(r["chain_ms_step"] for r in runs) / len(runs), 9.6, 0.3)
          and close(sum(r["catchup_ms_call"] for r in runs) / len(runs), 12.7, 0.3))
    import glob as globmod
    per_task, summaries = sim.parse_dflash(
        sorted(globmod.glob(os.path.join(ROOT, "results/spec/dflash/*.out"))))
    cmp_ = sim.compare_al(summaries, "t-dflash2-b8", "t-mtp-7")
    check("real dflash: MTP-7 AL beats DFlash2-b8 on every task",
          cmp_ is not None and all(v["AL_b"] > v["AL_a"]
                                   for v in cmp_["by_task"].values()), cmp_)
    check("real dflash AL values self-consistent",
          all(abs(d["AL"] - d["AL_check"]) < 0.01 for d in per_task))

# --- CLI ----------------------------------------------------------------------
out = subprocess.run([sys.executable, os.path.join(ROOT, "tools/accept_sim.py"),
                      "--json"], capture_output=True, text=True)
check("CLI --json exits 0", out.returncode == 0, out.stderr[-500:])
if out.returncode == 0:
    rep = json.loads(out.stdout)
    check("CLI --json has fit/grid/p_needed/calibration",
          all(k in rep for k in ("fit", "grid", "p_needed", "calibration", "dflash"))
          and set(rep["p_needed"]) >= {"base", "kernel1.3", "thermal0.9"}
          and len(rep["grid"]) >= 10
          and close(rep["calibration"]["anchor_prediction"]["tok_s"], 11.5, 0.05))
out = subprocess.run([sys.executable, os.path.join(ROOT, "tools/accept_sim.py"),
                      "--no-logs"], capture_output=True, text=True)
check("CLI text mode without logs still predicts",
      out.returncode == 0 and "p needed" in out.stdout, out.stderr[-500:])

print(f"\n{len(fails)} failures" if fails else "\nall ok")
sys.exit(1 if fails else 0)
