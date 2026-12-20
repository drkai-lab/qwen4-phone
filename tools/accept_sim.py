#!/usr/bin/env python3
"""Acceptance / pass-time simulator for wave-3 planning (Note10+ SD855, exact 8 experts).

Question it answers: how good does the drafter have to get (per-token acceptance p)
for 15/17/18/19/20 tok/s, at the best draft cap K, with/without kernel speedups
and a thermal derate? Everything here is an ESTIMATE, not a measurement. The only
measured inputs are the upstream Nord (SD765G) logs it parses:

  results/spec/prof_r9.log      PROF lines + tok/pass lines (9 paired runs)
  results/spec/cfg_gate_r9.log  config gate, tok/s + tok/pass + drafted
  results/spec/dflash/*.out     JSONL bench rows; AL = tokens/pass incl. bonus

Model
-----
Acceptance: depth-i conditional acceptance p_i = p * decay^(i-1) (decay=1 default,
pure geometric). Survival S_i = prod_{j<=i} p_j. Tokens/pass incl. the bonus token
    T(K) = sum_{i=0..K} S_i            (S_0 = 1, K = draft cap)
Drafted per pass: the shipped engine stops drafting on confidence (pth), so drafted
is NOT K. In prof_r9, drafted/pass ~= tokens/pass (mean drafted 2.89 vs mean T 2.94
at cap 7), i.e. drafting stops about one token past the accepted run. The default
"adaptive" mode idealises that: E[drafted] = sum_{i=0..K-1} S_i = T - S_K, and
verify rows = drafted + 1. --draft-waste w interpolates towards drafting the full
cap (w=1 == --draft-mode fixed, drafted=K, e.g. an untrimmed block drafter);
w=0 is ideal confidence stopping and makes the cap almost non-binding, which is
itself a finding, not an assumption to hide.
Pass time (base ms, Nord-equivalent), then scaled to SD855:
    pass = sd855_scale / kernel_speedup / thermal_derate *
           (verify_fixed + per_row*rows + union_ms*(U(rows)-U(1))
            + draft_fixed + draft_step*drafted)
    U(rows) = 8 * rows^0.76   (expert-union growth, docs/REVOLUTION.md wave 2)
tok/s = 1000 * T / pass_ms.

Calibration (default): shape from wave 2's normalised split -- 55% of the anchor
pass is fixed, 45% variable -- applied to a Nord anchor pass of 290 ms (the
combined prof+cfg OLS fit prediction at the anchor's 3.27 rows, see --json fit),
with draft_fixed/draft_step taken from prof_r9 (catchup ~12.7 ms/call, MTP chain
~9.6 ms/step on Nord). sd855_scale is then solved so p=0.56, K=10 gives exactly
the current centre estimate 11.5 tok/s (T=2.27, pass ~197 ms; wave 2 quotes
2.25 tok/pass / 196 ms). Changing decay/waste/mode/union does NOT recalibrate:
those are sensitivities measured against the same silicon. --sd855-scale overrides.

Honest caveat the fit forces: OLS on the logs alone gives a near-zero intercept
and ~80-92 ms/row (Nord), because rows only span ~2.8-6.1 and rows co-vary with
workload (acceptance, cold experts, skin temperature, free RAM, page-ins). The
logs cannot identify the fixed/per-row split; extrapolating that fit to rows=1 is
not credible, and its shape would cap speed below 20 tok/s at ANY acceptance.
--shape fit runs predictions on that pessimistic shape so the disagreement is a
number, not a footnote. Default predictions use the wave-2 normalised shape.

Usage: python3 tools/accept_sim.py [--json] [--decay 0.92] [--draft-waste 0.1]
       [--draft-mode fixed] [--shape fit] [--kernel 1.2] [--thermal 0.9]
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

# --- calibration constants (derived from the logs above, 2026-12-20; estimates) ---
ANCHOR_P, ANCHOR_K, ANCHOR_TOK_S = 0.56, 10, 11.5
ANCHOR_BASE_PASS_MS = 290.0     # combined prof+cfg OLS prediction at anchor rows (Nord ms)
FIXED_SHARE = 0.55              # wave-2 normalised split: 55% fixed / 45% per-row+draft
DRAFT_FIXED_MS = 12.7           # prof_r9 mean MTP catchup, ms/call (Nord)
DRAFT_STEP_MS = 9.6             # prof_r9 mean MTP chain, ms/step (Nord)
UNION_EXP = 0.76                # U(rows) = 8*rows^0.76 experts/layer (wave 2)


# ---------------------------------------------------------------- parsers ----
PROF_RE = re.compile(
    r"PROF ngot (\d+) passes (\d+) tg_ms_tok ([\d.]+) \| verify ([\d.]+) \[.*?\]"
    r" vargmax [\d.]+ \| ngram [\d.]+ \| mtp ([\d.]+) \[catchup ([\d.]+) \((\d+) calls\)"
    r" chain ([\d.]+) \((\d+) steps\)")
RUN_RE = re.compile(
    r"\[K=(\d+) mtp=(\d+) ngmin=\d+ pskip=[\d.]+ pth=([\d.]+)\] (\d+) tok in [\d.]+s = "
    r"([\d.]+) tok/s \| (\d+) passes, ([\d.]+) tok/pass \| drafted (\d+) accepted (\d+)")
DEPTH_RE = re.compile(r"accepted by depth:\s*([0-9/ ]*)$")
NHIST_RE = re.compile(r"Nhist ([0-9: ]+) dsteps")


def parse_prof(path):
    """Pair each PROF line with the tok/pass line that follows it.

    PROF component times are ms per generated token (they sum to tg_ms_tok);
    per-pass values multiply by ngot/passes. Standalone tok/pass lines (the
    noprof repeats) are counted but not paired.
    """
    runs, prof, standalone = [], None, 0
    with open(path) as f:
        for line in f:
            m = PROF_RE.search(line)
            if m:
                prof = m.groups()
                continue
            m = RUN_RE.search(line)
            if not m:
                continue
            if prof is None:
                standalone += 1
                continue
            ngot, passes = int(prof[0]), int(prof[1])
            drafted, accepted = int(m.group(8)), int(m.group(9))
            depth = []
            dm = DEPTH_RE.search(line.strip())
            if dm and dm.group(1).strip():
                depth = [tuple(map(int, p.split("/"))) for p in dm.group(1).split()]
            runs.append({
                "source": "prof_r9", "ngot": ngot, "passes": passes,
                "tok_s": float(m.group(5)), "tok_per_pass": float(m.group(7)),
                "drafted": drafted, "accepted": accepted,
                "accept_rate": accepted / drafted if drafted else None,
                "rows": (drafted + passes) / passes,
                "drafted_per_pass": drafted / passes,
                "pass_ms": float(prof[2]) * ngot / passes,
                "verify_ms_pass": float(prof[3]) * ngot / passes,
                "draft_ms_pass": float(prof[4]) * ngot / passes,
                "catchup_ms_call": float(prof[5]) * ngot / int(prof[6]),
                "chain_ms_step": float(prof[7]) * ngot / int(prof[8]),
                "mtp_cap": int(m.group(2)), "pth": float(m.group(3)),
                "depth": depth,
            })
            prof = None
    return runs, standalone


CFG_HDR_RE = re.compile(r"^### ([\d:.]+) r(\d+)")
CFG_ROW_RE = re.compile(r"^\s+(\S+) ([\d.]+) tok/s ([\d.]+) tok/pass drafted (\d+)")


def parse_cfg_gate(path, ngot=256):
    """cfg_gate rows. ngot is not printed; 256 is inferred because drafted/pass
    then stays at/below the config's MTP cap (t3: 372 drafted, T=2.06, cap 3
    needs ngot>=255). Passes = ngot/T, pass_ms = 1000*T/tok_s."""
    rows, cfg, rep = [], None, None
    with open(path) as f:
        for line in f:
            m = CFG_HDR_RE.match(line)
            if m:
                cfg, rep = m.group(1), int(m.group(2))
                continue
            m = CFG_ROW_RE.match(line)
            if m and cfg:
                tok_s, tpp, drafted = float(m.group(2)), float(m.group(3)), int(m.group(4))
                passes = ngot / tpp
                rows.append({
                    "source": "cfg_gate_r9", "config": cfg, "rep": rep,
                    "prompt": m.group(1), "tok_s": tok_s, "tok_per_pass": tpp,
                    "drafted": drafted, "passes": passes,
                    "drafted_per_pass": drafted / passes,
                    "rows": drafted / passes + 1,
                    "pass_ms": 1000.0 * tpp / tok_s, "ngot_assumed": ngot,
                })
    return rows


def parse_dflash(paths):
    """JSONL bench rows. AL = tokens/pass incl. bonus, checked against
    (accepted+passes)/passes. wall/tok_s are host-side and NOT used for the
    phone pass-time fit (different hardware); rows = draft_n/passes + 1."""
    per_task, summaries = [], []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if d.get("summary"):
                    summaries.append({"file": os.path.basename(path), "label": d["label"],
                                      "n_max": d["n_max"], "AL_all": d["AL_all"],
                                      "AL_by_task": d["AL_by_task"]})
                elif "AL" in d:
                    al_check = (d["accepted"] + d["passes"]) / d["passes"]
                    per_task.append({
                        "file": os.path.basename(path), "label": d["label"],
                        "n_max": d["n_max"], "task": d["task"], "name": d["name"],
                        "AL": d["AL"], "AL_check": round(al_check, 3),
                        "draft_n": d["draft_n"], "accepted": d["accepted"],
                        "passes": d["passes"],
                        "rows": d["draft_n"] / d["passes"] + 1,
                        "implied_p": implied_p(d["AL"], d["n_max"]),
                    })
    return per_task, summaries


# -------------------------------------------------------------------- fit ----
def _solve(a, b):
    """Gaussian elimination for small dense systems."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            raise ValueError("singular design matrix")
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def ols(points, union=False):
    """Fit pass_ms = fixed + per_row*rows [+ union_ms*(U(rows)-U(1))].

    points: list of dicts with rows/pass_ms (extra keys kept for residuals).
    Returns coefficients + R2/RMSE/max|residual| + per-point residuals. With
    union=True the rows and U(rows) columns are strongly collinear over the
    observed range, so coefficients can go wild while RMSE barely moves --
    that instability is reported, not hidden.
    """
    def feats(r):
        x = [1.0, r]
        if union:
            x.append(8.0 * r ** UNION_EXP - 8.0)
        return x
    xs = [feats(p["rows"]) for p in points]
    ys = [p["pass_ms"] for p in points]
    k = len(xs[0])
    ata = [[sum(x[i] * x[j] for x in xs) for j in range(k)] for i in range(k)]
    aty = [sum(x[i] * y for x, y in zip(xs, ys)) for i in range(k)]
    coef = _solve(ata, aty)
    resid = [y - sum(c * v for c, v in zip(coef, x)) for x, y in zip(xs, ys)]
    mean_y = sum(ys) / len(ys)
    ss_res = sum(r * r for r in resid)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    out = {
        "n": len(points), "fixed_ms": coef[0], "per_row_ms": coef[1],
        "r2": 1 - ss_res / ss_tot if ss_tot else None,
        "rmse_ms": math.sqrt(ss_res / len(ys)),
        "max_abs_resid_ms": max(abs(r) for r in resid),
        "rows_range": [min(p["rows"] for p in points), max(p["rows"] for p in points)],
        "pass_ms_range": [min(ys), max(ys)],
        "residuals": [{"rows": round(p["rows"], 3), "pass_ms": round(p["pass_ms"], 1),
                       "resid_ms": round(r, 1),
                       "label": p.get("prompt") or p.get("source", "")}
                      for p, r in zip(points, resid)],
    }
    if union:
        out["union_ms_per_expert"] = coef[2]
    return out


# ------------------------------------------------------------------ model ----
@dataclass
class Params:
    decay: float = 1.0
    draft_waste: float = 0.0
    draft_mode: str = "adaptive"      # adaptive | fixed
    fixed_share: float = FIXED_SHARE
    shape: str = "normalized"         # normalized (wave-2 split) | fit (OLS shape)
    union_ms: float = 0.0             # ms per extra union expert/layer, on top
    draft_fixed_ms: float = DRAFT_FIXED_MS
    draft_step_ms: float = DRAFT_STEP_MS
    sd855_scale: float = None         # None -> calibrate at anchor
    kernel_speedup: float = 1.0
    thermal_derate: float = 1.0
    fit_fixed_ms: float = 29.2        # combined OLS (fallback if logs absent)
    fit_per_row_ms: float = 79.9
    _coef: tuple = field(default=None, repr=False)

    def coefficients(self):
        """(verify_fixed_ms, per_row_ms, draft_fixed_ms, draft_step_ms) base Nord ms."""
        if self._coef is not None:
            return self._coef
        if self.shape == "fit":
            # OLS total-pass fit already includes drafting; do not add it again.
            coef = (self.fit_fixed_ms, self.fit_per_row_ms, 0.0, 0.0)
        else:
            t, drafted, rows = tokens_per_pass(ANCHOR_P, ANCHOR_K), None, None
            drafted = expected_drafted(ANCHOR_P, ANCHOR_K)
            rows = drafted + 1
            verify_fixed = self.fixed_share * ANCHOR_BASE_PASS_MS - self.draft_fixed_ms
            per_row = ((1 - self.fixed_share) * ANCHOR_BASE_PASS_MS
                       - self.draft_step_ms * drafted) / rows
            coef = (verify_fixed, per_row, self.draft_fixed_ms, self.draft_step_ms)
        self._coef = coef
        return coef

    def scale(self):
        if self.sd855_scale is not None:
            return self.sd855_scale
        # Calibrate on the default shape only (decay=1, waste=0, adaptive,
        # union=0, kernel=thermal=1) so sensitivities stay comparable.
        base = Params(fixed_share=self.fixed_share, shape=self.shape,
                      draft_fixed_ms=self.draft_fixed_ms, draft_step_ms=self.draft_step_ms,
                      fit_fixed_ms=self.fit_fixed_ms, fit_per_row_ms=self.fit_per_row_ms)
        anchor_pass = base.pass_ms_base(ANCHOR_P, ANCHOR_K)
        return (1000.0 * tokens_per_pass(ANCHOR_P, ANCHOR_K) / ANCHOR_TOK_S) / anchor_pass

    def pass_ms_base(self, p, k):
        vf, per_row, df, ds = self.coefficients()
        drafted = expected_drafted(p, k, self.decay, self.draft_waste, self.draft_mode)
        rows = drafted + 1
        union = self.union_ms * (8.0 * rows ** UNION_EXP - 8.0)
        return vf + per_row * rows + union + df + ds * drafted

    def predict(self, p, k):
        t = tokens_per_pass(p, k, self.decay)
        drafted = expected_drafted(p, k, self.decay, self.draft_waste, self.draft_mode)
        pass_ms = (self.pass_ms_base(p, k) * self.scale()
                   / self.kernel_speedup / self.thermal_derate)
        return {"p": p, "K": k, "tok_per_pass": t, "drafted": drafted,
                "rows": drafted + 1, "pass_ms": pass_ms,
                "tok_s": 1000.0 * t / pass_ms}


def survival(p, k, decay=1.0):
    """[S_0..S_k], S_i = P(first i drafted tokens all accepted)."""
    s, out = 1.0, [1.0]
    for i in range(1, k + 1):
        s *= p * decay ** (i - 1)
        out.append(s)
    return out


def tokens_per_pass(p, k, decay=1.0):
    return sum(survival(p, k, decay))


def expected_drafted(p, k, decay=1.0, waste=0.0, mode="adaptive"):
    if mode == "fixed":
        return float(k)
    adaptive = sum(survival(p, k, decay)[:k])     # T - S_k
    return adaptive + waste * (k - adaptive)


def implied_p(al, k):
    """Geometric p that would give tokens/pass = al at cap k (bisection).
    Label: implied -- a block drafter's acceptance is not a geometric chain."""
    if al <= 1.0:
        return 0.0
    lo, hi = 0.0, 0.9999
    if tokens_per_pass(hi, k) < al:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if tokens_per_pass(mid, k) < al:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def optimal_k(params, p, ks=range(3, 17)):
    preds = [params.predict(p, k) for k in ks]
    best = max(preds, key=lambda d: d["tok_s"])
    return best, preds


def p_needed(params, target, ks=range(3, 17)):
    """Smallest p whose optimal-K tok/s reaches target; None if unreachable
    even at p=0.999 (report the cap instead of extrapolating past 1)."""
    def best_tok_s(p):
        return optimal_k(params, p, ks)[0]["tok_s"]
    cap = best_tok_s(0.999)
    if cap < target:
        return {"target": target, "p_needed": None, "K_opt": None,
                "tok_per_pass": None, "cap_tok_s_at_p_0.999": cap}
    lo, hi = 0.0, 0.999
    for _ in range(70):
        mid = (lo + hi) / 2
        if best_tok_s(mid) < target:
            lo = mid
        else:
            hi = mid
    best, _ = optimal_k(params, hi, ks)
    return {"target": target, "p_needed": hi, "K_opt": best["K"],
            "tok_per_pass": best["tok_per_pass"], "pass_ms": best["pass_ms"],
            "cap_tok_s_at_p_0.999": cap}


def scenario_params(base, kernel=1.0, thermal=1.0):
    return Params(decay=base.decay, draft_waste=base.draft_waste,
                  draft_mode=base.draft_mode, fixed_share=base.fixed_share,
                  shape=base.shape, union_ms=base.union_ms,
                  draft_fixed_ms=base.draft_fixed_ms, draft_step_ms=base.draft_step_ms,
                  sd855_scale=base.sd855_scale, kernel_speedup=kernel,
                  thermal_derate=thermal, fit_fixed_ms=base.fit_fixed_ms,
                  fit_per_row_ms=base.fit_per_row_ms)


# ------------------------------------------------------------------- main ----
def collect(args):
    params = Params(decay=args.decay, draft_waste=args.draft_waste,
                    draft_mode=args.draft_mode, fixed_share=args.fixed_share,
                    shape=args.shape, union_ms=args.union_ms,
                    sd855_scale=args.sd855_scale, kernel_speedup=args.kernel,
                    thermal_derate=args.thermal)
    report = {"kind": "estimate", "anchor": {"p": ANCHOR_P, "K": ANCHOR_K,
                                             "tok_s": ANCHOR_TOK_S},
              "params": {k: getattr(params, k) for k in
                         ("decay", "draft_waste", "draft_mode", "fixed_share", "shape",
                          "union_ms", "kernel_speedup", "thermal_derate")},
              "warnings": []}
    prof_runs, cfg_runs, dflash_task, dflash_sum = [], [], [], []
    if not args.no_logs:
        for path, fn in ((args.prof, "prof"), (args.cfg, "cfg")):
            if not os.path.exists(path):
                report["warnings"].append(f"missing log: {path}")
        if os.path.exists(args.prof):
            prof_runs, standalone = parse_prof(args.prof)
            report["prof_standalone_tokpass_lines"] = standalone
        if os.path.exists(args.cfg):
            cfg_runs = parse_cfg_gate(args.cfg, ngot=args.cfg_ngot)
        dflash_task, dflash_sum = parse_dflash(
            sorted(glob.glob(os.path.join(args.dflash_dir, "*.out"))))
    if prof_runs and cfg_runs:
        combined = ols(prof_runs + cfg_runs)
        params.fit_fixed_ms, params.fit_per_row_ms = combined["fixed_ms"], combined["per_row_ms"]
        params._coef = None
        report["fit"] = {
            "prof_total": ols(prof_runs),
            "prof_verify_only": ols([dict(r, pass_ms=r["verify_ms_pass"]) for r in prof_runs]),
            "cfg_total": ols(cfg_runs),
            "combined_total": combined,
            "combined_union": ols(prof_runs + cfg_runs, union=True),
            "draft_costs_nord_ms": {
                "catchup_per_call_mean": sum(r["catchup_ms_call"] for r in prof_runs) / len(prof_runs),
                "chain_per_step_mean": sum(r["chain_ms_step"] for r in prof_runs) / len(prof_runs),
            },
            "depth_acceptance_prof": depth_profile(prof_runs),
            "caveats": [
                "rows span is narrow and rows co-vary with workload (acceptance, cold "
                "experts, skin temp, free RAM, page-ins): the intercept is an "
                "extrapolation and the fixed/per-row split is not identified by these logs",
                "cfg_gate ngot=256 inferred (drafted/pass <= MTP cap), not printed in log; "
                "r1/r2 reps are near-duplicates, so cfg n overstates independent runs",
                "prof pass_ms from tg_ms_tok*ngot/passes; component times are ms/token",
                "dflash wall/tok_s are host-side, excluded from the phone fit; AL only",
            ],
        }
    report["dflash"] = {"per_task": dflash_task, "summaries": dflash_sum,
                        "dflash2_b8_vs_mtp7_by_task": compare_al(dflash_sum,
                                                                "t-dflash2-b8", "t-mtp-7")}
    vf, per_row, df, ds = params.coefficients()
    report["calibration"] = {
        "sd855_scale": params.scale(),
        "base_coefficients_nord_ms": {"verify_fixed": vf, "per_row": per_row,
                                      "draft_fixed": df, "draft_step": ds},
        "anchor_prediction": params.predict(ANCHOR_P, ANCHOR_K),
        "note": "scale solved for 11.5 tok/s at p=0.56,K=10 on default shape; "
                "decay/waste/mode/union/kernel/thermal are un-recalibrated sensitivities",
    }
    grid_p = [0.40, 0.50, 0.56, 0.60, 0.65, 0.70, 0.72, 0.76, 0.80, 0.85, 0.90]
    report["grid"] = []
    for p in grid_p:
        best, preds = optimal_k(params, p)
        report["grid"].append({"p": p, "optimal": best,
                               "by_K": {d["K"]: d["tok_s"] for d in preds}})
    scenarios = [("base", 1.0, 1.0), ("kernel1.1", 1.1, 1.0), ("kernel1.2", 1.2, 1.0),
                 ("kernel1.3", 1.3, 1.0), ("thermal0.9", 1.0, 0.9),
                 ("kernel1.2+thermal0.9", 1.2, 0.9)]
    # scenario table is relative to base silicon: strip any --kernel/--thermal
    # already applied to the grid so columns stay comparable.
    scen_base = scenario_params(params)
    report["p_needed"] = {}
    for name, kernel, thermal in scenarios:
        sp = scenario_params(scen_base, kernel=kernel, thermal=thermal)
        report["p_needed"][name] = [p_needed(sp, t) for t in args.targets]
    # K=16 fixed here so the implied p and the predicted T refer to the same cap
    report["wave2_crosscheck"] = [
        {"tok_per_pass_target": t, "implied_p_K16": implied_p(t, 16),
         "predicted_tok_s_K16": scen_base.predict(implied_p(t, 16), 16)["tok_s"]}
        for t in (2.25, 3.0, 3.5, 4.0)]
    return report


def depth_profile(prof_runs):
    agg = {}
    for r in prof_runs:
        for i, (a, b) in enumerate(r["depth"], 1):
            x, y = agg.get(i, (0, 0))
            agg[i] = (x + a, y + b)
    return [{"depth": i, "accepted": a, "drafted": b, "rate": a / b}
            for i, (a, b) in sorted(agg.items()) if b]


def compare_al(summaries, label_a, label_b):
    a = next((s for s in summaries if s["label"] == label_a), None)
    b = next((s for s in summaries if s["label"] == label_b), None)
    if not a or not b:
        return None
    return {"a": label_a, "b": label_b,
            "by_task": {t: {"AL_a": a["AL_by_task"].get(t), "AL_b": b["AL_by_task"].get(t)}
                        for t in sorted(set(a["AL_by_task"]) | set(b["AL_by_task"]))},
            "AL_all_a": a["AL_all"], "AL_all_b": b["AL_all"]}


def fmt_fit(name, f):
    extra = (f" union={f['union_ms_per_expert']:.1f}ms/expert"
             if "union_ms_per_expert" in f else "")
    return (f"  {name:18s} n={f['n']:3d} fixed={f['fixed_ms']:7.1f}ms "
            f"per_row={f['per_row_ms']:6.1f}ms{extra} R2={f['r2']:.3f} "
            f"RMSE={f['rmse_ms']:.1f}ms max|resid|={f['max_abs_resid_ms']:.1f}ms "
            f"rows {f['rows_range'][0]:.2f}-{f['rows_range'][1]:.2f}")


def print_text(r):
    print("accept_sim -- ESTIMATES, not measurements (Nord logs + wave-2 normalised shape)")
    for w in r["warnings"]:
        print("  WARNING:", w)
    if "fit" in r:
        print("\nPass-time fit pass_ms = fixed + per_row*rows (Nord SD765G logs):")
        for name in ("prof_total", "prof_verify_only", "cfg_total",
                     "combined_total", "combined_union"):
            print(fmt_fit(name, r["fit"][name]))
        dc = r["fit"]["draft_costs_nord_ms"]
        print(f"  draft costs (Nord): catchup {dc['catchup_per_call_mean']:.1f} ms/call, "
              f"chain {dc['chain_per_step_mean']:.1f} ms/step")
        dp = r["fit"]["depth_acceptance_prof"]
        print("  prof acceptance by depth: " +
              " ".join(f"d{d['depth']}={d['rate']:.2f}" for d in dp))
        for c in r["fit"]["caveats"]:
            print("  caveat:", c)
    cmp_ = r["dflash"]["dflash2_b8_vs_mtp7_by_task"]
    if cmp_:
        print(f"\nDFlash AL (tokens/pass incl bonus, host bench) {cmp_['a']} vs {cmp_['b']}:")
        for task, v in cmp_["by_task"].items():
            print(f"  {task:5s} DFlash2-b8 AL={v['AL_a']:.3f}   MTP-7 AL={v['AL_b']:.3f}")
        print(f"  all   DFlash2-b8 AL={cmp_['AL_all_a']:.3f}   MTP-7 AL={cmp_['AL_all_b']:.3f}"
              "   (MTP-7 ahead on every task; block rows are untrimmed, MTP rows adaptive)")
    cal = r["calibration"]
    ap = cal["anchor_prediction"]
    print(f"\nCalibration: sd855_scale={cal['sd855_scale']:.3f}  base coef (Nord ms) "
          + ", ".join(f"{k}={v:.1f}" for k, v in cal["base_coefficients_nord_ms"].items()))
    print(f"  anchor p=0.56 K=10: T={ap['tok_per_pass']:.2f} drafted={ap['drafted']:.2f} "
          f"rows={ap['rows']:.2f} pass={ap['pass_ms']:.0f}ms -> {ap['tok_s']:.2f} tok/s")
    print("\nPredicted tok/s at optimal K (K=3..16), plus fixed-K columns:")
    print("    p     T@Kopt  Kopt  tok/s@Kopt   K=3    K=5    K=7   K=10   K=16")
    for g in r["grid"]:
        o, by = g["optimal"], g["by_K"]
        print(f"  {g['p']:.2f}   {o['tok_per_pass']:6.2f}  {o['K']:4d}   {o['tok_s']:8.2f}"
              f"   {by[3]:5.2f}  {by[5]:5.2f}  {by[7]:5.2f}  {by[10]:5.2f}  {by[16]:5.2f}")
    print("\nPer-token acceptance p needed (optimal K in brackets):")
    scen = list(r["p_needed"])
    print("  target " + " ".join(f"{s:>22s}" for s in scen))
    for i, t in enumerate([row[0]["target"] if row else None
                            for row in zip(*r["p_needed"].values())]):
        cells = []
        for s in scen:
            d = r["p_needed"][s][i]
            cells.append(f"p={d['p_needed']:.3f} K={d['K_opt']} T={d['tok_per_pass']:.2f}"
                         if d["p_needed"] is not None
                         else f"unreachable (cap {d['cap_tok_s_at_p_0.999']:.1f})")
        print(f"  {t:5.0f}  " + " ".join(f"{c:>22s}" for c in cells))
    print("\nWave-2 crosscheck (T -> implied p -> predicted tok/s; wave2: "
          "2.25->11.5, 3.0->13.6, 3.5->14.8, 4.0->15.9):")
    for w in r["wave2_crosscheck"]:
        print(f"  T={w['tok_per_pass_target']:.2f} p={w['implied_p_K16']:.3f} "
              f"-> {w['predicted_tok_s_K16']:.2f} tok/s")
    print("\nNote: Kopt=16 is a boundary optimum -- under ideal confidence stopping "
          "(waste=0, decay=1)\nthe cap barely binds. --draft-waste 0.15 or --decay 0.92 "
          "(prof depth profile) move\nKopt inside the range and raise p_needed "
          "substantially; try both before quoting the table.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--prof", default=os.path.join(ROOT, "results/spec/prof_r9.log"))
    ap.add_argument("--cfg", default=os.path.join(ROOT, "results/spec/cfg_gate_r9.log"))
    ap.add_argument("--cfg-ngot", type=int, default=256)
    ap.add_argument("--dflash-dir", default=os.path.join(ROOT, "results/spec/dflash"))
    ap.add_argument("--no-logs", action="store_true")
    ap.add_argument("--decay", type=float, default=1.0,
                    help="depth-decay of conditional acceptance (1=pure geometric)")
    ap.add_argument("--draft-waste", type=float, default=0.0,
                    help="0=ideal confidence stopping, 1=draft full cap")
    ap.add_argument("--draft-mode", choices=("adaptive", "fixed"), default="adaptive")
    ap.add_argument("--fixed-share", type=float, default=FIXED_SHARE)
    ap.add_argument("--shape", choices=("normalized", "fit"), default="normalized")
    ap.add_argument("--union-ms", type=float, default=0.0)
    ap.add_argument("--sd855-scale", type=float, default=None)
    ap.add_argument("--kernel", type=float, default=1.0, help="kernel speedup for grid")
    ap.add_argument("--thermal", type=float, default=1.0, help="thermal derate for grid")
    ap.add_argument("--targets", type=float, nargs="+",
                    default=[15, 17, 18, 19, 20])
    args = ap.parse_args(argv)
    report = collect(args)
    if args.json:
        json.dump(report, sys.stdout, indent=1, default=str)
        print()
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
