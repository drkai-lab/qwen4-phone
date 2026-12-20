#!/usr/bin/env python3
"""Mixed-precision bit-allocation planner (docs/REVOLUTION.md).

Reads per-cell sensitivity measurements (one row per expert/role cell: current bytes and
weighted error, alternative-tier bytes and error) and picks the upgrade set that minimizes
predicted total error under a byte budget, by exact knapsack DP over 1 KiB units.

Upstream lesson baked in (docs/EXPERIMENTS.md, mixB/mixC): per-cell sensitivity did NOT
predict whole-model KL -- a plan predicted 0.67x weighted error and measured 1.18x worse
ho60 KLD before distillation, because live blobs are co-adapted with neighbours and the
router. This planner therefore only proposes candidates; every plan must pass a whole-model
ho60-clean run (quant/s3/ho60_clean.py) before it is trusted, and the JSON says so.

Usage: rev_mixplan.py cells.csv --budget-bytes N [--out plan.json]
CSV header: id,cur_bytes,alt_bytes,cur_err,alt_err
"""
import argparse, csv, json, sys

UNIT = 1024

def plan(rows, budget):
    base = sum(r["cur_bytes"] for r in rows)
    if budget < base:
        sys.exit(f"budget {budget} < current size {base}")
    unit = 1 if budget - base <= 200000 else UNIT
    cap = (budget - base) // unit
    items = []
    for r in rows:
        cost = -(-(r["alt_bytes"] - r["cur_bytes"]) // unit)  # ceil
        gain = r["cur_err"] - r["alt_err"]
        if cost > 0 and gain > 0:
            items.append((r["id"], cost, gain))
    if len(items) * max(cap, 1) > 60_000_000:
        # too large for exact DP (tens of thousands of cells): greedy by gain/byte.
        chosen, spent = [], 0
        for _id, cost, gain in sorted(items, key=lambda x: -x[2] / x[1]):
            if spent + cost <= cap:
                chosen.append(_id); spent += cost
        return _finish(rows, base, budget, chosen, "greedy gain/byte (DP too large)")
    # exact DP; cap is at most pack-size/1KiB ~ 25M worst case, but realistic upgrade
    # budgets are a few hundred MB -> a few hundred thousand units, fine in Python.
    NEG = float("-inf")
    dp = [NEG] * (cap + 1); dp[0] = 0.0
    keep = []
    for _id, cost, gain in items:
        prev = dp[:]
        for c in range(cost, cap + 1):
            if prev[c - cost] != NEG and prev[c - cost] + gain > dp[c]:
                dp[c] = prev[c - cost] + gain
        keep.append(dp[:])
    best = max(range(cap + 1), key=lambda c: dp[c])
    chosen, c = [], best
    for i in range(len(items) - 1, -1, -1):
        before = keep[i - 1][c] if i else (0.0 if c == 0 else NEG)
        if keep[i][c] != before:
            chosen.append(items[i][0]); c -= items[i][1]
    return _finish(rows, base, budget, chosen, "exact knapsack DP")

def _finish(rows, base, budget, chosen, method):
    by_id = {r["id"]: r for r in rows}
    total = base + sum(by_id[i]["alt_bytes"] - by_id[i]["cur_bytes"] for i in chosen)
    err = sum(by_id[i]["alt_err"] if i in chosen else by_id[i]["cur_err"] for i in by_id)
    return {"upgraded": sorted(chosen), "total_bytes": total, "budget_bytes": budget,
            "predicted_error": err, "method": method,
            "warning": "per-cell sensitivity does not predict whole-model KL (mixB/mixC); "
                       "validate with a whole-model ho60-clean run before trusting this plan"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--budget-bytes", type=int, required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    with open(a.csv) as f:
        for r in csv.DictReader(f):
            rows.append({"id": r["id"], "cur_bytes": int(r["cur_bytes"]),
                         "alt_bytes": int(r["alt_bytes"]), "cur_err": float(r["cur_err"]),
                         "alt_err": float(r["alt_err"])})
    out = plan(rows, a.budget_bytes)
    text = json.dumps(out, indent=2)
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(text)

if __name__ == "__main__":
    main()
