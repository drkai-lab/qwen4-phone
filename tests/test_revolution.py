#!/usr/bin/env python3
"""Host tests for the revolution prototypes: adapt.h decision logic + quant mix planner.
Synthetic inputs only; no device or model numbers are claimed here."""
import json, subprocess, sys, tempfile, os

ROOT = os.path.join(os.path.dirname(__file__), "..")

C = r"""
#include <stdio.h>
#include <math.h>
#include "adapt.h"
static int fails;
#define CK(cond) do { if (!(cond)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); fails++; } } while (0)
int main(void) {
    NordAdapt a; nord_adapt_init(&a, 0.25f, 0.35f, 0.5f);
    // fixed pth still gates
    CK(nord_adapt_continue(&a, 1, 0.5f, 0.5f, 0.9f) == 0);
    CK(nord_adapt_continue(&a, 1, 0.95f, 0.95f, 0.9f) == 1);
    // cumulative confidence gates even when each step clears pth
    CK(nord_adapt_continue(&a, 4, 0.92f, 0.20f, 0.9f) == 0);
    CK(nord_adapt_continue(&a, 4, 0.92f, 0.30f, 0.9f) == 1);
    // cold start: survival does not gate until enough passes seen
    CK(nord_adapt_continue(&a, 3, 0.95f, 0.8f, 0.9f) == 1);
    // learn that depth>=2 almost never survives: chain must stop there
    for (int i = 0; i < 40; i++) nord_adapt_observe(&a, 2, 6);
    CK(a.surv[0] > 0.9f && a.surv[1] > 0.9f && a.surv[2] < 0.1f);
    CK(nord_adapt_continue(&a, 2, 0.99f, 0.9f, 0.9f) == 0);   // would draft depth 2
    CK(nord_adapt_continue(&a, 1, 0.99f, 0.9f, 0.9f) == 1);   // depth 1 still fine
    float e = nord_adapt_expected(&a, 6);
    CK(e > 2.8f && e < 3.2f);                                  // ~1 + 1 + 1 + ~0
    // perfect acceptance keeps growing
    NordAdapt b; nord_adapt_init(&b, 0.25f, 0.35f, 0.5f);
    for (int i = 0; i < 40; i++) nord_adapt_observe(&b, 10, 10);
    CK(nord_adapt_continue(&b, 9, 0.95f, 0.6f, 0.9f) == 1);
    CK(nord_adapt_expected(&b, 10) > 10.5f);

    // dynamic-k (aggressive): cumulative mass, min_k floor, layer alpha
    float w[8] = {0.50f, 0.20f, 0.10f, 0.08f, 0.05f, 0.03f, 0.02f, 0.02f};
    CK(nord_dynk_keep(w, 8, 0.0f, 4, 1.0f) == 8);    // off
    CK(nord_dynk_keep(w, 8, 0.7f, 4, 1.0f) == 4);    // mass met at 2, floor 4
    CK(nord_dynk_keep(w, 8, 0.7f, 1, 1.0f) == 2);
    CK(nord_dynk_keep(w, 8, 0.95f, 4, 1.0f) == 6);
    CK(nord_dynk_keep(w, 8, 0.7f, 1, 1.3f) == 5);    // important layer demands more mass
    CK(nord_dynk_keep(w, 8, 0.99f, 4, 1.0f) == 8);
    float flat[8] = {0.125f,0.125f,0.125f,0.125f,0.125f,0.125f,0.125f,0.125f};
    CK(nord_dynk_keep(flat, 8, 0.8f, 4, 1.0f) == 7); // flat router keeps most experts
    printf(fails ? "%d FAILURES\n" : "adapt.h OK\n", fails);
    return fails != 0;
}
"""

def test_adapt():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "t.c"); exe = os.path.join(d, "t")
        open(src, "w").write(C)
        subprocess.run(["cc", "-O2", "-I", os.path.join(ROOT, "engine/nord"), src, "-o", exe, "-lm"],
                       check=True, capture_output=True, text=True)
        r = subprocess.run([exe], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        print(r.stdout.strip())

def test_mixplan():
    with tempfile.TemporaryDirectory() as d:
        csv = os.path.join(d, "cells.csv"); out = os.path.join(d, "plan.json")
        # id,cur_bytes,alt_bytes,cur_err,alt_err -- alt = higher precision tier
        rows = ["id,cur_bytes,alt_bytes,cur_err,alt_err",
                "L0e1,1000,2000,10,2",   # gain 8 per +1000B
                "L0e2,1000,2000,9,8",    # gain 1
                "L1e1,1000,3000,10,1"]   # gain 9 per +2000B
        open(csv, "w").write("\n".join(rows) + "\n")
        subprocess.run([sys.executable, os.path.join(ROOT, "quant/rev_mixplan.py"),
                        csv, "--budget-bytes", "6000", "--out", out],
                       check=True, capture_output=True, text=True)
        plan = json.load(open(out))
        assert plan["total_bytes"] <= 6000, plan
        assert set(plan["upgraded"]) == {"L0e1", "L1e1"}, plan  # best gain within budget
        assert "whole-model" in plan["warning"], plan
        print("rev_mixplan OK", plan["total_bytes"], plan["predicted_error"])

if __name__ == "__main__":
    test_adapt(); test_mixplan(); print("ALL PASS")
