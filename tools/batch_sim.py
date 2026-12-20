#!/usr/bin/env python3
"""Continuous-batching throughput simulator for Qwen4-Phone as a Pi backend.

Question: Pi (https://pi.dev/) runs several agents against one provider.
Today nordchat serializes them (one engine, one reply at a time). If the
engine instead verified B agent sequences in ONE pass (continuous
batching), how much aggregate throughput does weight reuse buy, and what
does each agent get? All numbers are ESTIMATES from a calibrated
back-of-envelope model, not device measurements.

Calibration (single stream, exact 8 experts, Note10+ SD855 estimate):
  pass = 196 ms at T = 2.25 committed tokens/pass  -> 11.48 tok/s.
  Pass split (upstream profile, docs/NOTE10PLUS.md): dense ~40%,
  routed experts ~38%, rest (GDN/attention/head/draft) ~22%.

Model, for B sequences and T committed tokens/pass/sequence, N = B*T rows:
  dense(N)  = D * (f_d + (1-f_d) * N/T0)      weight unpack once per pass
                                               (fixed share f_d), per-row
                                               matmul for the rest
  routed(N) = R * (f_r * U(N)/U(T0) + (1-f_r) * N/T0)
              U(N) = min(256, 8 * N**0.76)    expert union per layer
                                               (wave-2 fit), f_r = share of
                                               routed time that is union
                                               unpack vs per-row compute
  other(N)  = O * (f_o + (1-f_o) * N/T0)      per-row state/head work,
                                               f_o fixed (draft setup etc.)
with D/R/O the 40/38/22 shares of 196 ms and T0 = 2.25, so
pass_time(1, 2.25) = 196 ms by construction.

Scenarios: "central" (f_d=.70, f_r=.80, f_o=0) and "optimistic"
(f_d=.85, f_r=1.0, f_o=.50: unpack dominates everything). The truth is
unknowable without a batched engine; the spread is the honest answer.

Rows caveat: a speculative pass verifies more rows than it commits
(draft + bonus). N = B*T treats committed tokens as rows, which keeps
the B-scaling ratios right but flatters absolute pass times at large T.
Use --rows-per-token to inflate N.

KV/RAM: ctx_bytes_per_token = 27,796 B (pack/manifest.json). RAM budget
= ram - fixed_gb (manifest 4.96, Android + dense) - hot experts
(hot_per_layer * 40 layers * 843,264 B). What is left is the TOTAL
context pool shared by all B agents (plus one shared-prefix snapshot).
"""
import argparse
import json

PASS_MS = 196.0
T0 = 2.25
SHARES = {"dense": 0.40, "routed": 0.38, "other": 0.22}
EXPERTS = 256
TOPK = 8
UNION_EXP = 0.76
CTX_BYTES_PER_TOKEN = 27796          # pack/manifest.json
EXPERT_BYTES = 843264                # pack/manifest.json
LAYERS = 40
RAM_GB = 12.0                        # Note10+ nominal (profile ram_kb)
FIXED_GB = 4.96                      # manifest fixed_gb (Nord-calibrated)

SCENARIOS = {
    "central":    {"f_dense": 0.70, "f_routed_union": 0.80, "f_other": 0.00},
    "optimistic": {"f_dense": 0.85, "f_routed_union": 1.00, "f_other": 0.50},
}


def union_experts(n_rows):
    """Distinct routed experts touched per layer by n_rows rows (estimate)."""
    if n_rows <= 0:
        return 0.0
    return min(float(EXPERTS), TOPK * n_rows ** UNION_EXP)


def pass_ms(b, t=T0, scenario="central", rows_per_token=1.0):
    """Estimated ms for one batched verify pass: b sequences, t tok/pass each."""
    p = SCENARIOS[scenario]
    n = b * t * rows_per_token
    n0 = T0 * rows_per_token
    dense = PASS_MS * SHARES["dense"] * (p["f_dense"] + (1 - p["f_dense"]) * n / n0)
    routed = PASS_MS * SHARES["routed"] * (
        p["f_routed_union"] * union_experts(n) / union_experts(n0)
        + (1 - p["f_routed_union"]) * n / n0)
    other = PASS_MS * SHARES["other"] * (p["f_other"] + (1 - p["f_other"]) * n / n0)
    return dense + routed + other


def rates(b, t=T0, scenario="central", rows_per_token=1.0):
    """(aggregate tok/s, per-agent tok/s, pass ms) for b concurrent agents."""
    ms = pass_ms(b, t, scenario, rows_per_token)
    agg = b * t / (ms / 1000.0)
    return agg, agg / b, ms


def min_b_for_aggregate(target=20.0, t=T0, scenario="central", b_max=64):
    """Smallest B reaching target aggregate tok/s, or None within b_max."""
    for b in range(1, b_max + 1):
        if rates(b, t, scenario)[0] >= target:
            return b
    return None


def kv_gb(b, ctx):
    """Total KV/state pool for b agents at ctx tokens each, GB (decimal)."""
    return b * ctx * CTX_BYTES_PER_TOKEN / 1e9


def hot_gb(hot_per_layer):
    return hot_per_layer * LAYERS * EXPERT_BYTES / 1e9


def ctx_pool_tokens(hot_per_layer, ram_gb=RAM_GB, fixed_gb=FIXED_GB):
    """Tokens of context that fit after fixed RAM + hot experts (estimate)."""
    left = ram_gb - fixed_gb - hot_gb(hot_per_layer)
    return max(0, int(left * 1e9 / CTX_BYTES_PER_TOKEN))


def shared_prefix_saving_gb(b, prefix_tokens):
    """KV saved if b agents share one prefix snapshot instead of b copies."""
    return max(0, b - 1) * prefix_tokens * CTX_BYTES_PER_TOKEN / 1e9


def table(scenario, t):
    rows = []
    for b in range(1, 9):
        agg, per, ms = rates(b, t, scenario)
        rows.append({"B": b, "pass_ms": round(ms, 1), "agg_tok_s": round(agg, 2),
                     "per_agent_tok_s": round(per, 2),
                     "union_experts_per_layer": round(union_experts(b * t), 1)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rows-per-token", type=float, default=1.0)
    a = ap.parse_args()

    out = {"calibration": {"pass_ms": PASS_MS, "t0": T0,
                           "single_tok_s": round(T0 / (PASS_MS / 1000), 2),
                           "shares": SHARES},
           "tables": {}, "aggregate_20": {}, "kv": {}}
    for sc in SCENARIOS:
        for t in (1.0, 2.25, 3.0):
            out["tables"][f"{sc} T={t}"] = [
                {**r, "pass_ms": round(pass_ms(r["B"], t, sc, a.rows_per_token), 1),
                 "agg_tok_s": round(rates(r["B"], t, sc, a.rows_per_token)[0], 2),
                 "per_agent_tok_s": round(rates(r["B"], t, sc, a.rows_per_token)[1], 2)}
                for r in table(sc, t)]
            b20 = min_b_for_aggregate(20.0, t, sc)
            out["aggregate_20"][f"{sc} T={t}"] = (
                {"B": b20, "agg_tok_s": round(rates(b20, t, sc)[0], 2),
                 "per_agent_tok_s": round(rates(b20, t, sc)[1], 2)} if b20 else None)
    for ctx in (8192, 16384, 32768):
        out["kv"][f"ctx={ctx}"] = {f"B={b}": round(kv_gb(b, ctx), 2) for b in (1, 2, 4, 8)}
    out["kv"]["ctx_pool_tokens_by_hot"] = {
        f"hot={h}": ctx_pool_tokens(h) for h in (224, 192, 176, 160, 144, 128)}
    out["kv"]["shared_prefix_saving_gb_prefix2048"] = {
        f"B={b}": round(shared_prefix_saving_gb(b, 2048), 3) for b in (2, 4, 8)}

    if a.json:
        print(json.dumps(out, indent=1))
        return
    print("ESTIMATES (calibrated model, no batched engine exists yet)")
    print(f"calibration: {PASS_MS:.0f} ms/pass at T={T0} -> "
          f"{T0 / (PASS_MS / 1000):.2f} tok/s single-stream")
    for name, rows in out["tables"].items():
        print(f"\n{name}:  B  pass_ms  agg_tok/s  per_agent  union/layer")
        for r in rows:
            print(f"  {r['B']}  {r['pass_ms']:7.1f}  {r['agg_tok_s']:8.2f}  "
                  f"{r['per_agent_tok_s']:8.2f}  {r['union_experts_per_layer']:6.1f}")
    print("\naggregate 20 tok/s first reached at:")
    for name, v in out["aggregate_20"].items():
        print(f"  {name}: " + (f"B={v['B']} (agg {v['agg_tok_s']}, "
                               f"per-agent {v['per_agent_tok_s']})" if v else ">64"))
    print("\nKV pool GB (27,796 B/token):")
    for ctx in (8192, 16384, 32768):
        print(f"  ctx {ctx}: " + "  ".join(
            f"B={b} {kv_gb(b, ctx):.2f}" for b in (1, 2, 4, 8)))
    print("context pool tokens after fixed 4.96 GB + hot experts (12 GB RAM):")
    for h in (224, 192, 176, 160, 144, 128):
        print(f"  hot={h}/layer ({hot_gb(h):.2f} GB): {ctx_pool_tokens(h):,} tokens total")
    print("shared 2048-token prefix saving: " + "  ".join(
        f"B={b} {shared_prefix_saving_gb(b, 2048):.3f} GB" for b in (2, 4, 8)))


if __name__ == "__main__":
    main()
