#!/usr/bin/env python3
"""Split-inference simulator: Note10+ (SD855) + partner node "Pi". ESTIMATES.

Premise (user, 2026-12-20): at runtime the phone works with "Pi"
(pi.dev), a multi-agent framework -- software, not Raspberry Pi
hardware. A framework provides orchestration, memory and agents; it
provides no FLOPs by itself. The compute/storage/link behind Pi depend
on where its agents run (same phone, another host, external model
APIs), and that host is UNKNOWN. So Pi is modelled as a parameter
vector, read as "whatever Pi routes to":

    compute   pi_verify_ms (full verify pass at reference rows) and/or
              pi_speed (per-layer speed relative to the phone)
    memory    ram_gb / storage_gb (what fraction of the ~24 GB pack fits)
    link      rtt_ms (network only, verify compute excluded) + bw_mbps
    presence  always_on (can precompute / hold caches between passes)

Fine-tuning on thx/Geekom is allowed and irrelevant here; thx as the
runtime verifier is OUT of scope. Two exactness consequences of Pi
being a framework: (1) an external model behind a Pi agent can only
DRAFT (splits a/e) -- phone verification is what keeps output exact
w.r.t. the phone pack; it cannot verify unless it runs the same pack.
(2) Pi agents running on the phone itself share the SD855 and its
thermal budget, so their draft_ms competes with verify instead of
adding a second computer; splits b/c/d then collapse to phone-alone. tools/coop_verify.py already models
"phone drafts, big machine verifies" for thx; this file reuses its
latency-model concepts (RTT separate from verify ms, serial vs 1-deep
optimistic pipeline with invalidation probability, token-only wire
traffic) and generalises the partner to the parameter vector above.
Nothing here is a measurement.

Phone anchor (wave-2 estimate, exact 8 experts): 196 ms/pass at
T = 2.25 tokens/pass ~= 11.5 tok/s. Verify is unpack/compute-bound;
split of the pass is roughly dense ~40%, routed experts ~38%,
GDN/attention ~9%, MTP drafting ~9% (remainder ~4%). Model: 40 layers,
embd 2048, vocab 248320, expert blob 843,264 B, pack ~24 GB.

Exactness: every split below is exactness-preserving *in principle* --
speculative decoding is exact w.r.t. the verifier's distribution for
any drafter, and layer/expert splits compute the same function if the
arithmetic matches. The caveats in coop_verify.py apply unchanged
(quantisation/kernel near-tie flips, KV/GDN rollback, greedy vs
full-distribution shipping at vocab 248320). A split that changes k,
quantisation or sampling is not modelled and would not be exact.

Pass-time shape: verify compute grows with verify rows. Rows use the
adaptive-drafting idealisation from tools/accept_sim.py
(drafted ~= T - S_K, rows = drafted + 1; reference rows 3.27 at
p=0.56, K=10, T~=2.27) and a 55%-fixed / 45%-per-row shape:
    row_scale(rows) = 0.55 + 0.45 * rows / 3.27
so row_scale = 1 at the anchor. pi_verify_ms and the phone verify base
are quoted AT reference rows and scaled by row_scale. This is the
single most debatable shape assumption; it is why very high T does not
give unbounded tok/s on a phone-verified split.

Splits evaluated:
  a) Pi drafts (retrieval/phrase/small model, draft_ms) + phone verifies
  b) phone drafts + Pi verifies (pi_verify_ms grid 30..300)
  c) layer partition, fraction f of layers on Pi, activation transfer
     rows*2048*2 B (fp16) per boundary crossing (1 if contiguous)
  d) expert partition: Pi holds cold experts and streams them per pass
  e) Pi as always-on cache/precompute: phrase/retrieval memory +
     prefix cache; phone queries draft tokens (~200 B) and buys T uplift

Usage: python3 tools/pi_split_sim.py [--json] [--target 20] [--k 10]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass

# ------------------------------------------------------------------ anchor --
PHONE_PASS_MS = 196.0        # ms/pass at T=2.25 (wave-2 estimate)
PHONE_TOK_S = 11.5           # 1000*2.25/196 = 11.48
BASE_P, BASE_K = 0.56, 10    # geometric acceptance giving T ~= 2.27
REF_ROWS = 3.27              # verify rows at the anchor (accept_sim)
REF_DRAFTED = REF_ROWS - 1.0
FIXED_SHARE = 0.55           # fixed share of verify pass (accept_sim shape)
MTP_SHARE = 0.09             # drafting share of the 196 ms pass
PHONE_VERIFY_MS = PHONE_PASS_MS * (1.0 - MTP_SHARE)   # 178.4 ms, verify only
PHONE_DRAFT_MS = 10.0        # token-only/MTP draft per pass (coop_verify)
LAYERS = 40
EMBD = 2048
VOCAB = 248320
EXPERT_BLOB_B = 843_264
PACK_GB = 24.0
EXPERTS_TOTAL_GB = LAYERS * 256 * EXPERT_BLOB_B / 1e9   # ~= 8.6 GB of experts
TOKEN_QUERY_B = 200          # draft-token query/response, order of magnitude

RTT_GRID = [0.2, 1, 2, 5, 10, 25, 50]
BW_GRID = [10, 50, 100, 500, 1000]


@dataclass
class Partner:
    """Pi as parameters. Defaults are a placeholder, not a guess at Pi."""
    pi_verify_ms: float = 100.0    # full verify pass at REF_ROWS
    pi_speed: float = 2.0          # per-layer speed vs phone (layer split)
    draft_ms: float = 5.0          # Pi draft cost per pass (split a)
    rtt_ms: float = 2.0            # network RTT only, excl. compute
    bw_mbps: float = 100.0
    ram_gb: float = 8.0
    storage_gb: float = 32.0
    always_on: bool = True


# ------------------------------------------------------------- acceptance --
def survival(p, k):
    """[S_0..S_k], S_i = P(first i draft tokens all accepted), geometric p."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    s, out = 1.0, [1.0]
    for _ in range(k):
        s *= p
        out.append(s)
    return out


def tokens_per_pass(p, k=BASE_K):
    """T incl. bonus/correction token: sum of survivals."""
    return sum(survival(p, k))


def expected_drafted(p, k=BASE_K):
    """Adaptive drafting: stop ~one token past the accepted run."""
    return tokens_per_pass(p, k) - survival(p, k)[k]


def rows_for(p, k=BASE_K):
    return expected_drafted(p, k) + 1.0


def row_scale(rows):
    return FIXED_SHARE + (1.0 - FIXED_SHARE) * rows / REF_ROWS


def phone_verify_ms(p, k=BASE_K):
    return PHONE_VERIFY_MS * row_scale(rows_for(p, k))


def phone_draft_ms(p, k=BASE_K, base=PHONE_DRAFT_MS):
    """Draft cost grows with drafted length; half fixed, half per-step."""
    return base * (0.5 + 0.5 * expected_drafted(p, k) / REF_DRAFTED)


def phone_alone_tok_s(p=BASE_P, k=BASE_K):
    """Anchor check: p=0.56,K=10 -> T=2.27 over ~197 ms ~= 11.5 tok/s.

    Uses the full 196 ms pass (verify + drafting) scaled by row_scale,
    so it reproduces the anchor instead of the verify-only split.
    """
    t = tokens_per_pass(p, k)
    return 1000.0 * t / (PHONE_PASS_MS * row_scale(rows_for(p, k)))


def invalidation_prob(p, k=BASE_K):
    """P(optimistic pre-draft is thrown away) >= 1 - p^K (coop_verify)."""
    return 1.0 - p ** k


# ------------------------------------------------------------------- link --
def transfer_ms(nbytes, bw_mbps, rtt_ms=0.0, crossings=1, one_way=True):
    """Serialisation + latency for `crossings` boundary crossings.

    Each crossing pays one-way latency (rtt/2) if one_way else a full
    RTT (request/response), plus bytes/bandwidth. bw in Mbit/s.
    """
    if bw_mbps <= 0:
        raise ValueError("bw_mbps must be positive")
    if crossings < 0:
        raise ValueError("crossings must be >= 0")
    if crossings == 0:
        return 0.0
    latency = (rtt_ms / 2.0 if one_way else rtt_ms) * crossings
    serial = crossings * nbytes / (bw_mbps * 125.0)  # B / (B per ms)
    return latency + serial


def activation_bytes(rows, crossings=1):
    """fp16 hidden states crossing a layer boundary: rows*2048*2 B each."""
    return rows * EMBD * 2 * crossings


# ----------------------------------------------------------------- splits --
def split_a_pi_drafts(draft_ms, rtt_ms, p=BASE_P, k=BASE_K, pipeline=False):
    """Pi drafts, phone verifies. Pass = draft + RTT + phone verify.

    The phone verify wall (~178 ms at anchor rows) is untouched, so this
    split only wins through draft QUALITY (higher p -> higher T), and
    higher T also means more verify rows. pipeline=True pre-drafts the
    next pass during verify; the pre-draft assumes all-accept and is
    discarded with prob >= 1-p^K (coop_verify's model).
    """
    t = tokens_per_pass(p, k)
    verify = phone_verify_ms(p, k)
    wait = draft_ms + rtt_ms + transfer_ms(TOKEN_QUERY_B, 100.0)
    if not pipeline:
        pass_ms = wait + verify
    else:
        p_inv = invalidation_prob(p, k)
        pass_ms = verify + (1 - p_inv) * max(0.0, wait - verify) \
            + p_inv * wait
    return {"split": "a_pi_drafts", "draft_ms": draft_ms, "rtt_ms": rtt_ms,
            "p": p, "K": k, "tok_per_pass": t, "pass_ms": pass_ms,
            "tok_s": 1000.0 * t / pass_ms, "pipeline": pipeline}


def split_b_pi_verifies(pi_verify_ms, rtt_ms, p=BASE_P, k=BASE_K,
                        draft_base_ms=PHONE_DRAFT_MS):
    """Phone drafts (token-only wire traffic), Pi verifies the full model.

    pi_verify_ms is Pi's verify pass at REF_ROWS, scaled by row_scale.
    This is coop_verify.py's split with thx replaced by the Pi parameter
    vector; Pi must hold the whole pack (storage >= ~24 GB) and enough
    RAM / fast storage for its resident set, whatever that turns out to
    be for the real Pi.
    """
    t = tokens_per_pass(p, k)
    pass_ms = (phone_draft_ms(p, k, draft_base_ms) + rtt_ms
               + transfer_ms(TOKEN_QUERY_B, 100.0)
               + pi_verify_ms * row_scale(rows_for(p, k)))
    return {"split": "b_pi_verifies", "pi_verify_ms": pi_verify_ms,
            "rtt_ms": rtt_ms, "p": p, "K": k, "tok_per_pass": t,
            "pass_ms": pass_ms, "tok_s": 1000.0 * t / pass_ms}


def split_c_layer(f, pi_speed, rtt_ms, bw_mbps, p=BASE_P, k=BASE_K,
                  crossings=1, pipeline=False):
    """Fraction f of the 40 layers on Pi, contiguous split.

    Serial (the honest single-stream model): layers are sequential, so
    compute = phone_part + pi_part; the devices never work at the same
    time within a pass. f=0 and f=1 degenerate to single-device (no
    boundary crossing: tokens in, token out). Interior f pays the
    activation transfer and, at fixed pi_speed, is dominated by an
    endpoint on latency alone -- its reasons to exist are capacity
    (Pi cannot hold the whole pack), thermals, or privacy, not speed.

    pipeline=True is an UPPER BOUND, not a plan: it assumes successive
    passes (or rows, or sequences) overlap so throughput is set by the
    slower stage. A single speculative stream cannot do this -- pass
    n+1's draft depends on pass n's accepted prefix -- and row-level
    pipelining fights GDN recurrent state, KV order, and the expert
    union batching that makes verify cheap. Multi-sequence serving or
    optimistic draft trees could approach it; one user chatting cannot.

    State residency: whichever side owns a layer owns its KV cache and
    GDN recurrent state, including rollback of rejected speculative
    rows. Splitting mid-model means the boundary hidden states for
    rejected rows must also be discarded consistently on both sides.
    """
    if not 0.0 <= f <= 1.0:
        raise ValueError("f must be in [0, 1]")
    if pi_speed <= 0:
        raise ValueError("pi_speed must be positive")
    t = tokens_per_pass(p, k)
    rows = rows_for(p, k)
    total = PHONE_PASS_MS * row_scale(rows)
    phone_part = (1.0 - f) * total
    pi_part = f * total / pi_speed
    xfer = 0.0 if f in (0.0, 1.0) else transfer_ms(
        activation_bytes(rows), bw_mbps, rtt_ms, crossings=crossings)
    if pipeline:
        # Throughput bound: bottleneck stage + transfer stage.
        pass_ms = max(phone_part, pi_part, xfer)
    else:
        pass_ms = phone_part + pi_part + xfer
    return {"split": "c_layer", "f": f, "pi_speed": pi_speed,
            "rtt_ms": rtt_ms, "bw_mbps": bw_mbps, "p": p, "K": k,
            "tok_per_pass": t, "rows": rows, "phone_part_ms": phone_part,
            "pi_part_ms": pi_part, "transfer_ms": xfer,
            "activation_bytes": activation_bytes(rows, crossings)
            if f not in (0.0, 1.0) else 0.0,
            "pass_ms": pass_ms, "tok_s": 1000.0 * t / pass_ms,
            "pipeline_upper_bound": pipeline}


def balanced_f(pi_speed):
    """f where phone_part == pi_part (pipeline upper-bound optimum)."""
    return pi_speed / (1.0 + pi_speed)


def split_d_expert_stream(cold_per_pass, bw_mbps, rtt_ms=2.0,
                          local_stall_ms=2.0, overlap_frac=0.0,
                          request_rtts=1.0, p=BASE_P, k=BASE_K):
    """Pi holds cold experts; phone streams the ones a pass touches.

    bytes = cold_per_pass * 843,264. Upstream logs put cold experts at
    ~25-45 per TOKEN at lower hot counts (~19 MB/token upper bound at
    192 hot ~= 22 experts/token); per pass the union over rows grows
    sub-linearly, so cold_per_pass is a parameter, not derived here.

    The catch is the baseline: at 192+ hot, cold experts are a minority
    cost (cold A/B moved speed ~0-1%, i.e. local stall of order <=2 ms
    per pass) because most "cold" blobs are page-cached in RAM and
    reads overlap compute. Streaming replaces local_stall_ms with
    stream time; it only wins if the link delivers the bytes faster
    than that small stall, which needs very high bandwidth (see
    breakeven_bw_mbps). Prefetch prediction (router lookahead) can hide
    stream time behind compute: overlap_frac is the hidden share.
    request_rtts counts synchronisation round trips: 1 if the pass's
    cold set is requested in one batch / prefetched, up to ~40 if each
    layer waits on the router before fetching (that variant is dead on
    any RTT above ~0.1 ms). Pi *computing* cold experts instead of
    streaming weights has the same per-layer synchronisation problem:
    40 crossings of rows*4096 B plus 40 half-RTTs per pass.
    """
    if not 0.0 <= overlap_frac <= 1.0:
        raise ValueError("overlap_frac must be in [0, 1]")
    t = tokens_per_pass(p, k)
    nbytes = cold_per_pass * EXPERT_BLOB_B
    stream = transfer_ms(nbytes, bw_mbps)
    added = stream * (1.0 - overlap_frac) + request_rtts * rtt_ms
    base = PHONE_PASS_MS * row_scale(rows_for(p, k))
    pass_ms = base - local_stall_ms + added
    return {"split": "d_expert_stream", "cold_per_pass": cold_per_pass,
            "bytes_per_pass": nbytes, "bw_mbps": bw_mbps,
            "rtt_ms": rtt_ms, "stream_ms": stream,
            "local_stall_ms": local_stall_ms, "overlap_frac": overlap_frac,
            "pass_ms": pass_ms, "tok_per_pass": t,
            "tok_s": 1000.0 * t / pass_ms,
            "beats_local": added < local_stall_ms}


def local_stall_ms(cold_per_pass, flash_mbps, cache_hit_frac,
                   overlap_frac=0.0):
    """Local cold-expert stall: uncached bytes off flash, partly hidden."""
    nbytes = cold_per_pass * EXPERT_BLOB_B * (1.0 - cache_hit_frac)
    return nbytes / (flash_mbps * 1000.0) * (1.0 - overlap_frac)  # MB/s->B/ms


def breakeven_bw_mbps(cold_per_pass, local_stall, rtt_ms=0.0,
                      overlap_frac=0.0, request_rtts=1.0):
    """Link bandwidth at which Pi streaming ties the local stall.

    None if request RTT alone already exceeds the local stall (no
    bandwidth can fix latency), or if overlap hides everything.
    """
    budget = local_stall - request_rtts * rtt_ms
    if budget <= 0:
        return None
    if overlap_frac >= 1.0:
        return 0.0
    nbytes = cold_per_pass * EXPERT_BLOB_B
    return nbytes * (1.0 - overlap_frac) / budget / 125.0


def split_e_cache(rtt_ms, tok_per_pass, lookup_ms=1.0, miss_frac=1.0,
                  k=BASE_K):
    """Pi as always-on phrase/retrieval/prefix cache; phone verifies.

    Phone sends ~200 B of context tail, Pi returns draft tokens from
    memory it maintains between passes (phrase memory, retrieval index,
    user-adapted draft state). Marginal Pi compute is a lookup, so the
    cost is RTT + lookup on the fraction of passes that actually query
    (miss_frac < 1 if Pi precomputes drafts for the predicted next
    context while the phone verifies -- always_on is what buys this).
    The benefit is entirely T uplift; rows ~= T+1 under adaptive
    drafting, so verify cost grows with the uplift it buys.

    Prefix cache is separate: it saves prefill, not decode. Amortised
    saving per generated token = prefill_saved_ms / tokens_generated;
    it does not move steady-state tok/s and is not in pass_ms here.
    """
    rows = tok_per_pass + 1.0
    verify = PHONE_VERIFY_MS * row_scale(rows)
    added = miss_frac * (rtt_ms + lookup_ms
                         + transfer_ms(TOKEN_QUERY_B, 100.0))
    pass_ms = verify + added
    return {"split": "e_cache", "rtt_ms": rtt_ms, "lookup_ms": lookup_ms,
            "miss_frac": miss_frac, "tok_per_pass": tok_per_pass,
            "pass_ms": pass_ms, "tok_s": 1000.0 * tok_per_pass / pass_ms}



# ------------------------------------------------------- Pi 5 8GB preset --
# Concrete preset the user can prepare. Specs as given (2026-12-20):
# 4x Cortex-A76 @2.4 GHz, 8 GB LPDDR4X ~17 GB/s, GbE, NVMe via PCIe,
# USB3, always-on, active cooling. Derived parameters are ESTIMATES:
# pi_speed ~0.85 (range 0.7-1.0): A76 cores resemble the SD855's big
# cores (4x2.4 GHz vs 1x2.84+3x2.42 GHz + 2xA55) and active cooling
# helps sustained clocks, but memory bandwidth is ~half the SD855's
# paper figure; verify is unpack/compute-bound, so CPU dominates.
# GbE LAN RTT ~0.2-1 ms. NVMe on Pi 5 PCIe is ~400-500 MB/s at Gen2 x1
# (Gen3 x1 unofficially ~800 MB/s); nvme_mbps is a parameter.
PI5_SPECS = {"cpu": "4x Cortex-A76 @2.4GHz", "ram_gb": 8.0,
             "mem_bw_gbs": 17.0, "link": "GbE", "storage": "NVMe/PCIe",
             "always_on": True, "cooling": "active"}
PI5_PI_SPEED = 0.85
PI5_USABLE_RAM_GB = 6.5   # after OS + Pi framework/agents (estimate)


def pi5_preset(nvme_gb=256.0):
    """Partner preset for a prepared Pi 5 8GB. nvme_gb is assumed --
    the user did not specify a drive size; only >=24 GB matters here."""
    return Partner(pi_verify_ms=PHONE_VERIFY_MS / PI5_PI_SPEED,
                   pi_speed=PI5_PI_SPEED, draft_ms=3.0, rtt_ms=0.5,
                   bw_mbps=1000.0, ram_gb=8.0, storage_gb=nvme_gb,
                   always_on=True)


def pi5_verify_ms(nonresident_gb_per_pass=0.0, nvme_mbps=450.0,
                  pi_speed=PI5_PI_SPEED):
    """Pi 5 full-verify pass: compute lower bound + NVMe streaming.

    8 GB RAM cannot resident-hold the 24 GB pack (experts alone are
    ~8.6 GB; dense/head/MTP are the rest, and dense matrices are
    touched every pass). With ~6.5 GB usable, part of every pass's
    working set streams from NVMe. nonresident_gb_per_pass is the
    uncached bytes a pass actually reads -- unknown, so gridded.
    Even at zero streaming the compute bound (~210 ms) is >2x the
    <=93 ms split (b) needs at RTT10: Pi 5 verify cannot reach 20.
    """
    compute = PHONE_VERIFY_MS / pi_speed
    stream = nonresident_gb_per_pass * 1e9 / (nvme_mbps * 1000.0)
    return {"compute_only_ms": compute, "nvme_stream_ms": stream,
            "pi_verify_ms": compute + stream,
            "nonresident_gb_per_pass": nonresident_gb_per_pass,
            "nvme_mbps": nvme_mbps}


def role_framework_host(contention_frac, ram_freed_gb=1.0, k=BASE_K):
    """Pi 5 hosts the Pi framework/agents/tools; phone only infers.

    Benefit is relative to the framework running ON the phone: if it
    steals contention_frac of phone CPU during decode, moving it off
    restores that share (it does not exceed the clean phone anchor).
    If the framework would run on another always-on host anyway, this
    role adds ~0 tok/s. Freed phone RAM buys hot experts / context:
    1 GB ~= 29 extra hot experts per layer, but cold stall is already
    ~2 ms/pass, so the speed value is small; context is the real gain.
    Tool execution on Pi 5 also stops tools competing with decode and
    can run while the phone generates (TTFT/accuracy, not tok/s).
    """
    if not 0.0 <= contention_frac < 1.0:
        raise ValueError("contention_frac must be in [0, 1)")
    clean = phone_alone_tok_s(BASE_P, k)
    return {"contention_frac": contention_frac,
            "tok_s_framework_on_phone": clean * (1.0 - contention_frac),
            "tok_s_framework_on_pi5": clean,
            "gain_frac": contention_frac / (1.0 - contention_frac)
            if contention_frac else 0.0,
            "ram_freed_gb": ram_freed_gb,
            "extra_hot_experts_per_layer":
                ram_freed_gb * 1e9 / EXPERT_BLOB_B / LAYERS}


def role_batching(n_seq, k=BASE_K):
    """Pi 5 as batching coordinator for multi-agent requests.

    B sequences verified together: rows scale with B, pass cost is
    sub-linear (55% fixed shape), so AGGREGATE tok/s rises while
    per-sequence tok/s falls. This is throughput for parallel agents,
    not single-stream speed. Caveats: expert-union growth, KV/GDN
    state per sequence, and phone RAM for B contexts are not modelled;
    acceptance per sequence assumed unchanged.
    """
    if n_seq < 1:
        raise ValueError("n_seq must be >= 1")
    t = tokens_per_pass(BASE_P, k)
    rows = n_seq * REF_ROWS
    pass_ms = PHONE_PASS_MS * row_scale(rows)
    agg = 1000.0 * n_seq * t / pass_ms
    return {"n_seq": n_seq, "rows": rows, "pass_ms": pass_ms,
            "aggregate_tok_s": agg, "per_seq_tok_s": agg / n_seq}


def pi5_roles(target=20.0, k=BASE_K):
    """Tok/s contribution per Pi 5 role. Estimates; see docstrings."""
    pi5 = pi5_preset()
    return {
        "specs": PI5_SPECS, "preset": vars(pi5),
        "capacity": capacity(pi5),
        "ram_note": "8GB RAM (~~6.5GB usable) cannot resident-hold the "
                    "24GB pack; NVMe holds it, RAM holds a hot subset",
        "verify": [pi5_verify_ms(gb, nvme)
                   for gb in (0.0, 0.25, 0.5, 1.0, 2.0)
                   for nvme in (450.0,)],
        "verify_tok_s_compute_only": split_b_pi_verifies(
            pi5.pi_verify_ms, pi5.rtt_ms, BASE_P, k)["tok_s"],
        "layer_serial": [split_c_layer(f, PI5_PI_SPEED, pi5.rtt_ms,
                                       pi5.bw_mbps, BASE_P, k)
                         for f in (0.25, 0.5, 0.75, 0.9, 1.0)],
        "layer_interleaved_40_crossings": split_c_layer(
            0.5, PI5_PI_SPEED, pi5.rtt_ms, pi5.bw_mbps, BASE_P, k,
            crossings=LAYERS),
        "layer_pipeline_upper_bound": split_c_layer(
            balanced_f(PI5_PI_SPEED), PI5_PI_SPEED, pi5.rtt_ms,
            pi5.bw_mbps, BASE_P, k, pipeline=True),
        "draft": [split_a_pi_drafts(d, pi5.rtt_ms, p, k)
                  for d in (1, 3, 10, 25)
                  for p in (0.56, 0.65, 0.72, 0.82)],
        "expert_stream_gbe": [split_d_expert_stream(c, 1000.0,
                                                    pi5.rtt_ms)
                              for c in (25, 35, 45)],
        "cache": [split_e_cache(pi5.rtt_ms, t)
                  for t in (2.25, 2.75, 3.0, 3.5, 4.94)],
        "framework_host": [role_framework_host(c)
                           for c in (0.0, 0.05, 0.10, 0.20)],
        "batching": [role_batching(b, k) for b in (1, 2, 4, 8)],
        "accuracy_roles": {
            "rag_rerank": "retrieval+rerank on Pi 5 in parallel with "
                          "phone prefill/decode: accuracy/TTFT gain, "
                          "~0 steady-state tok/s; retrieved text also "
                          "enables copy-drafting (split a/e p uplift) "
                          "on grounded tasks",
            "tool_exec": "tools run off-phone, overlapped with decode; "
                         "frees phone CPU/RAM (framework_host role)",
            "voting": "multi-agent self-consistency via phone backend: "
                      "accuracy up, tok/s down ~1/n_samples",
            "expert_set_swap": "domain hot-expert sets staged on NVMe, "
                               "pushed to phone between sessions "
                               "(8.6GB experts ~= 69s at GbE line rate); "
                               "in-pass streaming does not pay (split d)",
        },
    }


# --------------------------------------------------------------- capacity --
def capacity(partner: Partner, f=None):
    """What Pi's RAM/storage allow, parametrically. Estimates only.

    Layer fraction f needs roughly f * 24 GB of pack on Pi storage.
    Full verify needs the whole pack plus a resident set whose size
    depends on Pi's engine (phone mirrors ~12 GB RAM; a fast-NVMe node
    could resident-set less and pay in pi_verify_ms instead -- the
    parameterisation already charges for that). Cold-expert holding
    needs a slice of the ~8.6 GB expert total. Draft/cache splits need
    MBs-to-a-few-GB (phrase/retrieval index, or a small draft model).
    """
    out = {
        "storage_gb": partner.storage_gb, "ram_gb": partner.ram_gb,
        "max_layer_f_by_storage": min(1.0, partner.storage_gb / PACK_GB),
        "can_hold_full_pack": partner.storage_gb >= PACK_GB,
        "experts_total_gb": EXPERTS_TOTAL_GB,
        "can_hold_all_experts": partner.storage_gb >= EXPERTS_TOTAL_GB,
        "always_on": partner.always_on,
    }
    if f is not None:
        out["f"] = f
        out["f_storage_gb_needed"] = f * PACK_GB
        out["f_fits_storage"] = f * PACK_GB <= partner.storage_gb
    return out


# ---------------------------------------------------------------- solvers --
def _bisect(fn, target, lo, hi, increasing=True, iters=80):
    """Smallest x in [lo,hi] with fn(x) >= target (increasing), or the
    largest x with fn(x) >= target (decreasing). None if unreachable."""
    if increasing:
        if fn(hi) < target:
            return None
        if fn(lo) >= target:
            return lo
    else:
        if fn(lo) < target:
            return None
        if fn(hi) >= target:
            return hi
    for _ in range(iters):
        mid = (lo + hi) / 2
        if (fn(mid) >= target) == increasing:
            hi = mid
        else:
            lo = mid
    return hi if increasing else lo


def required_p_split_a(draft_ms, rtt_ms, target=20.0, k=BASE_K,
                       pipeline=False):
    return _bisect(lambda p: split_a_pi_drafts(draft_ms, rtt_ms, p, k,
                                               pipeline)["tok_s"],
                   target, 0.0, 0.999)


def required_p_split_e(rtt_ms, lookup_ms=1.0, miss_frac=1.0, target=20.0,
                       k=BASE_K):
    def tok_s(p):
        return split_e_cache(rtt_ms, tokens_per_pass(p, k), lookup_ms,
                             miss_frac, k)["tok_s"]
    return _bisect(tok_s, target, 0.0, 0.999)


def required_t_split_e(rtt_ms, lookup_ms=1.0, miss_frac=1.0, target=20.0):
    return _bisect(lambda t: split_e_cache(rtt_ms, t, lookup_ms,
                                           miss_frac)["tok_s"],
                   target, 1.0, 30.0)


def max_pi_verify_ms(rtt_ms, p=BASE_P, target=20.0, k=BASE_K):
    """Largest pi_verify_ms (at REF_ROWS) still hitting target tok/s."""
    return _bisect(lambda v: split_b_pi_verifies(v, rtt_ms, p, k)["tok_s"],
                   target, 1.0, 2000.0, increasing=False)


def min_pi_speed_layer(f, rtt_ms, bw_mbps, p=BASE_P, target=20.0,
                       k=BASE_K, pipeline=False):
    if f == 0.0:
        return None  # Pi does nothing; speed is phone-alone whatever Pi is
    return _bisect(lambda s: split_c_layer(f, s, rtt_ms, bw_mbps, p, k,
                                           pipeline=pipeline)["tok_s"],
                   target, 0.01, 1000.0)


def max_draft_plus_rtt_split_a(p, target=20.0, k=BASE_K):
    """Budget for draft_ms + rtt_ms at acceptance p (split a)."""
    return _bisect(lambda d: split_a_pi_drafts(d, 0.0, p, k)["tok_s"],
                   target, 0.0, 1000.0, increasing=False)


# ----------------------------------------------------------------- report --
def collect(target=20.0, k=BASE_K):
    r = {"kind": "estimate", "target_tok_s": target, "K": k,
         "pi_identity": "pi.dev multi-agent framework (software); "
         "host compute/storage/link unknown -- partner is a parameter vector",
         "anchor": {"phone_pass_ms": PHONE_PASS_MS, "tok_per_pass": 2.25,
                    "phone_alone_tok_s_model": phone_alone_tok_s(BASE_P, k),
                    "phone_verify_only_ms": PHONE_VERIFY_MS,
                    "ref_rows": REF_ROWS, "fixed_share": FIXED_SHARE},
         "assumptions": [
             "196 ms/pass at T=2.25 is a wave-2 estimate, not measured "
             "on a Note10+",
             "verify cost scales 55% fixed / 45% per-row vs REF_ROWS=3.27",
             "RTT is network-only; verify/draft compute added separately",
             "token-only wire traffic ~200 B/pass for draft/verify splits",
             "layer split is contiguous, 1 boundary crossing, fp16 acts",
             "cold-expert local stall ~2 ms/pass at 192+ hot (cold A/B "
             "~0-1%); varied parametrically",
             "exactness w.r.t. verifier distribution; quant/kernel "
             "near-tie caveats from coop_verify.py apply",
         ]}
    ps = [0.56, 0.65, 0.72, 0.76, 0.80, 0.85]
    r["a_pi_drafts"] = {
        "grid_rtt5": [split_a_pi_drafts(d, 5.0, p, k)
                      for d in (0, 2, 5, 10, 25, 50) for p in ps],
        "required_p": {f"draft{d}_rtt{rtt}": required_p_split_a(d, rtt,
                                                                 target, k)
                       for d in (0, 5, 25) for rtt in (0.2, 2, 10, 25)},
        "max_draft_plus_rtt_ms": {f"p{p}": max_draft_plus_rtt_split_a(
            p, target, k) for p in ps},
    }
    r["b_pi_verifies"] = {
        "grid": [split_b_pi_verifies(v, rtt, p, k)
                 for p in (BASE_P, 0.72)
                 for v in (30, 50, 75, 100, 150, 200, 300)
                 for rtt in RTT_GRID],
        "max_pi_verify_ms": {f"p{p}_rtt{rtt}": max_pi_verify_ms(
            rtt, p, target, k) for p in (BASE_P, 0.65, 0.72)
            for rtt in RTT_GRID},
    }
    r["c_layer"] = {
        "grid_rtt2_bw100": [split_c_layer(f, s, 2.0, 100.0, BASE_P, k)
                            for s in (0.5, 1.0, 2.0, 4.0)
                            for f in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)],
        "link_grid_f0.5_speed2": [split_c_layer(0.5, 2.0, rtt, bw,
                                                BASE_P, k)
                                  for rtt in RTT_GRID for bw in BW_GRID],
        "pipeline_upper_bound": [
            split_c_layer(balanced_f(s), s, 2.0, 100.0, BASE_P, k,
                          pipeline=True) for s in (0.5, 1.0, 2.0, 4.0)],
        "min_pi_speed_rtt2_bw100": {
            f"f{f}": min_pi_speed_layer(f, 2.0, 100.0, BASE_P, target, k)
            for f in (0.25, 0.5, 0.75, 0.9, 1.0)},
        "min_pi_speed_pipeline_ub_rtt2_bw100": {
            f"f{balanced_f(s):.2f}_s{s}": s for s in (0.5, 1.0, 2.0)},
    }
    r["d_expert_stream"] = {
        "grid": [split_d_expert_stream(c, bw, 2.0)
                 for c in (25, 35, 45) for bw in BW_GRID],
        "local_stall_scenarios": [
            {"cold_per_pass": c, "flash_mbps": fl, "cache_hit_frac": h,
             "stall_ms": local_stall_ms(c, fl, h)}
            for c in (35,) for fl in (500, 1000, 2000)
            for h in (0.0, 0.9, 0.99)],
        "breakeven_bw_mbps": {
            f"cold{c}_stall{s}_rtt{rtt}": breakeven_bw_mbps(c, s, rtt)
            for c in (25, 35, 45) for s in (2.0, 10.0, 30.0)
            for rtt in (0.0, 2.0)},
        "cap_even_if_free": split_d_expert_stream(
            35, 1e9, 0.0, local_stall_ms=10.0, request_rtts=0.0)["tok_s"],
    }
    ts = [2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5, 5.0]
    r["e_cache"] = {
        "grid_sync": [split_e_cache(rtt, t) for t in ts
                      for rtt in (0.2, 2, 10, 25, 50)],
        "grid_async_miss0.1": [split_e_cache(rtt, t, miss_frac=0.1)
                               for t in ts for rtt in (2, 25)],
        "required_t": {f"rtt{rtt}": required_t_split_e(rtt, target=target)
                       for rtt in (0.2, 2, 10, 25, 50)},
        "required_p": {f"rtt{rtt}": required_p_split_e(rtt, target=target,
                                                       k=k)
                       for rtt in (0.2, 2, 10, 25, 50)},
        "required_p_async_miss0.1_rtt25": required_p_split_e(
            25.0, miss_frac=0.1, target=target, k=k),
    }
    r["capacity_examples"] = {
        name: capacity(Partner(ram_gb=ram, storage_gb=sto))
        for name, ram, sto in [("small_2gb_ram_16gb_store", 2, 16),
                               ("phone_class_12gb_256gb", 12, 256),
                               ("desktop_class_32gb_1tb", 32, 1024)]}
    r["pi5_8gb"] = pi5_roles(target, k)
    r["verdict"] = verdict(target, k)
    return r


def verdict(target=20.0, k=BASE_K):
    """Which split can credibly reach target, and what Pi must be."""
    return {
        "b_pi_verifies": {
            "credible_if": "Pi routes verify to a genuinely faster host "
                           "running the same full pack",
            "max_pi_verify_ms_at_rtt2_p0.56":
                max_pi_verify_ms(2.0, BASE_P, target, k),
            "max_pi_verify_ms_at_rtt10_p0.56":
                max_pi_verify_ms(10.0, BASE_P, target, k),
            "max_pi_verify_ms_at_rtt25_p0.56":
                max_pi_verify_ms(25.0, BASE_P, target, k),
            "max_pi_verify_ms_at_rtt10_p0.72":
                max_pi_verify_ms(10.0, 0.72, target, k),
            "storage_needed_gb": PACK_GB,
        },
        "a_pi_drafts": {
            "credible_if": "Pi's drafter reaches acceptance far above "
                           "today's p~0.56; draft speed is secondary",
            "required_p_draft5_rtt2": required_p_split_a(5, 2, target, k),
            "required_p_draft0_rtt0": required_p_split_a(0, 0, target, k),
        },
        "c_layer_serial": {
            "credible_if": "almost all layers move to a faster Pi "
                           "(approaches split b); interior f is a "
                           "capacity compromise, not a speed split",
            "min_pi_speed_f0.5": min_pi_speed_layer(0.5, 2, 100, BASE_P,
                                                    target, k),
            "min_pi_speed_f0.9": min_pi_speed_layer(0.9, 2, 100, BASE_P,
                                                    target, k),
            "min_pi_speed_f1.0": min_pi_speed_layer(1.0, 2, 100, BASE_P,
                                                    target, k),
        },
        "d_expert_stream": {
            "credible_if": "never alone: cold stall is ~2 ms of a "
                           "196 ms pass, so even free streaming caps "
                           "near phone-alone speed",
        },
        "e_cache": {
            "credible_if": "always-on phrase/retrieval memory lifts T "
                           "to ~4.9+ (p~0.82+); RTT is nearly free, "
                           "draft quality is everything",
            "required_t_rtt2": required_t_split_e(2, target=target),
            "required_p_rtt2": required_p_split_e(2, target=target, k=k),
        },
    }


# ------------------------------------------------------------------ print --
def _mark(tok_s, target):
    return "*" if tok_s >= target else " "


def print_text(r):
    target, k = r["target_tok_s"], r["K"]
    a = r["anchor"]
    print("pi_split_sim -- ESTIMATES, not measurements. Pi = pi.dev "
          "multi-agent\nframework (software); host compute unknown, so "
          "partner = (compute, RAM,\nstorage, RTT, bandwidth, "
          "always-on). thx runtime verify is out of scope.")
    print(f"Phone anchor: {a['phone_pass_ms']:.0f} ms/pass at T=2.25, "
          f"model phone-alone {a['phone_alone_tok_s_model']:.1f} tok/s, "
          f"verify-only {a['phone_verify_only_ms']:.0f} ms at "
          f"{a['ref_rows']} rows.  * = >= {target:g} tok/s exact\n")

    ps = [0.56, 0.65, 0.72, 0.76, 0.80, 0.85]
    print("a) Pi drafts + phone verifies (RTT 5 ms, K=%d) tok/s" % k)
    print("  draft_ms\\p " + " ".join(f"{p:6.2f}" for p in ps)
          + "   (T: " + " ".join(f"{tokens_per_pass(p, k):.2f}"
                                  for p in ps) + ")")
    for d in (0, 2, 5, 10, 25, 50):
        cells = []
        for p in ps:
            v = split_a_pi_drafts(d, 5.0, p, k)["tok_s"]
            cells.append(f"{v:5.1f}{_mark(v, target)}")
        print(f"  {d:8d}   " + " ".join(cells))
    print("  required p for %g: draft5/RTT2 p>=%.3f, draft0/RTT0 p>=%.3f"
          % (target, required_p_split_a(5, 2, target, k),
             required_p_split_a(0, 0, target, k)))

    print("\nb) phone drafts + Pi verifies, p=0.56 (T=%.2f) tok/s"
          % tokens_per_pass(BASE_P, k))
    print("  pi_verify\\RTT " + " ".join(f"{x:6g}" for x in RTT_GRID))
    for v in (30, 50, 75, 100, 150, 200, 300):
        cells = []
        for rtt in RTT_GRID:
            s = split_b_pi_verifies(v, rtt, BASE_P, k)["tok_s"]
            cells.append(f"{s:5.1f}{_mark(s, target)}")
        print(f"  {v:10d}ms  " + " ".join(cells))
    print("  same at p=0.72 (T=%.2f): max pi_verify for %g tok/s is "
          "%.0f ms at RTT10 (vs %.0f ms at p=0.56)"
          % (tokens_per_pass(0.72, k), target,
             max_pi_verify_ms(10, 0.72, target, k),
             max_pi_verify_ms(10, BASE_P, target, k)))
    print("  required: pi_verify <= %.0f ms @RTT2, <= %.0f @RTT10, "
          "<= %.0f @RTT25, <= %.0f @RTT50 (p=0.56); Pi storage >= %.0f GB"
          % (max_pi_verify_ms(2, BASE_P, target, k),
             max_pi_verify_ms(10, BASE_P, target, k),
             max_pi_verify_ms(25, BASE_P, target, k),
             max_pi_verify_ms(50, BASE_P, target, k), PACK_GB))

    print("\nc) layer partition, serial (RTT 2 ms, 100 Mbps, p=0.56) tok/s")
    fs = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
    print("  pi_speed\\f " + " ".join(f"{f:6.2f}" for f in fs))
    for s in (0.5, 1.0, 2.0, 4.0):
        cells = []
        for f in fs:
            v = split_c_layer(f, s, 2.0, 100.0, BASE_P, k)["tok_s"]
            cells.append(f"{v:5.1f}{_mark(v, target)}")
        print(f"  {s:8.1f}x  " + " ".join(cells))
    x = split_c_layer(0.5, 2.0, 2.0, 100.0, BASE_P, k)
    print("  activation transfer at f=0.5: %.1f KB/pass, %.2f ms "
          "(RTT2/100Mbps); link grid f=0.5 speed2 tok/s:"
          % (x["activation_bytes"] / 1024, x["transfer_ms"]))
    print("    RTT\\Mbps " + " ".join(f"{b:6d}" for b in BW_GRID))
    for rtt in RTT_GRID:
        cells = []
        for bw in BW_GRID:
            v = split_c_layer(0.5, 2.0, rtt, bw, BASE_P, k)["tok_s"]
            cells.append(f"{v:5.1f}{_mark(v, target)}")
        print(f"    {rtt:6g}   " + " ".join(cells))
    print("  required pi_speed serial @RTT2/100Mbps: f=0.5 >= %.1fx, "
          "f=0.9 >= %.2fx, f=1 >= %.2fx (f=1 is split b)"
          % (min_pi_speed_layer(0.5, 2, 100, BASE_P, target, k),
             min_pi_speed_layer(0.9, 2, 100, BASE_P, target, k),
             min_pi_speed_layer(1.0, 2, 100, BASE_P, target, k)))
    ub = [split_c_layer(balanced_f(s), s, 2.0, 100.0, BASE_P, k,
                        pipeline=True) for s in (0.5, 1.0, 2.0)]
    print("  pipeline UPPER BOUND (not single-stream achievable, see "
          "docstring): " + ", ".join(
              f"speed{s:g} f={balanced_f(s):.2f} {u['tok_s']:.1f} tok/s"
              for s, u in zip((0.5, 1.0, 2.0), ub)))
    print("  GDN/KV state lives with the layer owner incl. speculative "
          "rollback;\n  interior f exists for capacity/thermal/privacy, "
          "not latency.")

    print("\nd) Pi streams cold experts (RTT 2 ms, 1 request RTT, "
          "local stall 2 ms) tok/s")
    print("  cold/pass\\Mbps " + " ".join(f"{b:6d}" for b in BW_GRID)
          + "   MB/pass")
    for c in (25, 35, 45):
        cells = []
        for bw in BW_GRID:
            v = split_d_expert_stream(c, bw, 2.0)["tok_s"]
            cells.append(f"{v:5.1f}{_mark(v, target)}")
        print(f"  {c:10d}     " + " ".join(cells)
              + f"   {c * EXPERT_BLOB_B / 1e6:5.1f}")
    print("  break-even BW vs local stall (cold=35, RTT0): stall2ms "
          "needs %.0f Mbps, stall10ms %.0f, stall30ms %.0f; "
          "with RTT2 + 1 request RTT, stall2ms is unbeatable at any BW"
          % (breakeven_bw_mbps(35, 2.0, 0.0),
             breakeven_bw_mbps(35, 10.0, 0.0),
             breakeven_bw_mbps(35, 30.0, 0.0)))
    print("  even free/instant streaming with a generous 10 ms local "
          "stall caps at %.1f tok/s -- d) alone cannot reach %g."
          % (r["d_expert_stream"]["cap_even_if_free"], target))

    print("\ne) Pi always-on cache/precompute, phone verifies, "
          "sync query (lookup 1 ms) tok/s")
    ts = [2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5, 5.0]
    print("  T\\RTT " + " ".join(f"{x:6g}" for x in (0.2, 2, 10, 25, 50)))
    for t in ts:
        cells = []
        for rtt in (0.2, 2, 10, 25, 50):
            v = split_e_cache(rtt, t)["tok_s"]
            cells.append(f"{v:5.1f}{_mark(v, target)}")
        print(f"  {t:5.2f} " + " ".join(cells))
    print("  required T for %g: %.2f @RTT2, %.2f @RTT25 sync; "
          "p>=%.3f @RTT2 (K=%d). Async precompute (miss 0.1) makes "
          "RTT25 cost like RTT2.5 -- quality, not latency, is the wall."
          % (target, required_t_split_e(2, target=target),
             required_t_split_e(25, target=target),
             required_p_split_e(2, target=target, k=k), k))
    print("  prefix cache saves prefill only; it does not move "
          "steady-state decode tok/s.")

    pi5 = r["pi5_8gb"]
    print("\nf) Pi 5 8GB preset (4xA76@2.4GHz, 8GB LPDDR4X ~17GB/s, "
          "GbE, NVMe,\nalways-on, active cooling; pi_speed~0.85 est., "
          "RTT~0.5 ms LAN) -- role by role")
    print("  verify (b): compute-only lower bound %.0f ms/pass -> %.1f "
          "tok/s; 8GB RAM\n    cannot resident-hold the 24GB pack, "
          "NVMe streaming adds %.0f ms per\n    0.25GB/pass uncached "
          "@450MB/s. Needs <=93 ms @RTT10: NO."
          % (pi5["verify"][0]["pi_verify_ms"],
             pi5["verify_tok_s_compute_only"],
             pi5["verify"][1]["nvme_stream_ms"]))
    print("  layer split (c) serial tok/s: " + ", ".join(
        f"f={x['f']:g}:{x['tok_s']:.1f}" for x in pi5["layer_serial"])
        + f"; interleaved\n    40 crossings f=0.5: "
          f"{pi5['layer_interleaved_40_crossings']['tok_s']:.1f} tok/s "
          f"(transfer {pi5['layer_interleaved_40_crossings']['transfer_ms']:.0f} ms/pass); "
          f"pipeline UB {pi5['layer_pipeline_upper_bound']['tok_s']:.1f} "
          "(not single-stream). NO for speed.")
    print("  expert streaming (d) over GbE tok/s: " + ", ".join(
        f"cold{x['cold_per_pass']}:{x['tok_s']:.1f}"
        for x in pi5["expert_stream_gbe"])
        + ". NO in-pass; YES as\n    between-session expert-set "
          "staging on NVMe (~69 s for 8.6GB at GbE).")
    print("  draft side (a) draft3ms/RTT0.5 tok/s: " + ", ".join(
        f"p{x['p']:g}:{x['tok_s']:.1f}" for x in pi5["draft"]
        if x["draft_ms"] == 3)
        + ". Retrieval/phrase\n    drafting fits Pi 5 CPU; a small "
          "LM drafter at 25ms/pass needs p~0.85+.\n    Value = p "
          "uplift from memory/RAG copy-drafting, not raw draft speed.")
    print("  cache/precompute (e) RTT0.5 tok/s: " + ", ".join(
        f"T{x['tok_per_pass']:g}:{x['tok_s']:.1f}"
        for x in pi5["cache"])
        + ". Always-on\n    phrase/prefix/RAG memory is Pi 5's best "
          "decode-adjacent role.")
    print("  framework host/tool exec: if Pi framework+tools would "
          "otherwise run\n    on-phone stealing 5/10/20% CPU, Pi 5 "
          "restores 11.0/10.4/9.3 -> 11.6 tok/s\n    and frees phone "
          "RAM (~29 hot experts/layer per GB; context is the gain).\n"
          "    If framework already lives on another host: ~0 tok/s.")
    print("  batching coordinator (multi-agent): " + ", ".join(
        f"B{x['n_seq']}: agg {x['aggregate_tok_s']:.1f}/per-seq "
        f"{x['per_seq_tok_s']:.1f}" for x in pi5["batching"])
        + " tok/s.\n    Aggregate throughput for parallel agents, "
          "not single-stream speed.")
    print("  RAG/rerank/voting: accuracy + TTFT (parallel with "
          "decode), ~0 decode\n    tok/s; voting costs ~1/n_samples "
          "tok/s for its accuracy.")
    print("  PREPARE Pi 5 IF: Pi framework host + always-on cache/RAG/"
          "tools/draft\n    memory (credible combined: restore "
          "contention loss + T 2.25->~3\n    from phrase/RAG drafting "
          "= ~15 tok/s class, exact). DON'T prepare it\n    as a "
          "compute offload: verify/layer/expert-streaming on Pi 5 all "
          "run\n    at or below phone-alone speed and none reaches 20.")


    print("\nVerdict: (b) phone drafts + Pi verifies reaches %g exact "
          "only IF Pi can\nroute verify to a fast host running the "
          "same ~24 GB pack (pi_verify\n<= ~%.0f ms at RTT10, p=0.56 "
          "-- roughly %.1fx the phone's verify speed).\nPi the "
          "framework alone supplies no such host. If Pi's agents are "
          "external\nmodels or on-phone, the exact route is (a)/(e): "
          "Pi drafts from agent/\nmemory/retrieval, phone verifies -- "
          "and that needs acceptance p>=~%.2f,\na draft-quality "
          "breakthrough, not a latency fix. (c) serial only reaches\n"
          "%g as f->1, i.e. it becomes (b). (d) never reaches %g "
          "alone. Pi's\ncredible always-on value is (e): phrase/"
          "retrieval memory, precompute,\nprefix/context management "
          "-- worth exactly the T uplift it buys."
          % (target, max_pi_verify_ms(10, BASE_P, target, k),
             PHONE_VERIFY_MS / max_pi_verify_ms(10, BASE_P, target, k),
             required_p_split_e(2, target=target, k=k), target, target))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--target", type=float, default=20.0)
    ap.add_argument("--k", type=int, default=BASE_K, help="draft cap K")
    args = ap.parse_args(argv)
    report = collect(args.target, args.k)
    if args.json:
        json.dump(report, sys.stdout, indent=1)
        print()
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
