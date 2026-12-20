// Pure decision logic for the "revolution" prototypes (docs/REVOLUTION.md). Header-only and
// dependency-free so tests/test_revolution.py can compile and exercise it on the host.
//
// 1. Adaptive draft length (exact): speculative decoding stays lossless whatever length we
//    choose, so the only question is utility -- expected accepted tokens vs the verify rows
//    and draft steps they cost (Cascade, arXiv:2506.20675; AdaSpec, doi:10.1145/3772052.3772239).
//    We track per-depth survival (P(draft i accepted | drafted)) with an EMA and stop the
//    chain when the cumulative confidence or the learned survival says the next row is
//    unlikely to pay for itself, instead of one fixed per-token probability threshold.
// 2. Dynamic expert count (AGGRESSIVE, quality-changing, default off): keep the smallest
//    k >= min_k whose cumulative renormalized router mass reaches `mass`. Upstream measured
//    quality following the average k (docs/EXPERIMENTS.md), so this is a labeled tradeoff,
//    never a default. MoDES (arXiv:2511.15690) adds per-layer importance scaling on top;
//    the layer scale hook is here so calibration can fill it in later.
#pragma once

#define NORD_ADAPT_MAXD 15

typedef struct {
    float surv[NORD_ADAPT_MAXD];   // EMA of P(depth i accepted), i = 0-based draft index
    float rate;                    // EMA rate
    float cum_min;                 // stop when product of draft probs would fall below this
    float surv_min;                // stop when learned survival at this depth is below this
    int seen;                      // passes observed (cold start: trust the fixed pth)
} NordAdapt;

static inline void nord_adapt_init(NordAdapt *a, float cum_min, float surv_min, float rate) {
    for (int i = 0; i < NORD_ADAPT_MAXD; i++) a->surv[i] = 0.75f;
    a->rate = rate > 0 && rate < 1 ? rate : 0.1f;
    a->cum_min = cum_min;
    a->surv_min = surv_min;
    a->seen = 0;
}

// accepted = drafts the target agreed with (0..drafted), drafted = chain length proposed.
static inline void nord_adapt_observe(NordAdapt *a, int accepted, int drafted) {
    if (drafted <= 0) return;
    if (accepted > drafted) accepted = drafted;
    for (int i = 0; i < drafted && i < NORD_ADAPT_MAXD; i++) {
        float y = i < accepted ? 1.0f : 0.0f;
        a->surv[i] += a->rate * (y - a->surv[i]);
    }
    a->seen++;
}

// Should the chain grow from nd drafts to nd+1? pm = draft prob of the last drafted token,
// cum = product of draft probs so far (including pm), pth = the fixed threshold it replaces.
// The first draft is always allowed by the caller (pskip governs it); this gates depth >= 1.
static inline int nord_adapt_continue(const NordAdapt *a, int nd, float pm, float cum, float pth) {
    if (nd <= 0) return 1;
    if (pth > 0 && pm < pth) return 0;
    if (a->cum_min > 0 && cum < a->cum_min) return 0;
    if (a->seen >= 8 && a->surv_min > 0) {
        int i = nd < NORD_ADAPT_MAXD ? nd : NORD_ADAPT_MAXD - 1;
        if (a->surv[i] < a->surv_min) return 0;
    }
    return 1;
}

// Expected tokens committed per pass for a chain of length nd under the learned survival
// curve (bonus token included): 1 + sum_i prod_{j<i} surv[j]. For logging / offline tuning.
static inline float nord_adapt_expected(const NordAdapt *a, int nd) {
    float e = 1.0f, p = 1.0f;
    for (int i = 0; i < nd && i < NORD_ADAPT_MAXD; i++) { p *= a->surv[i]; e += p; }
    return e;
}

// Aggressive dynamic-k: w = renormalized router weights, descending, k entries.
// Returns how many to keep: smallest count >= min_k reaching `mass` cumulative weight,
// scaled by the layer importance alpha (MoDES-style; alpha > 1 = important layer, keep
// more by demanding more mass). mass <= 0 or >= 1 keeps all k (feature off).
static inline int nord_dynk_keep(const float *w, int k, float mass, int min_k, float alpha) {
    if (mass <= 0 || mass >= 1 || k <= 1) return k;
    if (min_k < 1) min_k = 1;
    if (min_k > k) min_k = k;
    float want = mass * (alpha > 0 ? alpha : 1.0f);
    if (want > 0.999f) want = 0.999f;
    float cum = 0;
    for (int i = 0; i < k; i++) {
        cum += w[i];
        if (i + 1 >= min_k && cum >= want) return i + 1;
    }
    return k;
}
