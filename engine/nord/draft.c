#include <stdio.h>
#include "draft.h"
#include "adapt.h"
#include "suffix.h"
#include "phrase.h"
#include <stdlib.h>
#include <string.h>

// ---------------- prompt lookup (n-gram) ----------------
typedef struct { int maxng, ngmin; NordPhrase *phrase; int tail[64], ntail, expect; } NG;
static int phrase_on(void) { static int v = -1; if (v < 0) v = getenv("NORD_PHRASE") != NULL; return v; }
// NORD_PHRASE=1 (wave 2, exact, default off): learn committed phrases across requests and
// draft from them (phrase.h). observe() is called by main.c only when the flag is on.
static void ng_observe(Drafter *d, const int *t, const float *h, int p, int n) {
    (void)h; NG *g = d->self;
    if (!phrase_on()) return;
    if (!g->phrase) g->phrase = calloc(1, sizeof(NordPhrase));
    if (p != g->expect) g->ntail = 0;                    // new stream: don't learn across the seam
    int buf[64 + 256]; int nb = 0;
    for (int i = 0; i < g->ntail; i++) buf[nb++] = g->tail[i];
    for (int i = 0; i < n && nb < 64 + 256; i++) buf[nb++] = t[i];
    nord_phrase_learn(g->phrase, buf, nb);
    g->ntail = nb < 64 ? nb : 64;
    memcpy(g->tail, buf + nb - g->ntail, (size_t)g->ntail * 4);
    g->expect = p + n;
}
static int ng_draft(Drafter *d, const int *ctx, int len, int K, int *out) {
    NG *g = d->self; int nd = 0;
    if (g->phrase) { nd = nord_phrase_draft(g->phrase, ctx, len, K, out); if (nd) return nd; }
    // NORD_SUFFIX="minmatch:maxmatch" (wave 2, exact): longest-suffix retrieval with extension
    // past the copied segment, instead of the fixed n-gram window below. Draft tokens only;
    // the target verifies, so answers cannot change. Also used to extend MTP drafts when
    // NORD_DRAFT_STACK=1 (main.c passes ctx+draft as the sequence).
    { static int smin = -1, smax = 16;
      if (smin < 0) { const char *e = getenv("NORD_SUFFIX"); smin = 0;
                      if (e && strcmp(e, "0")) { smin = 3; if (strchr(e, ':')) sscanf(e, "%d:%d", &smin, &smax); } }
      if (smin > 0) return nord_suffix_extend(ctx, len, 0, K, smin > g->ngmin ? smin : g->ngmin, smax, out); }
    for (int n = g->maxng; n >= g->ngmin && K > 0 && !nd; n--) {
        if (len < n + 1) continue;
        for (int j = len - n - 1; j >= 0; j--) {   // most recent earlier occurrence of the last n tokens
            if (memcmp(ctx + j, ctx + len - n, n * 4)) continue;
            for (int q = j + n; q < len && nd < K; q++) out[nd++] = ctx[q];
            break;
        }
    }
    return nd;
}
static void nop_reset(Drafter *d) { (void)d; }
Drafter *drafter_ngram(int maxng, int ngmin) {
    Drafter *d = calloc(1, sizeof *d); NG *g = calloc(1, sizeof *g); g->maxng = maxng; g->ngmin = ngmin;
    d->observe = ng_observe; d->draft = ng_draft; d->reset = nop_reset; d->self = g; return d;
}

// ---------------- MTP head ----------------
// H: the target's hidden rows the MTP head pairs with tokens (row p-1 goes with token p). Only rows mv-1 .. n_past are
// ever read again, so H is a ring of R rows (32 KB a row): context length no longer costs H memory. observe() catches
// the MTP up before the ring would overwrite a row it still needs, so this holds in every caller; below R tokens of lag
// (all prompts under R tokens) the catch-up runs exactly when and how it did before.
#define MTP_RING 2048
typedef struct {
    Model *m; State *ms, *ms0, *mse; float *H; int HE, mv, mv0, chain, max_ctx; float pth, pskip; float *hb;
    int R; float *hz, *hg, *h0;   // ring rows, a zero row (row -1), gather scratch (NORD_MAXT rows), row mv0-1 for mt_reset
    int prompt_done;
    int last_nd; float ema, a_lo, a_pth, a_rate;   // adaptive stop (NORD_PTH_ADAPT="pth_hi:ema_lo:rate"): pth -> pth_hi while EMA accept < ema_lo
    NordAdapt adapt; int adapt_on;   // NORD_ADAPT_DRAFT="cum_min:surv_min:rate" (exact; docs/REVOLUTION.md)
} MT;
static float *hrow(MT *x, int r) { return r < 0 ? x->hz : x->H + (size_t)(r % x->R) * x->HE; }
// the n rows p-1 .. p+n-2 that mtp_forward pairs with tokens p .. p+n-1, contiguous (gathered from the ring)
static const float *hrows(MT *x, int p, int n) {
    for (int j = 0; j < n; j++) memcpy(x->hg + (size_t)j * x->HE, hrow(x, p - 1 + j), (size_t)x->HE * 4);
    return x->hg;
}
static void mt_catchup(MT *x, const int *ctx, int np) {   // MTP KV through position np-1 (prefill style: no logits)
    for (int p = x->mv; p < np; p += NORD_MAXT) { int n = np - p < NORD_MAXT ? np - p : NORD_MAXT; mtp_forward(x->m, x->ms, ctx + p, hrows(x, p, n), n, p, NULL, 0, NULL); }
    if (np > x->mv) x->mv = np;
}
static void mt_observe(Drafter *d, const int *t, const float *h, int p, int n) {
    MT *x = d->self;
    // rows mv-1 .. p+n-1 must fit in the ring: else catch up to p first (every caller passes t = its context + p)
    if (p + n - x->mv + 1 > x->R) mt_catchup(x, t - p, p);
    for (int j = 0; j < n; j++) memcpy(hrow(x, p + j), h + (size_t)j * x->HE, (size_t)x->HE * 4);
    if (x->last_nd > 0) { float r = (float)(n - 1) / x->last_nd; if (r > 1) r = 1; x->ema += x->a_rate * (r - x->ema);
                          if (x->adapt_on) nord_adapt_observe(&x->adapt, n - 1, x->last_nd); x->last_nd = 0; }
}
static int mt_draft(Drafter *d, const int *ctx, int len, int K, int *out) {
    MT *x = d->self; Model *m = x->m; const int HE = x->HE, P = len - 1;
    if (K <= 0) return 0;
    double t0 = now_sec(); float pm = 1; int tok = -1, nlast = 1;
    // catch the MTP KV up: position p pairs token ctx[p] with the target row of p-1
    for (int p = x->mv; p <= P; p += NORD_MAXT) {
        int n = P + 1 - p < NORD_MAXT ? P + 1 - p : NORD_MAXT;
        tok = mtp_forward(m, x->ms, ctx + p, hrows(x, p, n), n, p, x->hb, p + n > P, &pm); nlast = n; mtp_prof[8]++;
    }
    double tc = now_sec(); mtp_prof[5] += tc - t0;
    if (nlast > 1) memmove(x->hb, x->hb + (size_t)(nlast - 1) * HE, HE * 4);
    x->mv = P + 1;
    int nd = 0; float pth = x->pth;
    if (x->a_rate > 0 && x->ema < x->a_lo) pth = x->a_pth;
    if (pm >= x->pskip) out[nd++] = tok;
    float cum = pm;   // cumulative draft confidence (adaptive stop, exact either way)
    for (int i = 1; nd && i < x->chain && i < K; i++) {
        if (x->adapt_on ? !nord_adapt_continue(&x->adapt, nd, pm, cum, pth) : (pth > 0 && pm < pth)) break;
        int t = mtp_forward(m, x->ms, &out[nd - 1], x->hb, 1, P + i, x->hb, 1, &pm); out[nd++] = t; cum *= pm; mtp_prof[7]++;
    }
    mtp_prof[6] += now_sec() - tc; x->last_nd = nd;
    d->t_draft += now_sec() - t0; d->n_calls++;
    return nd;
}
static void mt_reset(Drafter *d) {
    MT *x = d->self; x->ema = 1; x->last_nd = 0; if (x->adapt_on) nord_adapt_init(&x->adapt, x->adapt.cum_min, x->adapt.surv_min, x->adapt.rate);
    if (!x->ms0) { x->ms0 = mtp_state_new(x->m, x->max_ctx); state_copy(x->m, x->ms0, x->ms, 1); x->mv0 = x->mv;
                   x->h0 = malloc((size_t)x->HE * 4); memcpy(x->h0, hrow(x, x->mv0 - 1), (size_t)x->HE * 4); }
    else { state_copy(x->m, x->ms, x->ms0, 1); x->mv = x->mv0; if (x->mv0 > 0) memcpy(hrow(x, x->mv0 - 1), x->h0, (size_t)x->HE * 4); }
}
Drafter *drafter_mtp(Model *m, int max_ctx, int chain, float pth, float pskip) {
    Drafter *d = calloc(1, sizeof *d); MT *x = calloc(1, sizeof *x);
    x->m = m; x->max_ctx = max_ctx; x->HE = m->hc * m->n_embd; x->chain = chain; x->pth = pth; x->pskip = pskip;
    x->ema = 1; { const char *e = getenv("NORD_PTH_ADAPT"); if (e) sscanf(e, "%f:%f:%f", &x->a_pth, &x->a_lo, &x->a_rate); }
    { const char *e = getenv("NORD_ADAPT_DRAFT"); float cm = 0.25f, sm = 0.35f, rt = 0.1f;
      if (e && strcmp(e, "0")) { x->adapt_on = 1; if (strchr(e, ':')) sscanf(e, "%f:%f:%f", &cm, &sm, &rt); nord_adapt_init(&x->adapt, cm, sm, rt); } }
    x->ms = mtp_state_new(m, max_ctx); x->mse = mtp_state_new(m, max_ctx);
    x->R = max_ctx + 1 + NORD_MAXT < MTP_RING ? max_ctx + 1 + NORD_MAXT : MTP_RING;
    x->H = calloc((size_t)x->R * x->HE, 4); x->hz = calloc(x->HE, 4); x->hg = malloc((size_t)NORD_MAXT * x->HE * 4);
    x->hb = malloc((size_t)NORD_MAXT * x->HE * 4);
    d->observe = mt_observe; d->draft = mt_draft; d->reset = mt_reset; d->self = x; return d;
}
void drafter_mtp_set(Drafter *d, int chain, float pth, float pskip) { MT *x = d->self; x->chain = chain; x->pth = pth; x->pskip = pskip; }
// run the MTP over the prompt now (part of prefill), so the first draft has no catch-up to do
void drafter_mtp_prefill(Drafter *d, const int *ctx, int np) {
    MT *x = d->self;
    mt_catchup(x, ctx, np); x->mv = np;
}

// ---------------- chain ----------------
typedef struct { Drafter *a, *b; } CH;
static void ch_observe(Drafter *d, const int *t, const float *h, int p, int n) { CH *c = d->self; c->a->observe(c->a, t, h, p, n); c->b->observe(c->b, t, h, p, n); }
static int ch_draft(Drafter *d, const int *ctx, int len, int K, int *out) {
    CH *c = d->self; int nd = c->a->draft(c->a, ctx, len, K, out);
    return nd ? nd : c->b->draft(c->b, ctx, len, K, out);
}
static void ch_reset(Drafter *d) { CH *c = d->self; c->a->reset(c->a); c->b->reset(c->b); }
Drafter *drafter_chain(Drafter *a, Drafter *b) {
    Drafter *d = calloc(1, sizeof *d); CH *c = calloc(1, sizeof *c); c->a = a; c->b = b;
    d->observe = ch_observe; d->draft = ch_draft; d->reset = ch_reset; d->self = c; return d;
}

// forget everything (new conversation): empty MTP KV, no target rows
void drafter_mtp_clear(Drafter *d) { MT *x = d->self; state_copy(x->m, x->ms, x->mse, 1); x->mv = 0; x->ema = 1; x->last_nd = 0; }

// snapshot / restore of the MTP KV + catch-up position (serve mode: cached system prompt)
void *drafter_mtp_save(Drafter *d, void *snap, int max_ctx) {
    MT *x = d->self; State *s = snap ? snap : mtp_state_new(x->m, max_ctx);
    x->ms->n_past = x->mv; state_copy_prefix(x->m, s, x->ms, 1); s->n_past = x->mv;
    if (!s->h_out) s->h_out = malloc((size_t)x->HE * 4);   // the target row the next catch-up pairs with: later requests may overwrite H
    memcpy(s->h_out, hrow(x, x->mv - 1), (size_t)x->HE * 4); return s;
}
void drafter_mtp_restore(Drafter *d, void *snap) { MT *x = d->self; State *s = snap; state_copy_prefix(x->m, x->ms, s, 1); x->mv = s->n_past;
    if (s->h_out && x->mv > 0) memcpy(hrow(x, x->mv - 1), s->h_out, (size_t)x->HE * 4); }
