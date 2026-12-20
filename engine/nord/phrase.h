// Phrase memoization drafter (wave 2 assumption-breaking prototype, NORD_PHRASE=1, default
// off, exact). Assumption attacked: "the model must answer from its weights, and drafting
// memory dies with the request." This table remembers committed token phrases across
// requests in the same server process: key = last 4 tokens, value = the continuation the
// target actually produced last time (up to 12 tokens). On a hit it drafts that
// continuation; the target verifies every token, so answers cannot change -- worst case
// is a wasted verify row, same as any drafter. It is prompt-lookup with a persistent,
// cross-request memory: recombination, not a new algorithm (see docs/REVOLUTION.md).
// Falsification: if hit rate x acceptance on real chat traffic does not beat the MTP-only
// tokens/pass by >2% in the sweep, delete it.
#pragma once
#include <stdint.h>
#include <string.h>

#define NORD_PHRASE_KEY 4
#define NORD_PHRASE_CONT 12
#define NORD_PHRASE_SLOTS 16384   // power of two; ~1.1 MB, fixed

typedef struct {
    int key[NORD_PHRASE_KEY];
    int cont[NORD_PHRASE_CONT];
    uint8_t ncont, used;
    uint16_t hits;
} NordPhraseEnt;
typedef struct { NordPhraseEnt e[NORD_PHRASE_SLOTS]; long lookups, hits, learned; } NordPhrase;

static inline uint32_t nord_phrase_hash(const int *key) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < NORD_PHRASE_KEY; i++) { h ^= (uint32_t)key[i] + 0x9e3779b9u; h *= 16777619u; }
    return h & (NORD_PHRASE_SLOTS - 1);
}
// Learn: tokens[0..n) is a committed stream; every 4-window keys the following tokens.
static inline void nord_phrase_learn(NordPhrase *p, const int *tokens, int n) {
    for (int i = 0; i + NORD_PHRASE_KEY < n; i++) {
        NordPhraseEnt *e = &p->e[nord_phrase_hash(tokens + i)];
        int nc = n - (i + NORD_PHRASE_KEY); if (nc > NORD_PHRASE_CONT) nc = NORD_PHRASE_CONT;
        // keep the longest continuation seen for this key; a different key evicts (direct-mapped)
        if (e->used && !memcmp(e->key, tokens + i, sizeof e->key) && e->ncont >= nc) continue;
        memcpy(e->key, tokens + i, sizeof e->key);
        memcpy(e->cont, tokens + i + NORD_PHRASE_KEY, (size_t)nc * sizeof(int));
        e->ncont = (uint8_t)nc; e->used = 1; p->learned++;
    }
}
// Draft: ctx[0..len), key on the last 4 tokens. Returns tokens written to out (<= K).
static inline int nord_phrase_draft(NordPhrase *p, const int *ctx, int len, int K, int *out) {
    if (len < NORD_PHRASE_KEY || K <= 0) return 0;
    p->lookups++;
    NordPhraseEnt *e = &p->e[nord_phrase_hash(ctx + len - NORD_PHRASE_KEY)];
    if (!e->used || memcmp(e->key, ctx + len - NORD_PHRASE_KEY, sizeof e->key)) return 0;
    int nd = e->ncont < K ? e->ncont : K;
    memcpy(out, e->cont, (size_t)nd * sizeof(int));
    e->hits++; p->hits++;
    return nd;
}
