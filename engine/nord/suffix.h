// Suffix-retrieval drafting (wave 2, docs/REVOLUTION.md): longest-suffix match against the
// context, copy the continuation, then re-match on context+draft to extend past the copied
// segment (SuffixDecoding-style, simplified: linear scan instead of a suffix automaton; at
// ctx ~10k and maxmatch 16 the scan is ~1e5 int compares per pass, noise next to a verify
// pass). Exactness: these are only draft tokens; the target verifies every one, so answers
// cannot change. The continuation is always copied from the original context (never from
// the draft itself), so a self-referential match cannot loop.
#pragma once
#include <string.h>

// seq[0..len) is the context, seq[len..len+nd0) tokens already drafted (e.g. by MTP) that we
// want to extend. Writes up to K further tokens into out, returns how many.
static inline int nord_suffix_extend(const int *seq, int len, int nd0, int K, int minmatch, int maxmatch, int *out) {
    int nd = 0;
    if (minmatch < 1) minmatch = 1;
    while (nd < K) {
        int total = len + nd0 + nd;
        int best_n = 0, best_j = -1;
        int nmax = maxmatch < total - 1 ? maxmatch : total - 1;
        for (int n = nmax; n >= minmatch && best_j < 0; n--) {
            // most recent occurrence of seq[total-n..total) that has a continuation in seq[0..len)
            for (int j = len - n - 1; j >= 0; j--) {
                if (j == total - n) continue;              // the suffix itself, not an earlier occurrence
                if (seq[j] != seq[total - n]) continue;
                if (!memcmp(seq + j, seq + total - n, (size_t)n * sizeof(int))) { best_n = n; best_j = j; break; }
            }
        }
        if (best_j < 0) break;
        int avail = len - (best_j + best_n);
        int take = avail < K - nd ? avail : K - nd;
        if (take <= 0) break;
        memcpy(out + nd, seq + best_j + best_n, (size_t)take * sizeof(int));
        nd += take;
    }
    return nd;
}
