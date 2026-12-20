// lut_bench: is a T-MAC-style codebook-dot LUT worth it against our SDOT
// kernels? Compares, for one GEMV tile (M rows x K, NT activation tokens):
//   (i)   q4-unpack : current-style Q4X4 lane kernel (kernels.c LANE_KERNEL):
//                     4-row x 32k blocks, 8 tbl/shift-class unpack ops per
//                     128 weights, then by-element sdot per token.
//   (ii)  lut       : codebook-dot LUT, activation group g=8. Per token and
//                     k-group, precompute T[256] = pattern sums of the 8
//                     int8 activations; weights are repacked offline as
//                     bit-plane indices idx[row][group][plane] (4 index
//                     bytes per 8 weights = same 0.5 B/weight as Q4).
//                     dot = sum_plane (T[idx_plane] << plane) - 8*sum(x)
//                     with offset codes code=v+8 packed into the indices.
//   (iii) int8      : pre-expanded int8 weights (Q8X4 lane layout), loads +
//                     sdot only, 1 B/weight. This is the unpack-deletion
//                     ceiling dense-Q8 (NORD_DENSE_Q8) already buys with RAM.
//
// All three compute the identical integer dot (signed nibble x int8 act);
// checksums are verified against a scalar reference. Activation scales and
// weight scales are omitted (common factor, same for all methods).
//
// Output: wall time on THIS host (x86 numbers say nothing about SD855; run
// the aarch64 build on device for device numbers) plus an analytic NEON
// instruction-proxy count per weight-token, which is the portable part:
// T-MAC's published wins are against FP16 dequant baselines, and the
// question here is whether LUT beats int8 SDOT, where 1 instruction does
// 16 MACs. The ops model counts, per 4-row x 32k block: q4 = 4 weight
// loads + 8 unpack + NT*(2 act loads + 8 sdot + 3 scale/cvt/add);
// int8 = 8 weight loads + NT*(same); lut = per row-group-plane 1 gather +
// 1 shift-add (2 scalar instrs; NEON has no 256-entry byte gather, tbl
// covers 16-64 entries, so the gather stays scalar or costs several tbl+
// blend) + index loads + table build amortized over M rows.
//
// Build (host):    cc -O2 -march=native -o /tmp/lut_bench lut_bench.c -lm
// Build (aarch64): aarch64-linux-gnu-gcc -O2 -march=armv8.2-a+dotprod
//                      -o /tmp/lut_bench_a64 lut_bench.c -lm
// Run:             /tmp/lut_bench [M K reps]   (defaults 1024 2048 auto)
// On device, pin to a big core and repeat; thermal state dominates noise.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define HAVE_NEON 1
#endif

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static uint32_t rng_state = 12345;
static uint32_t rnd(void) { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

static int M_, K_;
static int8_t *Wv;        // [M][K] signed nibble values -8..7 (reference)
static uint8_t *Wq4;      // Q4X4-style blocks: [M/4][K/32][64]
static int8_t *Wi8;       // Q8X4-style blocks: [M/4][K/32][128]
static uint8_t *Widx;     // LUT indices: [M][K/8][4]
static int8_t *X;         // [NTmax][K] int8 activations

static void build_weights(void) {
    Wv = malloc((size_t)M_ * K_);
    for (size_t i = 0; i < (size_t)M_ * K_; i++) Wv[i] = (int8_t)(rnd() % 16) - 8;
    Wq4 = calloc((size_t)(M_ / 4) * (K_ / 32) * 64, 1);
    Wi8 = malloc((size_t)(M_ / 4) * (K_ / 32) * 128);
    for (int r = 0; r < M_; r++) for (int k = 0; k < K_; k++) {
        int v = Wv[(size_t)r * K_ + k], code = v & 15;
        uint8_t *b4 = Wq4 + ((size_t)(r / 4) * (K_ / 32) + k / 32) * 64;
        int kk = k % 32, pos = 16 * ((kk % 16) / 4) + 4 * (r % 4) + (kk % 4);
        if (kk < 16) b4[pos] |= code; else b4[pos] |= code << 4;
        int8_t *b8 = Wi8 + ((size_t)(r / 4) * (K_ / 32) + k / 32) * 128;
        b8[16 * (k % 32 / 4) + 4 * (r % 4) + (k % 4)] = (int8_t)v;
    }
    Widx = malloc((size_t)M_ * (K_ / 8) * 4);
    for (int r = 0; r < M_; r++) for (int g = 0; g < K_ / 8; g++)
        for (int p = 0; p < 4; p++) {
            int idx = 0;
            for (int j = 0; j < 8; j++)
                idx |= (((Wv[(size_t)r * K_ + g * 8 + j] + 8) & 15) >> p & 1) << j;  // offset code v+8
            Widx[((size_t)r * (K_ / 8) + g) * 4 + p] = (uint8_t)idx;
        }
}

// ---- (i) Q4 unpack + SDOT tile; out[NT][M] int32 (exact dot) ----
static void run_q4(int NT, int32_t *out) {
    for (int r0 = 0; r0 < M_; r0 += 4) {
        int32_t acc[8][4] = {{0}};
        for (int b = 0; b < K_ / 32; b++) {
            const uint8_t *g = Wq4 + ((size_t)(r0 / 4) * (K_ / 32) + b) * 64;
#if HAVE_NEON
            uint8x16_t u0 = vld1q_u8(g), u1 = vld1q_u8(g + 16),
                       u2 = vld1q_u8(g + 32), u3 = vld1q_u8(g + 48);
            const uint8x16_t hm = vdupq_n_u8(0xF0);
            // unpacked values are 16*v (as in kernels.c, scale carries 1/16)
            int8x16_t w0 = vshlq_n_s8(vreinterpretq_s8_u8(u0), 4);
            int8x16_t w1 = vshlq_n_s8(vreinterpretq_s8_u8(u1), 4);
            int8x16_t w2 = vshlq_n_s8(vreinterpretq_s8_u8(u2), 4);
            int8x16_t w3 = vshlq_n_s8(vreinterpretq_s8_u8(u3), 4);
            int8x16_t w4 = vreinterpretq_s8_u8(vandq_u8(u0, hm));
            int8x16_t w5 = vreinterpretq_s8_u8(vandq_u8(u1, hm));
            int8x16_t w6 = vreinterpretq_s8_u8(vandq_u8(u2, hm));
            int8x16_t w7 = vreinterpretq_s8_u8(vandq_u8(u3, hm));
            for (int n = 0; n < NT; n++) {
                const int8_t *p = X + (size_t)n * K_ + 32 * b;
                int8x16_t x0 = vld1q_s8(p), x1 = vld1q_s8(p + 16);
                int32x4_t s0 = vdotq_laneq_s32(vdupq_n_s32(0), w0, x0, 0);
                int32x4_t s1 = vdotq_laneq_s32(vdupq_n_s32(0), w4, x1, 0);
                s0 = vdotq_laneq_s32(s0, w1, x0, 1); s1 = vdotq_laneq_s32(s1, w5, x1, 1);
                s0 = vdotq_laneq_s32(s0, w2, x0, 2); s1 = vdotq_laneq_s32(s1, w6, x1, 2);
                s0 = vdotq_laneq_s32(s0, w3, x0, 3); s1 = vdotq_laneq_s32(s1, w7, x1, 3);
                int32x4_t s = vshrq_n_s32(vaddq_s32(s0, s1), 4);  // undo 16x
                int32_t cur[4]; vst1q_s32(cur, s);
                for (int r = 0; r < 4; r++) acc[n][r] += cur[r];
            }
#else
            int8_t w[4][32];
            for (int r = 0; r < 4; r++) for (int kk = 0; kk < 16; kk++) {
                uint8_t byte = g[16 * (kk / 4) + 4 * r + (kk % 4)];
                int lo = byte & 15, hi = byte >> 4;
                w[r][kk] = (int8_t)(lo < 8 ? lo : lo - 16);
                w[r][kk + 16] = (int8_t)(hi < 8 ? hi : hi - 16);
            }
            for (int n = 0; n < NT; n++) {
                const int8_t *p = X + (size_t)n * K_ + 32 * b;
                for (int r = 0; r < 4; r++) {
                    int s = 0;
                    for (int k = 0; k < 32; k++) s += w[r][k] * p[k];
                    acc[n][r] += s;
                }
            }
#endif
        }
        for (int n = 0; n < NT; n++)
            for (int r = 0; r < 4; r++) out[(size_t)n * M_ + r0 + r] = acc[n][r];
    }
}

// ---- (iii) pre-expanded int8 + SDOT tile ----
static void run_i8(int NT, int32_t *out) {
    for (int r0 = 0; r0 < M_; r0 += 4) {
        int32_t acc[8][4] = {{0}};
        for (int b = 0; b < K_ / 32; b++) {
            const int8_t *g = Wi8 + ((size_t)(r0 / 4) * (K_ / 32) + b) * 128;
#if HAVE_NEON
            int8x16_t w0 = vld1q_s8(g), w1 = vld1q_s8(g + 16), w2 = vld1q_s8(g + 32),
                      w3 = vld1q_s8(g + 48), w4 = vld1q_s8(g + 64), w5 = vld1q_s8(g + 80),
                      w6 = vld1q_s8(g + 96), w7 = vld1q_s8(g + 112);
            for (int n = 0; n < NT; n++) {
                const int8_t *p = X + (size_t)n * K_ + 32 * b;
                int8x16_t x0 = vld1q_s8(p), x1 = vld1q_s8(p + 16);
                int32x4_t s0 = vdotq_laneq_s32(vdupq_n_s32(0), w0, x0, 0);
                int32x4_t s1 = vdotq_laneq_s32(vdupq_n_s32(0), w4, x1, 0);
                s0 = vdotq_laneq_s32(s0, w1, x0, 1); s1 = vdotq_laneq_s32(s1, w5, x1, 1);
                s0 = vdotq_laneq_s32(s0, w2, x0, 2); s1 = vdotq_laneq_s32(s1, w6, x1, 2);
                s0 = vdotq_laneq_s32(s0, w3, x0, 3); s1 = vdotq_laneq_s32(s1, w7, x1, 3);
                int32_t cur[4]; vst1q_s32(cur, vaddq_s32(s0, s1));
                for (int r = 0; r < 4; r++) acc[n][r] += cur[r];
            }
#else
            for (int n = 0; n < NT; n++) {
                const int8_t *p = X + (size_t)n * K_ + 32 * b;
                for (int r = 0; r < 4; r++) {
                    int s = 0;
                    for (int k = 0; k < 32; k++)
                        s += g[16 * (k / 4) + 4 * r + (k % 4)] * p[k];
                    acc[n][r] += s;
                }
            }
#endif
        }
        for (int n = 0; n < NT; n++)
            for (int r = 0; r < 4; r++) out[(size_t)n * M_ + r0 + r] = acc[n][r];
    }
}

// ---- (ii) codebook-dot LUT, g=8. Table build timed separately. ----
static int16_t *lut_tab;   // [NT][K/8][256]
static int32_t *lut_corr;  // [NT][K/8]  -8*sum(x_group)
static void lut_build(int NT) {
    for (int n = 0; n < NT; n++) for (int g = 0; g < K_ / 8; g++) {
        const int8_t *x = X + (size_t)n * K_ + g * 8;
        int16_t *T = lut_tab + ((size_t)n * (K_ / 8) + g) * 256;
        T[0] = 0;
        for (int p = 1; p < 256; p++) {           // DP: add lowest set bit
            int bit = __builtin_ctz(p);
            T[p] = (int16_t)(T[p & (p - 1)] + x[bit]);
        }
        int s = 0; for (int j = 0; j < 8; j++) s += x[j];
        lut_corr[(size_t)n * (K_ / 8) + g] = -8 * s;
    }
}
static void run_lut(int NT, int32_t *out) {
    // No NEON path: a 256-entry int16 gather has no single-instruction form
    // (tbl covers 16 entries/reg, 64 with 4 regs, bytes only). Scalar gather
    // is the honest device cost too, unless g drops to 4 (16-entry table,
    // tbl-able, but then indices cost 1 B/weight -- int8's footprint with
    // extra gathers). Ops model in the header counts both.
    for (int n = 0; n < NT; n++) {
        const int16_t *Tn = lut_tab + (size_t)n * (K_ / 8) * 256;
        const int32_t *corr = lut_corr + (size_t)n * (K_ / 8);
        for (int r = 0; r < M_; r++) {
            const uint8_t *idx = Widx + (size_t)r * (K_ / 8) * 4;
            int32_t acc = 0;
            for (int g = 0; g < K_ / 8; g++, idx += 4) {
                const int16_t *T = Tn + (size_t)g * 256;
                acc += T[idx[0]] + (T[idx[1]] << 1) + (T[idx[2]] << 2) +
                       (T[idx[3]] << 3) + corr[g];
            }
            out[(size_t)n * M_ + r] = acc;
        }
    }
}

static void reference(int NT, int32_t *out) {
    for (int n = 0; n < NT; n++) for (int r = 0; r < M_; r++) {
        int64_t s = 0;
        for (int k = 0; k < K_; k++) s += Wv[(size_t)r * K_ + k] * X[(size_t)n * K_ + k];
        out[(size_t)n * M_ + r] = (int32_t)s;
    }
}

// Analytic NEON instruction-proxy per weight-token (see header for model).
static void ops_model(int NT, double *q4, double *lut, double *i8) {
    double blocks = (M_ / 4.0) * (K_ / 32.0);          // 4x32 blocks
    double wt = (double)M_ * K_ * NT;                  // weight-tokens
    double per_tok = 2 /*act loads*/ + 8 /*sdot*/ + 3 /*scale/cvt/add*/;
    *q4 = blocks * (4 /*w loads*/ + 8 /*unpack*/ + NT * per_tok) / wt;
    *i8 = blocks * (8 /*w loads*/ + NT * per_tok) / wt;
    double gathers = (double)M_ * (K_ / 8) * 4 * NT;   // 1 per row-group-plane
    double idx_loads = (double)M_ * (K_ / 8) * 4 / 16; // 16 index bytes/load
    double build = (double)NT * (K_ / 8) * 256;        // DP adds, amortized /M
    double scale = (double)M_ * NT * (K_ / 256);       // per-256 scale ops ~3/4row blk
    *lut = (gathers * 2 /*gather+shiftadd as 2 scalar instr*/ + idx_loads +
            build + scale * 3) / wt;
}

int main(int argc, char **argv) {
    M_ = argc > 1 ? atoi(argv[1]) : 1024;
    K_ = argc > 2 ? atoi(argv[2]) : 2048;
    int reps_arg = argc > 3 ? atoi(argv[3]) : 0;
    if (M_ % 4 || K_ % 32) { fprintf(stderr, "M%%4 and K%%32 required\n"); return 1; }
    build_weights();
    X = malloc((size_t)8 * K_);
    for (int i = 0; i < 8 * K_; i++) X[i] = (int8_t)(rnd() % 255) - 127;
    lut_tab = malloc((size_t)8 * (K_ / 8) * 256 * 2);
    lut_corr = malloc((size_t)8 * (K_ / 8) * 4);
    int32_t *out = malloc((size_t)8 * M_ * 4), *ref = malloc((size_t)8 * M_ * 4);

    printf("lut_bench M=%d K=%d host=%s (wall time is THIS host, not SD855)\n",
           M_, K_,
#if HAVE_NEON
           "aarch64 NEON+dotprod"
#else
           "x86 scalar fallback"
#endif
    );
    printf("%-4s %-10s %10s %10s %14s %s\n", "NT", "method", "ms/rep",
           "GMAC/s", "ops/wt-tok", "weight bytes/rep");
    const int NTs[] = {1, 3, 4, 8};
    int fails = 0;
    for (int t = 0; t < 4; t++) {
        int NT = NTs[t];
        reference(NT, ref);
        double oq, ol, oi; ops_model(NT, &oq, &ol, &oi);
        int reps = reps_arg ? reps_arg
                            : (int)(2e8 / ((double)M_ * K_ * NT)) + 5;
        struct { const char *name; void (*fn)(int, int32_t *); double ops;
                 double bytes; } ms[3] = {
            {"q4-unpack", run_q4, oq, (double)M_ * K_ / 2},
            {"lut-g8", run_lut, ol, (double)M_ * K_ / 2},
            {"int8", run_i8, oi, (double)M_ * K_},
        };
        for (int m = 0; m < 3; m++) {
            if (m == 1) lut_build(NT);
            ms[m].fn(NT, out);
            long bad = 0;
            for (int i = 0; i < NT * M_; i++) bad += out[i] != ref[i];
            if (bad) { printf("MISMATCH NT=%d %s: %ld/%d\n", NT, ms[m].name,
                              bad, NT * M_); fails++; }
            double t0 = now_s();
            volatile int32_t sink = 0;
            for (int rep = 0; rep < reps; rep++) {
                if (m == 1) lut_build(NT);   // table build is per-tile cost
                ms[m].fn(NT, out);
                sink += out[rep % (NT * M_)];
            }
            double ms_rep = (now_s() - t0) * 1e3 / reps;
            printf("%-4d %-10s %10.3f %10.2f %14.4f %.0f%s\n", NT, ms[m].name,
                   ms_rep, (double)M_ * K_ * NT / (ms_rep * 1e6), ms[m].ops,
                   ms[m].bytes, sink == 0x7fffffff ? "?" : "");
        }
    }
    printf("ops/wt-tok = analytic NEON instruction proxy (header model); "
           "lut gather+shiftadd counted as 2 scalar instr.\n");
    printf(fails ? "FAILURES %d\n" : "all checksums exact\n", fails);
    return fails != 0;
}
