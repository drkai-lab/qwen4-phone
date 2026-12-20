// Persistent pinned thread pool; units handed out by an atomic counter (work stealing across big/little cores).
#define _GNU_SOURCE
#include "nord.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double now_sec(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int nth = 1, nex = 0;   // nex: extra workers (e.g. the UI's little cores) that join only while pool_wide is set (prefill)
static int cpu_of[64];
static _Atomic int gen, wgen, next_unit, done_threads;
int pool_wide;
static pool_fn cur_fn; static void *cur_ctx; static int cur_n;

static int cpu_isolated(int c);
static void pin(int cpu) {
    if (cpu >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }
    // NORD_RT_PRIO=1..99: SCHED_FIFO for decode threads, so OneUI background work cannot preempt a
    // verify pass mid-layer. Opt-in (needs root/CAP_SYS_NICE; failure is silent), sweep it: a spinning
    // RT thread can also starve the very daemons that feed it.
    static int rt = -1; if (rt < 0) rt = getenv("NORD_RT_PRIO") ? atoi(getenv("NORD_RT_PRIO")) : 0;
    if (rt > 0) { struct sched_param sp = { rt > 99 ? 99 : rt }; sched_setscheduler(0, SCHED_FIFO, &sp); }
}

static inline void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield");
#else
    __builtin_ia32_pause();
#endif
}

static void work(int tid) {
    for (;;) {
        int u = atomic_fetch_add_explicit(&next_unit, 1, memory_order_relaxed);
        if (u >= cur_n) break;
        cur_fn(cur_ctx, u, tid);
    }
}

static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg; pin(cpu_of[tid]);
    int seen = 0;
    // NORD_SPIN: yields before a worker sleeps between pool runs (default 200000, the Nord tuning).
    // Fewer spins = less heat/bandwidth burned by idle little cores, more wake latency; sweep it.
    static long spin_max = -1; if (spin_max < 0) spin_max = getenv("NORD_SPIN") ? atol(getenv("NORD_SPIN")) : 200000;
    for (;;) {
        int g;
        // spin while work is arriving back-to-back (decode), back off to short sleeps when idle (serve mode between messages)
        for (long spins = 0; (g = atomic_load_explicit(&gen, memory_order_acquire)) == seen; spins++) {
            if (spins < spin_max) cpu_relax(); else { struct timespec ts = { 0, 200000 }; nanosleep(&ts, NULL); }
        }
        seen = g;
        work(tid);
        atomic_fetch_add_explicit(&done_threads, 1, memory_order_release);
    }
    return NULL;
}
static void *xworker(void *arg) {   // extra worker: wakes only on wide runs (wgen), so it never spins during decode
    int tid = (int)(intptr_t)arg; pin(cpu_of[tid]);
    int seen = 0;
    for (;;) {
        int g;
        for (long spins = 0; (g = atomic_load_explicit(&wgen, memory_order_acquire)) == seen; spins++) {
            if (spins < 20000) cpu_relax(); else { struct timespec ts = { 0, 200000 }; nanosleep(&ts, NULL); }
        }
        seen = g;
        work(tid);
        atomic_fetch_add_explicit(&done_threads, 1, memory_order_release);
    }
    return NULL;
}
void pool_add_extra(int n, const int *cpus) {   // NORD_PREFILL_CPUS: more cores for prefill chunks only
    for (int i = 0; i < n && nth + nex < 64; i++) {
        if (cpu_isolated(cpus[i])) { fprintf(stderr, "pool: extra cpu%d is isolated, skipping\n", cpus[i]); continue; }
        int tid = nth + nex++; cpu_of[tid] = cpus[i]; pthread_t t; pthread_create(&t, NULL, xworker, (void *)(intptr_t)tid);
    }
}

static int cpu_isolated(int c) {   // Qualcomm core_ctl isolates cores; a thread pinned there gets migrated onto a busy core
    char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/isolate", c);
    FILE *f = fopen(p, "r"); if (!f) return 0; int v = 0; if (fscanf(f, "%d", &v) != 1) v = 0; fclose(f); return v;
}
void pool_init(int n, const int *cpus) {
    nth = 0;
    for (int i = 0; i < n; i++) {
        if (cpus && cpu_isolated(cpus[i])) { fprintf(stderr, "pool: cpu%d is isolated (core_ctl), skipping\n", cpus[i]); continue; }
        cpu_of[nth++] = cpus ? cpus[i] : -1;
    }
    pin(cpu_of[0]);
    for (int i = 1; i < nth; i++) { pthread_t t; pthread_create(&t, NULL, worker, (void *)(intptr_t)i); }
}
int pool_nthreads(void) { return nth; }

void pool_run(pool_fn fn, void *ctx, int n_units) {
    if (n_units <= 0) return;
    const int w = pool_wide && nex && n_units >= 2 * (nth + nex);
    if ((nth == 1 && !w) || n_units == 1) { for (int u = 0; u < n_units; u++) fn(ctx, u, 0); return; }
    cur_fn = fn; cur_ctx = ctx; cur_n = n_units;
    atomic_store_explicit(&next_unit, 0, memory_order_relaxed);
    atomic_store_explicit(&done_threads, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&gen, 1, memory_order_release);
    if (w) atomic_fetch_add_explicit(&wgen, 1, memory_order_release);
    work(0);
    while (atomic_load_explicit(&done_threads, memory_order_acquire) < nth - 1 + (w ? nex : 0)) cpu_relax();
}
