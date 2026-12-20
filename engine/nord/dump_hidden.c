// NORD_DUMP_HIDDEN implementation; see dump_hidden.h and
// quant/draft_train/HIDDEN_DUMP.md for the format contract.
//
// Layout of the work: token ids are small, so they accumulate in RAM; hidden
// rows are 16 KB a token at the pack's shape, so they stream to a
// <id>.nhd.part file as fp16 while the conversation runs. Finalizing writes
// header + token ids + the streamed rows into <id>.nhd (via a .tmp rename,
// so a crash never leaves a truncated .nhd) and rewrites manifest.json.
// The extra sequential copy of the rows costs well under a millisecond a
// token next to a forward pass, and RAM stays bounded whatever --ctx is.
#define _GNU_SOURCE
#include "dump_hidden.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int nord_dump_on;

extern const char *nord_experts_path;   // model.c side files: part of the stamp
extern const char *nord_dense_path;

static char *d_dir, *d_base_id, *d_domain;
static int d_embd, d_hc, d_he, d_layer, d_experts_used, d_vocab, d_ctx;
static char *d_model, *d_experts_file, *d_dense_file;   // basenames, may be NULL
static int d_broken, d_prechecked;            // mid-run IO failure: stop dumping, keep generating
static int d_seq;               // conversations begun this process
static char *d_old_entries;     // entries JSON text from a pre-existing manifest, or NULL
static char **d_entries; static int d_n_entries, d_cap_entries;   // this process's manifest entries

// current conversation
static int d_active, d_dead;    // dead: discarded (gap/overlap/IO), ignore until next begin
static char *d_id, *d_part_path;
static FILE *d_part;
static int *d_toks; static int d_n, d_cap_toks;
static uint16_t *d_row;         // fp16 scratch, one row

// ---------------- small helpers ----------------
static char *xstrdup(const char *s) { char *p = strdup(s ? s : ""); if (!p) { fprintf(stderr, "dump_hidden: out of memory\n"); exit(1); } return p; }
static const char *basename_of(const char *p) { const char *s = p ? strrchr(p, '/') : NULL; return s ? s + 1 : p; }
static char *path_join(const char *dir, const char *name) {
    char *p = NULL; if (asprintf(&p, "%s/%s", dir, name) < 0) { fprintf(stderr, "dump_hidden: out of memory\n"); exit(1); } return p;
}
static int mkdir_p(const char *path) {
    char *tmp = xstrdup(path); size_t len = strlen(tmp);
    while (len > 1 && tmp[len - 1] == '/') tmp[--len] = 0;
    for (char *p = tmp + 1; *p; p++) if (*p == '/') { *p = 0; if (mkdir(tmp, 0777) && errno != EEXIST) { free(tmp); return -1; } *p = '/'; }
    int rc = mkdir(tmp, 0777) && errno != EEXIST ? -1 : 0;
    struct stat st; if (!rc && (stat(tmp, &st) || !S_ISDIR(st.st_mode))) rc = -1;
    free(tmp); return rc;
}
// ids become file names: keep [A-Za-z0-9._-], fold the rest to '_'
static char *sanitize_id(const char *s) {
    char *p = xstrdup(s && *s ? s : "conv");
    for (char *q = p; *q; q++) {
        char c = *q;
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-')) *q = '_';
    }
    if (p[0] == '.') p[0] = '_';   // no hidden files, no "." / ".."
    return p;
}
static void json_escape(FILE *f, const char *s) {
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
}

// ---------------- SHA-256 (manifest digests; no crypto library in the engine) ----------------
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; int nbuf; } Sha256;
static const uint32_t SHA_K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(Sha256 *s, const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i-15], 7) ^ ROR(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = ROR(w[i-2], 17) ^ ROR(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=s->h[0],b=s->h[1],c=s->h[2],d=s->h[3],e=s->h[4],f=s->h[5],g=s->h[6],h=s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR(e,6) ^ ROR(e,11) ^ ROR(e,25), ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = ROR(a,2) ^ ROR(a,13) ^ ROR(a,22), mj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + mj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    s->h[0]+=a; s->h[1]+=b; s->h[2]+=c; s->h[3]+=d; s->h[4]+=e; s->h[5]+=f; s->h[6]+=g; s->h[7]+=h;
}
static void sha_init(Sha256 *s) {
    static const uint32_t h0[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 };
    memcpy(s->h, h0, sizeof h0); s->len = 0; s->nbuf = 0;
}
static void sha_update(Sha256 *s, const void *data, size_t n) {
    const uint8_t *p = data; s->len += n;
    while (n) {
        int take = 64 - s->nbuf; if ((size_t)take > n) take = (int)n;
        memcpy(s->buf + s->nbuf, p, take); s->nbuf += take; p += take; n -= take;
        if (s->nbuf == 64) { sha_block(s, s->buf); s->nbuf = 0; }
    }
}
static void sha_final_hex(Sha256 *s, char out[65]) {
    uint64_t bits = s->len * 8;
    uint8_t pad = 0x80; sha_update(s, &pad, 1);
    pad = 0; while (s->nbuf != 56) sha_update(s, &pad, 1);
    uint8_t lb[8]; for (int i = 0; i < 8; i++) lb[i] = (uint8_t)(bits >> (56 - 8 * i));
    // feed the length without counting it: sha_update would bump s->len, already captured
    for (int i = 0; i < 8; i++) { s->buf[s->nbuf++] = lb[i]; if (s->nbuf == 64) sha_block(s, s->buf); }
    for (int i = 0; i < 8; i++) sprintf(out + 8 * i, "%08x", s->h[i]);
}

// ---------------- manifest ----------------
// Existing manifest.json is merged, never clobbered: its entries text is
// lifted out verbatim (object form {"entries":[...]} or a bare array) and
// re-emitted ahead of this process's entries. A file we cannot recognize is
// a fatal config error at init, while the user is still watching.
static int load_old_manifest(void) {
    char *path = path_join(d_dir, "manifest.json");
    FILE *f = fopen(path, "rb");
    if (!f) { free(path); return errno == ENOENT ? 0 : -1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc(sz + 1);
    if (!buf || fread(buf, 1, sz, f) != (size_t)sz) { fclose(f); free(buf); free(path); return -1; }
    fclose(f); buf[sz] = 0;
    char *open = NULL;
    char *key = strstr(buf, "\"entries\"");
    if (key) open = strchr(key, '[');
    else { char *p = buf; while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') p++; if (*p == '[') open = p; }
    char *close = strrchr(buf, ']');
    if (!open || !close || close < open) {
        fprintf(stderr, "dump_hidden: %s exists but is not a manifest this engine wrote; refusing to overwrite it\n", path);
        free(buf); free(path); return -1;
    }
    // warn (but merge) when the old dump describes a different shape: the
    // per-entry stamps stay authoritative, mixed directories are detectable
    const char *e = strstr(buf, "\"embd\"");
    if (d_embd && e && atoi(e + 6 + strspn(e + 6, " :")) != d_embd)
        fprintf(stderr, "dump_hidden: warning: %s already holds dumps with a different embd; entries keep their own stamps\n", path);
    *close = 0;
    char *inner = open + 1;
    while (*inner == ' ' || *inner == '\n' || *inner == '\t' || *inner == '\r') inner++;
    char *end = inner + strlen(inner);
    while (end > inner && (end[-1] == ' ' || end[-1] == '\n' || end[-1] == '\t' || end[-1] == '\r')) *--end = 0;
    if (*inner) d_old_entries = xstrdup(inner);
    free(buf); free(path); return 0;
}
static int write_manifest(void) {
    char *tmp = path_join(d_dir, "manifest.json.tmp");
    char *path = path_join(d_dir, "manifest.json");
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "dump_hidden: cannot write %s: %s\n", tmp, strerror(errno)); free(tmp); free(path); return -1; }
    fprintf(f, "{\"format\": \"nhd-manifest-1\", \"row_bytes\": %d, \"embd\": %d, \"hc\": %d, \"entries\": [",
            d_he * 2, d_embd, d_hc);
    int first = 1;
    if (d_old_entries) { fprintf(f, "\n%s", d_old_entries); first = 0; }
    for (int i = 0; i < d_n_entries; i++) { fprintf(f, "%s\n%s", first ? "" : ",", d_entries[i]); first = 0; }
    fprintf(f, "%s]}\n", first ? "" : "\n");
    int ok = fclose(f) == 0 && rename(tmp, path) == 0;
    if (!ok) { fprintf(stderr, "dump_hidden: cannot finish %s: %s\n", path, strerror(errno)); unlink(tmp); }
    free(tmp); free(path); return ok ? 0 : -1;
}
static char *manifest_entry(const char *id, const char *file, int n_tokens, const char *sha) {
    // build via a temp stream so json_escape can be reused
    char *buf = NULL; size_t sz = 0; FILE *f = open_memstream(&buf, &sz);
    if (!f) { fprintf(stderr, "dump_hidden: out of memory\n"); exit(1); }
    fprintf(f, "{\"id\": \""); json_escape(f, id);
    fprintf(f, "\", \"domain\": \""); json_escape(f, d_domain);
    fprintf(f, "\", \"file\": \""); json_escape(f, file);
    fprintf(f, "\", \"n_tokens\": %d, \"sha256\": \"%s\"", n_tokens, sha);
    fprintf(f, ", \"embd\": %d, \"hc\": %d, \"n_layer\": %d, \"n_expert_used\": %d, \"n_vocab\": %d, \"ctx\": %d",
            d_embd, d_hc, d_layer, d_experts_used, d_vocab, d_ctx);
    fprintf(f, ", \"model\": \""); json_escape(f, d_model); fprintf(f, "\"");
    if (d_experts_file) { fprintf(f, ", \"experts\": \""); json_escape(f, d_experts_file); fprintf(f, "\""); }
    if (d_dense_file) { fprintf(f, ", \"dense\": \""); json_escape(f, d_dense_file); fprintf(f, "\""); }
    fprintf(f, "}");
    fclose(f); return buf;
}

// ---------------- conversation lifecycle ----------------
static void discard_current(const char *why) {
    if (d_part) fclose(d_part);
    d_part = NULL;
    if (d_part_path) unlink(d_part_path);
    if (why && d_n > 0) fprintf(stderr, "dump_hidden: discarding conversation %s (%d tokens): %s\n", d_id, d_n, why);
    free(d_id); d_id = NULL; free(d_part_path); d_part_path = NULL;
    d_n = 0; d_active = 0; d_dead = 1;
}
void nord_dump_abort(const char *why) { if (nord_dump_on && d_active) discard_current(why); }

static void io_fail(const char *what) {
    fprintf(stderr, "dump_hidden: %s failed (%s); dumping disabled for the rest of this process\n", what, strerror(errno));
    d_broken = 1; discard_current(NULL);
}

void nord_dump_begin(void) {
    if (!nord_dump_on || d_broken || !d_base_id) return;
    if (d_active && !d_dead && d_n > 0) nord_dump_end();
    else if (d_active) discard_current(NULL);
    d_dead = 0;
    // id: base, then base-1, base-2, ...; skip names already on disk so a
    // second process never overwrites an earlier dump
    for (int k = d_seq; ; k++) {
        char *id = NULL;
        if (k == 0) id = xstrdup(d_base_id);
        else if (asprintf(&id, "%s-%d", d_base_id, k) < 0) exit(1);
        char *name = NULL; if (asprintf(&name, "%s.nhd", id) < 0) exit(1);
        char *path = path_join(d_dir, name); free(name);
        struct stat st; int taken = stat(path, &st) == 0; free(path);
        if (!taken) { d_id = id; d_seq = k + 1; break; }
        free(id);
    }
    char *name = NULL; if (asprintf(&name, "%s.nhd.part", d_id) < 0) exit(1);
    d_part_path = path_join(d_dir, name); free(name);
    d_part = fopen(d_part_path, "wb");
    if (!d_part) { io_fail("opening partial dump file"); return; }
    d_n = 0; d_active = 1;
}

void nord_dump_observe(const int *tokens, const float *h, int pos0, int n) {
    if (!nord_dump_on || d_broken || n <= 0) return;
    if (!d_active && !d_dead) nord_dump_begin();
    if (!d_active || d_dead) return;
    if (!h || pos0 != d_n) {
        // a gap or overlap means the caller reused cached state or replayed
        // positions; a file with a hole would poison training silently
        char why[128];
        snprintf(why, sizeof why, "non-contiguous positions (expected %d, got %d)", d_n, pos0);
        discard_current(why);
        return;
    }
    if (d_n + n > d_cap_toks) {
        int cap = d_cap_toks ? d_cap_toks : 1024;
        while (cap < d_n + n) cap *= 2;
        d_toks = realloc(d_toks, (size_t)cap * 4);
        if (!d_toks) { fprintf(stderr, "dump_hidden: out of memory\n"); exit(1); }
        d_cap_toks = cap;
    }
    memcpy(d_toks + d_n, tokens, (size_t)n * 4);
    for (int i = 0; i < n; i++) {
        const float *row = h + (size_t)i * d_he;
        for (int j = 0; j < d_he; j++) d_row[j] = f32_to_fp16(row[j]);
        if (fwrite(d_row, 2, d_he, d_part) != (size_t)d_he) { io_fail("writing hidden rows"); return; }
    }
    d_n += n;
}

void nord_dump_end(void) {
    if (!nord_dump_on || !d_active) return;
    if (d_dead || d_n == 0) { discard_current(NULL); d_dead = 0; return; }
    if (fclose(d_part) != 0) { d_part = NULL; io_fail("closing partial dump file"); return; }
    d_part = NULL;
    char *name = NULL, *tmpname = NULL;
    if (asprintf(&name, "%s.nhd", d_id) < 0 || asprintf(&tmpname, "%s.nhd.tmp", d_id) < 0) exit(1);
    char *path = path_join(d_dir, name), *tmp = path_join(d_dir, tmpname);
    FILE *out = fopen(tmp, "wb"), *in = fopen(d_part_path, "rb");
    if (!out || !in) { if (out) fclose(out); if (in) fclose(in); free(name); free(tmpname); free(path); free(tmp); io_fail("assembling dump file"); return; }
    Sha256 sha; sha_init(&sha);
    uint32_t hdr[4] = { (uint32_t)d_embd, (uint32_t)d_hc, (uint32_t)d_n, 1 };   // flags bit0: fp16 rows
    int ok = fwrite("NHD1", 1, 4, out) == 4 && fwrite(hdr, 4, 4, out) == 4
          && fwrite(d_toks, 4, d_n, out) == (size_t)d_n;
    if (ok) { sha_update(&sha, "NHD1", 4); sha_update(&sha, hdr, sizeof hdr); sha_update(&sha, d_toks, (size_t)d_n * 4); }
    uint8_t buf[65536]; size_t r;
    while (ok && (r = fread(buf, 1, sizeof buf, in)) > 0) {
        ok = fwrite(buf, 1, r, out) == r;
        if (ok) sha_update(&sha, buf, r);
    }
    ok = ok && !ferror(in);
    fclose(in);
    ok = fclose(out) == 0 && ok && rename(tmp, path) == 0;
    if (!ok) { unlink(tmp); free(name); free(tmpname); free(path); free(tmp); io_fail("assembling dump file"); return; }
    unlink(d_part_path);
    char hex[65]; sha_final_hex(&sha, hex);
    if (d_n_entries == d_cap_entries) {
        d_cap_entries = d_cap_entries ? d_cap_entries * 2 : 16;
        d_entries = realloc(d_entries, (size_t)d_cap_entries * sizeof(char *));
        if (!d_entries) { fprintf(stderr, "dump_hidden: out of memory\n"); exit(1); }
    }
    d_entries[d_n_entries++] = manifest_entry(d_id, name, d_n, hex);
    fprintf(stderr, "dump_hidden: %s (%d tokens, %.1f MB)\n", path, d_n,
            (20.0 + 4.0 * d_n + 2.0 * d_n * d_he) / 1e6);
    free(name); free(tmpname); free(path); free(tmp);
    free(d_id); d_id = NULL; free(d_part_path); d_part_path = NULL;
    d_n = 0; d_active = 0; d_dead = 0;
    if (write_manifest() != 0) d_broken = 1;   // .nhd is on disk; reader can rebuild the manifest
}

// Fail fast on a bad dump directory before the (slow) model load.
int nord_dump_precheck(void) {
    const char *dir = getenv("NORD_DUMP_HIDDEN");
    if (!dir || !*dir || !strcmp(dir, "0")) return 0;
    d_dir = xstrdup(dir);
    size_t len = strlen(d_dir);
    while (len > 1 && d_dir[len - 1] == '/') d_dir[--len] = 0;
    if (mkdir_p(d_dir)) {
        fprintf(stderr, "dump_hidden: cannot create directory %s: %s\n", d_dir, strerror(errno));
        return -1;
    }
    if (load_old_manifest()) return -1;
    d_prechecked = 1;
    return 0;
}

int nord_dump_init(const Model *m, const char *model_path, int ctx) {
    if (!d_prechecked && nord_dump_precheck()) return -1;
    if (!d_dir) return 0;   // off
    d_embd = m->n_embd; d_hc = m->hc; d_he = m->hc * m->n_embd;
    d_layer = m->n_layer; d_experts_used = m->n_expert_used; d_vocab = m->n_vocab; d_ctx = ctx;
    d_model = xstrdup(basename_of(model_path));
    if (nord_experts_path) d_experts_file = xstrdup(basename_of(nord_experts_path));
    if (nord_dense_path) d_dense_file = xstrdup(basename_of(nord_dense_path));
    d_base_id = sanitize_id(getenv("NORD_DUMP_ID"));
    const char *dom = getenv("NORD_DUMP_DOMAIN");
    d_domain = xstrdup(dom && *dom ? dom : "unknown");
    d_row = malloc((size_t)d_he * 2);
    if (!d_row) { fprintf(stderr, "dump_hidden: out of memory\n"); return -1; }
    nord_dump_on = 1;
    fprintf(stderr, "dump_hidden: on, dir %s, id base %s, domain %s, row %d fp16 (%d bytes/token)\n",
            d_dir, d_base_id, d_domain, d_he, d_he * 2);
    return 0;
}
