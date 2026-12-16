/*
 * read_support.c -- count how many reads contain given junction sequences (canonical, strand-independent).
 *
 * Input 1 (--seqs file): one query per line "SEQ" (A/C/G/T, any length 20..200). Several different lengths are allowed.
 * Input 2: reads as FASTQ (4-line records) or FASTA (single-line sequences) on stdin (use zcat for .gz).
 * Output (--out file): one integer per query line = number of read windows equal to the query (or its reverse
 * complement). A read that contains the query twice counts twice. Canonical via a 64-bit polynomial hash.
 *
 * Options:
 *   --threads N   OpenMP threads for the scan (default 1 = single-threaded, as before). Needs a -fopenmp build;
 *                 without OpenMP the flag is accepted and ignored (a note is printed if N > 1).
 *
 * Implementation: reads are parsed serially into blocks; each read of a block is decoded ONCE into prefix
 * hashes (forward and reverse-complement) and a prefix count of non-ACGT bases, after which the canonical
 * hash of every window of every distinct query length is O(1). The query lengths are bucketed once (sorted
 * ascending, so lengths longer than the read are skipped). With --threads N the reads of a block are split
 * among threads; hits are added with atomic increments. The hash values are exactly those of the previous
 * rolling-hash version (same polynomial, mod 2^64), so the counts are identical.
 *
 * Build: gcc -O3 -march=native -Wall -o read_support read_support.c            (single-threaded)
 *        gcc -O3 -march=native -Wall -fopenmp -o read_support read_support.c   (enables --threads)
 * Run:   zcat reads.fastq.gz | ./read_support --seqs junctions.txt --out counts.txt [--threads 8]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef uint64_t u64;
#define B 0x9E3779B97F4A7C15ULL
static u64 BINV;
static inline int code(char c) {
    switch (c) { case 'A': case 'a': return 1; case 'C': case 'c': return 2; case 'G': case 'g': return 3; case 'T': case 't': return 4; }
    return 0;
}
typedef struct { u64 *key; uint32_t *cnt; u64 mask; } Table;
static inline u64 mix(u64 h, int m) { h ^= (u64)m * 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 29; return h ? h : 1; }
static Table T; /* one table; key includes length */
static inline long find(u64 h) { u64 i = h & T.mask; while (T.key[i]) { if (T.key[i] == h) return (long)i; i = (i + 1) & T.mask; } return -1; }
static long insert(u64 h) { u64 i = h & T.mask; while (T.key[i]) { if (T.key[i] == h) return (long)i; i = (i + 1) & T.mask; } T.key[i] = h; return (long)i; }

static void oom(double bytes) { fprintf(stderr, "read_support: out of memory (%.0f bytes)\n", bytes); exit(1); }
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) oom((double)n); return p; }
static void *xcalloc(size_t n, size_t s) { void *p = calloc(n ? n : 1, s); if (!p) oom((double)n * (double)s); return p; }
static void *xrealloc(void *q, size_t n) { void *p = realloc(q, n ? n : 1); if (!p) oom((double)n); return p; }

/* canonical hash of a whole string of length m */
static u64 canon_hash(const char *s, int m, int *valid) {
    u64 f = 0, r = 0, p = 1; *valid = 1;
    for (int i = 0; i < m; i++) { int c = code(s[i]); if (!c) { *valid = 0; return 0; } f = f * B + c; r += (u64)(5 - c) * p; p *= B; }
    return mix(f < r ? f : r, m);
}
static int lens[64], nl = 0;   /* distinct query lengths, sorted ascending before the scan */
static u64 BM[64];             /* B^m for each length */
static u64 *IPOW = NULL;       /* IPOW[i] = BINV^i, i < ipow_n */
static size_t ipow_n = 0;
static int nthreads = 1;

static void grow_ipow(size_t n) {   /* serial: called before a parallel scan */
    if (n <= ipow_n) return;
    size_t nn = ipow_n ? ipow_n : 256; while (nn < n) nn <<= 1;
    IPOW = xrealloc(IPOW, nn * sizeof(u64));
    if (!ipow_n) IPOW[0] = 1;
    for (size_t i = ipow_n ? ipow_n : 1; i < nn; i++) IPOW[i] = IPOW[i - 1] * BINV;
    ipow_n = nn;
}

/* per-thread scratch: prefix hashes and prefix count of invalid bases */
typedef struct { u64 *F, *R; int *bad; size_t cap; } Scratch;

/* Window [st, st+m): forward f = sum c[st+j] B^(m-1-j) = F[st+m] - F[st]*B^m;
 * reverse r = sum (5-c[st+j]) B^j = (R[st+m] - R[st]) * BINV^st. Identical to the old rolling values mod 2^64. */
static void scan(const char *s, int n, Scratch *w) {
    if (nl == 0 || n < lens[0]) return;
    if ((size_t)n + 1 > w->cap) {
        w->cap = (size_t)n + 1 + 256;
        w->F = xrealloc(w->F, w->cap * sizeof(u64)); w->R = xrealloc(w->R, w->cap * sizeof(u64)); w->bad = xrealloc(w->bad, w->cap * sizeof(int));
    }
    u64 *F = w->F, *R = w->R; int *bad = w->bad;
    u64 f = 0, r = 0, p = 1; int nb = 0;
    F[0] = 0; R[0] = 0; bad[0] = 0;
    for (int i = 0; i < n; i++) {
        int c = code(s[i]);
        if (!c) nb++;
        f = f * B + (u64)c; r += (u64)(c ? 5 - c : 0) * p; p *= B;
        F[i + 1] = f; R[i + 1] = r; bad[i + 1] = nb;
    }
    int par = nthreads > 1;
    for (int li = 0; li < nl; li++) {
        int m = lens[li]; if (n < m) break;          /* sorted ascending: all longer lengths skip too */
        u64 bm = BM[li];
        for (int st = 0; st + m <= n; st++) {
            if (bad[st + m] != bad[st]) continue;
            u64 fw = F[st + m] - F[st] * bm;
            u64 rv = (R[st + m] - R[st]) * IPOW[st];
            long x = find(mix(fw < rv ? fw : rv, m));
            if (x >= 0) {
                if (par) {
#ifdef _OPENMP
                    #pragma omp atomic
#endif
                    T.cnt[x]++;
                } else T.cnt[x]++;
            }
        }
    }
}

/* a block of reads parsed serially, scanned (optionally) in parallel */
typedef struct { char *seq; size_t used, cap; size_t *off; int *len; long n, ncap; int maxlen; } Block;
#define BLOCK_READS 262144
#define BLOCK_BYTES (64u << 20)

static void block_add(Block *b, const char *s, int n) {
    if (b->n == b->ncap) { b->ncap = b->ncap ? b->ncap * 2 : 1024; b->off = xrealloc(b->off, b->ncap * sizeof(size_t)); b->len = xrealloc(b->len, b->ncap * sizeof(int)); }
    if (b->used + (size_t)n + 1 > b->cap) { b->cap = (b->used + (size_t)n + 1) * 2; b->seq = xrealloc(b->seq, b->cap); }
    memcpy(b->seq + b->used, s, (size_t)n); b->seq[b->used + n] = 0;
    b->off[b->n] = b->used; b->len[b->n] = n; b->n++; b->used += (size_t)n + 1;
    if (n > b->maxlen) b->maxlen = n;
}

static Scratch *scr;
static void block_scan(Block *b) {
    if (b->n == 0) return;
    grow_ipow((size_t)b->maxlen + 1);
    long nr = b->n;
    if (nthreads <= 1) {
        for (long i = 0; i < nr; i++) scan(b->seq + b->off[i], b->len[i], &scr[0]);
    } else {
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 256) num_threads(nthreads)
#endif
        for (long i = 0; i < nr; i++) {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            scan(b->seq + b->off[i], b->len[i], &scr[tid]);
        }
    }
    b->n = 0; b->used = 0; b->maxlen = 0;
}
static inline int block_full(const Block *b) { return b->n >= BLOCK_READS || b->used >= BLOCK_BYTES; }

/* buffered line reader for stdin with getline() semantics (line incl. the newline; last line may lack it; -1 at EOF).
 * Same bytes as getline(), but reads 1 MiB at a time: the MinGW/msvcrt getline is several times slower. */
static char rbuf[1 << 20]; static size_t rpos = 0, rlen = 0; static int reof = 0;
static ssize_t read_line(char **lp, size_t *cp) {
    size_t n = 0;
    for (;;) {
        if (rpos == rlen) {
            if (reof) break;
            rlen = fread(rbuf, 1, sizeof rbuf, stdin); rpos = 0;
            if (rlen == 0) { reof = 1; break; }
        }
        char *st = rbuf + rpos, *nl = memchr(st, '\n', rlen - rpos);
        size_t take = nl ? (size_t)(nl - st) + 1 : rlen - rpos;
        if (n + take + 1 > *cp) { size_t nc = (n + take + 1) * 2; if (nc < 128) nc = 128; *lp = xrealloc(*lp, nc); *cp = nc; }
        memcpy(*lp + n, st, take); n += take; rpos += take;
        if (nl) break;
    }
    if (n == 0) return -1;
    (*lp)[n] = 0;
    return (ssize_t)n;
}

static int cmp_int(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    const char *sf = NULL, *of = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seqs") && i + 1 < argc) sf = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) of = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthreads = atoi(argv[++i]);
    }
    if (!sf || !of) { fprintf(stderr, "usage: zcat reads.fq.gz | %s --seqs junctions.txt --out counts.txt [--threads N]\n", argv[0]); return 1; }
    if (nthreads < 1) nthreads = 1;
#ifndef _OPENMP
    if (nthreads > 1) { fprintf(stderr, "note: built without OpenMP; --threads %d ignored (rebuild with -fopenmp)\n", nthreads); nthreads = 1; }
#endif
    u64 x = B; for (int i = 0; i < 6; i++) x *= 2 - B * x; BINV = x;           /* inverse of B mod 2^64 (Newton) */
    FILE *f = fopen(sf, "r"); if (!f) { perror("seqs"); return 1; }
    long nq = 0; char *line = NULL; size_t cap = 0; ssize_t len;
    while ((len = getline(&line, &cap, f)) > 0) nq++;
    rewind(f);
    u64 cap2 = 1; while (cap2 < (u64)nq * 2 + 16) cap2 <<= 1;
    T.key = xcalloc(cap2, 8); T.cnt = xcalloc(cap2, 4); T.mask = cap2 - 1;
    long *slot = xmalloc((size_t)nq * sizeof(long)); long q = 0;
    while ((len = getline(&line, &cap, f)) > 0) {
        if (q >= nq) break;   /* file grew between the two passes */
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        int valid; u64 h = canon_hash(line, (int)len, &valid);
        if (!valid) { slot[q++] = -1; continue; }
        int known = 0; for (int i = 0; i < nl; i++) if (lens[i] == (int)len) known = 1;
        if (!known) { if (nl >= 64) { fprintf(stderr, "too many distinct lengths\n"); return 1; } lens[nl++] = (int)len; }
        slot[q++] = insert(h);
    }
    fclose(f);
    while (q < nq) slot[q++] = -1;
    qsort(lens, nl, sizeof(int), cmp_int);                                    /* bucket lengths once */
    for (int i = 0; i < nl; i++) { u64 p = 1; for (int j = 0; j < lens[i]; j++) p *= B; BM[i] = p; }
    fprintf(stderr, "%ld queries, %d distinct lengths\n", nq, nl);
    scr = xcalloc((size_t)nthreads, sizeof(Scratch));
    Block blk; memset(&blk, 0, sizeof blk);
    long nr = 0; int mode = 0;
    char *d = NULL; size_t c2 = 0;
    while ((len = read_line(&line, &cap)) > 0) {
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (!mode) mode = line[0] == '@' ? 1 : (line[0] == '>' ? 2 : 3);
        if (mode == 1) { if (read_line(&line, &cap) <= 0) break; len = strlen(line); while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0; block_add(&blk, line, (int)len); read_line(&d, &c2); read_line(&d, &c2); nr++; }
        else if (mode == 2) { if (line[0] == '>') continue; block_add(&blk, line, (int)len); nr++; }
        else { block_add(&blk, line, (int)len); nr++; }
        if (block_full(&blk)) block_scan(&blk);
        if (nr % 5000000 == 0) fprintf(stderr, "%ld reads\n", nr);
    }
    block_scan(&blk);
    free(d);
    fprintf(stderr, "%ld reads scanned\n", nr);
    FILE *o = fopen(of, "w"); if (!o) { perror("out"); return 1; }
    for (long i = 0; i < nq; i++) fprintf(o, "%u\n", slot[i] < 0 ? 0u : T.cnt[slot[i]]);
    if (fclose(o) != 0) { perror("out"); return 1; }
    return 0;
}
