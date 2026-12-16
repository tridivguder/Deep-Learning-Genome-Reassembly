/*
 * kmer_count.c  --  parallel canonical k-mer counting with OpenMP
 *
 * Counting k-mers is the first step of De Bruijn graph construction and is a
 * textbook data-parallel problem: the reads can be split among threads, but all
 * threads update one shared set of counters. This program implements the same
 * task with several strategies so they can be compared:
 *
 *   serial       one thread, one hash table (the baseline)
 *   shared       all threads insert into ONE shared lock-free hash table
 *                (compare-and-swap on the key, atomic add on the count)
 *   private      each thread counts into its own small cache-sized table and
 *                flushes it into the shared table when it fills (combiner)
 *   partitioned  every thread scans all reads but only inserts the k-mers it
 *                "owns" (hash partition), so there is no synchronisation at all
 *                but the k-mer extraction work is repeated by every thread
 *   partitioned2 two-phase partitioning: each thread extracts the k-mers of its
 *                own reads only and scatters them into T outgoing buckets by
 *                hash partition; after a barrier thread t inserts bucket t of
 *                every producer into its own table (no atomics, no repeated
 *                extraction; the inserts use software prefetching)
 *
 * Build:   gcc -O3 -march=native -fopenmp -Wall -o kmer_count kmer_count.c
 * Example: ./kmer_count --strategy shared --threads 4 --k 21 --log2cap 26 reads.fastq
 *
 * Options
 *   --strategy serial|shared|private|partitioned|partitioned2   (default shared)
 *   --mode M           same as --strategy M
 *   --threads N        number of OpenMP threads (serial always uses 1)
 *   --k K              k-mer length, 1..31 (default 21)
 *   --log2cap C        hash table capacity 2^C slots of 16 bytes (default 26)
 *   --log2cap-local C  per-thread table for 'private', 2^C slots (default 20)
 *   --schedule static|dynamic   loop schedule for shared/private/partitioned2 (default dynamic)
 *   --chunk N          chunk size of the schedule in reads (default 1024)
 *   --block N          reads read per block (default 200000)
 *   --max-reads N      stop after N reads (default: all)
 *   --overlap-io       double-buffer the input: block i+1 is read and parsed while
 *                      block i is counted. For the parallel strategies one team
 *                      thread parses (OpenMP single nowait) and then joins the
 *                      counting loop; 'serial' uses a second thread for reading.
 *                      In this mode t_read is only the non-overlapped read of the
 *                      first block, t_count is the wall time of the overlapped
 *                      phase, and the CSV strategy name gets the suffix "+oio".
 *                      (No gain for 'partitioned': every thread scans every read.)
 *   --hist FILE        write the count histogram (count <TAB> number of k-mers)
 *   --csv              print one CSV result line (used by the benchmark script)
 *   --csv-header       print the CSV header and exit
 *   FILES...           FASTQ files; they are read one after the other (no limit)
 *
 * Reads longer than 65536 bases are truncated. K-mers containing N are skipped.
 */
#define _GNU_SOURCE
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
typedef uint32_t u32;

#define OCC (1ULL << 63)   /* marks an occupied slot, so key 0 (poly-A) is valid */
#define MAXLEN 65536
#define HMAX 1000          /* histogram bins 1..HMAX (last bin = HMAX or more) */
#define PAD 8              /* 8 doubles = 64 bytes: avoids false sharing of counters */
#define PF_DIST 16         /* software prefetch distance (k-mers) in partitioned2 */

typedef struct { u64 key; u32 cnt; u32 pad; } Slot;   /* 16 bytes: one cache line miss */
typedef struct { Slot *s; u64 cap, mask, distinct; } Table;

static int K = 21;
static u64 KMASK;
static int8_t LUT[256];

static inline u64 mix(u64 x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static u64 next_pow2(u64 x) { u64 p = 1; while (p < x) p <<= 1; return p; }

static void die(const char *msg) { fprintf(stderr, "ERROR: %s\n", msg); exit(1); }

static int table_alloc(Table *t, u64 cap, int parallel) {
    t->s = (Slot *)malloc(cap * sizeof(Slot));
    if (!t->s) return 0;
    t->cap = cap; t->mask = cap - 1; t->distinct = 0;
    if (parallel) {
        #pragma omp parallel for schedule(static)
        for (u64 i = 0; i < cap; i++) { t->s[i].key = 0; t->s[i].cnt = 0; t->s[i].pad = 0; }
    } else {
        memset(t->s, 0, cap * sizeof(Slot));
    }
    return 1;
}

/* ---- insertion: single-threaded table ---- */
static inline int add_serial(Table *t, u64 key, u32 n) {
    u64 stored = key | OCC, i = mix(key) & t->mask;
    for (u64 p = 0; p < t->cap; p++) {
        u64 k = t->s[i].key;
        if (k == stored) { t->s[i].cnt += n; return 1; }
        if (k == 0) { t->s[i].key = stored; t->s[i].cnt = n; t->distinct++; return 2; }
        i = (i + 1) & t->mask;
    }
    return 0;  /* table full */
}

/* same as add_serial, with the hash mix(key) already computed */
static inline int add_serial_h(Table *t, u64 key, u64 h, u32 n) {
    u64 stored = key | OCC, i = h & t->mask;
    for (u64 p = 0; p < t->cap; p++) {
        u64 k = t->s[i].key;
        if (k == stored) { t->s[i].cnt += n; return 1; }
        if (k == 0) { t->s[i].key = stored; t->s[i].cnt = n; t->distinct++; return 2; }
        i = (i + 1) & t->mask;
    }
    return 0;
}

/* ---- insertion: shared table, lock-free (CAS on key, atomic add on count) ---- */
static inline int add_atomic(Table *t, u64 key, u32 n) {
    u64 stored = key | OCC, i = mix(key) & t->mask;
    for (u64 p = 0; p < t->cap; p++) {
        Slot *sl = &t->s[i];
        u64 k = __atomic_load_n(&sl->key, __ATOMIC_ACQUIRE);
        int isnew = 0;
        if (k == 0) {
            u64 expect = 0;
            if (__atomic_compare_exchange_n(&sl->key, &expect, stored, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                isnew = 1; k = stored;
            } else {
                k = expect;  /* another thread claimed the slot first */
            }
        }
        if (k == stored) {
            __atomic_fetch_add(&sl->cnt, n, __ATOMIC_RELAXED);
            return isnew ? 2 : 1;
        }
        i = (i + 1) & t->mask;
    }
    return 0;
}

/* ---- reads ---- */
typedef struct {
    char *seq; size_t *off; int *len;
    size_t n, used, seq_cap, max_reads;
} Block;

typedef struct { char **paths; int n, cur; FILE *f; char *line; size_t lcap; } Input;

static int next_read(Input *in, Block *b) {
    for (;;) {
        if (!in->f) {
            if (in->cur >= in->n) return 0;
            in->f = fopen(in->paths[in->cur], "r");
            if (!in->f) { perror(in->paths[in->cur]); exit(1); }
        }
        ssize_t r = getline(&in->line, &in->lcap, in->f);  /* header */
        if (r < 0) { fclose(in->f); in->f = NULL; in->cur++; continue; }
        r = getline(&in->line, &in->lcap, in->f);          /* sequence */
        if (r < 0) return 0;
        while (r > 0 && (in->line[r - 1] == '\n' || in->line[r - 1] == '\r')) r--;
        int L = r > MAXLEN ? MAXLEN : (int)r;
        if (b->used + (size_t)L + 1 > b->seq_cap) {
            b->seq_cap = (b->used + L + 1) * 2;
            b->seq = (char *)realloc(b->seq, b->seq_cap);
            if (!b->seq) die("out of memory (read block)");
        }
        memcpy(b->seq + b->used, in->line, L);
        b->off[b->n] = b->used; b->len[b->n] = L;
        b->used += L; b->n++;
        if (getline(&in->line, &in->lcap, in->f) < 0) return 1;  /* '+' line */
        if (getline(&in->line, &in->lcap, in->f) < 0) return 1;  /* quality */
        return 1;
    }
}

static inline int extract(const char *s, int L, u64 *out) {
    u64 fwd = 0, rc = 0; int valid = 0, n = 0;
    for (int i = 0; i < L; i++) {
        int b = LUT[(unsigned char)s[i]];
        if (b < 0) { valid = 0; fwd = rc = 0; continue; }
        fwd = ((fwd << 2) | (u64)b) & KMASK;
        rc = (rc >> 2) | ((u64)(3 - b) << (2 * (K - 1)));
        if (++valid >= K) out[n++] = fwd < rc ? fwd : rc;   /* canonical k-mer */
    }
    return n;
}

/* move everything from a private table into the shared one, then clear it */
static void flush_local(Table *L, Table *g, u64 *newc, int *fail) {
    for (u64 i = 0; i < L->cap; i++) {
        u64 k = L->s[i].key;
        if (k) {
            int r = add_atomic(g, k & ~OCC, L->s[i].cnt);
            if (r == 2) (*newc)++; else if (r == 0) *fail = 1;
        }
    }
    memset(L->s, 0, L->cap * sizeof(Slot));
    L->distinct = 0;
}

/* walk a table in parallel: distinct, total, histogram, order-independent checksum */
static void summarise(Table *t, u64 *distinct, u64 *total, u64 *csum, u64 *hist) {
    #pragma omp parallel
    {
        u64 lh[HMAX + 1]; memset(lh, 0, sizeof lh);
        u64 ld = 0, lt = 0, lc = 0;
        #pragma omp for schedule(static) nowait
        for (u64 i = 0; i < t->cap; i++) {
            u64 k = t->s[i].key;
            if (k) {
                u32 c = t->s[i].cnt;
                ld++; lt += c; lc += mix(k & ~OCC) * (u64)c;
                lh[c > HMAX ? HMAX : c]++;
            }
        }
        #pragma omp critical
        {
            *distinct += ld; *total += lt; *csum += lc;
            for (int j = 0; j <= HMAX; j++) hist[j] += lh[j];
        }
    }
}

/* ---- counting state shared by the per-block counting functions ---- */
enum { SERIAL, SHARED, PRIVATE, PARTITIONED, PARTITIONED2 };
static int T = 1;
static Table g, *locals = NULL, *parts = NULL;
static u64 **bufs;
static double *tbusy;
static u64 *tnew, *tk;
static int fail = 0;
/* partitioned2: per producer thread, T outgoing buckets of k-mers */
typedef struct { u64 **b; size_t *n, *cap; char pad[64]; } Out;
static Out *outs = NULL;

static inline void out_push(Out *o, int d, u64 k) {
    if (o->n[d] == o->cap[d]) {
        size_t nc = o->cap[d] ? o->cap[d] * 2 : 4096;
        u64 *p = (u64 *)realloc(o->b[d], nc * sizeof(u64));
        if (!p) die("out of memory (partitioned2 buckets)");
        o->b[d] = p; o->cap[d] = nc;
    }
    o->b[d][o->n[d]++] = k;
}

/* serial strategy, one block (called by one thread) */
static void count_serial(const Block *b) {
    double t0 = omp_get_wtime();
    long nr = (long)b->n;
    u64 *buf = bufs[0];
    for (long i = 0; i < nr; i++) {
        int n = extract(b->seq + b->off[i], b->len[i], buf);
        tk[0] += n;
        for (int j = 0; j < n; j++) {
            int r = add_serial(&g, buf[j], 1);
            if (r == 0) fail = 1;
        }
    }
    tbusy[0] += omp_get_wtime() - t0;
    if (g.distinct > g.cap * 85 / 100) fail = 2;
}

/* The team_* functions are executed by EVERY thread of an enclosing parallel
 * region (orphaned work-sharing constructs), so the same code runs with and
 * without --overlap-io. */
static void team_shared(const Block *b) {
    long nr = (long)b->n;
    int tid = omp_get_thread_num();
    double w0 = omp_get_wtime();
    u64 *buf = bufs[tid]; u64 newc = 0, nk = 0;
    #pragma omp for schedule(runtime) nowait
    for (long i = 0; i < nr; i++) {
        int n = extract(b->seq + b->off[i], b->len[i], buf);
        nk += n;
        for (int j = 0; j < n; j++) {
            int r = add_atomic(&g, buf[j], 1);
            if (r == 2) newc++; else if (r == 0) __atomic_store_n(&fail, 1, __ATOMIC_RELAXED);
        }
    }
    tnew[tid * PAD] += newc; tk[tid * PAD] += nk;
    tbusy[tid * PAD] += omp_get_wtime() - w0;
}

static void team_private(const Block *b) {
    long nr = (long)b->n;
    int tid = omp_get_thread_num();
    double w0 = omp_get_wtime();
    u64 *buf = bufs[tid]; u64 newc = 0, nk = 0;
    Table *L = &locals[tid];
    int lfail = 0;
    #pragma omp for schedule(runtime) nowait
    for (long i = 0; i < nr; i++) {
        int n = extract(b->seq + b->off[i], b->len[i], buf);
        nk += n;
        for (int j = 0; j < n; j++) {
            if (add_serial(L, buf[j], 1) == 0) { lfail = 1; break; }
            if (L->distinct >= L->cap * 7 / 10) flush_local(L, &g, &newc, &lfail);
        }
    }
    if (lfail) __atomic_store_n(&fail, 1, __ATOMIC_RELAXED);
    tnew[tid * PAD] += newc; tk[tid * PAD] += nk;
    tbusy[tid * PAD] += omp_get_wtime() - w0;
}

static void team_partitioned(const Block *b) {
    long nr = (long)b->n;
    int tid = omp_get_thread_num();
    if (omp_get_num_threads() != T) __atomic_store_n(&fail, 3, __ATOMIC_RELAXED);
    double w0 = omp_get_wtime();
    u64 *buf = bufs[tid]; u64 nk = 0;
    Table *mine = &parts[tid];
    for (long i = 0; i < nr; i++) {
        int n = extract(b->seq + b->off[i], b->len[i], buf);
        nk += n;
        for (int j = 0; j < n; j++) {
            if ((int)((mix(buf[j]) >> 32) % (u64)T) == tid)
                if (add_serial(mine, buf[j], 1) == 0) __atomic_store_n(&fail, 1, __ATOMIC_RELAXED);
        }
    }
    if (tid == 0) tk[0] += nk;   /* every thread sees every k-mer: count once */
    tbusy[tid * PAD] += omp_get_wtime() - w0;
}

static void team_partitioned2(const Block *b) {
    long nr = (long)b->n;
    int tid = omp_get_thread_num();
    int nt = omp_get_num_threads();
    if (nt != T) __atomic_store_n(&fail, 3, __ATOMIC_RELAXED);
    int ok = tid < T && nt == T;   /* on a thread-count mismatch only report (fail = 3) */
    double w0 = omp_get_wtime();
    u64 nk = 0;
    if (ok) {
        Out *o = &outs[tid];
        for (int d = 0; d < T; d++) o->n[d] = 0;
    }
    /* phase 1: extract the k-mers of this thread's reads into T outgoing buckets */
    #pragma omp for schedule(runtime)
    for (long i = 0; i < nr; i++) {
        if (!ok) continue;
        u64 *buf = bufs[tid];
        Out *o = &outs[tid];
        int n = extract(b->seq + b->off[i], b->len[i], buf);
        nk += n;
        for (int j = 0; j < n; j++) {
            u64 k = buf[j];
            out_push(o, (int)((mix(k) >> 32) % (u64)T), k);
        }
    }
    /* implicit barrier above: every producer has finished its buckets */
    if (ok) {
        /* phase 2: thread tid inserts bucket tid of every producer, no atomics */
        Table *mine = &parts[tid];
        u64 ring[PF_DIST];
        int lfail = 0;
        for (int p = 0; p < T && !lfail; p++) {
            const u64 *src = outs[p].b[tid];
            size_t n = outs[p].n[tid];
            size_t pre = n < PF_DIST ? n : PF_DIST;
            for (size_t j = 0; j < pre; j++) {
                u64 h = mix(src[j]); ring[j] = h;
                __builtin_prefetch(&mine->s[h & mine->mask], 1, 1);
            }
            for (size_t j = 0; j < n; j++) {
                u64 h = ring[j % PF_DIST];
                if (j + PF_DIST < n) {
                    u64 h2 = mix(src[j + PF_DIST]); ring[j % PF_DIST] = h2;
                    __builtin_prefetch(&mine->s[h2 & mine->mask], 1, 1);
                }
                if (add_serial_h(mine, src[j], h, 1) == 0) { lfail = 1; break; }
            }
        }
        if (lfail) __atomic_store_n(&fail, 1, __ATOMIC_RELAXED);
        tk[tid * PAD] += nk;
    }
    tbusy[tid * PAD] += omp_get_wtime() - w0;
}

static void team_count(int S, const Block *b) {
    if (S == SHARED) team_shared(b);
    else if (S == PRIVATE) team_private(b);
    else if (S == PARTITIONED) team_partitioned(b);
    else team_partitioned2(b);
}

/* read and parse one block; *parsed = reads parsed before this block (for --max-reads) */
static void read_block(Input *in, Block *b, size_t block, size_t max_reads, u64 parsed) {
    b->n = 0; b->used = 0;
    while (b->n < block && (max_reads == 0 || parsed + b->n < max_reads))
        if (!next_read(in, b)) break;
}

static void block_alloc(Block *b, size_t block) {
    memset(b, 0, sizeof *b);
    b->max_reads = block;
    b->off = (size_t *)malloc(block * sizeof(size_t));
    b->len = (int *)malloc(block * sizeof(int));
    b->seq_cap = block * 128; b->seq = (char *)malloc(b->seq_cap);
    if (!b->off || !b->len || !b->seq) die("out of memory (read block)");
}

/* checks after every block (same as before) */
static void check_block(int S) {
    if (S == PARTITIONED || S == PARTITIONED2)
        for (int t = 0; t < T; t++)
            if (parts[t].distinct > parts[t].cap * 85 / 100) fail = 2;
    if (S == SHARED || S == PRIVATE) {
        u64 sum = 0;
        for (int t = 0; t < T; t++) sum += tnew[t * PAD];
        if (sum > g.cap * 85 / 100) fail = 2;
    }
    if (fail == 1 || fail == 2) die("hash table is full: increase --log2cap (or --log2cap-local)");
    if (fail == 3) die("OpenMP did not provide the requested number of threads");
}

int main(int argc, char **argv) {
    const char *strategy = "shared", *schedule = "dynamic", *histfile = NULL;
    int threads = 1, log2cap = 26, log2local = 20, chunk = 1024, csv = 0, overlap = 0;
    size_t block = 200000, max_reads = 0;
    char **files = (char **)malloc((size_t)(argc > 0 ? argc : 1) * sizeof(char *));
    int nfiles = 0;
    if (!files) die("out of memory (file list)");

    for (int i = 1; i < argc; i++) {
        #define ARG(name) (strcmp(argv[i], name) == 0 && i + 1 < argc)
        if (ARG("--strategy") || ARG("--mode")) strategy = argv[++i];
        else if (ARG("--threads")) threads = atoi(argv[++i]);
        else if (ARG("--k")) K = atoi(argv[++i]);
        else if (ARG("--log2cap")) log2cap = atoi(argv[++i]);
        else if (ARG("--log2cap-local")) log2local = atoi(argv[++i]);
        else if (ARG("--schedule")) schedule = argv[++i];
        else if (ARG("--chunk")) chunk = atoi(argv[++i]);
        else if (ARG("--block")) block = (size_t)atol(argv[++i]);
        else if (ARG("--max-reads")) max_reads = (size_t)atol(argv[++i]);
        else if (ARG("--hist")) histfile = argv[++i];
        else if (strcmp(argv[i], "--overlap-io") == 0) overlap = 1;
        else if (strcmp(argv[i], "--csv") == 0) csv = 1;
        else if (strcmp(argv[i], "--csv-header") == 0) {
            printf("strategy,schedule,threads,k,log2cap,reads,kmers,distinct,checksum,"
                   "t_init,t_read,t_count,t_final,t_total,imbalance,mkmers_per_s\n");
            return 0;
        }
        else if (argv[i][0] == '-') { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
        else files[nfiles++] = argv[i];   /* at most argc - 1 files: the array cannot overflow */
    }
    if (nfiles == 0) die("no input FASTQ files given");
    if (K < 1 || K > 31) die("--k must be between 1 and 31");
    if (block < 1) die("--block must be at least 1");
    int S;
    if (!strcmp(strategy, "serial")) S = SERIAL;
    else if (!strcmp(strategy, "shared")) S = SHARED;
    else if (!strcmp(strategy, "private")) S = PRIVATE;
    else if (!strcmp(strategy, "partitioned")) S = PARTITIONED;
    else if (!strcmp(strategy, "partitioned2")) S = PARTITIONED2;
    else die("unknown strategy");
    if (S == SERIAL) threads = 1;
    if (threads < 1) threads = 1;
    int is_static = !strcmp(schedule, "static");

    KMASK = (1ULL << (2 * K)) - 1;
    memset(LUT, -1, sizeof LUT);
    LUT['A'] = LUT['a'] = 0; LUT['C'] = LUT['c'] = 1;
    LUT['G'] = LUT['g'] = 2; LUT['T'] = LUT['t'] = 3;

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    if (is_static) omp_set_schedule(omp_sched_static, 0);
    else omp_set_schedule(omp_sched_dynamic, chunk);

    T = threads;
    u64 cap = 1ULL << log2cap;

    /* ---------- allocation (timed as t_init) ---------- */
    double t_start = omp_get_wtime();
    int par = (S != SERIAL);
    memset(&g, 0, sizeof g);
    if (S == SERIAL || S == SHARED || S == PRIVATE) {
        if (!table_alloc(&g, cap, par)) die("cannot allocate the main table (lower --log2cap)");
    }
    if (S == PRIVATE) {
        locals = (Table *)calloc(T, sizeof(Table));
        if (!locals) die("cannot allocate local tables");
        for (int t = 0; t < T; t++)
            if (!table_alloc(&locals[t], 1ULL << log2local, 1)) die("cannot allocate local tables");
    }
    if (S == PARTITIONED || S == PARTITIONED2) {
        parts = (Table *)calloc(T, sizeof(Table));
        if (!parts) die("cannot allocate partition tables");
        u64 pc = next_pow2((cap + T - 1) / T);
        for (int t = 0; t < T; t++)
            if (!table_alloc(&parts[t], pc, 1)) die("cannot allocate partition tables");
    }
    if (S == PARTITIONED2) {
        outs = (Out *)calloc(T, sizeof(Out));
        if (!outs) die("out of memory (partitioned2 buckets)");
        for (int t = 0; t < T; t++) {
            outs[t].b = (u64 **)calloc(T, sizeof(u64 *));
            outs[t].n = (size_t *)calloc(T, sizeof(size_t));
            outs[t].cap = (size_t *)calloc(T, sizeof(size_t));
            if (!outs[t].b || !outs[t].n || !outs[t].cap) die("out of memory (partitioned2 buckets)");
        }
    }
    bufs = (u64 **)malloc(T * sizeof(u64 *));
    if (!bufs) die("out of memory (k-mer buffers)");
    for (int t = 0; t < T; t++) {
        bufs[t] = (u64 *)malloc(MAXLEN * sizeof(u64));
        if (!bufs[t]) die("out of memory (k-mer buffers)");
    }
    double t_init = omp_get_wtime() - t_start;

    tbusy = (double *)calloc(T * PAD, sizeof(double));
    tnew = (u64 *)calloc(T * PAD, sizeof(u64));
    tk = (u64 *)calloc(T * PAD, sizeof(u64));
    if (!tbusy || !tnew || !tk) die("out of memory (counters)");

    Input in = { files, nfiles, 0, NULL, NULL, 0 };
    double t_read = 0, t_count = 0, t_hidden = 0;
    u64 reads_total = 0;

    if (!overlap) {
        Block b; block_alloc(&b, block);
        for (;;) {
            /* ---- serial phase: read and parse one block of reads ---- */
            double t0 = omp_get_wtime();
            read_block(&in, &b, block, max_reads, reads_total);
            t_read += omp_get_wtime() - t0;
            if (b.n == 0) break;
            reads_total += b.n;

            /* ---- parallel phase: count the k-mers of this block ---- */
            t0 = omp_get_wtime();
            if (S == SERIAL) count_serial(&b);
            else {
                #pragma omp parallel
                team_count(S, &b);
            }
            t_count += omp_get_wtime() - t0;
            check_block(S);
        }
    } else {
        /* ---- double-buffered: parse block i+1 while block i is counted ---- */
        Block bb[2]; block_alloc(&bb[0], block); block_alloc(&bb[1], block);
        int cur = 0;
        u64 parsed = 0;
        double t0 = omp_get_wtime();
        read_block(&in, &bb[0], block, max_reads, parsed);   /* first block: not overlapped */
        parsed += bb[0].n;
        t_read += omp_get_wtime() - t0;
        while (bb[cur].n > 0) {
            Block *b = &bb[cur], *nx = &bb[1 - cur];
            reads_total += b->n;
            double th = 0;
            t0 = omp_get_wtime();
            if (S == SERIAL) {
                #pragma omp parallel sections num_threads(2)
                {
                    #pragma omp section
                    { double r0 = omp_get_wtime(); read_block(&in, nx, block, max_reads, parsed); th = omp_get_wtime() - r0; }
                    #pragma omp section
                    count_serial(b);
                }
            } else {
                #pragma omp parallel
                {
                    #pragma omp single nowait
                    { double r0 = omp_get_wtime(); read_block(&in, nx, block, max_reads, parsed); th = omp_get_wtime() - r0; }
                    team_count(S, b);
                }
            }
            t_count += omp_get_wtime() - t0;
            t_hidden += th;
            parsed += nx->n;
            check_block(S);
            cur = 1 - cur;
        }
    }

    /* ---------- final phase: flush private tables, then summarise ---------- */
    double t0 = omp_get_wtime();
    if (S == PRIVATE) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            u64 newc = 0; int lfail = 0;
            flush_local(&locals[tid], &g, &newc, &lfail);
            if (lfail) __atomic_store_n(&fail, 1, __ATOMIC_RELAXED);
        }
        if (fail) die("hash table is full during the final flush: increase --log2cap");
    }
    u64 distinct = 0, total = 0, csum = 0, hist[HMAX + 1];
    memset(hist, 0, sizeof hist);
    if (S == PARTITIONED || S == PARTITIONED2) for (int t = 0; t < T; t++) summarise(&parts[t], &distinct, &total, &csum, hist);
    else summarise(&g, &distinct, &total, &csum, hist);
    double t_final = omp_get_wtime() - t0;
    double t_total = t_init + t_read + t_count + t_final;

    u64 kmers = 0;
    for (int t = 0; t < T; t++) kmers += tk[t * PAD];
    double bmax = 0, bsum = 0;
    for (int t = 0; t < T; t++) { double x = tbusy[t * PAD]; if (x > bmax) bmax = x; bsum += x; }
    double imbalance = bsum > 0 ? bmax / (bsum / T) : 1.0;

    if (total != kmers)
        fprintf(stderr, "WARNING: total counted (%llu) differs from k-mers extracted (%llu)\n",
                (unsigned long long)total, (unsigned long long)kmers);

    if (histfile) {
        FILE *h = fopen(histfile, "w");
        if (h) {
            for (int j = 1; j <= HMAX; j++)
                if (hist[j]) fprintf(h, "%d\t%llu\n", j, (unsigned long long)hist[j]);
            fclose(h);
        }
    }

    char sname[64];
    snprintf(sname, sizeof sname, "%s%s", strategy, overlap ? "+oio" : "");
    if (csv) {
        printf("%s,%s,%d,%d,%d,%llu,%llu,%llu,%016llx,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f\n",
               sname, (S == SHARED || S == PRIVATE || S == PARTITIONED2) ? schedule : "-", T, K, log2cap,
               (unsigned long long)reads_total, (unsigned long long)total,
               (unsigned long long)distinct, (unsigned long long)csum,
               t_init, t_read, t_count, t_final, t_total, imbalance,
               t_count > 0 ? total / t_count / 1e6 : 0.0);
    } else {
        printf("strategy      %s (%d thread%s)\n", sname, T, T == 1 ? "" : "s");
        printf("reads         %llu\n", (unsigned long long)reads_total);
        printf("k-mers        %llu total, %llu distinct (k=%d)\n",
               (unsigned long long)total, (unsigned long long)distinct, K);
        printf("checksum      %016llx\n", (unsigned long long)csum);
        if (overlap)
            printf("time (s)      init %.3f | read %.3f (first block) + %.3f (overlapped) | count+read %.3f | final %.3f | total %.3f\n",
                   t_init, t_read, t_hidden, t_count, t_final, t_total);
        else
            printf("time (s)      init %.3f | read %.3f (serial) | count %.3f (parallel) | final %.3f | total %.3f\n",
                   t_init, t_read, t_count, t_final, t_total);
        printf("load balance  max/mean thread busy time = %.3f\n", imbalance);
        printf("throughput    %.1f M k-mers/s in the counting phase\n",
               t_count > 0 ? total / t_count / 1e6 : 0.0);
    }
    return 0;
}
