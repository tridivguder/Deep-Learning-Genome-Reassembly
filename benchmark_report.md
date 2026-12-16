# Benchmark report: BEFORE (original code) vs AFTER (optimized code)

- **BEFORE** = `repo_before_phase0` (original code); **AFTER** = `repo_before_phase3b` (frozen optimized snapshot). Neither tree, nor the live repo, was modified. All Python runs used `python -B`, so no `__pycache__` was written into the trees.
- **Machine**: Windows 11, Git Bash, Python 3.11.2, MinGW.org GCC 6.3.0 (32-bit `mingw32`), linked against the `libpthread.dll` shim from the earlier `p3_c/ompfix`. The brief said 16 GB RAM, but psutil reported **31.5 GB RAM and 21 logical / 15 physical CPUs**.
- **Method**: every timing is the **median of 3 runs**, with reps interleaved (rep loop outermost). Wall time is measured around the process. Peak RSS is the peak working set of the measured process, read with `GetProcessMemoryInfo` on the child handle after exit. It covers **the direct process only**, so the `read_support` child that `contig_window_support.py` / `read_support_features.py` spawn is not included.
- **Data**: everything is synthetic. Raw CSVs are in `benchmark_csv/`, the chart is `benchmark_before_after.png`, and the harness scripts are in the bench scratchpad (`runner.py`, `py_bench.sh`, `rs_bench.py`, `kc_bench.py`, `corr*.sh`, `gen_graph.py`, `make_paf.py`, `make_report.py`).

![before vs after](benchmark_before_after.png)

## 1. Tests

| check | tree | passed | failed |
|---|---|---:|---:|
| `python tests/test_common.py` | AFTER | 1442 checks | 0 (exit 0, "all 1442 checks passed") |
| `py_compile`, every `.py` file | BEFORE | 50 | 0 |
| `py_compile`, every `.py` file | AFTER | 69 | 0 |
| `bash -n`, every `.sh` file | BEFORE | 44 | 0 |
| `bash -n`, every `.sh` file | AFTER | 54 | 0 |

## 2. Summary table (median of 3)

| component | metric | before | after | change % |
|---|---|---:|---:|---:|
| end_multiplicity_labels (small) | wall s | 4.799 | 4.058 | -15.4 |
| end_multiplicity_labels (small) | peak RSS MiB | 182.7 | 172.7 | -5.5 |
| end_multiplicity_labels (mid) | wall s | 11.446 | 8.302 | -27.5 |
| end_multiplicity_labels (mid) | peak RSS MiB | 898.5 | 369.0 | -58.9 |
| homology_features (small) | wall s | 3.496 | 3.358 | -3.9 |
| homology_features (small) | peak RSS MiB | 378.6 | 230.0 | -39.2 |
| homology_features (mid) | wall s | 36.360 | 31.583 | -13.1 |
| homology_features (mid) | peak RSS MiB | 4,495.8 | 2,339.1 | -48.0 |
| cut_ml k-mer block (small) | wall s | 1.905 | 0.943 | -50.5 |
| cut_ml k-mer block (small) | peak RSS MiB | 259.4 | 139.4 | -46.3 |
| cut_ml k-mer block (mid) | wall s | 14.676 | 6.813 | -53.6 |
| cut_ml k-mer block (mid) | peak RSS MiB | 2,160.1 | 775.2 | -64.1 |
| contig_window_support (each script with its own binary) | wall s | 5.211 | 2.984 | -42.7 |
| contig_window_support (both with the BEFORE binary) | wall s | 5.211 | 4.086 | -21.6 |
| contig_window_support (python process) | peak RSS MiB | 136.5 | 136.5 | +0.0 |
| read_support_features (each script with its own binary) | wall s | 6.817 | 5.325 | -21.9 |
| **read_support_features (both with the BEFORE binary)** | wall s | 6.817 | 7.490 | **+9.9** |
| read_support_features (python process) | peak RSS MiB | 166.1 | 166.0 | -0.1 |
| read_support.c, 700k reads: AFTER `--threads 1` vs BEFORE | wall s | 14.088 | 6.694 | -52.5 |
| read_support.c: AFTER `--threads 2` vs BEFORE | wall s | 14.088 | 3.422 | -75.7 |
| read_support.c: AFTER `--threads 4` vs BEFORE | wall s | 14.088 | 2.211 | -84.3 |
| read_support.c: AFTER `--threads 8` vs BEFORE | wall s | 14.088 | 1.485 | -89.5 |
| **read_support.c** | peak RSS MiB (BEFORE vs AFTER t=8) | 5.1 | 56.2 | **+1002.0** |
| kmer_count serial T=1 | wall s | 13.415 | 13.528 | +0.8 |
| kmer_count shared T=1 / 2 / 4 / 8 | wall s | 14.500 / 10.632 / 9.534 / 9.125 | 13.902 / 10.485 / 9.321 / 9.350 | -4.1 / -1.4 / -2.2 / **+2.5** |
| kmer_count private T=1 / 2 / 4 / 8 | wall s | 19.841 / 15.005 / 11.629 / 10.776 | 19.715 / 15.538 / 11.640 / 10.367 | -0.6 / **+3.6** / +0.1 / -3.8 |
| kmer_count partitioned T=1 / 2 / 4 / 8 | wall s | 14.336 / 12.264 / 11.472 / 12.226 | 14.474 / 12.541 / 11.509 / 12.259 | +1.0 / +2.3 / +0.3 / +0.3 |
| kmer_count AFTER `partitioned2` vs BEFORE `shared`, T=1 / 2 / 4 / 8 | wall s | 14.500 / 10.632 / 9.534 / 9.125 | 13.416 / 11.041 / 9.736 / 9.388 | -7.5 / **+3.8 / +2.1 / +2.9** |
| kmer_count AFTER `shared --overlap-io` vs BEFORE `shared`, T=1 / 2 / 4 / 8 | wall s | 14.500 / 10.632 / 9.534 / 9.125 | 13.426 / 8.636 / 8.319 / 8.246 | -7.4 / -18.8 / -12.7 / -9.6 |
| kmer_count AFTER `serial --overlap-io` vs BEFORE `serial` | wall s | 13.415 | 9.397 | -30.0 |
| kmer_count best configuration (BEFORE: shared T=8; AFTER: shared+oio T=8) | wall s | 9.125 | 8.246 | -9.6 |
| kmer_count program-reported count time, `partitioned2` (AFTER) vs `partitioned` (BEFORE), T=8 | t_count s | 3.946 | 1.258 | -68.1 |
| kmer_count program-reported count time, `partitioned2` (AFTER) vs `shared` (BEFORE), T=8 | t_count s | 1.046 | 1.258 | **+20.3** |

Bold marks regressions (positive change %). The kmer_count rows for strategies whose code is unchanged (serial, shared, private, partitioned, all within about ±4%) are run-to-run noise. The min–max spread of those configurations is about 0.3–3 s; see `kmer_count_timings_median.csv`.

## 3. Identical outputs (default arguments, same input for both versions)

| script | input | result |
|---|---|---|
| end_multiplicity_labels.py | p3_py/small (+ `--preds`) | `nodes_labels.csv` **identical**, stdout identical. stderr: AFTER adds 1 WARNING line about non-ACGT bases in end 31-mers. Also identical on the `mid` timing runs. |
| end_multiplicity_labels.py | `em/` (no `--preds`) | **Both crash identically** (pandas `ValueError: Length mismatch`, at BEFORE line 92 / AFTER line 106). A pre-existing problem, not introduced by AFTER. |
| homology_features.py | p3_py/small, `hf/u.fa`, mid | CSV **identical** (all 3). AFTER adds 1 stderr WARNING line. |
| cut_ml.py (full run) | `cm/` contigs + w.csv + ref.paf | All 9 outputs **identical** (`candidates_scored.csv`, 7 `mlcut_t*.fa`, `oracle_cut.fa`), stdout identical. Needs `--block-size 6000` for both: with the default 5 Mb block the 30 kb genome falls into one CV block, and **both versions fail identically** (`HistGradientBoosting: 0 samples`). AFTER needs no `--trust-paf` for a PAF without a sidecar; it only prints a WARNING about the missing `.meta`. |
| cut_ml.py k-mer block (`cutml_block.py`) | small / mid contigs | `uk`/`uc` arrays **identical** (510,574 and 12,455,208 distinct 21-mers) |
| cut_ml_seed.py (AFTER = shim to cut_ml.py) | cm data, SEED=0 and SEED=3 | all outputs + stdout **identical** |
| cut_ablation.py | BEFORE `candidates_scored.csv` | stdout **identical** |
| xfer_cut.py | same | 6 FASTAs + stdout **identical**. Both versions crash if `--out-dir` does not already exist (pre-existing). |
| frontier_summary.py | report with dotted tags (`sage_t0.5`) | table, stdout, PNG **identical** |
| frontier_summary.py | `fs/report.tsv` (undotted `predh_t05`) | **different by design** (the regex bug fix): BEFORE reads the thresholds as 3.0/5.0/9.0, AFTER as 0.3/0.5/0.9. PNG identical. |
| repeat_aware_walker.py | synthetic graph; greedy default, and `--mode pred --min-len 64 --paths` | contigs + paths **identical**. AFTER adds 1 stdout line (N50 of contigs >= 100 bp). |
| diagnose_misassemblies.py | walker contigs/paths + a synthetic PAF (`make_paf.py`; no minimap2) | breakpoints, summary and stdout **identical** |
| read_support_features.py | synthetic graph + 200k reads | **byte-different but identical after sorting.** Row order is nondeterministic even between two BEFORE runs (iteration over a set of `(int, str)` tuples, string-hash randomization). With `PYTHONHASHSEED=0`, BEFORE vs AFTER is **byte-identical**. Same with the AFTER script on the BEFORE binary. |
| contig_window_support.py | walker contigs + reads; and genome 2 Mb (124,755 windows) in the timing runs | CSV **identical**, with own binaries and with the same binary. AFTER removes its per-pid tmp dir; BEFORE leaves `window_tmp/` behind. |
| gbm_cv_preds.py | synthetic graph | preds + summary JSON **identical**; stdout differs only in the out-dir path |
| support_features_gbm.py | synthetic graph + read-support CSV | all metric lines **identical**. AFTER adds a WARNING line and a note on the hard-coded reference numbers. |
| edge_model.py | synthetic graph + links | CSV + stdout **identical** |
| train_gnn.py / cv_fast.py / transfer_fast.py / transfer_predictions.py | synthetic graph, `--model mlp` only | outputs **identical** (JSON, preds CSVs, the 5 fold `.pt` state dicts are tensor-equal). stdout differs only in elapsed-seconds fields. `torch` 2.5.1 **is** installed but `torch_geometric` is not, so a stub module that only defines the layer class names was put on PYTHONPATH. **GNN modes (sage/gcn/gat) were not runnable.** |
| read_support.c | 700k reads × 3,000 queries | counts **identical** for BEFORE and AFTER at threads 1/2/4/8, in all 15 runs (2,201 non-zero queries, 4,127,584 hits) |
| kmer_count.c | 1.2M reads | reads / k-mers / distinct / checksum **match the BEFORE serial baseline** in all 141 runs (every strategy × thread count × overlap-io × rep) |

Not covered: the AFTER-only new scripts (no BEFORE counterpart) and `cv_fast` / `train_gnn` GNN models (need torch_geometric). `.sh` drivers differing between the trees were only syntax-checked (`bash -n`).

## 4. Per-experiment details

### E4: Python memory and time (2 sizes)
Inputs come from `p3_py/gen.py`. **small** = genome 0.6 MB, unitigs 3.2 MB, contigs 4.9 MB (the existing `p3_py/small`). **mid** = `gen.py mid 15`: genome 15.3 MB, unitigs 46.4 MB, contigs 45.1 MB. mid was chosen so that the BEFORE peak stays under 6 GB; the largest BEFORE peak was homology_features at 4,496 MiB. The older `p3_py/big` reached about 9 GB in homology_features in an earlier round. The cut_ml row times the whole `cutml_block.py` process, so it also includes the harness's FASTA parse, which is the same for both. Outputs of all timed runs are identical (above).

### E5: read_support.c and the Python parsers
- Both were built with `gcc -O3 -fopenmp`. BEFORE has no `--threads` option (it is single-threaded), so the same BEFORE timing is the baseline for every AFTER thread count. Input: `p3_c/reads_7.fq` (700,000 reads, 188.6 MB) and `q_7.txt` (3,000 queries). These were made by the existing `gen_rs.py` rather than `gen_fq.py`, because `gen_fq.py` produces no query file that matches its genome.
- Medians: BEFORE 14.088 s. AFTER 6.694 / 3.422 / 2.211 / 1.485 s at 1/2/4/8 threads, which is 2.10× / 4.12× / 6.37× / 9.49× vs BEFORE. AFTER t=1→8 scaling is 4.51×. Peak working set grew from 5.1 MiB to 56.2 MiB.
- The Python parsers run `read_support` with its default of 1 thread in both versions. The **+9.9%** for `read_support_features.py` with the same BEFORE binary comes from noisy per-rep times: BEFORE 9.800 / 6.738 / 6.817 s, AFTER 8.199 / 5.854 / 7.490 s. The script-level change only affects parsing 7,268 count lines. It is reported as measured.

### E6: kmer_count.c
- Built with `gcc -O3 -fopenmp`. Input: `gen_fq.py 11 1200000` → 275.8 MB FASTQ, 1,200,000 reads. Settings: k=21, `--log2cap 26`. All values are medians of 3. The full table, including the program's own `t_read`, `t_count` and `t_total` per configuration, is `benchmark_csv/kmer_count_timings_median.csv`.
- On this machine the run is **dominated by the serial FASTQ read/parse** (t_read ≈ 7.4–8.1 s of a 9–14 s wall). So the count-stage gains of AFTER show up only partly in wall time:
  - `partitioned2` count stage at T=8: 1.258 s, vs 3.946 s for `partitioned` (same in both versions).
  - Best wall time: `shared --overlap-io`, T=8, 8.246 s; BEFORE's best was `shared` T=8 at 9.125 s.
  - Wall speedup over BEFORE serial: BEFORE best 1.47×, AFTER best 1.63×.
- With `--overlap-io`, `t_count` includes the overlapped read, so it is not comparable with the non-oio `t_count`.
- Peak working set is about 1.05–1.28 GiB for every configuration, dominated by the 2^26-slot table. `partitioned2` uses the most memory, up to 1,280 MiB with oio at T=8.

## 5. Caveats
- **Windows I/O and the environment skew the timings.** All runs were on Windows/NTFS through Git Bash with a 32-bit MinGW GCC 6.3 toolchain and a pthread shim. FASTQ parsing and stdio dominate kmer_count, and file-cache state varies between reps. Another agent was working on this machine at the same time (it was editing the live repo), so background load is possible. Single-digit-percent differences between configurations whose code is unchanged are noise. Linux/WSL numbers will differ.
- **Synthetic data stands in for real data.** Genomes, unitig graphs, reads, PAFs (`make_paf.py`, made without minimap2) and QUAST-style reports are all generated. Repeat structure, error profiles and graph topology are not realistic. The correctness results show that BEFORE and AFTER produce the same outputs on these inputs; they say nothing about model quality.
- **The real-data model results were not measured**: classification MCC/AUROC, assembly misassemblies at matched N50, NGA50 and QUAST metrics. The data (GAGE chr14 reads, BCALM graphs, MEGAHIT assemblies) lives on the owner's WSL/Colab, and QUAST, minimap2, BCALM and torch_geometric are not available here.
- Several scripts fail identically in both versions under strictly default arguments on small synthetic inputs: `cut_ml` with a 5 Mb block on a 30 kb genome, `xfer_cut` without an existing out-dir, and `end_multiplicity_labels` without `--preds` on the `em/` data. The non-default arguments used to get past these are listed in section 3, and they were the same for both versions.

## Addendum (orchestrator, 2026-11-30)
- The AFTER snapshot predates the E7-completion work. On the live repo after E7, `python tests/test_common.py` passes **1,567** checks. The 13 scripts moved onto `src/common` were each checked byte-identical against the pre-E7 code in 28 runs (see `optimization.md`).
