
**Baselines**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy walk (no repeat information) | 11685 | 148.92 | 2696 | 1286 | 87.82 | 38014 | 81853 | 1.012 | 208.86 | 21.07 | 0.0 |
| Mutual-best neighbour only | 2534 | 32.42 | 2196 | 1219 | 87.46 | 28276 | 89908 | 1.012 | 114.11 | 11.97 | -78.3 |
| Rules: mutual-best + coverage ratio 2 | 1454 | 18.62 | 1502 | 854 | 87.05 | 28276 | 111304 | 1.016 | 94.22 | 8.65 | -87.6 |

**Baselines + read support**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy walk + read-support filter | 6241 | 79.31 | 2548 | 1321 | 88.09 | 32230 | 84319 | 1.012 | 165.39 | 17.12 | -46.6 |
| Rules + read-support filter | 991 | 12.68 | 1501 | 858 | 87.1 | 28205 | 111314 | 1.016 | 91.97 | 8.35 | -91.5 |

**Model alone**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GraphSAGE node blocking, thr 0.5 | 1935 | 24.82 | 2001 | 934 | 86.75 | 31241 | 116322 | 1.018 | 143.82 | 13.24 | -83.4 |

**Model + rules**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GraphSAGE blocking + rules, thr 0.5 | 153 | 1.99 | 1364 | 703 | 85.5 | 27823 | 123571 | 1.018 | 77.92 | 7.0 | -98.7 |
| GraphSAGE blocking + rules, thr 0.7 | 381 | 4.95 | 1478 | 786 | 85.68 | 27823 | 116733 | 1.017 | 81.4 | 7.35 | -96.7 |
| GraphSAGE blocking + rules, thr 0.9 | 769 | 9.97 | 1515 | 831 | 86.0 | 28205 | 110993 | 1.016 | 86.54 | 7.86 | -93.4 |

**Model + rules + read support**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GraphSAGE blocking + rules + support, thr 0.5 | 94 | 1.22 | 1363 | 703 | 85.49 | 27823 | 123582 | 1.018 | 77.63 | 6.94 | -99.2 |
| GraphSAGE blocking + rules + support, thr 0.7 | 235 | 3.06 | 1476 | 786 | 85.69 | 27823 | 116794 | 1.017 | 80.72 | 7.24 | -98.0 |
| GraphSAGE blocking + rules + support, thr 0.9 | 484 | 6.28 | 1513 | 833 | 86.01 | 28205 | 111097 | 1.016 | 85.16 | 7.65 | -95.9 |
