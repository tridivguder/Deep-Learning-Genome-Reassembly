
**Baselines**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy walk (no repeat information) | 11911 | 152.28 | 1795 | 931 | 87.31 | 28793 | 98598 | 1.015 | 203.93 | 19.02 | 0.0 |
| Mutual-best neighbour only | 2692 | 34.59 | 1559 | 894 | 86.85 | 15083 | 106072 | 1.015 | 114.91 | 10.23 | -77.4 |
| Coverage-ratio rule only (ratio 2) | 5400 | 68.91 | 1298 | 748 | 87.22 | 13234 | 121746 | 1.018 | 136.05 | 11.41 | -54.7 |
| Rules: mutual-best + coverage ratio 2 | 1587 | 20.43 | 1271 | 734 | 86.51 | 12630 | 120738 | 1.017 | 96.6 | 7.95 | -86.7 |

**Controls**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random blocking, same budget as model thr 0.5 | 5015 | 63.64 | 818 | 487 | 86.58 | 10923 | 164620 | 1.031 | 148.42 | 12.32 | -57.9 |
| Coverage blocking, same budget as model thr 0.5 | 3779 | 47.96 | 775 | 474 | 86.6 | 8925 | 170160 | 1.031 | 142.22 | 12.09 | -68.3 |
| Random blocking + rules, same budget | 323 | 4.18 | 785 | 464 | 85.28 | 8925 | 162635 | 1.027 | 74.83 | 6.07 | -97.3 |

**Model alone**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GraphSAGE node blocking, thr 0.5 | 1667 | 21.45 | 1263 | 665 | 86.22 | 14417 | 135067 | 1.021 | 133.22 | 10.91 | -86.0 |
| GraphSAGE node blocking, thr 0.9 | 4330 | 55.92 | 1676 | 872 | 86.36 | 18600 | 111781 | 1.016 | 155.27 | 13.33 | -63.6 |

**Model + rules**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GraphSAGE blocking + rules, thr 0.5 | 122 | 1.59 | 1093 | 590 | 85.06 | 12630 | 135401 | 1.02 | 78.68 | 6.09 | -99.0 |
| GraphSAGE blocking + rules, thr 0.9 | 654 | 8.53 | 1264 | 700 | 85.43 | 12630 | 122277 | 1.017 | 86.12 | 6.83 | -94.5 |

**Learned join veto**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Learned join veto only (thr 0.9) | 10223 | 130.49 | 1723 | 915 | 87.36 | 24553 | 102922 | 1.016 | 195.83 | 17.89 | -14.2 |
| Learned join veto + rules | 1169 | 15.04 | 1258 | 727 | 86.48 | 12630 | 122297 | 1.018 | 95.27 | 7.72 | -90.2 |

**Model + veto + rules**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GraphSAGE blocking + join veto + rules, thr 0.5 | 74 | 0.97 | 1090 | 590 | 85.06 | 12630 | 135563 | 1.02 | 78.56 | 6.09 | -99.4 |
| GraphSAGE blocking + join veto + rules, thr 0.7 | 208 | 2.71 | 1195 | 646 | 85.21 | 12630 | 128749 | 1.018 | 81.65 | 6.36 | -98.3 |
| GraphSAGE blocking + join veto + rules, thr 0.9 | 435 | 5.67 | 1253 | 696 | 85.44 | 12630 | 123022 | 1.017 | 85.35 | 6.67 | -96.3 |

**CNN-stacked model**

| method | misassemblies | mis_per_Mb | N50 | NGA50 | genome_frac_% | largest_contig | contigs | dup_ratio | mismatches_per_100kb | indels_per_100kb | vs_greedy_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GraphSAGE+CNN blocking, thr 0.5 | 1902 | 24.5 | 1330 | 693 | 86.2 | 15599 | 131733 | 1.02 | 137.12 | 11.36 | -84.0 |
| GraphSAGE+CNN blocking + rules, thr 0.5 | 172 | 2.25 | 1121 | 608 | 85.09 | 12630 | 133471 | 1.019 | 79.22 | 6.19 | -98.6 |
| GraphSAGE+CNN blocking + veto + rules, thr 0.5 | 120 | 1.57 | 1119 | 607 | 85.09 | 12630 | 133650 | 1.019 | 78.95 | 6.16 | -99.0 |
| GraphSAGE+CNN blocking + veto + rules, thr 0.9 | 447 | 5.82 | 1252 | 699 | 85.47 | 12630 | 122624 | 1.017 | 86.98 | 6.86 | -96.2 |
