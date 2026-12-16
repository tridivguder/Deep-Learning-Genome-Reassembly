# Implementation plan: optimizing the Genome-Reassembly project

Scope: GAGE chr14 NA12878, BCALM k=31 walker (lane 1), MEGAHIT breakpoint corrector (lane 2), OpenMP k-mer counter (lane 3, course part).

How this plan was made: cheaper models (Haiku) read every source file, script, result table and reference document (the .docx report, the research-gaps PDF, PROMPTS.md, HANDOFF_NEXT_STEPS.md, README.md, CLAUDE.md). A stronger model (Opus) then planned the optimizations and spot-checked the code behind every high-priority item. Where the spot-check disagreed with the readers, the item says so.

Handoff IDs (A1-A5, B1-B6, C1-C5) appear in brackets wherever an item overlaps one. Items here use the prefixes **V** (validity), **M** (method) and **E** (engineering).

Constraints that apply to every item:
- **Keep the script names working.** Every script keeps its filename and its current default behaviour, because `link_scripts.sh` links them into `~/work` and the owner calls them by bare name. New behaviour goes behind new flags or new files. Shims are fine; renames are not.
- **Get the owner's approval first** for anything that changes a label definition, a split, or the evaluation script (handoff rule 4). That covers V1, V7, V9 and M6.
- **State the protocol with every claim:** matched N50, genomic-block CV, and seeds.

---

## A. Correctness and validity (highest priority)

### V1. Frontier summary: threshold parsing and a hard-coded N50 grid [A1 prerequisite]
- **Problem.** `src/eval/frontier_summary.py:11` parses `_t([\d.]+)$`, so `predh_t05` becomes 5.0 and not 0.5.
  - The checked drivers (`run_frontier.sh`, `run_mega_assembly.sh`) use `sage_t0.5`-style names, which parse correctly. The `t05`-style names come from `run_tradeoff.sh:43`, which is summarized by `summarize_tradeoff.py` instead. So today the bug only affects the threshold column of `frontier_table.csv`, and only when this tool is pointed at tradeoff output.
  - The more serious problem is `grid = [1000..1500]` (L16). It is hard-coded and only fits the 42x walker. For MEGAHIT or corrector frontiers (N50 6,900-10,700) every interpolated cell is `-`. That means the matched-N50 numbers for the corrector and metaMIC (3.6-4.8x) were not produced by this tool.
  - The bare `except` at L37 hides plotting failures.
- **Change.**
  - Parse the tag by putting a decimal point after the first digit when there is no dot (`05`→0.5, `035`→0.35, `15`→1.5, `0.5`→0.5).
  - Add `--grid` (comma list) and `--grid auto`: 8 log-spaced points over the overlap of all models' N50 ranges. With no flag, the current grid stays the default.
  - Print the exception type when the plot fails.
- **Impact.** No reported number changes. This unblocks M-level frontier comparisons for the corrector. **Effort** S. **Risk** low.
- **Verify.** Rerun on `assembly_42x_frontier/quast/report.tsv`. The table must be identical to the current one under the default grid. Run on the MEGAHIT cut report with `--grid auto` and check that the 3.6x and 4.8x ratios are reproduced.

### V2. A frontier metric with uncertainty [A1]
- **Problem.** Frontiers are compared by eye or at one interpolated N50. The 5 corrector seeds only vary the `random_state` of `HistGradientBoostingClassifier`.
  - Checked at `cut_ml.py:134`: `early_stopping` is never set anywhere in `src/`, so the sklearn default `'auto'` is on for n>10k. The seed therefore only changes the internal 10% validation split.
  - So the ±1 to ±10 seed spread understates real variance. It contains no data-split or contig-sampling variance.
- **Change.** Add `src/eval/frontier.py` (new file).
  - Input: QUAST `report.tsv` plus the per-contig misassembly lists from `contigs_reports/*.stdout`.
  - Output: mean log10(misassemblies) over a common N50 grid (area under the log frontier), plus misassemblies at named N50 anchors.
  - Bootstrap: resample contigs (1,000 replicates) and recompute N50 and misassembly counts per replicate. Report 95% CIs and the paired difference between two methods.
  - Add a second variance source for the corrector: block offset. Redefine `group = ((pos + o) // 5Mb) % 5` for o ∈ {0, 1, 2, 3, 4} Mb, as a new `--block-offset` flag in `cut_ml.py` with default 0.
- **Impact.** Every headline ratio (2.0x/3.0x walker, 3.6-4.8x corrector, ±10% transfer) gets a CI. Expect the CIs to be several times wider than the seed sd. **Effort** M. **Risk** low; this is an evaluation change, so get the owner's sign-off.
- **Verify.** The point estimates must equal the V1 interpolation at the same grid. Report the CIs in a new `results/assembly/frontier_metric.csv`.

### V3. GBM + homology "MCC 0.677" may be a test-split comparison
- **Problem.** `src/models/support_features_gbm.py:46-56` compares up to 6 feature sets on the fixed **test** split (`sp==2`). There is no validation-based selection, and the reference numbers in the prints are hard-coded (L1, L49: 0.563, 0.579). The 0.677 figure is not in `results/`, so its source is unclear.
  - `gbm_cv_preds.py` is the block-CV version. Its per-fold loop is correct (test f, val (f-1)%5 held out and unused, L41-45).
  - The handoff's "Metric vs benefit" row puts 0.677 next to SAGE 0.588. If 0.677 came from the fixed split and 0.588 from block CV, the comparison is not like-for-like.
- **Change.**
  - Re-report every GBM number from `gbm_cv_preds.py`'s `_summary.json` (pooled held-out plus per-fold mean ± sd), with and without `--extra homology_42x.csv`.
  - Add a header warning to `support_features_gbm.py` ("exploratory, test split") and a `--split val` option so feature-set choices are made on split 1.
  - Leave the file name and default behaviour unchanged.
- **Impact.** Removes one test-set-selection risk from the paper's central "metric vs benefit" argument. The reversal itself almost certainly survives, because the frontier came from the CV preds `cv_gbm/gbm_homology_preds.csv` (`run_frontier.sh:7`). **Effort** S. **Risk** none.
- **Verify.** Find which script and split produced 0.677, then regenerate the row from `cv_gbm/*_summary.json`.

### V4. Edge (join) model: second-order stacking leakage and duplicated rows
- **Problem.** All of the following hold in `src/models/edge_model.py`:
  - **Second-order leakage (L40, L60-64).** Node repeat probabilities from block-CV predictions are used as features. Those probabilities are out-of-fold for each node. But when the edge model is trained on folds ≠ f, the node probabilities for those training rows came from node models whose training data included fold f's labels. That is mild stacking leakage into test fold f. Its size has never been measured.
  - **Duplicated rows (L46-48).** Every link appears in both directions with the same label and fold. The pooled AUROC/AP are computed over roughly 2x correlated rows. This does not bias the point estimate much, but any CI would be half as wide as it should be.
  - **Unstated early stopping.** `HistGradientBoostingClassifier` uses the default `early_stopping='auto'` with a random split (unstated).
- **Change.**
  - Add `--nested-probs DIR`: for edge fold f, read node probabilities from node models trained without f. For GBM node models that is 5×4 cheap fits; GNNs are optional on Colab.
  - Compute metrics on the forward rows only, and keep writing scores for both directions.
  - Set `early_stopping=False` (or pass an explicit validation fold) behind a `--no-es` flag.
- **Impact.** Gives a leakage-free number for the "node repeat probabilities only" ablation row. Expect a drop of at most 0.01 AUROC. If the drop is larger, every walker row that uses `--edge-scores` (the `predeh*` rows in `run_diagnose.sh`, `run_support.sh`) must be rerun. **Effort** M. **Risk** low.
- **Verify.** Compare the ablation table from `edge_model.py` with and without `--nested-probs`. Rerun the `predeh_t05` and `predeh_t09` walker rows plus QUAST only if AP(wrong) changes by more than 0.01.

### V5. Breakpoint definitions differ between scripts [prerequisite for M3]
- **Problem.** The scripts use different alignment settings:
  - `diagnose_misassemblies.py:41,54`: minimap2 `-x asm5`, `--min-aln 200`.
  - `cut_ml.py:38-44`: QUAST-like `asm10 ... -s 65`, `min-aln 65`.
  - QUAST itself grades the final results.

  The finding that 65-70% of remaining breakpoints sit near missed repeats, and the 16-22 breakpoint floor, both come from the asm5/200 definition. They are not QUAST's misassemblies; the handoff itself says "own minimap2 counts".
- **Change.**
  - Add `--preset quastlike` to `diagnose_misassemblies.py`, reusing the exact option string from `cut_ml.py:38`. The default stays as it is.
  - Fix the contig-index parse so it also works on MEGAHIT names (it currently assumes `contig_<i>`).
- **Impact.** M3 rests on this number, so it must be reproduced under the QUAST-consistent definition first. **Effort** S. **Risk** low.
- **Verify.** Rerun `run_diagnose_42x.sh` with the new preset. Report both shares (asm5 and quastlike) and how many breakpoints match QUAST's misassembly list within ±200 bp.

### V6. Silent cache reuse and temp-file collisions
- **Problem.** Three ways to silently get wrong results:
  - **Stale PAF cache.** `cut_ml.py:35-37` reuses any non-empty `contigs_vs_ref_quastlike.paf` in the output directory. `run_cut_seeds.sh` copies the 42x PAF on purpose. If a 21x run reuses an output directory or `--paf`, the labels are silently wrong. (If query names are missing, `idx_of[p[0]]` raises a KeyError; if names collide across assemblies, it is wrong without any error.)
  - **Fixed temp file.** `contig_window_support.py:10,30` always writes `window_tmp/q.txt`, so two concurrent runs overwrite each other's window queries.
  - **Labels from 5 Mb blocks.** `cut_ml.py:51` assigns each contig to the block of its highest-scoring alignment. That is fine, but it is undocumented.
- **Change.**
  - In `cut_ml.py`, write a sidecar `paf.meta` (contig file path, size, mtime, contig count) and refuse a mismatch unless `--trust-paf` is given.
  - Make the `--tmp` default `window_tmp_<pid>`, or derive it from the output name. The CLI does not change.
- **Impact.** Prevents a whole class of silent label corruption. It does not change any existing result if the runs were done one at a time. **Effort** S. **Risk** low; the PAF check may flag `run_cut_seeds.sh`, so the driver should write a matching meta file.
- **Verify.** Run `run_cut_seeds.sh` for seed 0. `candidates_scored.csv` must be byte-identical to the current file.

### V7. Genomic-block assignment of multi-copy nodes (evaluation caveat)
- **Problem.** `build_graph_and_labels.py:231,241` assigns a multi-hit unitig to the block of `hs[0][0]`. *(Corrected in Phase 1: `hs` comes from `dedupe()`, which sorts by identity, so this is the highest-identity hit, ties in PAF order. The readers were right; the earlier "first hit" note was wrong.)*
  - Other copies of the same repeat family can sit in other blocks, so family-level similarity crosses train and test.
  - The block rule at L242 is hard-coded to 3/4 even though `--block-size` is a parameter.
- **Change.** No relabelling, since that would change a split. Instead add an evaluation-only filter to `full_metrics.py`: report MCC/AUROC on (a) all test nodes and (b) test nodes whose hits all fall in the test block, or which are single-hit.
- **Impact.** Bounds how optimistic the repeat-class metrics are. It has no effect on the assembly results, because QUAST does not use folds. **Effort** S. **Risk** none. Ask the owner before any split change.
- **Verify.** Two-row table per model. Treat a gap above 0.03 MCC as material.

### V8. Smaller correctness items
Each is S effort, and none is expected to move a headline number.
- **N treated as T.** `cut_ml.py:61-67` uses `np.minimum(LUT, 3)`, so N becomes T in the background 21-mer counts. `flank_feats` itself filters non-ACGT flanks (L80). MEGAHIT contigs normally contain no N.
  - Run `grep -c N` on `final.contigs.fa`. If the count is 0, document it and move on. Otherwise drop k-mers that span an N (mask array) and rerun the 5 seeds.
  - Apply the same check to `end_multiplicity_labels.py:72` and `homology_features.py:25`.
- **Overflow guard.** `homology_features.py` packs `(can<<21)|owner`. Add an assertion that K≤21 and the unitig count is below 2^21. The current `--ks 17,21` is safe.
- **Walker `--min-len` default.** `repeat_aware_walker.py:108` defaults `--min-len` to 0. The help text says to use 64, and every driver passes 64.
  - Do not change the default. Print a warning when `--mode pred` runs with `min_len==0`.
  - The walker's printed N50 (L260-262) counts contigs under 100 bp, so it never matches QUAST. Add a `--min-contig 100` N50 to the log line.
- **GNN crash on NaN.** `train_gnn.py:128,146,153`: if val MCC is ever NaN, `best_state` stays None and `load_state_dict(None)` crashes. Guard with `np.nan_to_num`.
- **Two training recipes.** `train_gnn.py` uses 100/15 epochs/patience against 300/30 in the CV scripts. State which recipe produced each table; do not mix them in one comparison.
- **Documentation inconsistencies to reconcile from saved files.**
  - GAT 0.564 against 0.531 (1 seed in `results/paper/results_table.csv`).
  - SAGE block-CV 0.591 against 0.606.
  - MLP 0.490 against 0.492.
  - 118,814 against 118,197 candidates.
  - The "rules" label on the 991 row (it is rules + read support).
  - The depth of the 74-misassembly learned-veto result is not stated in docx §4.2.5 (it is 21x).
  - Transfer described as "almost no loss" while contiguity is 64%.
  - Note that the fixed-split numbers already have 3 seeds (`results/paper/results_table.csv`), contrary to the handoff's "single seed".
- **metaMIC tuned on the test assembly.** The metaMIC settings s1-s6 were chosen by QUAST outcome on the same 42x test assembly. That favours metaMIC, so the 3.6-4.8x claim is conservative. Say so in the paper; no rerun is needed.

### V9. Investigate the base-error drop [A5]
- Learned cuts lower mismatches from 144.4 to 110-115 per 100 kb.
- Control 1: random cuts placed at low-support candidates (same `cand-max`), matched to the same cut count and N50.
- Control 2: cuts at candidates ranked by `dist_end` only.
- If the random low-support control reproduces about 110, the effect is "cutting removes error-rich low-support regions", not learning.
- **Effort** S-M. **Verify.** QUAST mismatches per 100 kb with 5 random seeds.

---

## B. Method improvements for the actual assembly outcome

The evidence that shapes this section:
1. Ranking by classification metric reverses at assembly level (GBM + homology has the best MCC but the worst frontier: 156 against 62 at N50 1,300).
2. The model alone (1,935 / N50 2,001) is worse than the rules alone (1,454 / 1,502). The model helps only on top of the rules.
3. About two thirds of the remaining breakpoints are near missed repeats.
4. The walker and the corrector have never been combined.
5. Thresholds are chosen by looking at QUAST.

### M1. An assembly-aligned proxy metric for model selection and early stopping (new; supports B6)
- **Problem.** Model choice and early stopping (val MCC@0.5, `train_gnn.py:146`) optimize node-level MCC, which the evidence shows does not predict frontier benefit.
  - The walker only consults predictions at forks. `--decision-only` exists (`repeat_aware_walker.py:130-191`) because blocking flagged nodes in linear chains just breaks contigs.
  - Nodes under 64 bp are never blocked (L172-175).
- **Change.**
  1. Add `src/eval/decision_metrics.py` (new). Restrict node metrics to the decision set D = {len ≥ 64, at_junction}, using the same `at_junction` logic as the walker. Report AUROC, MCC and AP on D per model, plus the share of D among all test nodes.
  2. Add a join-level proxy with no QUAST. Run the walker with `--paths` (cheap, about minutes) and score the joins with the existing `src/eval/join_accuracy.py`. The proxy is wrong joins per Mb at matched N50, computed from the unitig-vs-reference PAF.
  3. Check the proxies. For the 4 models in `run_frontier.sh` (sage, sagecnn, gbm, gbmh) × 7 thresholds, compute the Spearman correlation of each proxy against QUAST misassemblies. Use the D-restricted AUROC and the join proxy only if ρ > 0.8. If neither works, that is a negative result and belongs in the paper.
  4. If a proxy works, add `--select-metric {mcc,decision_auroc}` to `cv_fast.py` (default `mcc`) for early stopping on the validation fold.
- **Impact.** Explains the GBM-versus-SAGE reversal, e.g. by showing homology gains sit in non-decision nodes. It also gives a cheap selection criterion, which makes architecture and feature choices about 10x cheaper than QUAST loops. **Effort** M. **Risk** the proxies may not correlate; that is still reportable.
- **Verify.** A correlation table, plus the frontier (V2 metric) of a SAGE selected by `decision_auroc` against the current one, over 5 seeds.

### M2. Train where decisions happen: junction-weighted loss, or a join-level model as the primary signal
- **Problem.** The node classifier spends its capacity on all nodes ≥ 64 bp, while only decision nodes matter. The handoff's own lesson is that read support is the join-correctness signal, not node class.
- **Change.** Two options; run both, as separate experiments.
  - (a) `--decision-weight w` in `cv_fast.py`: multiply the loss weight of nodes in D by w (try 3 or 10). Labels and splits do not change.
  - (b) Promote `edge_model.py` (after the V4 fix) from a veto to the primary walker criterion. At each fork, choose the successor with the highest P(correct join), and stop if it is below τ. That needs a new `--mode edgebest` in the walker (additive) with features: node probabilities, coverage ratios, `c32`/`c_ctx` read support, and fork statistics.
    - Read-support features are allowed because they are reference-free.
    - Train on `label_links.py` labels with block-CV folds.
- **Impact.** Unknown. The target is to beat the rules + support + SAGE frontier (484 at N50 1,513; 94 at 1,363) by a margin outside the V2 CI. Option (b) directly targets the finding that the model alone is worse than the rules. **Effort** M (a), L (b). **Risk** moderate; (b) needs nested probabilities (V4).
- **Verify.** `run_frontier.sh`-style sweep plus QUAST and the V2 metric against the SAGE + rules + support baseline, 3 seeds.

### M3. Attack the missed repeats (needs V5 first)
- **Problem.** About two thirds of the remaining breakpoints sit near repeats the classifier missed. LTR, LINE, DNA and Unknown are the weak classes, and unique-class F1 is only 0.58-0.73.
  - The walker structurally never blocks unitigs under 64 bp (L172-175). A missed-repeat breakpoint at a short unitig is therefore unfixable by the model.
- **Change.**
  1. Diagnostic first, S effort. For each remaining breakpoint near a missed repeat (quastlike preset), break it down by: (i) unitig length < 64 or ≥ 64; (ii) predicted probability band (0.3-0.5, 0.5-0.9, ≥ 0.9 but freed by rules); (iii) RepeatMasker family; (iv) fork degree.
  2. Choose a fix by what dominates:
     - **Short unitigs dominate:** add a rule branch for short nodes, `--short-rule`, which blocks a short node whose coverage ratio to both neighbours is above R or whose degree is above 2. Alternatively, extend training to all lengths with a `len < 64` indicator feature.
     - **Mid-probability band dominates:** this is a thresholding problem; go to M5.
     - **LTR/LINE/DNA dominate:** add family-aware features that need no reference: homology at more k values (`--ks 15,17,21,25`, which needs the V8 overflow fix), plus copy-number from coverage ratio to the chromosome median. Possibly add a multi-class head whose loss weights the weak families.
- **Impact.** The handoff says a repeat-perfect oracle removes about half the remaining breakpoints. That oracle is the ceiling for this item. A realistic target is 15-25% fewer misassemblies at matched N50 (estimate). **Effort** S diagnostic, then M. **Risk** low.
- **Verify.** Rerun the diagnostic table after the fix. Rerun the frontier, compare with the V2 metric, and also report the oracle walker frontier.

### M4. Combine the walker and the corrector [B3]
- **Problem.** The two lanes have never been chained, though their error sources are complementary: the walker misses repeats, and the corrector cuts at low read support.
- **Change.**
  - (a) Feed the walker contigs (SAGE + rules + support at thresholds 0.7, 0.9, 0.97) through `contig_window_support.py` and then `cut_ml.py`, with block-CV inside the walker assembly. Walker contigs carry no `multi=` tag, so `multi` defaults to 1.0 (`cut_ml.py:29`); drop that feature for this run or derive it from km.
  - (b) Transfer variant: train on the MEGAHIT candidates (`--train-cand assembly_break_ml2/candidates_scored.csv`, which uses the `xfer_rel` normalization already in `cut_ml.py:164-181`).
  - (c) Later: feed corrector-style window scores back into the walker as a join penalty, i.e. the `--support-col` mechanism with a learned score.
- **Impact.** Success means a frontier below both single methods under the V2 metric with a non-overlapping CI. The walker's N50 is about 1.5 kb, so for the corrector to have room to help, run the walker at lenient thresholds (higher N50, more errors). **Effort** M. **Risk** few candidates per short contig; check the candidate count and positive rate first.
- **Verify.** QUAST on the combined assemblies at the walker thresholds × corrector thresholds 0.3/0.5/0.7. Plot on the same axes as `assembly_42x_frontier`.

### M5. Choose thresholds without the reference [B4, C3]
- **Problem.** Operating points (walker 0.5/0.7/0.9; corrector 0.3/0.5/0.7) are presented as a frontier, which is fine. But any single recommended operating point is picked by looking at QUAST.
- **Change.**
  - Use cross-fitted calibration. The existing `calibration.py` isotonic step (ECE 0.111 → 0.002) is fitted on the training depth's out-of-fold predictions only.
  - Rule: choose the corrector threshold t* where the expected precision of the cuts, mean(calibrated p | p ≥ t), first falls below a fixed target π. π is set once on 21x and frozen.
  - Walker analogue: choose the node threshold so that the expected false-block rate among decision nodes stays at or below a fixed budget.
  - Transfer: apply the 21x-calibrated rule at 42x and 7x, with the existing coverage shift.
  - Implement as new `src/eval/choose_threshold.py`. The cutting scripts are unchanged and receive `--thrs t*`.
- **Impact.** Makes the method deployable, and directly answers Stash's "per-dataset thresholds" gap. **Effort** M. **Risk** calibration may shift across depth (C3 asks exactly this).
- **Verify.** The gap between the chosen point and the best point on the frontier at the same N50, given as V2 metric difference and misassembly ratio, at 21x→42x and 21x→7x.

### M6. Corrector feature upgrades, tuned only on inner CV [A4, partly C2]
- **Problem.** Magic constants are fixed (`cut_ml.py:17-18,21,133-134`: cand-max 3, flank 60, kk 21, cw cap 20, lr 0.08, max_iter 300). There is no record that they were tuned on held-out data. Repeat-likeness raised AP from 0.395 to 0.505.
- **Change.**
  - (a) New feature: the maximum GraphSAGE repeat probability of BCALM unitigs that share 31-mers with each 60 bp flank. Look it up from k-mers to unitig ids; both inputs are reference-free.
  - (b) Tune lr, max_iter, flank and kk by nested grouped CV, with the inner folds on training blocks and AP as the objective. Never use QUAST for tuning. `cand-max` and `tol` define candidates and labels, so leave them fixed (owner rule).
  - (c) Produce the A4 ablation table with `cut_ablation.py`.
- **Impact.** AP is the measurable target (currently 0.565). M-level benefit is measured with the V2 metric. **Effort** M. **Risk** low.
- **Verify.** Grouped-CV AP/AUROC table, then QUAST at the 3 thresholds × 5 seeds.

### M7. Error breakdown by length and label sensitivity [B5, B6]
- **B5.** Bin misassemblies by contig length (<1 kb, 1-5 kb, ≥5 kb) from the QUAST per-contig reports. There are no new runs; it is one small script.
- **B6.** Compare label definitions (RepeatMasker overlap, alignment multiplicity, end multiplicity, copy number) using the M1 proxy and the V2 frontier, not MCC.
  - Evidence that labels matter: a model trained on the RepeatMasker label scored MCC 0.074 on the end-multiplicity label.
  - Owner approval is required before any label definition becomes the default.

---

## C. Compute and engineering efficiency

### E1. One seedable corrector; stop generating code with sed
- **Problem.** `run_cut_seeds.sh:7` writes `cut_ml_seed.py` with `sed` into `~/work`, which follows the symlink and overwrites the repo file. Any edit to `cut_ml_seed.py` is silently lost, and the two files drift.
- **Change.**
  - Make `cut_ml.py` read `random_state = int(os.environ.get("SEED", "0"))`. The default is identical, so the 0-seed results are reproduced exactly.
  - Replace `cut_ml_seed.py` with a 3-line shim that runs `cut_ml.py` (`runpy.run_path`).
  - Remove the `sed` line from the driver. If the owner prefers, keep it as a no-op `[ -f cut_ml_seed.py ]`.
  - `xfer_cut.py` (hard-coded `random_state=0`) gets the same env read.
- **Effort** S. **Risk** low. **Verify.** For seeds 0 and 1, `candidates_scored.csv` must be identical before and after the change.

### E2. A cheap frontier evaluator from the cached PAF (makes A2 affordable) [A2]
- **Problem.**
  - A2 asks for 17 thresholds × 5 seeds, which is 85 QUAST runs on about 90 Mb assemblies. Each run takes minutes on 4 threads, so the full sweep is several hours.
  - `cut_ml.py:156-181` writes up to 14 full FASTAs per run.
  - `cut_ml.py:124` is O(breakpoints × candidates).
- **Change.**
  - Add `src/eval/cut_proxy.py` (new). Input: `candidates_scored.csv` plus the cached `contigs_vs_ref_quastlike.paf`. For each threshold:
    - Proxy misassemblies = the true breakpoints (the same `bps` logic as `cut_ml.py:45-56`) that are not separated by any cut within `tol`.
    - N50 = computed from the piece lengths (≥ 100 bp).
    - It runs in seconds.
  - Run QUAST only at 0.3, 0.5 and 0.7 to calibrate the proxy against QUAST.
  - Vectorize L124 with a per-contig `searchsorted`.
  - Add `--no-fasta` to `cut_ml.py` so it only writes candidates.
- **Impact.** The dense frontier with seed bands becomes about 1 minute instead of hours. **Effort** S-M. **Risk** the proxy can deviate where cuts land between alignment blocks; correct for that, or report the proxy as such.
- **Verify.** At the 15 existing QUAST points (5 seeds × 3 thresholds), proxy against QUAST misassemblies should give R² > 0.95 and N50 within 1%.

### E3. Remove redundant GNN training; use the T4 properly [A3]
- **Redundant transfer training.** `transfer_predictions.py:179-201` retrains all 5 fold models for each variant (raw and norm).
  - The train graph's features are identical across variants (`delta_for` returns 0 for A at L145), and the union graph is disjoint, so the target components do not influence training.
  - `transfer_fast.py` already trains once (L148) and reuses the models across variants (L169-174).
  - Document `transfer_fast.py` as canonical and add a header note to `transfer_predictions.py`; do not delete it. This halves the training cost. Verify that the target AUROC matches within the seed noise.
- **Multi-seed block CV (A3).** Run `cv_fast.py` (GPU, L37) on Colab: {MLP, GCN, SAGE, GAT} × 5 seeds × 5 folds at 21x and 42x.
  - Add a `--seeds 0,1,2,3,4` loop inside one process so the data loads once (the files are currently re-read 3x, `block_cv_predictions.py:67,73-74`).
  - Set `torch.backends.cudnn.deterministic` and `torch.use_deterministic_algorithms(True, warn_only=True)`.
  - Use the 300/30 recipe everywhere.
  - Full-batch SAGE on 1.65M nodes with 7-10 features and hidden 64 fits easily in the T4's 16 GB.
- **CPU training.** Give `train_gnn.py` a `--device auto` flag (it is CPU-only now, L107).
- **Effort** S-M. **Verify.** A3 table with mean ± sd of MCC and AUROC per model.

### E4. Memory on the 16 GB laptop
- **Problem.** `end_multiplicity_labels.py` holds fwd, rc and min uint64 arrays over about 107M positions, roughly 2.6 GB of uint64 plus sort copies. `cut_ml.py:70-75` does the same over the whole contig set.
- **Change.**
  - Compute the canonical k-mer in place: `np.minimum(fwd, rc, out=fwd)`, then `del rc` before filtering, and sort in place.
  - Alternatively, process in 4 chunks of contigs, build sorted unique counts per chunk, and merge them with a k-way merge (`np.unique` over concatenated uniques, then weighted counts).
- **Impact.** Peak memory drops by about 40-50% (estimate; measure with `/usr/bin/time -v`). **Effort** S. **Risk** low; check that the outputs are byte-identical.

### E5. Read and window support throughput
- `read_support.c` rescans every read once per distinct query length and is single-threaded. Bucket the queries by length once, then run one pass per read with all lengths, parallelized with OpenMP over read blocks.
- `contig_window_support.py` and `read_support_features.py` read with `np.loadtxt`; switch to `pd.read_csv(engine="c")` or `np.fromfile` for about 5-10x faster parsing.
- Behind the same CLI. **Effort** M. **Verify** identical output files.

### E6. k-mer counter scaling (course part, separate track)
Confirmed in `kmer_count.c`:
- The read and parse phase is serial, with no overlap with counting (L298-306).
- The partitioned mode makes every thread extract every k-mer of the block and keep only its share (L370-376). That cannot scale.
- The counter does an atomic add on every hit (L113, L334).

Changes:
- **(a)** Double-buffer the input. One OpenMP task parses block i+1 while the team counts block i. That gives `t ≈ max(t_read, t_count)` and not their sum. The program already prints `t_read` and `t_count`, so the Amdahl ceiling can be computed before building anything.
- **(b)** Two-phase partitioning. Each thread extracts k-mers from its own read range into T outgoing buckets. After a barrier, thread t counts bucket t from every producer without atomics.
- **(c)** Optionally, batch software prefetch for the shared table. Keep the existing modes and add `--mode partitioned2` and `--overlap-io`.
- **Impact.** Speedup at 8 threads should rise from 3.43 toward the I/O ceiling, plausibly 5-6x (estimate). **Verify** `run_benchmark.sh` and `analyze_scaling.py` against KMC's 4.1 s.

### E7. Reproducibility and duplication [C4, C5]
All of this is additive; nothing is renamed or moved.
- **Shared module.** Add `src/common/` with `blocks.py` (the split rule), `fasta.py`, `quast_tsv.py`, `metrics.py` and `paths.py`.
  - Today the split rule, fold loop, FASTA and QUAST parsers, and metrics code are duplicated across about 10 files (metrics in 6, the QUAST parser in 5).
  - Use the module in new scripts only. Migrate old scripts one at a time, with an identical-output check.
- **Pipeline and environments.** Add `make_all.sh`, which regenerates the `results/` tables from saved intermediates; it orchestrates, it does not recompute. Pin `environment.yml` per conda env (gnn, base, metamic, quast, mega), with pandas 1.3.5 for metamic.
  - Add one smoke test: recompute one frontier point from a saved `report.tsv`.
- **Config.** Add `config.yaml`, read through `env.sh` exports. Remove hard-coded `~/work`, `/mnt/d/DL` and `/home/kalash/work` (`status.sh`) only where an env var with the same default replaces them.
- **Missing result tables.** Copy them into `results/`: GBM metrics, transfer classification, MEGAHIT and learned-cut assembly tables, frontier, oracle, diagnose, and seed ensemble. Reproducibility depends on them.
- **Driver fixes.**
  - Mark the obsolete drivers in their headers ("superseded by X"): `check_preset2`, `resume2`, `finish7`, `run_xfer_all`, `run_gnn`, `run_frontier2`, `run_combos`.
  - Add `set -e` to `sweep_metamic.sh`.
  - Make `rebuild_kad.py` raise on a non-zero `os.system` return.
  - Fix the comment/value mismatch in `run_tool_scaling.sh` (abundance-min 2 against comment 3).
  - Script the 21x and 7x graph building.
  - Put `xfer_cut.py`'s caller into `scripts/`.
- **Effort** M overall. **Risk** low if done incrementally.

---

## Phased roadmap

**Phase 0: quick fixes (1-2 days, no QUAST reruns)**
V1, V6, V8 (including the `grep -c N` check), E1, the V3 re-report from existing JSON, the V8 documentation reconciliation, the E7 results copy plus driver headers, and E3's documentation note.
Exit: all existing tables regenerate bit-identically, and the documentation numbers match `results/`.

**Phase 1: measurement backbone (3-5 days)**
- V2 frontier metric with bootstrap and block offset (needs V1); owner sign-off.
- E2 corrector proxy, then A2 dense sweep (needs E1).
- V5 diagnose under the quastlike preset.
- V4 nested edge probabilities, and the `predeh` reruns if needed.
- V7 split-sensitivity table.
- E3 multi-seed block CV on Colab (A3).
- V9 base-error controls (A5).
- M6c ablation (A4).

Exit: every headline claim has a CI, and the missed-repeat share is reproduced under QUAST-consistent breakpoints.

**Phase 2: method work (1-3 weeks; needs Phase 1's V2 and V5)**
- M1 proxies and the correlation check. Do this first: it decides whether M2a and model choices can skip QUAST.
- M3 diagnostic, then the targeted fix.
- M4 walker → corrector chaining (B3).
- M5 reference-free thresholds (B4/C3).
- M2a junction-weighted loss.
- M6a/b corrector features with nested tuning.
- M7 (B5, B6).

**Phase 3: research extensions**
- M2b, the join-level walker mode.
- C2: 1D CNN on the raw support profile. Use the E2 proxy for fast iteration, and the Colab T4.
- B1: other assemblers (SPAdes, Minia, ABySS) through the identical corrector.
- B2: a second chromosome, coordinated with the teammates.
- C1: competitor tools, only if code exists and accepts the data.
- E4, E5 and E6 can run in parallel at any phase. E6 is course-deadline driven.

---

## Results that must be re-run or re-reported after the fixes
1. **GBM node-classification rows and the "metric vs benefit" row** (0.677 against 0.588): re-report from block-CV summaries (V3).
2. **Edge-model ablation AUROC/AP:** recompute on deduplicated rows with nested probabilities. Rerun the walker rows that used `--edge-scores` (`predeh*`) if AP changes by more than 0.01 (V4).
3. **Remaining-breakpoint analysis** (two thirds near missed repeats, the 16-22 floor): rerun under the quastlike preset (V5).
4. **Every frontier comparison:** re-express with the V2 metric and CIs.
   - 42x walker (2.0x/3.0x).
   - 21x walker (74/122 against 1,587).
   - Corrector against metaMIC (3.6-4.8x), which also needs the V1 grid.
   - Depth transfer (±10%).
5. **Corrector seed spread:** add the block-offset and bootstrap variance (V2). Only if N is found in the contigs, rerun the 5 seeds (V8).
6. **GNN rankings** (GraphSAGE > GAT > GCN): replace with 5-seed block-CV mean ± sd (A3).
7. **Base-error drop:** report with the random-cut control (V9).
8. **Repeat-class metrics:** add the split-sensitivity row (V7).
9. **Documentation numbers** listed in V8: reconcile against `results/`.

## Not worth doing (already tested and closed, per handoff §3)
- Bigger or different GNN architectures, or larger models. Variants are within 0.02 MCC, and 10x more data gave +0.02.
- Read-support node features for node classification (0.561 → 0.563). Use read support at join level only (M2b).
- Ranking or choosing models by classification MCC or AUROC alone.
- A combiner in the k-mer counter (tested twice).
- Doubling coverage as a fix (11,911 against 11,685 misassemblies).
- Retraining metaMIC's contig classifier (the oracle still leaves 1,691).

Also not worth it:
- Renaming or moving scripts, or a big-bang refactor.
- Speeding up the Python walker (minutes per run; not a bottleneck).
- Tuning `cand-max` or `tol` (these define the labels).
- Choosing any hyperparameter by QUAST on the test assembly.

## Risks and open questions
- **Where 0.677 came from** (fixed test split or block CV) is unverified; V3 settles it.
- **Edge veto results.** Whether the `predeh` and soft-mode (`run_soft.sh`) walker results were ever reported is unknown. If they were not, V4's rerun condition is moot.
- **Proxy validity.** M1 and E2 depend on proxies that may not track QUAST. Their validation is part of the deliverable, and a failed validation still counts as a reportable result.
- **Breakpoint definition.** If V5 shifts the missed-repeat share a lot, M3's priority changes.
- **Approvals.** The owner must approve the evaluation additions (V2, V7) and any label or split change (V7, M7/B6).
- **Colab.** Session limits (about 12 h, preemption) mean A3 and C2 need resumable per-fold checkpoints (`--resume` writing per-fold `.npy`).
- **Scope.** Everything is still one chromosome and one library. None of these items lifts that limit; only B2 does.

### Critical files for implementation
- `Genome-Reassembly-main/src/assembly/cut_ml.py`
- `Genome-Reassembly-main/src/assembly/repeat_aware_walker.py`
- `Genome-Reassembly-main/src/eval/frontier_summary.py`
- `Genome-Reassembly-main/src/models/edge_model.py`
- `Genome-Reassembly-main/src/assembly/diagnose_misassemblies.py`
