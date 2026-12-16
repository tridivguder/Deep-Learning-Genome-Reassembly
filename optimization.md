# Optimization log

A running record of every change made while carrying out [implementation_plan.md](implementation_plan.md): what changed, and why, in brief. Item IDs (V/M/E) match the plan; handoff IDs (A1-C5) are in brackets.

Ground rules followed in every phase:
- No file was renamed, moved or deleted.
- Every script keeps its CLI and its default behaviour; new behaviour sits behind new flags.
- Existing results should regenerate identically.

Who did what: cheaper models (Haiku) did the reading, mechanical edits and document checks. Opus did the planning and the code changes. The orchestrator reviewed the diffs and ran the checks.

---

## Phase 0: quick fixes (2026-11-29)

Backup of the pre-Phase-0 repo (session scratchpad, temporary):
`C:\Users\Tridiv\AppData\Local\Temp\claude\2d8aa75dd6fea4a3\be6e1273-5b65-4642-956c-e96406350878\scratchpad\repo_before_phase0`

### Code changes

| Item | File | Change | Why |
|---|---|---|---|
| V1 | `src/eval/frontier_summary.py` | Added `parse_thr()`: a tag without a dot gets a decimal point after the first digit (`t05` → 0.5, previously 5.0). Added `--grid` (comma list, or `auto` = 8 log-spaced points over the models' common N50 range); the default grid is unchanged. A failed plot now prints the exception type. | The hard-coded 1000-1500 grid only fits the 42x walker, so the corrector and metaMIC frontiers (N50 7-10 kb) could not be compared at matched N50. Threshold tags like `t05` were misread. |
| V3 | `src/models/support_features_gbm.py` | Header warning: this script is exploratory and compares feature sets on the fixed **test** split. Added `--split {test,val}` (default `test`). The hard-coded reference numbers (0.579 / 0.901 / 0.563) are now labelled as hard-coded. | Choosing feature sets on the test split is optimistic. Report GBM numbers from `gbm_cv_preds.py` block CV instead. |
| V6 | `src/assembly/cut_ml.py` | When the script creates the alignment PAF, it now writes a `<paf>.meta` sidecar recording the contigs file (path, size, mtime, contig count). On reuse, a size or contig-count mismatch stops the run unless `--trust-paf` is given. A PAF with no sidecar gives a warning and the run continues. | A cached PAF from another assembly was reused silently, which corrupts labels. Only content fields are checked, so a plain `cp` of the same contigs is still accepted. |
| V6 | `src/assembly/contig_window_support.py` | `--tmp` now defaults to `window_tmp_<pid>`, which is removed after use. An explicit `--tmp` behaves as before. | Concurrent runs overwrote each other's `window_tmp/q.txt`. |
| V8 | `src/assembly/cut_ml.py`, `src/graph/end_multiplicity_labels.py`, `src/graph/homology_features.py` | These scripts now print to stderr how many non-ACGT bases or k-mers are present. The counting itself is unchanged (N is still read as T). | Tells the owner whether the N→T mapping matters on real data. If the count is 0, nothing needs to change. |
| V8 | `src/graph/homology_features.py` | Asserts K ≤ 21 and fewer than 2^21 unitigs, with clear messages. | `(kmer << 21) \| owner` overflowed silently for K > 21. |
| V8 | `src/assembly/repeat_aware_walker.py` | Warns on stderr when a prediction mode runs with `--min-len 0`; the default is unchanged. Adds a line with N50 over contigs ≥ 100 bp; the original N50 line is unchanged. | The model would act on nodes it was never trained on. The walker's printed N50 was not comparable to QUAST's. |
| V8 | `src/models/train_gnn.py` | A NaN val MCC is treated as -1 for early stopping. If no best state was ever saved, the script keeps the final weights and warns instead of crashing. | `load_state_dict(None)` crashed. The normal case is unchanged. |
| E1 | `src/assembly/cut_ml.py` | `random_state = SEED` env var, default 0. | Seeds are configurable without code generation. Default 0 reproduces the old output. |
| E1 | `src/assembly/cut_ml_seed.py` | Replaced with a shim that runs `cut_ml.py` with the same arguments. | It was a full copy that differed by 2 lines and drifted. |
| E1 | `scripts/run_cut_seeds.sh` | Removed the `sed ... > cut_ml_seed.py` line. | Through the `~/work` symlink it overwrote the repo file on every run. |
| E1 | `src/assembly/xfer_cut.py` | `random_state` read from SEED, default 0. | Seeds now carry through to the transfer runs. |

### Script and document changes

| Item | File | Change | Why |
|---|---|---|---|
| E7 | `scripts/check_preset.sh`, `check_preset2.sh`, `resume2.sh`, `finish7.sh`, `run_xfer_all.sh`, `run_gnn.sh`, `run_frontier2.sh`, `run_combos.sh` | Added a one-line "SUPERSEDED by X / kept for reference" header to each. | Marks obsolete drivers without deleting anything. |
| E3 | `src/models/transfer_predictions.py` | Header note saying `transfer_fast.py` is the canonical version. | This script retrains 5 fold models per variant; `transfer_fast.py` trains once (half the cost). |
| E7 | `src/metamic/sweep_metamic.sh` | Added `set -e`. | A failed metaMIC predict went on to run `build_full` on stale output. |
| E7 | `src/parallel/run_tool_scaling.sh` | Fixed the comment so it matches the code (`-abundance-min 2`). The value is unchanged. | The comment said 3 and the code used 2. |
| – | `Genome-Reassembly-main/CLAUDE.md` | Updated the `cut_ml.py` seed rule. | The old text ("hard-codes random_state=0") became wrong after E1. |

### Verification
- All `.py` files under `src/` pass `py_compile`. All `.sh` files pass `bash -n`.
- Opus compared old and new code on synthetic inputs. The default outputs were byte-identical for `cut_ml.py` and its shim (SEED unset, 0 and 1), `homology_features.py` and `frontier_summary.py` with dotted tags. The paths tested were: PAF meta match, mismatch and `--trust-paf`; `--grid auto` and an explicit list; `--ks 23` rejected.
- **Not verified:**
  - The real pipeline (no data on this machine).
  - The branch that writes the PAF meta right after minimap2 (minimap2 is not installed here).
  - `train_gnn.py` beyond compiling (torch is not installed).
  - The SEED effect at real scale. On synthetic data with fewer than 10k rows, sklearn's early stopping is off, so the seed changes nothing there.

### Documentation reconciliation (V8): findings only, the paper was not edited
| Number | Supported by `results/` | Note |
|---|---|---|
| GAT 21x fixed MCC | **0.564** (`metrics_fixed_21x_table.csv`) | 0.531 is a different single-seed run in `results_table.csv`. |
| GraphSAGE 21x block-CV MCC | **0.606** (`metrics_21x_table.csv`) | 0.591 comes from the separate CNN run (`metrics_cv_cnn_table.csv`). The docx uses both, so it should say which run each number is from. |
| MLP 21x block-CV MCC | **0.492** pooled / 0.490 fold mean | HANDOFF uses the fold mean. Both are correct; label which one is meant. |
| Breakpoint candidates | neither | 118,814 (docx) vs 118,197 (handoff). No file in `results/` has the count; check `candidates_scored.csv`. |
| 991 misassemblies row | 991 = "Rules + read-support filter" | docx §4.1.9 calls it "the rules"; the rules alone give 1,454. |
| 74 misassemblies | **21x** (`paper_assembly.csv`) | docx §4.2.5 does not state the depth. |
| Repeat share | 76.1% / 60.3% (full labelled set) | 75% / 61% are the fixed test split (0.754 / 0.606). Both are right for their subset; label which one is meant. |

### Blocked in Phase 0 (needs the owner's `~/work` data, which is not on this machine)
- **V3 re-report:** regenerate the GBM rows, and the source of "MCC 0.677", from `cv_gbm/*_summary.json`.
- **E7:** copy the missing result tables into `results/` (GBM metrics, transfer classification, MEGAHIT and learned-cut assembly tables, frontier, oracle, diagnose, seed ensemble).
- **V8:** run `grep -c N megahit_42x/final.contigs.fa`. The new warnings will also report this on the next run.
- **Optional:** have `run_cut_seeds.sh` copy `<paf>.meta` alongside the PAF, which silences the "no sidecar" warning.

### Exit check for Phase 0 (owner, on the WSL machine)
Rerun `run_cut_seeds.sh` for seed 0 and `frontier_summary.py` on `assembly_42x_frontier/quast/report.tsv`. `candidates_scored.csv` and the frontier table should be identical to the current ones.

---

## Phase 1: measurement backbone (2026-11-29)

There is no pipeline data on this machine, so this phase built and tested the **tooling** and **driver scripts**. The owner runs them on WSL or Colab, and that run produces the numbers.

Backup of the pre-Phase-1 repo (session scratchpad, temporary):
`C:\Users\Tridiv\AppData\Local\Temp\claude\2d8aa75dd6fea4a3\be6e1273-5b65-4642-956c-e96406350878\scratchpad\repo_before_phase1`

### Changes to existing files (new flags only; the defaults give byte-identical output on synthetic data)

| Item | File | Change | Why |
|---|---|---|---|
| V2 | `src/assembly/cut_ml.py` | `--block-offset` (bp, default 0) shifts the 5 Mb CV blocks. | A second source of variance, beyond the HGB seed, for frontier confidence intervals. |
| E2 | `src/assembly/cut_ml.py` | `--no-fasta` writes only `candidates_scored.csv`. Breakpoint labelling is vectorised with `searchsorted` instead of the O(breakpoints × candidates) loop. | Cheap reruns. Labels were identical in 2,000 random cases and in full synthetic runs. |
| V4 | `src/models/gbm_cv_preds.py` | `--nested-out DIR` writes `nested_f{f}.csv`. Every node outside fold f is scored by a model that never saw fold f's labels (10 extra fits). | Needed for a leakage-free edge model. |
| V4 | `src/models/edge_model.py` | `--nested-probs DIR`, `--dedup-metrics` (one direction per link), `--no-es` (no HGB early stopping), `--metrics-out CSV`. These flags also print per-fold metrics. | Removes the second-order stacking leakage and the double-counted links. On synthetic data, flipping fold-2 labels changed the default probabilities but left the nested ones unchanged, so the leakage is real. |
| V5 | `src/assembly/diagnose_misassemblies.py` | `--preset {asm5,quastlike}` (default asm5). quastlike uses `cut_ml.py`'s exact minimap2 options and min-aln 65, with its own PAF. MEGAHIT-style contig names now map to their record number. | The "two thirds near missed repeats" figure used a non-QUAST breakpoint definition. The old name parse silently used the MEGAHIT ID as a row index, giving the wrong contig or a crash. |
| E3 | `src/models/cv_fast.py` | `--seeds 0,1,2,3,4` (one process, data loaded once), `--deterministic`, `--resume` (per-fold checkpoints, written atomically, checked against the settings), and the `gcn`/`gat` models. The help text states the 300/30 recipe. | The multi-seed block-CV table (A3) on Colab survives preemption. |
| E3 | `src/models/transfer_fast.py` | `train_fold` can build GCN/GAT. The mlp and sage paths are unchanged. | Needed by the new `cv_fast` models. |
| E3 | `src/models/train_gnn.py` | `--device {cpu,cuda,auto}` (default cpu). | GPU training for the fixed-split script. |
| M6c | `src/assembly/cut_ablation.py` | `--out CSV` writes the ablation table. | The A4 table becomes a file in `results/`. |

### New files

| Item | File | Purpose |
|---|---|---|
| V2 | `src/eval/frontier.py` | Matched-N50 frontier metric: misassemblies interpolated on a common grid, an area metric (mean log10), bootstrap CIs from resampling original contigs (paired across methods), and `--compare A,B` differences. Its point estimates equal `frontier_summary.py`. |
| E2 | `src/eval/cut_proxy.py` | Estimates misassemblies and N50 for each corrector threshold from the cached PAF, without QUAST, in about 2 s per sweep. `--quast` reports R² against QUAST. |
| V9 | `src/assembly/random_cuts.py` | Control cuts (`random` among low-support candidates, or `distend`), matched to the learned cut count. Uses the same cut and write logic as `cut_ml.py`. |
| V7 | `src/eval/split_sensitivity.py` | Node metrics split into single-hit, multi-hit within one fold group, and multi-hit across fold groups. Shows how much repeat copies that cross blocks flatter the CV metrics. |
| E3 | `src/eval/aggregate_cv_seeds.py` | Mean ± sd over seeds of MCC, AUROC, AUPRC, balanced accuracy and fold-wise MCC; this is the A3 table (CSV and Markdown). |
| – | `scripts/run_phase1_corrector.sh` | WSL driver: (a) dense proxy sweep over 5 seeds plus proxy-vs-QUAST calibration, (b) block-offset runs, (c) base-error controls plus QUAST, (d) bootstrap frontiers. |
| – | `scripts/run_phase1_validity.sh` | WSL driver: nested GBM probabilities (42x, 21x), the three edge-model variants side by side, diagnosis at both presets, split sensitivity. |
| – | `scripts/run_phase1_ablation.sh` | WSL driver for the A4 table, written to `results/assembly/cut_ablation_42x.csv`. |
| – | `scripts/colab_multiseed_cv.sh` | Colab T4 driver: {mlp, gcn, sage, gat} × 5 seeds × {21x, 42x}, then aggregation. |

### Verification
- All `.py` files compile. All `.sh` files pass `bash -n`. `--help` works for every new tool.
- On synthetic data, the default runs of `cut_ml.py`, `gbm_cv_preds.py`, `edge_model.py`, `diagnose_misassemblies.py`, `cv_fast.py` (run against torch stubs) and `cut_ablation.py` give byte-identical output to the backup copies.
- `cut_proxy` matched `cut_ml`'s cut counts, N50 and an independent brute-force misassembly count.
- `random_cuts` reproduced `mlcut_t0.5.fa` byte-for-byte when given the learned ranking.
- `cv_fast --resume` recovered from deleted checkpoints with identical results.
- **Not verified:**
  - Real data, QUAST or minimap2.
  - Real torch or CUDA. This includes GCN/GAT training in `cv_fast`, `train_gnn --device cuda`, and whether GAT at hidden 64 with 4 heads fits on a T4 at 42x; if it doesn't, use `GAT_HIDDEN=32 GAT_HEADS=2`.
  - `frontier.py` parses QUAST 5's `contigs_reports` layout from memory. On the first real run, check that no "differs from report.tsv" lines are printed.
  - Whether the proxy reaches R² > 0.95 against QUAST; the drivers measure this.
  - Matching V5 breakpoints to QUAST's own list within ±200 bp is not implemented.

### Corrections and caveats found while implementing
- **V7 in the plan was wrong:** `hs[0][0]` is the highest-identity hit (`dedupe` sorts by identity), not the first hit. `implementation_plan.md` has been corrected.
- **Edge and node folds use different rules.** `label_links.py` takes a link's fold from endpoint a's first raw hit at min-cov 0.9, while the 42x graph used min-cov 0.7. The nested probabilities are leakage-free either way.
- **V4 covers GBM node probabilities only.** The walker's `predeh*` rows used GNN probabilities, so the rerun flag in the validity driver is a proxy for them.
- **V7 reading:** all multi-hit nodes are labelled repeat. The fair contrast is therefore multi-same vs multi-cross recall, not "clean minus all" MCC, which mostly reflects a change in the repeat mix.
- **`frontier.py` bootstrap edges:** a replicate whose N50 range is narrower than the grid is extrapolated from its end segment, and the number of such points is printed. Misassemblies not attributed to any contig are kept as a fixed offset.
- **CI determinism:** PyG scatter ops have no deterministic CUDA kernel, so a little seed-to-seed noise can remain even with `--deterministic`.

### Owner actions to produce the Phase 1 numbers
1. On WSL, run `bash link_scripts.sh` to link the new files, then:
   - `bash ~/work/run_phase1_corrector.sh`. Steps: (a) seconds, (b) about 4 × 25 min, (c) about 1-2 h of QUAST.
   - `bash ~/work/run_phase1_validity.sh`
   - `bash ~/work/run_phase1_ablation.sh`
2. On Colab T4, with `graph_21x/` and `graph_42x_cov70/` in `/content/work`, run `OUT=/content/drive/MyDrive/cv_results_seeds bash scripts/colab_multiseed_cv.sh`.
3. Owner sign-off is needed before reporting the new evaluation views (V2 CIs, V7 split sensitivity, V9 controls).
4. Still open from Phase 0: re-report the GBM numbers and the source of 0.677 (V3), copy the missing results into `results/`, and check the MEGAHIT contigs for N.

**Phase 1 exit criterion** (to be met after the owner's runs): every headline claim has a CI, and the missed-repeat share is reproduced with QUAST-consistent breakpoints.

---

## Phase 2: method tooling (2026-11-29, tooling done, numbers pending)

Backup of the pre-Phase-2 repo: `...\scratchpad\repo_before_phase2` (same scratchpad as above).

Phase 2 changes have been reviewed, completed (`scripts/run_phase2_corrector.sh` added), and verified on synthetic fixtures against `repo_before_phase2`:
- Every `.py` file compiles (`py_compile`), and every `.sh` file passes `bash -n` in WSL bash (with LF line endings).
- All 4 modified files (`cut_ml.py`, `repeat_aware_walker.py`, `cv_fast.py`, `transfer_fast.py`) produce **byte-identical** default outputs compared to `repo_before_phase2` (and `cut_ml.py` matches `repo_before_phase0` byte-for-byte on `scratchpad/p1_corrector/synA`).
- All 8 new Phase 2 tools (`decision_metrics.py`, `proxy_correlation.py`, `missed_repeat_breakdown.py`, `choose_threshold.py`, `flank_repeat_prob.py`, `cut_tune.py`, `errors_by_length.py`, `label_sensitivity.py`) and all new flags (`--drop-feats`, `--extra-feats`, `--hgb-lr`, `--hgb-iter`, `--cw-cap`, `--xfer-thrs`, `--save-xfer`, `--short-rule`, `--decision-weight`, `--select-metric`) pass `--help` and synthetic end-to-end tests.
- **Not verified:** real pipeline data, minimap2, QUAST, real PyTorch/PyG/CUDA (no `~/work` data on this machine).

| Item | Files | Change |
|---|---|---|
| M1 | NEW `src/eval/decision_metrics.py`, NEW `src/eval/proxy_correlation.py` | Node metrics on the walker's decision set `D` (`len >= 64` and `at_junction`); Spearman ρ of join and decision proxies vs QUAST misassemblies at matched N50 (usable if ρ > 0.8). |
| M2a | `src/models/cv_fast.py`, `src/models/transfer_fast.py` | `--decision-weight w` (per-node CE loss multiplier on `D`), `--select-metric {mcc,decision_auroc}` (early stopping on val `D` AUROC), `--unitigs`, `--decision-min-len`. Non-default settings add a tag suffix (`_dw*`, `_seldauroc`) and enter `--resume` ckpt configs; defaults unchanged. |
| M3 | NEW `src/assembly/missed_repeat_breakdown.py`, `src/assembly/repeat_aware_walker.py` | Diagnostic breakdown of near-repeat breakpoints by length, culprit prob band, RepeatMasker family, and fork degree; `--short-rule R` and `--short-deg` (default 0 = off) to block high-ratio or high-degree short unitigs `< --min-len`. |
| M4 | NEW `scripts/run_phase2_chain.sh` | Walker contigs → window support → corrector (`--drop-feats multi` in-assembly CV and `--train-cand` transfer) → QUAST and `frontier.py`. |
| M5 | NEW `src/eval/choose_threshold.py` | Cross-fitted isotonic calibration at training depth (`corrector` and `walker` modes); freezes calibrator + target precision `π` (or false-block `budget`) to JSON and picks `t*`/`τ*` on target depths without reference. |
| M6 | `src/assembly/cut_ml.py`, NEW `src/assembly/flank_repeat_prob.py`, NEW `src/assembly/cut_tune.py` | `cut_ml.py` adds `--drop-feats`, `--extra-feats`, `--hgb-lr`, `--hgb-iter`, `--cw-cap`, `--xfer-thrs`, `--save-xfer`. `flank_repeat_prob.py` extracts max/mean unitig repeat prob and hit share on 60 bp candidate flanks. `cut_tune.py` runs 5×4 nested grouped CV (AP objective, never QUAST). |
| M7 | NEW `src/eval/errors_by_length.py`, NEW `src/eval/label_sensitivity.py` | B5 extensive misassemblies binned by contig length (`<1kb`, `1-5kb`, `>=5kb`) via `frontier.py`'s QUAST parser; B6 label-set comparison & pairwise agreement matrix (`rmsk` vs `endmult` vs `linklabel`). |
| – | NEW `scripts/run_phase2_selection.sh`, `colab_phase2_decision.sh`, `run_phase2_repeats.sh`, `run_phase2_chain.sh`, `run_phase2_corrector.sh` | Drivers for WSL and Colab (`run_phase2_corrector.sh` covers M6a/b flank + tune + 5-seed retrain + QUAST/frontier, M5 21x→42x/7x threshold selection, and M7/B5+B6). |

---

## Summary so far

- **Analysis:** Haiku agents read every file and document. Opus wrote `implementation_plan.md`: 9 validity items (V), 7 method items (M), 7 engineering items (E), in 4 phases.
- **Phase 0 (done):** bug and safety fixes. The frontier threshold parsing and N50 grid are fixed. Stale-PAF and temp-file collisions are guarded against. The seedable corrector replaces the `sed` copy. N, overflow and NaN guards are added, obsolete drivers are marked, and the documentation numbers are reconciled against `results/`. All of these keep the default outputs identical.
- **Phase 1 (tooling done, numbers pending):**
  - Bootstrap frontier metric.
  - Fast QUAST-free corrector proxy.
  - Base-error controls.
  - Leakage-free (nested) edge model; the synthetic test showed the leakage is real.
  - QUAST-consistent misassembly diagnosis.
  - Split sensitivity.
  - Resumable multi-seed CV for Colab.
  - Ablation CSV.
  - 4 driver scripts.
- **Phase 2 (tooling done, numbers pending):** see the table above.
- **Nothing has been run on real data.** The pipeline data lives in the owner's WSL `~/work`, which is not on this machine (confirmed `/home/tridiv/work` is absent here). Every claimed improvement is still a hypothesis until the drivers are run.

## Next implementation plan

**Step 1: finish and verify Phase 2 (done on this machine)**
1. Diffed the repo against `repo_before_phase2`, compiled all `.py` files, ran `bash -n` on all `.sh` files in WSL bash, and removed `__pycache__`.
2. Verified default outputs are byte-identical for `cut_ml.py` (against both `repo_before_phase2` and `repo_before_phase0`), `repeat_aware_walker.py` (5 modes), `cv_fast.py` (4 models × 2 seeds), and `transfer_fast.py` (torch stub).
3. Wrote `scripts/run_phase2_corrector.sh`, verified all 8 new Phase 2 tools on synthetic data, and updated this log.

**Step 2: owner runs, in this order (WSL and Colab)**
1. `bash link_scripts.sh` (links the new files into `~/work`).
2. Phase 0 exit check: `run_cut_seeds.sh` for seed 0 and `frontier_summary.py`. The outputs must be identical to the current ones.
3. Phase 1: `run_phase1_validity.sh`, `run_phase1_corrector.sh`, `run_phase1_ablation.sh`; on Colab, `colab_multiseed_cv.sh`.
4. Read the gates:
   - Proxy R² vs QUAST > 0.95? If not, keep QUAST for the dense sweeps.
   - Did AP of the nested edge model drop by more than 0.01? If so, rerun the `predeh*` walker rows.
   - Does the missed-repeat share hold with the quastlike preset? That decides M3's priority.
   - Does the random-cut control reproduce the base-error drop? If so, reword the A5 claim.
5. Phase 2: run `run_phase2_selection.sh` first. If ρ < 0.8, the M1 proxies fail; report that, and keep QUAST for model selection. Then run `run_phase2_repeats.sh`, `run_phase2_chain.sh` and `run_phase2_corrector.sh`, and on Colab `colab_phase2_decision.sh`.
6. Copy every result table into `results/`, and settle the source of the 0.677 MCC (V3).

**Step 3: decide and report**
- Report a method gain only if its V2 frontier CI does not overlap the baseline's at matched N50.
- Owner sign-off is needed for the new evaluation views (V2, V7, V9) and for any label change (B6).
- Update the paper's numbers: GAT 0.564, SAGE block-CV 0.606, 74 misassemblies is 21x, 991 is rules + read support.

**Step 4: Phase 3 (only after Step 3)**
- M2b: join-level walker mode (`--mode edgebest`), using the nested edge model.
- C2: 1D CNN on the raw support profile, iterated with the E2 proxy on a Colab T4.
- B1: SPAdes, Minia and ABySS through the same corrector.
- B2: a second chromosome.
- C1: DeepMM, Stash and GraSSRep, if code is available.
- Engineering items (E4-E7): **done on 2026-11-29**, see "Phase 3 engineering" below.
- Still open in E7: move existing scripts onto `src/common/` one at a time with an identical-output check; `config.yaml`; script the 21x/7x graph building; put `xfer_cut.py`'s caller into `scripts/`.

---

## Phase 3 engineering: E4-E7 (2026-11-29)

These items do not depend on any real-data results, so they were done ahead of the method items. Opus wrote the code, Haiku wrote the env files, and the orchestrator reviewed it all.
Backup of the repo before these changes: `...\scratchpad\repo_before_phase3`.

| Item | File | Change | Evidence |
|---|---|---|---|
| E4 | `src/graph/end_multiplicity_labels.py` | The reference is streamed into one buffer, canonical k-mers are built in chunks in place, and the array is sorted in place. | Byte-identical output on 0.6 Mb and 30 Mb synthetic sets. Peak memory 1,641 → 545 MiB (-67%). |
| E4 | `src/assembly/cut_ml.py` (global k-mer count block only) | A boolean keep mask replaces the int32 repeat arrays; chunked in-place k-mers; unique counts taken from the sorted array (no second sort). | Identical `uk`/`uc` arrays (25M distinct 21-mers; k=31 also checked). Peak memory 4,273 → 1,519 MiB (-64%). |
| E4 | `src/graph/homology_features.py` | Unitig owners come from `searchsorted` per chunk; keys go into a preallocated array; large arrays are freed early. | Byte-identical `homology.csv`. Peak memory 8,963 → 4,624 MiB (-48%); the pandas groupby that remains was left alone so the float output does not change. All three scripts ran 1.3-2.6x faster. |
| E5 | `src/graph/read_support.c` | Each read is decoded once and every query length is hashed from the same pass; `--threads N` (OpenMP, default 1); checked allocations; buffered line reader. Still builds without `-fopenmp`. | Count files byte-identical to the old binary in 20/20 cases (query lengths 20-300, reverse complements, N, FASTA/FASTQ, CRLF, empty input), including at 1-8 threads. Windows timing for 700k reads: 12.5 s old → 6.3 s at 1 thread, 1.35 s at 8. |
| E5 | `src/assembly/contig_window_support.py`, `src/graph/read_support_features.py` | `np.loadtxt` replaced by the pandas C parser. | Same array shape, dtype and values; window CSV byte-identical; about 1.5x faster here, more with older numpy. |
| E6 | `src/parallel/kmer_count.c` | `--overlap-io` (parsing block i+1 overlaps counting block i); new `--strategy partitioned2` (each thread buckets its own reads, then counts one partition without atomics, with prefetch); `--mode` alias; the silent 256-file input cap removed. Existing strategies unchanged. | 648/648 runs match the old serial binary on reads, totals, distinct k-mers, checksum and histogram (k 21/31, 1-8 threads, many block sizes). Windows `t_count` for partitioned 1.41 s → partitioned2 0.30 s at 8 threads. Windows parsing is slow (MinGW `getline`), so **the scaling numbers must be re-measured on WSL**. |
| E6 | `src/parallel/run_benchmark.sh` | New `EXTRA_STRATEGIES` variable, empty by default (e.g. `"partitioned2 partitioned2+oio shared+oio"`). | The default run is unchanged. |
| E7 | NEW `src/common/` (`blocks.py`, `fasta.py`, `quast_tsv.py`, `metrics.py`) | Shared versions of the split rule, FASTA readers, QUAST TSV parsers and the metric panel. **No existing script imports them yet.** | `tests/test_common.py`: all 1,442 checks against the existing code pass (verified again by the orchestrator). |
| E7 | NEW `make_all.sh` | Rebuilds the `results/` tables from saved intermediates by calling the existing aggregation scripts. It skips steps whose inputs are missing, never reruns assemblies, QUAST or training, writes to `results_regen/` by default and compares against `results/`. | `bash -n` passes. From the saved tables, the `paper_*_extended` and `dup_adjacent_summary` outputs came out identical (apart from CRLF line endings). `CV21CNN` and `FIXED_CNN21` are guessed paths that can be overridden. |
| E7 | NEW `envs/` (`gnn`, `base_tools`, `quast`, `mega`, `metamic` `.yml` + README) | Conda environments; only the versions the docs state are pinned (metamic: Python 3.8, pandas 1.3.5, kmer-jellyfish 2.3.1, bwa 0.7.17, samtools 1.9). The orchestrator added numpy, pandas and matplotlib to `quast.yml`, because the summary scripts run inside that env. | Not created here. The package names `pytorch_geometric` and `metamic` are unverified. Which env bcalm and minimap2 run in is unclear, because no script activates `base`. |

**Notes**
- `kmer_count.c` needs `-fopenmp` to link. The original did too, and every build line uses it, so this is not a regression.
- In this repo, `read_support` built without `-fopenmp` is single-threaded. Rebuild it with `gcc -O3 -march=native -fopenmp -o read_support read_support.c` to use `--threads`. The Python callers don't pass `--threads` yet.
- A pre-existing bug, unchanged: an empty `--seqs` file crashes `read_support` under MinGW. It is not reached in normal use.

**Owner actions (WSL)**
1. Rebuild the two C tools with `-fopenmp`.
2. Run `EXTRA_STRATEGIES="partitioned2 partitioned2+oio shared+oio private+oio serial+oio" ./run_benchmark.sh <fastq> 21 26 3 "1 2 4 8"`, then `analyze_scaling.py`, and compare with KMC (4.1 s).
3. Compare one real `c.txt` from the old and new `read_support`.
4. Run `python tests/test_common.py` and `WORK=~/work bash make_all.sh`. Every table it can rebuild should print IDENTICAL.
5. Create the envs from `envs/` on a fresh machine to check the package names.

---

## Phase 3 engineering: E7 completion (2026-11-30)

These are the four E7 items that were still open. No data, QUAST, minimap2, bcalm, MEGAHIT or torch are on this machine, so everything was checked on synthetic inputs against the backup `...\scratchpad\repo_before_phase3b`. No file was renamed, moved or deleted. No CLI, default, label, split or threshold changed.

| File | Change | Reason | Verification |
|---|---|---|---|
| NEW `scripts/run_xfer_cut.sh` | Driver for `xfer_cut.py`. By default the 21x-trained corrector (`assembly_break_ml_21x`) scores 42x (`assembly_break_ml2`) and 7x, for SEED 0-4 and thresholds 0.3/0.5/0.7, then runs QUAST (`--min-contig 100 --fast`) for each target. It writes to `xfer_cut/21x_to_<depth>/` and never into the candidate folders. Every path is an env var (WORK=~/work). Missing inputs are skipped with a message. `TRAIN=assembly_break_ml2 TARGETS=21x SEEDS=0` reproduces the only earlier documented call (`finish_21x.sh`, 42x → 21x). | E7: "put xfer_cut.py's caller into scripts/". | `bash -n` passes. Run end to end on a synthetic WORK (seeds 0, 1): FASTAs and logs are written, the 7x target is skipped (inputs missing), QUAST is skipped (`quast.py` not present), and a missing WORK exits 0 with a message. |
| NEW `scripts/build_graph_depth.sh 21\|7` | The 42x build steps for 21x/7x: subsample (only if the reads are missing), `bcalm -kmer-size 31 -abundance-min` 3 (21x) or 2 (7x), minimap2 with `work42/preset.txt`, `build_graph_and_labels.py` (`--min-cov` 0.9 → `graph_21x`, 0.7 → `graph_7x_cov70`), `label_links.py`, `read_support_features.py`. A step is skipped when its output already exists. | E7: "script the 21x and 7x graph building". | `bash -n` passes. 21x was run on synthetic reads with stubbed `bcalm`/`minimap2`: subsampling, PAF, graph and links were written, step 5 was skipped because its output was pre-made. 7x stops because SUB_EVERY is not set (by design); a bad argument prints usage. |
| NEW `config.yaml`, NEW `src/common/config.py` | Records k, abundance and min-cov per depth, the block rule `(pos // 5_000_000) % 5` and the fixed/CV split, the QUAST flags, window 64 / step 16 / cand-max 3, the thresholds, seeds 0-4, the depth shifts +0.658 / -0.840, the conda env names and the default paths. `load()` falls back to the built-in `DEFAULTS` without PyYAML. No script reads it. | E7 config (C5). | `tests/test_common.py` checks that yaml equals DEFAULTS, the no-PyYAML and no-file fallbacks, and that every value matches the code (argparse defaults read with ast; every `quast.py` call in the drivers; `run_cut_seeds.sh` seeds; the CLAUDE.md shifts; the env names in `envs/*.yml` and in `conda activate`; the paths in `scripts/`). |
| `cut_ml.py` (FASTA reader + block group), `xfer_cut.py`, `random_cuts.py`, `break_contigs.py`, `contig_window_support.py`, `homology_features.py` (FASTA), `end_multiplicity_labels.py` (unitig dict + fixed split), `node_labels_from_links.py`, `build_graph_and_labels.py` (fixed split), `gbm_cv_preds.py` (CV fold + held-out prob), `frontier_summary.py`, `make_assembly_table.py` (QUAST TSV), `full_metrics.py` (metric panel) | Each script now uses `src/common` through a small `_common()` helper. The helper finds the repo via `os.path.realpath(__file__)`, so the `~/work` symlinks work, and checks that the module comes from this repo's `src/common`. It restores `sys.path`, and it returns None on any failure, in which case the unchanged local copy runs (`DL_NO_COMMON=1` forces the local copy). | E7: migrate onto `src/common` "one at a time with an identical-output check". | 28 old-vs-new runs on synthetic data (400 kb genome with repeats, 840 unitigs, 2 contig sets with chimeras, 14x/7x reads, `report.tsv`). Each script ran as new, as new with `DL_NO_COMMON=1`, and copied alone with no `src/common` (real import failure). All 28 match the old code byte for byte in stdout, stderr (paths and line numbers normalised) and every output file, including cut_ml seed 1 + `--block-offset`, `--train-cand --save-xfer`, and xfer_cut seeds 0/1. The one error case (`frontier_summary --grid auto` with no overlap) fails the same way in the old and new code. `test_common.py`: 1,567 checks pass (1,442 before); the new ones cover the helper (finds src/common, restores sys.path, falls back). |

**Notes and findings**
- The depth shifts are not an input to `xfer_cut.py`. +0.658 / -0.840 are the median cov_log shifts that `transfer_fast.py` computes itself for the node classifier (variant norm). `xfer_cut.py`'s own depth handling is `xfer_rel` (counts divided by the contig median + 1). The driver prints the values for reference only.
- `build_graph_and_labels.py` (old and new) writes `edges.csv` rows in an order that depends on `PYTHONHASHSEED` (it iterates a set of tuples containing strings). The set of rows does not change. The checks above ran with `PYTHONHASHSEED=0`. This is pre-existing and was left unchanged.
- `run_phase2_corrector.sh` uses `$C7`/`$W7` in its threshold step but never sets them. With `assembly_break_ml_7x` present, the 7x threshold is chosen but the cut and QUAST steps are always skipped. Not changed here.
- Symlinks cannot be made on this Windows machine. The realpath step was tested through the helper's logic and the copied-script case, not through a real `~/work` symlink.
- Synthetic data are small: HGB early stopping (more than 10k samples) is never triggered, so seeds 0 and 1 gave identical models here.

**Skipped (not migrated) and why**
- `cv_fast.py`, `block_cv_predictions.py`, `transfer_fast.py`, `transfer_predictions.py`, `seq_composition_and_breakdown.py`: they need torch, so their output cannot be compared here.
- `label_links.py`: stdlib-only by design, and the split rule there is one scalar expression.
- The streamed reference read in `end_multiplicity_labels.py`: `fasta.concat_with_separators` returns a `bytes` copy, which would undo part of the E4 memory saving.
- `megahit_to_unitigs.py`, `recut_21x.py` (hard-coded paths), `cut_proxy.py` (reads lengths only), `flank_repeat_prob.read_fasta`: different reader shapes, low value.
- QUAST parsers in `choose_threshold.py`, `cut_proxy.py`, `errors_by_length.py`, `frontier.py`, `aggregate_*.py`, `summarize_tradeoff.py`, `proxy_correlation.py`, and the other metric code (`decision_metrics.py`, `ensemble_preds.py` …): not identical in shape to the `src/common` functions, or not covered by an end-to-end check this round.
- `split_sensitivity.py`: uses a `--folds`-variable rule. It imports `build_graph_and_labels`, which now calls `_common` at import time (harmless; checked by importing it).

**Owner TODOs (marked `TODO(owner): confirm` in the scripts)**
1. How the subsamples were made: 21x is documented as "every 2nd pair", but not which pair of each two is kept. The 7x rule (every 6th pair?) is not documented, so `SUB_EVERY` must be set by hand.
2. The 7x file names (`reads.unitigs.fa` vs `reads7.unitigs.fa`, and the PAF, links and support names), the 7x MEGAHIT contigs, and the `assembly_break_ml_7x` folder.
3. Whether the original 21x/7x PAFs used `work42/preset.txt`, the BCALM `-max-memory`/`-nb-cores` settings, and whether the 7x links used `label_links.py`'s default `--min-cov 0.9`.
4. On WSL: run `python tests/test_common.py`, then `bash scripts/run_xfer_cut.sh` (needs `assembly_break_ml_21x/candidates_scored.csv`).

| Fix (orchestrator, 2026-11-30) | `scripts/run_phase2_corrector.sh` | Added defaults `C7=megahit_7x/final.contigs.fa`, `W7=windows_mh7_w64.csv` (named like `windows_mh21_w64.csv`), marked `TODO(owner): confirm`. | `$C7`/`$W7` were never set, so the 7x M5 threshold cut and QUAST were always skipped. `bash -n` passes. |
