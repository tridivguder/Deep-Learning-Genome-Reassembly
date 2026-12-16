# Handoff: how to take this project further

Audience: a collaborator (and their Claude) who has not seen the project. Read this together with `CLAUDE.md`
(the short rules file) and `README.md` (folder layout). Every number below was measured on real data in this
project; where something is a guess it says so.

---------------------------------------------------------------------------------------------------------

## 0. How to use this file with Claude

Attach this file, `CLAUDE.md` and `README.md` to the chat (or open the repo in Claude Code and let it read them).
A good first message:

> Read HANDOFF_NEXT_STEPS.md, CLAUDE.md and README.md. Do not change any code yet. Summarise the project in
> five lines, list the experiments in section 4 you would run first and why, and say which files you would read
> to start. Then wait for my go-ahead.

Rules for every task you give it:
1. One experiment per branch, one pull request per experiment.
2. Every claim comes with the evaluation protocol in section 1.3 (matched N50, block CV, seeds). No protocol, no claim.
3. Never put data, logs or large files in git.
4. Ask the owner (Kalash) before changing a label definition, a split, or the evaluation script.

---------------------------------------------------------------------------------------------------------

## 1. The project on one page

### 1.1 Goal
Short-read genome assembly breaks or joins wrongly at repeats. We learn, from the assembly graph and the read
evidence alone, where repeats and unsupported joins are, and use that to **block bad joins** (repeat-aware walker)
and to **cut bad contigs** (breakpoint corrector on MEGAHIT contigs). The reference genome is used only to make
training labels and to score the result.

### 1.2 Data and pipeline
- Data: GAGE human chromosome 14, NA12878, Illumina 101 bp paired reads (insert mean 160 bp, sd 13: a short-insert
  library). Subsamples at 7x, 21x and 42x (42x = 36,504,800 reads).
- Graph: BCALM2 unitig de Bruijn graph, k = 31. Node labels from minimap2 + RepeatMasker.
- Node classifier: GraphSAGE / GCN / GAT / MLP / 1D CNN / gradient boosting, repeat vs unique.
- Walker: builds contigs from the graph, refuses joins into predicted repeats, plus rules and a read-support veto.
- Corrector (`src/assembly/cut_ml.py`): candidate cut windows are 64 bp windows every 16 bp with read count <= 3
  (118,197 labelled candidates, 4.4% positive); gradient boosting scores them using the read-support profile,
  position and repeat-likeness of the flanks; contigs are cut where the score passes a threshold (0.3, 0.5, 0.7).
- Evaluation: QUAST with `--min-contig 100 --fast` against `genome.fasta`.

### 1.3 Evaluation protocol (the part that keeps results honest)
1. **Matched N50.** Cutting a contig always lowers misassemblies and also lowers N50. Never compare error counts at
   different N50s. Compare curves, or compare at the same N50.
2. **Genomic-block 5-fold CV** for any model. Random node or window splits leak, because neighbours are almost identical.
3. **Seeds.** The corrector has been run with 5 seeds (`cut_ml_seed.py`, seed from the `SEED` environment variable;
   `cut_ml.py` itself is hard-coded to `random_state=0`). Report mean and sd. GNN models so far have a single seed.
4. **Imbalance.** Repeat share is 75% at 21x and 61% at 7x. Headline metrics are MCC, balanced accuracy, kappa and the
   confusion matrix, never accuracy.
5. **Reference use.** No feature may be derived from the reference.

---------------------------------------------------------------------------------------------------------

## 2. Where we are (measured results)

| Result | Number |
|---|---|
| Walker frontier at 42x, matched N50 about 1,500 | model + rules + read support 484 misassemblies; rules + read support 991; rules alone 1,454 (2.0x and 3.0x fewer). Best point 94 at N50 1,363 |
| MEGAHIT multi-k contigs, original | 2,299 misassemblies at N50 10,688 |
| Learned cuts, 5 seeds | 263 +/- 1 at N50 6,925; 371 +/- 10 at 8,291; 522 +/- 5 at 9,333 |
| metaMIC on the same contigs, 6 settings | 1,787 at N50 8,202 and 1,887 at 9,300 (4.8x and 3.6x more errors than learned cuts at matched N50) |
| Why metaMIC is shallow | 49.5% of the 2,299 errors are in contigs under 5 kb (it only evaluates >= 5 kb); its contig score has AUROC 0.907; its breakpoint precision is 11.5-15.4%. Oracle contig choice with its own breakpoints still leaves 1,691 at N50 9,850 |
| Node classification, 21x fixed test | MCC 0.421 MLP, 0.553 GCN, 0.564 GAT, 0.577 GraphSAGE. 5-fold block CV: 0.606 vs 0.490 (MLP) |
| Metric vs benefit | The classifier with the best MCC (GBM + homology, 0.677) gave the worst assembly frontier; plain GraphSAGE (0.588) the best. Classification scores do not predict assembly benefit |
| Depth transfer | 21x-trained model scored at 42x and 7x is within about +/-10% of the in-depth model at matched N50 when coverage is shifted by the median difference (+0.658 at 42x, -0.840 at 7x). Raw transfer (no shift) is worse mid-curve |
| Corrector classifier | Grouped 5-fold CV AUROC 0.949, AP 0.565. Repeat-likeness features raise AP from 0.395 to 0.505 on top of the support profile |
| Base errors per 100 kb | mismatches 144.4 original, 110-115 learned cuts, 142-143 metaMIC |
| Where walker errors remain | About two thirds of the remaining breakpoints sit near repeats the classifier missed. A floor of about 16-22 breakpoints (0.2-0.3 per Mb) is not explained by repeats >= 64 bp (own minimap2 counts, not QUAST) |

Solid: matched-N50 comparisons, the metaMIC comparison, seed spread of the corrector, depth transfer.
Shakier: GNN rankings (single seed, models within 0.02 MCC of each other); the base-error improvement (cause not
investigated); everything is one chromosome and one library.

---------------------------------------------------------------------------------------------------------

## 3. Do not waste time here (already tested)

- **Bigger or different GNN architectures.** GCN, GraphSAGE and GAT are within 0.02 MCC. For gradient boosting on base
  features, 10x more training data gave only +0.02 MCC. Neighbour and flow aggregates gave about +0.14, so
  *features* mattered, *model size* did not.
- **Read-support node features for node classification.** They add nothing beyond coverage and graph structure
  (MCC 0.561 -> 0.563). Read support is the signal for *join correctness*, not node class.
- **Ranking models by classification score alone.** See the reversal above.
- **A "combiner" in the parallel k-mer counter.** Tested twice, not supported (course part, not the paper).
- **Doubling coverage as a fix.** 21x -> 42x raised greedy N50 by 50% but not misassemblies (11,911 vs 11,685).
- **Retraining metaMIC's contig classifier.** The oracle upper bound (perfect contig choice) still leaves 1,691 errors.

---------------------------------------------------------------------------------------------------------

## 4. Ranked next steps

Each item says what, why (evidence), where to start, and what counts as success.

### A. Quick wins (hours to a day each)

**A1. A single number for "which frontier is better".** Right now curves are compared by eye or at one N50. Write
`src/eval/frontier.py`: interpolate misassemblies on a log scale over a common N50 grid and report the mean log
misassemblies (or area under the frontier). Success: every table in the paper reports it, with bootstrap intervals
over contigs.

**A2. Dense thresholds.** The corrector has only three thresholds (0.3, 0.5, 0.7). Sweep 0.1 to 0.9 in steps of 0.05
for the full curve; reuse `run_cut_seeds.sh` (it reuses `contigs_vs_ref_quastlike.paf` and runs QUAST). Success: a
smooth frontier with seed bands, which also exposes where the curve bends.

**A3. Multi-seed node classification.** GNN and MLP results are single-seed. Run 5 seeds under block CV and report
mean +/- sd for MCC and AUROC. Success: the ranking GraphSAGE > GAT > GCN either holds or is shown to be noise.

**A4. Corrector feature ablation.** `src/assembly/cut_ablation.py` exists. Produce a table: support profile only,
+ position, + repeat-likeness, + each new feature group. Success: a defensible statement of which signals matter.

**A5. Investigate the base-error drop.** Learned cuts lower mismatches from 144.4 to 110-115 per 100 kb. Check whether
that is a real effect or just that cutting removes error-rich contig ends. Compare against random cuts at the same
N50 and against the oracle (124.9). Success: a one-paragraph explanation backed by a control.

### B. Medium (a few days each, the real paper material)

**B1. Other assemblers.** DeepMM's own list of gaps says "trained on MEGAHIT assemblies". We only used MEGAHIT multi-k
contigs. Run SPAdes, Minia or ABySS contigs through the same corrector (train on MEGAHIT, test on the others and the
reverse). Success: a generalisation table at matched N50. Risk: label generation must stay identical.

**B2. Second chromosome and other species.** Everything is chr14. Train on chr14, test on another chromosome with block
CV inside each (coordinate with the teammates who own this; do not duplicate their work). Success: the +/-10% depth
claim and the 3.6-4.8x claim either replicate or are bounded.

**B3. Join the two methods.** The walker leaves errors near missed repeats; the corrector scores positions on finished
contigs. Try (a) running the corrector on walker contigs, (b) feeding corrector scores into the walker as a join
penalty. Success: a frontier that sits below both single methods.

**B4. Threshold choice without the reference.** Today thresholds are picked by looking at QUAST. Build a rule that picks
the operating point from the read-support score distribution alone, then check it transfers across depth (the
classifier already transfers within 5-10%).

**B5. Error breakdown by contig length.** 49.5% of the original errors are in contigs under 5 kb. Report error reduction
in bins (<1 kb, 1-5 kb, >=5 kb) for learned cuts and metaMIC. Success: a figure that shows where each method works.

**B6. Label sensitivity study.** When labels were redefined by end multiplicity, a classifier trained on the RepeatMasker
label scored MCC 0.074 on the new label (0.591 on the old). Labels matter more than models. Systematically compare label
definitions (RepeatMasker overlap, alignment multiplicity, copy number, divergence) against assembly benefit, not against
classification metrics.

### C. Larger / stretch

**C1. Run the competitor tools if code exists.** DeepMM, Stash (long-read, alignment-free) and GraSSRep (repeat node
classification on assembly graphs) were NOT run by us. First check whether code is released and whether the tool accepts
short reads of a human chromosome. Never state we beat a tool we did not run.

**C2. Learned model on the raw support signal.** Replace gradient boosting by a 1D CNN over the per-position read-support
profile around each candidate (a DeepMM-like idea). Success: beats gradient boosting at matched N50 across seeds, or a
clear negative result.

**C3. Calibration.** Check calibration of the corrector scores across depths (reliability curves, isotonic regression).
It may close part of the 5-10% transfer gap.

**C4. Paper readiness.** Add `make_all.sh` that regenerates every table and figure from saved intermediates, pin
environments (`environment.yml` per env), and a small test that re-computes one frontier point.

**C5. Engineering clean-up.** Scripts read files from the current folder and call each other by bare name (that is why
`link_scripts.sh` exists). Introduce a single `config.yaml` for paths and parameters, then refactor gradually. Do not
rename or move files without telling the owner: his running experiments depend on the current names.

---------------------------------------------------------------------------------------------------------

## 5. Research-gap context (what the literature leaves open)

Our work is positioned against six papers. Gaps listed are the authors' own statements.

| Paper | Venue / status | Their stated gap that we address |
|---|---|---|
| GNNome (Vrcek et al.) | Genome Research 35(4):839, 2025, doi 10.1101/gr.279307.124 | simulated training reads; de Bruijn graphs untested; more misassemblies than hifiasm |
| DeepMM | bioRxiv Feb 2025, doi 10.1101/2025.02.07.637187 (preprint) | metagenomes only; eukaryotes future work; one comparator (metaMIC); trained on MEGAHIT |
| COGRAM (Coggins, Ramasamy) | ASONAM 2025, Springer LNCS 16322:391, doi 10.1007/978-3-032-13513-1_31 | E. coli windows only; N50 and misassemblies deferred; no graph cleaning |
| Supregraph (Bankevich) | arXiv 2604.21951, 2026 (preprint) | error-free reads assumed; no practical multiplexing heuristics |
| Stash (Sarvar, Coombe, Birol) | PLOS ONE 21(7):e0333729, 2026, doi 10.1371/journal.pone.0333729 | long reads only; ML on fingerprints future work; per-dataset thresholds |
| GraSSRep (Azizpour et al.) | Genome Research 34(9):1468, 2024 | simulated data; unitig-level metrics only; assembler integration planned |

Still open after our work: other chromosomes and species, other assemblers (B1, B2), head-to-head runs of the other
tools (C1), data-type transfer (e.g. different read length). Any of these is a real contribution.

---------------------------------------------------------------------------------------------------------

## 6. Lessons learned (mistakes already paid for)

1. **Leakage is easy.** An oracle-derived feature once leaked into the inputs and was removed. Labels must never enter
   features, and splits must be genomic blocks.
2. **Label corrections change everything.** The 42x labels were corrected once (graph_42x_cov70 supersedes the earlier
   0.9-label version). Always check which label version a result used.
3. **Classification metrics lie about assembly benefit** (section 2). Evaluate with QUAST at matched N50.
4. **Do not claim a transfer works without the no-shift control.** An earlier claim that raw transfer matched the
   in-depth frontier was wrong; raw is worse mid-curve.
5. **Compare like with like when a tool has limits.** metaMIC only evaluates contigs >= 5 kb and writes pieces > 1 kb;
   say so whenever it is compared.
6. **metaMIC environment pitfalls** (if you rerun it): separate Python 3.8 env, pandas 1.3.5 (pandas 2.x silently breaks
   its feature step), `kmer-jellyfish` not `jellyfish`, the MEGAHIT model must be extracted manually, and
   `--st 0.0` is treated as "unset".
7. **WSL disk.** The Ubuntu vhdx does not shrink after deleting files; compact it with diskpart if C: fills up.
8. **Be careful with summaries.** Check every number against the saved tables in `results/` before it goes into a paper.

---------------------------------------------------------------------------------------------------------

## 7. Environment and compute

- Work machine: Windows laptop (i7, 16 GB RAM, CPU only) running WSL2 Ubuntu. Long jobs go to Google Colab (T4); give
  Colab-ready code for anything that takes hours on CPU.
- Conda envs: `gnn` (PyTorch, PyTorch Geometric), `base` (bcalm, minimap2), `metamic` (Python 3.8, see section 6).
- Tools: BCALM2 (k = 31), MEGAHIT (multi-k 21 to 119), minimap2, QUAST, bwa 0.7.17, samtools 1.9, kmer-jellyfish 2.3.1,
  RepeatMasker table `rmsk_chr14.txt`.
- Data is not in git. The owner will share a link. Put files in `work/` (git-ignored) after running `link_scripts.sh`.

## 8. Which script does what (starting points)

| Script | Role |
|---|---|
| `src/assembly/repeat_aware_walker.py` | the walker (graph traversal with repeat and read-support rules) |
| `src/assembly/cut_ml.py`, `cut_ml_seed.py` | breakpoint corrector (seeded copy uses the SEED env var) |
| `src/assembly/cut_ablation.py` | feature ablation for the corrector |
| `src/models/train_gnn.py`, `edge_model.py` | GNN node and edge models |
| `src/models/cv_fast.py`, `block_cv_predictions.py` | genomic-block cross-validation |
| `src/models/transfer_fast.py`, `transfer_predictions.py` | cross-depth transfer |
| `src/metamic/` | running, sweeping and diagnosing metaMIC; `oracle_select.py` is the upper-bound test |
| `src/eval/paper_confusion.py`, `full_metrics.py` | confusion matrices and extended metrics |
| `scripts/run_*.sh` | pipeline drivers; read the header of each before running |

If a header is missing, read the script before running it; some take hours.

---------------------------------------------------------------------------------------------------------

## 9. Working agreement

- Branch per experiment (`exp/<short-name>`), pull request with: question, protocol used, table of results, seeds, and
  the exact command to reproduce.
- Save raw outputs (QUAST reports, prediction files) in `work/`, and small summary tables in `results/`.
- Log the git commit hash in every result file name or header.
- Write negative results down too. They belong in the paper as "tested, not supported".
- Keep claims proportionate: one chromosome and one library is one chromosome and one library.
- Mark anything you did not verify as unverified.

## 10. Glossary

- **Unitig**: maximal non-branching path in the de Bruijn graph.
- **N50**: contig length such that contigs of that length or longer cover half the assembly.
- **Misassembly**: QUAST-detected structural error (relocation, translocation, inversion).
- **Matched N50**: comparing error counts when two assemblies have the same N50.
- **MCC**: Matthews correlation coefficient, robust to class imbalance.
- **Frontier**: misassemblies as a function of N50 across thresholds; lower is better.
- **Block CV**: cross-validation where whole chromosome regions are held out together.
