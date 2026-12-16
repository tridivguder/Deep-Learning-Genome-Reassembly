# Context for Claude (read this first)

## Project
ML repeat detection in de Bruijn graphs from real GAGE human chr14 short reads (NA12878, Illumina 101 bp; 7x, 21x,
42x subsamples of one library). Group course project that is also meant to become a journal paper.
Task: classify graph nodes as repeat or unique, then use that to (1) block joins in a repeat-aware walker and
(2) cut misassembled MEGAHIT contigs. Compared with metaMIC.

## Rules that must not be broken
- The reference genome is used ONLY for labels (minimap2 + RepeatMasker) and for evaluation. No reference-derived
  feature may enter a model.
- Validation is 5-fold genomic-block CV (held-out chromosome blocks), never random node splits.
- Assembly results are compared at MATCHED N50 (cutting contigs always lowers errors). QUAST flags:
  `--min-contig 100 --fast`, reference genome.fasta.
- Report MCC / balanced accuracy / confusion matrix, not accuracy (repeat share is 75% at 21x, 61% at 7x).
- Do not claim a tool was beaten unless we ran it. DeepMM, Stash and GraSSRep were not run on our data.
- `cut_ml.py` reads `random_state` from the SEED environment variable (default 0 = the old hard-coded value);
  `cut_ml_seed.py` is now a shim that runs `cut_ml.py` (seeds 0-4 used). See ../optimization.md.
- Do not commit data, logs or large files (see .gitignore).

## Key results so far (42x unless stated)
- Walker frontier: model + rules + read support 94 misassemblies at N50 1,363 and 484 at 1,513; rules + support 991 at
  1,501; rules alone 1,454 at 1,502.
- MEGAHIT multi-k contigs: 2,299 misassemblies at N50 10,688. Learned cuts (5 seeds): 263 +/- 1 at N50 6,925;
  371 +/- 10 at 8,291; 522 +/- 5 at 9,333. metaMIC sweep: 1,787 at 8,202 and 1,887 at 9,300.
- Depth transfer: a 21x-trained model scored at 42x and 7x is within about +/-10% of the in-depth model at matched N50
  with the depth shift (+0.658 at 42x, -0.840 at 7x); raw transfer is worse mid-curve.
- Classification (21x fixed test): MCC 0.421 MLP vs 0.577 GraphSAGE.

## Open items
- A second chromosome and other species.
- Head-to-head runs of DeepMM / Stash / GraSSRep if code is available.
- Ideas for further optimisation are welcome, but state the evaluation (matched N50, block CV) with every claim.

> Also read HANDOFF_NEXT_STEPS.md for the full context and ranked next steps.
