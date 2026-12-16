# Conda environments

Five environments. Create each one once, then activate it by name where a script says `conda activate <name>`.

| Env (file) | What runs in it | Scripts that use it |
|---|---|---|
| `gnn` (`gnn.yml`) | Python ML and evaluation: GraphSAGE/GCN/GAT, MLP, gradient boosting, the breakpoint corrector (`cut_ml.py`), the walker and frontier/metric scripts. | `scripts/run_cut_seeds.sh`, `run_cut_21x.sh`, `run_mega_graph.sh`, `run_phase1_corrector.sh`, `run_phase1_validity.sh`, `run_phase1_ablation.sh`, `run_phase2_chain.sh`, `run_phase2_corrector.sh`, `run_phase2_repeats.sh`, `run_phase2_selection.sh`, `run_gnn.sh`, `resume2.sh`, `resume_xfer.sh`, `finish7.sh` |
| `base_tools` (`base_tools.yml`) | BCALM2 graph building; minimap2 alignments; samtools. | `scripts/run_42x_bcalm.sh`, `run_42x_labels.sh`, `run_tool_scaling.sh`, `check_preset.sh`, `check_preset2.sh`, `run_diagnose.sh`, `run_diagnose_42x.sh`. Note: these scripts do not activate this env; see the note in `base_tools.yml`. |
| `quast` (`quast.yml`) | QUAST evaluation of every assembly (`--min-contig 100 --fast`, reference `genome.fasta`). | About 25 scripts, including `run_frontier.sh`, `run_tradeoff.sh`, `run_cut_ml.sh`, `run_cut_seeds.sh`, `run_phase1_corrector.sh`, `run_phase2_corrector.sh`, `run_seeds.sh`, `run_soft.sh`, `run_42x_assembly.sh` |
| `mega` (`mega.yml`) | MEGAHIT assembly (multi-k 21-119 at 21x and 42x; k=31 for the cleaned graph). | `scripts/run_cut_21x.sh`, `run_mega_graph.sh` |
| `metamic` (`metamic.yml`) | metaMIC plus bwa, samtools and kmer-jellyfish, on Python 3.8. | `src/metamic/run_metamic.sh`, `src/metamic/sweep_metamic.sh` |

## Create the environments

```bash
conda env create -f envs/gnn.yml
conda env create -f envs/base_tools.yml
conda env create -f envs/quast.yml
conda env create -f envs/mega.yml
conda env create -f envs/metamic.yml
```

If an env already exists, update it with `conda env update -f envs/<file>.yml --prune` instead.

## Notes

- `gnn`: the conda `pytorch` package is the CPU build. Use the CUDA build from pytorch.org on a GPU machine. Colab
  installs `torch_geometric` with pip instead of using this file.
- `metamic`: `python=3.8` and `pandas=1.3.5` are required. pandas 2.x silently breaks metaMIC. The MEGAHIT model
  must be extracted manually.
- Not in any env: `kmer_count`, `read_support` and the other small C programs. Build them with
  `gcc -O3 -march=native -fopenmp` (see `src/parallel/demo.sh`); this needs a C compiler on the PATH.
- Not verified: the `pytorch_geometric` and `metamic` package names on conda-forge and bioconda. Check them when
  first creating the env.
