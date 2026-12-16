# Machine learning for repeat detection in de Bruijn graphs (human chr14, short reads)

Group course and journal-paper project. A model finds repeats and unsupported joins in the de Bruijn graph of real
GAGE chr14 short reads (NA12878, Illumina 101 bp). That is used to block bad joins in a repeat-aware walker and to
cut bad contigs of MEGAHIT assemblies. The reference is used only for labels and evaluation.

## Layout
| Folder | What is in it |
|---|---|
| `src/graph/` | graph building (BCALM2 unitigs), labels (minimap2 + RepeatMasker), read-support and homology features |
| `src/models/` | GraphSAGE / GCN / GAT / MLP / CNN training, gradient boosting, cross-depth transfer, metrics |
| `src/assembly/` | repeat-aware walker, breakpoint corrector (`cut_ml.py`), misassembly diagnostics |
| `src/metamic/` | scripts used to run and diagnose metaMIC on the MEGAHIT contigs |
| `src/eval/` | QUAST aggregation, frontier tables, seeds, confusion matrices |
| `src/parallel/` | OpenMP k-mer counter (course part, not the paper) |
| `scripts/` | shell drivers (`run_*.sh`, `finish_*.sh`, `resume_*.sh`) |
| `results/` | small result tables and figures that were produced |
| `data/`, `work/` | **not in git**: reads, reference, assemblies, graphs, logs |

## Data (not in the repo)
The reads, genome.fasta, RepeatMasker table (rmsk_chr14.txt), assemblies and graphs are too big for GitHub.
TODO (owner): add download links or a Drive folder here.

## Running
```bash
bash link_scripts.sh      # symlinks every script into ./work
cd work && source ../env.sh
# put data files in this folder, then e.g.
bash ../scripts/run_42x_assembly.sh
```
Environments used so far: conda env `gnn` (PyTorch, PyTorch Geometric), conda `base` (bcalm, minimap2), a separate
Python 3.8 env `metamic` (pandas 1.3.5, bwa 0.7.17, samtools 1.9, kmer-jellyfish 2.3.1). Windows users: run in WSL2.
