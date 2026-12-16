#!/bin/bash
set -e
cd ~/work
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gnn
export PATH=$PATH:~/miniforge3/bin
for S in 0 1 2 3 4; do
  D=assembly_break_ml2_seed$S
  mkdir -p $D
  cp assembly_break_ml2/contigs_vs_ref_quastlike.paf $D/
  SEED=$S python cut_ml_seed.py --contigs megahit_42x/final.contigs.fa --windows windows_mh_w64.csv --genome genome.fasta --paf $D/contigs_vs_ref_quastlike.paf --out-dir $D --thrs 0.3,0.5,0.7 > $D/cut_ml.log 2>&1
  echo "seed $S: $(grep -E '^threshold|^oracle' $D/cut_ml.log | tr '\n' ' ')"
done
conda activate quast
mkdir -p seeds_quast
for S in 1 2 3 4; do for T in 0.3 0.5 0.7; do cp assembly_break_ml2_seed$S/mlcut_t$T.fa seeds_quast/s${S}_t$T.fa; done; done
quast.py seeds_quast/*.fa -r genome.fasta --min-contig 100 --threads 2 --fast -o seeds_quast/quast > seeds_quast/quast.log 2>&1
echo ALL DONE
