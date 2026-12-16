#!/bin/bash
set -e
cd ~/work
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate metamic
C=$PWD/megahit_42x/final.contigs.fa
mkdir -p metamic_sweep
run() {
  n=$1; shift
  d=metamic_sweep/$n
  mkdir -p $d
  ln -sfn $PWD/metamic42/feature_matrix $d/feature_matrix
  ln -sfn $PWD/metamic42/temp $d/temp
  metaMIC predict -c $C -o $d -a MEGAHIT -m meta "$@" > $d/predict.log 2>&1
  python build_full.py $C $d/metaMIC_corrected_contigs.fa metamic_sweep/full_$n.fa
  echo "$n ($*): $(grep 'misassembled contigs' $d/predict.log)"
}
run s1 --st 0.7
run s2 --st 0.6 --at 0.8
run s3 --st 0.5 --at 0.7
run s4 --st 0.4 --at 0.6 --nb 3
run s5 --st 0.3 --at 0.5 --nb 3 --rb 0.05
run s6 --st 0.0 --at 0.4 --nb 2 --rb 0.02
echo SWEEP DONE
