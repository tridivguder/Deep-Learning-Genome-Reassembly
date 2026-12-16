#!/bin/bash
# Phase 1 corrector evaluation (implementation_plan V2, E2, V9). Run in tmux on the WSL machine.  usage: bash run_phase1_corrector.sh [a|b|c|d ...]
#  (a) E2: cut_proxy.py dense threshold sweep (0.1..0.9 step 0.05) over the 5 existing seed dirs, calibrated against the existing QUAST
#      runs (seed 0: assembly_break_ml2/quast, seeds 1-4: seeds_quast/quast). Seconds.
#  (b) V2: block-offset runs o = 1..4 Mb (cut_ml.py --block-offset, --no-fasta, seed 0) + cut_proxy. About 25 min each.
#  (c) V9: random_cuts.py controls (random, 5 seeds; distend) matched to the learned cut count at thr 0.3/0.5/0.7, one QUAST run together
#      with the learned cuts, the original contigs and the metaMIC sweep (if metamic_sweep/full_s*.fa exist). QUAST: 1-2 h.
#  (d) V2: frontier.py with 1000 bootstrap replicates on that QUAST run: learned cuts vs metaMIC vs controls vs original.
# Every step skips work whose output already exists (delete the output to redo it). Outputs go to phase1_corrector/.
set -e
REPO_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"   # works when run through the ~/work symlink too
cd ~/work
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gnn
export PATH=$PATH:~/miniforge3/bin
STEPS="${*:-a b c d}"
P=phase1_corrector; C=megahit_42x/final.contigs.fa; G=genome.fasta; WIN=windows_mh_w64.csv; BASE=assembly_break_ml2
CUT_ML=$REPO_DIR/src/assembly/cut_ml.py; PROXY=$REPO_DIR/src/eval/cut_proxy.py; RND=$REPO_DIR/src/assembly/random_cuts.py
FRONT=$REPO_DIR/src/eval/frontier.py
mkdir -p $P
has() { case " $STEPS " in *" $1 "*) return 0;; *) return 1;; esac; }

# ---------- (a) dense proxy sweep over the 5 seeds ----------
if has a; then
  for S in 0 1 2 3 4; do
    D=${BASE}_seed$S; O=$P/proxy_seed$S.csv
    [ -s $D/candidates_scored.csv ] || { echo "skip seed $S: $D/candidates_scored.csv missing (run run_cut_seeds.sh)"; continue; }
    # existing QUAST runs: seed 0 = run_cut_ml.sh's $BASE/quast (columns mlcut_t*; SEED=0 reproduces $BASE), seeds 1-4 = run_cut_seeds.sh
    if [ $S = 0 ]; then QR=$BASE/quast/report.tsv; QM=mlcut; else QR=seeds_quast/quast/report.tsv; QM=s$S; fi
    Q=""; if [ -s $QR ]; then Q="--quast $QR --quast-model $QM"; fi
    [ -s $O ] || python $PROXY --cand $D/candidates_scored.csv --paf $D/contigs_vs_ref_quastlike.paf --contigs $C $Q --label seed$S --out $O > $P/proxy_seed$S.log 2>&1
    echo "seed $S: $(grep -E '^proxy vs QUAST' $P/proxy_seed$S.log || echo 'no QUAST overlap')"
  done
  python $PROXY --pool $P/proxy_seed*.csv | tee $P/proxy_calibration.txt   # plan target: R^2 > 0.95, N50 within 1% at the 15 QUAST points
fi

# ---------- (b) block-offset variance (seed 0, offsets 1-4 Mb) ----------
if has b; then
  for O in 1 2 3 4; do
    D=${BASE}_off${O}M
    mkdir -p $D
    [ -s $D/contigs_vs_ref_quastlike.paf ] || cp $BASE/contigs_vs_ref_quastlike.paf $D/
    if [ -f $BASE/contigs_vs_ref_quastlike.paf.meta ] && [ ! -f $D/contigs_vs_ref_quastlike.paf.meta ]; then cp $BASE/contigs_vs_ref_quastlike.paf.meta $D/; fi
    [ -s $D/candidates_scored.csv ] || SEED=0 python $CUT_ML --contigs $C --windows $WIN --genome $G --paf $D/contigs_vs_ref_quastlike.paf \
        --out-dir $D --thrs 0.3,0.5,0.7 --block-offset $((O * 1000000)) --no-fasta > $D/cut_ml.log 2>&1
    [ -s $P/proxy_off${O}M.csv ] || python $PROXY --cand $D/candidates_scored.csv --paf $D/contigs_vs_ref_quastlike.paf --contigs $C \
        --label off${O}M --out $P/proxy_off${O}M.csv > $P/proxy_off${O}M.log 2>&1
    echo "offset ${O} Mb: $(grep -E '^pooled' $D/cut_ml.log)"
  done
  # proxy misassemblies at each threshold: seeds (seed variance) vs block offsets (data-split variance); offset 0 = seed 0
  python - $P <<'EOF'
import glob, sys, pandas as pd
P = sys.argv[1]; fs = sorted(glob.glob(f"{P}/proxy_seed*.csv") + glob.glob(f"{P}/proxy_off*M.csv"))
D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); D.to_csv(f"{P}/proxy_all.csv", index=False)
D["kind"] = D.run.str.replace(r"\d+M?$", "", regex=True)
off = pd.concat([D[D.run == "seed0"].assign(kind="off"), D[D.kind == "off"]])
for nm, X in (("seeds 0-4", D[D.kind == "seed"]), ("block offsets 0-4 Mb", off)):
    g = X.groupby("thr").agg(n=("proxy_mis", "size"), mis_mean=("proxy_mis", "mean"), mis_sd=("proxy_mis", "std"),
                             N50_mean=("proxy_N50", "mean"), N50_sd=("proxy_N50", "std"))
    print(f"\n{nm} (proxy, not QUAST):\n{g.round(1).to_string()}")
print(f"\nwrote {P}/proxy_all.csv")
EOF
fi

# ---------- (c) base-error controls + one QUAST run ----------
F=$P/fa
if has c; then
  mkdir -p $F
  D0=$BASE; if [ ! -s $D0/candidates_scored.csv ]; then D0=${BASE}_seed0; fi   # same candidates/probabilities as the mlcut_t*.fa below
  ln -sfn $PWD/$C $F/mh_raw.fa
  for f in $BASE/mlcut_t*.fa; do if [ -e "$f" ]; then ln -sfn $PWD/$f $F/$(basename $f); fi; done   # learned cuts, seed 0 (all thresholds written)
  for T in 0.3 0.5 0.7; do
    for S in 0 1 2 3 4; do
      [ -s $F/rnd_s${S}_t$T.fa ] || python $RND --cand $D0/candidates_scored.csv --contigs $C --match-thr $T --mode random --seed $S --out $F/rnd_s${S}_t$T.fa
    done
    [ -s $F/de_t$T.fa ] || python $RND --cand $D0/candidates_scored.csv --contigs $C --match-thr $T --mode distend --seed 0 --out $F/de_t$T.fa
  done
  # metaMIC sweep (src/metamic/sweep_metamic.sh): label each setting by its --st value so frontier tools see metamic_t<st>
  declare -A ST=( [s1]=0.7 [s2]=0.6 [s3]=0.5 [s4]=0.4 [s5]=0.3 [s6]=0.0 )
  for s in s1 s2 s3 s4 s5 s6; do
    if [ -s metamic_sweep/full_$s.fa ]; then ln -sfn $PWD/metamic_sweep/full_$s.fa $F/metamic_t${ST[$s]}.fa; else echo "note: metamic_sweep/full_$s.fa missing"; fi
  done
  if [ ! -s $P/quast/report.tsv ]; then
    conda activate quast
    quast.py $F/*.fa -r $G --min-contig 100 --threads 4 --fast -o $P/quast > $P/quast_stdout.txt 2>&1
    conda activate gnn
  fi
  # mismatches per 100 kbp per assembly (the V9 question: does a random low-support control also give ~110?)
  python - $P/quast/report.tsv $P/base_error_controls.csv <<'EOF'
import csv, re, sys
r = list(csv.reader(open(sys.argv[1]), delimiter="\t")); names = r[0][1:]; rows = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
key = next(k for k in rows if k.startswith("# mismatches per 100 kbp"))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["assembly", "method", "thr", "N50", "misassemblies", "mismatches_per_100kbp", "indels_per_100kbp"])
    for n in names:
        m = re.match(r"(\w+?)_t([\d.]+)$", n); ind = next((rows[k][n] for k in rows if k.startswith("# indels per 100 kbp")), "")
        w.writerow([n, m.group(1) if m else n, m.group(2) if m else "", rows["N50"][n], rows["# misassemblies"][n], rows[key][n], ind])
        print(f"{n:<16} N50 {rows['N50'][n]:>7}  misassemblies {rows['# misassemblies'][n]:>6}  mismatches/100kb {rows[key][n]:>7}")
print("wrote", sys.argv[2])
EOF
fi

# ---------- (d) frontier metric with bootstrap CIs ----------
if has d; then
  [ -s $P/quast/report.tsv ] || { echo "(d) needs $P/quast/report.tsv from step c"; exit 1; }
  # learned cuts vs metaMIC (and the original as a single point), grid auto over their common N50 range, plus the headline anchors
  python $FRONT --report $P/quast/report.tsv --methods mlcut,metamic,mh_raw --grid auto --fasta-dir $F --parents $C --boot 1000 \
      --compare mlcut,metamic --out $P/frontier_metric_vs_metamic.csv | tee $P/frontier_metric_vs_metamic.txt
  python $FRONT --report $P/quast/report.tsv --methods mlcut,metamic --grid 8202,9300 --fasta-dir $F --parents $C --boot 1000 \
      --compare mlcut,metamic --out $P/frontier_metric_anchors.csv | tee $P/frontier_metric_anchors.txt
  # learned cuts vs the controls (random seeds 0-4, distend) at matched N50
  CMP=""; for S in 0 1 2 3 4; do CMP="$CMP --compare mlcut,rnd_s$S"; done
  python $FRONT --report $P/quast/report.tsv --methods mlcut,rnd_s0,rnd_s1,rnd_s2,rnd_s3,rnd_s4,de --grid auto --fasta-dir $F --parents $C \
      --boot 1000 $CMP --compare mlcut,de --out $P/frontier_metric_controls.csv | tee $P/frontier_metric_controls.txt
  mkdir -p $REPO_DIR/results/assembly
  [ -e $REPO_DIR/results/assembly/frontier_metric.csv ] || cp $P/frontier_metric_vs_metamic.csv $REPO_DIR/results/assembly/frontier_metric.csv
fi
echo ALL DONE
