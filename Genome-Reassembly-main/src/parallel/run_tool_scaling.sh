#!/bin/bash
# run_tool_scaling.sh -- thread scaling of BCALM2 and minimap2 on your real reads
#
# Usage: ./run_tool_scaling.sh reads.fastq genome.fasta [repeats] ["thread list"]
# Example: ./run_tool_scaling.sh sub_1.fastq genome.fasta 3 "1 2 4 8"
#
# Use a SMALL input (e.g. the 7x subsample) so that 3 repeats x 4 thread counts finish
# in reasonable time. Do NOT run while a training job is running: timings would be wrong.
# Output: tool_scaling.csv  (tool,threads,seconds)
set -e
READS=$1; REF=$2; REP=${3:-3}; THREADS=${4:-"1 2 4 8"}
[ -f "$READS" ] && [ -f "$REF" ] || { echo "usage: $0 reads.fastq genome.fasta [repeats] [\"threads\"]"; exit 1; }
command -v bcalm >/dev/null || echo "WARNING: bcalm not on PATH (bcalm runs will fail)"
command -v minimap2 >/dev/null || echo "WARNING: minimap2 not on PATH (minimap2 runs will fail)"

export OMP_PROC_BIND=true OMP_PLACES=cores
OUT=tool_scaling.csv
TMP=tool_scaling_tmp
mkdir -p $TMP
echo "tool,threads,seconds" > $OUT
cat "$READS" "$REF" > /dev/null          # warm the file cache

# build the minimap2 index once, and time it separately (index building is a serial-ish step)
s=$(date +%s.%N)
minimap2 -x sr -t 1 -d $TMP/ref.mmi "$REF" 2> /dev/null
e=$(date +%s.%N)
echo "minimap2_index,1,$(echo "$e - $s" | bc -l)" >> $OUT
echo "index built"

for rep in $(seq "$REP"); do
  echo "=== repetition $rep of $REP ==="
  for T in $THREADS; do
    # BCALM2: k=31, -abundance-min 2 (7x data uses min abundance 2). Comment previously said 3; mismatch with the code fixed here.
    s=$(date +%s.%N)
    ( cd $TMP && bcalm -in "../$READS" -kmer-size 31 -abundance-min 2 \
        -nb-cores "$T" -out bc_T"$T" > /dev/null 2>&1 )
    e=$(date +%s.%N)
    echo "bcalm,$T,$(echo "$e - $s" | bc -l)" >> $OUT
    rm -f $TMP/bc_T"$T"* $TMP/trashme* 2>/dev/null || true

    # minimap2 short-read mapping against the prebuilt index (mapping time only)
    s=$(date +%s.%N)
    minimap2 -x sr -N 20 -t "$T" $TMP/ref.mmi "$READS" > /dev/null 2>&1
    e=$(date +%s.%N)
    echo "minimap2_map,$T,$(echo "$e - $s" | bc -l)" >> $OUT
    echo "  T=$T done"
  done
done
echo "wrote $OUT"
python3 - <<'EOF'
import pandas as pd
d = pd.read_csv("tool_scaling.csv")
m = d[d.tool != "minimap2_index"].groupby(["tool", "threads"]).seconds.median().reset_index()
for tool, g in m.groupby("tool"):
    t1 = g[g.threads == g.threads.min()].seconds.iloc[0]
    g = g.assign(speedup=t1 / g.seconds, efficiency=t1 / g.seconds / g.threads)
    print("\n" + tool); print(g.round(2).to_string(index=False))
EOF
