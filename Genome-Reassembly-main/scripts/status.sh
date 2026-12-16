#!/bin/bash
cd /home/kalash/work
echo "== running =="
pgrep -af train_gnn || echo "nothing running"
echo "== finished result files (target: 20) =="
ls gnn_results | wc -l
echo "== last 2 log lines =="
tail -2 log_seeds.txt
echo "== last finished runs =="
grep -E "^\[|^  test" log_seeds.txt | tail -6
echo "== memory =="
free -h | head -3
