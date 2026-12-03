#!/bin/bash
# LibTorch intra-op, CPU, B=1: one process per (setting, round), settings in a
# shuffled order each round. Pinned settings: taskset + OMP_PROC_BIND=true with
# one OpenMP place per listed CPU. CPUs 0-15 = 8 P-cores (pairs 0/1, 2/3, ...
# share a core), 16-19 = 4 E-cores.
cd ~/AlphaZero-Gomoku
D=experiments/data/lab/pin_20261204
declare -A SET=(
  [P1]="1 0"
  [P4]="4 0,2,4,6"
  [E4]="4 16,17,18,19"
  [P8]="8 0,2,4,6,8,10,12,14"
  [P8+HT2]="10 0,1,2,3,4,6,8,10,12,14"
  [P8+E2]="10 0,2,4,6,8,10,12,14,16,17"
  [P8+HT4]="12 0,1,2,3,4,5,6,7,8,10,12,14"
  [P8+E4]="12 0,2,4,6,8,10,12,14,16,17,18,19"
  [free8]="8 -"
  [free10]="10 -"
  [free12]="12 -"
)
ROUNDS=${1:-10}
for r in $(seq 0 $((ROUNDS-1))); do
  for name in $(printf "%s\n" "${!SET[@]}" | shuf); do
    read n cpus <<< "${SET[$name]}"
    out=$D/raw/${name}_r$r.csv
    if [ "$cpus" = "-" ]; then
      ./build/batch_bench model/alpha-zero.pt cpu 1 200 $out $n 1 2>/dev/null
    else
      places=$(echo $cpus | sed "s/\([0-9]\+\)/{\1}/g")
      OMP_PROC_BIND=true OMP_PLACES="$places" taskset -c $cpus \
        ./build/batch_bench model/alpha-zero.pt cpu 1 200 $out $n 1 2>/dev/null
    fi
  done
  echo "round $r done"
done
