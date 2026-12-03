#!/bin/bash
#SBATCH -A pp
#SBATCH -p class_nodes
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --gres=gpu:nvidia_geforce_gtx_1060_6gb:1
#SBATCH -t 00:25:00
cd ~/PP_final_bench
D=ws/out/gtx1060_$SLURM_JOB_ID; mkdir -p $D
{ date; hostname; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket"; free -g | sed -n 2p
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader
  echo "libtorch: torch 2.6.0+cu124 (conda env DL_HW), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  git log --oneline -1; md5sum model/alpha-zero.pt; uptime; } > $D/env.txt
./build-ws/batch_bench model/alpha-zero.pt cuda 20 50 $D/batch.csv 2> $D/batch.err
./build-ws/kb_bench gtx1060 20 800 $D/kb.csv
echo done >> $D/env.txt
