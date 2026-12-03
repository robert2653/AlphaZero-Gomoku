Course workstation (hpclogin02 Slurm, partition class_nodes, account pp),
node cmpt053: i5-10500 (12 logical CPUs) + GTX 1060 6GB, driver 570.86.10.
LibTorch = torch 2.6.0+cu124 from the conda env DL_HW (pre-C++11 ABI), built
with CMakeLists.txt here (benchmarks only) at commit 50b3035, Release.
Job script: full.sh (sbatch, --exclusive). RTX 5050 nodes fail with
"no kernel image is available" (cu124 build has no sm_120 code), so only
the GTX 1060 was measured.
batch.csv: batch_bench model/alpha-zero.pt cuda 20 50
kb.csv:    kb_bench gtx1060 20 800 (columns: build,round,config,ms,
           inference_ms,batches,batched_positions,collisions)
