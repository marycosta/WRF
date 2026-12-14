#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:05:00 -J diffm -o diffm-%j.out
source ../../env_wrf_hip.sh; ulimit -c 0
WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./test_diff_metrics
