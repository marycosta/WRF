#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:05:00
#SBATCH -o hdiff-%j.out
source ../../env_wrf_hip.sh; ulimit -c 0
WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./test_hdiff
