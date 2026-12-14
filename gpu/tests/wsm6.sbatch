#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:05:00 -o wsm6-%j.out -e wsm6-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./test_wsm6; echo "exit status: $?"
