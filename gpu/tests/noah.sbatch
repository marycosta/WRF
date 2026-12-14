#!/bin/bash
#SBATCH --job-name=wrf-hip-noah
#SBATCH --account=CSC571
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=noah-%j.out
#SBATCH --error=noah-%j.out
# Noah LSM shadow test: gating run at the default tolerance, then an informational run that
# prints every field's max |GPU-CPU| (WRF_GPU_TOL=0).
cd "$SLURM_SUBMIT_DIR"
source ../../env_wrf_hip.sh
ulimit -c 0
echo "=== test_noah (shadow, default tol)"
WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./test_noah; echo "exit status: $?"
echo "=== test_noah (shadow, tol=0: all nonzero diffs)"
WRF_GPU_TOL=0 WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./test_noah; echo "exit status: $?"
