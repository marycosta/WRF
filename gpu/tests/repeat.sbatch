#!/bin/bash
#SBATCH --job-name=wrf-hip-rep
#SBATCH --account=CSC571
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=00:15:00
#SBATCH --output=repeat-%j.out
#SBATCH --error=repeat-%j.out
# Repeat a unit test N times to catch intermittent GPU results. Usage: sbatch repeat.sbatch test_big_step 10
cd "$SLURM_SUBMIT_DIR"
source ../../env_wrf_hip.sh >/dev/null 2>&1
ulimit -c 0
T=${1:-test_big_step}; N=${2:-10}
for n in $(seq 1 $N); do
  out=$(WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./$T 2>&1)
  echo "run $n: exit=$? $(echo "$out" | grep -c MISMATCH) mismatches"
  echo "$out" | grep -E "nonfinite |maxdiff |MISMATCH" | head -5
done
