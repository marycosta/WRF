#!/bin/bash
#SBATCH --account=CSC571
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=p-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../../env_wrf_hip.sh >/dev/null 2>&1
export GFORTRAN_CONVERT_UNIT=big_endian WRF_RRTMG_TIME=1
for t in test_rrtmg_sw test_rrtmg_lw; do WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./$t 2>&1 | grep -E "RRTMG_|PASS|FAIL" | tail -8; done
