#!/bin/bash
#SBATCH --account=CSC571
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=p3-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../../env_wrf_hip.sh >/dev/null 2>&1
export GFORTRAN_CONVERT_UNIT=big_endian WRF_RRTMG_TIME=1
WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./big_lw_p 2>&1 | grep -E "P3PROF|TIME|PASS" | tail -6
