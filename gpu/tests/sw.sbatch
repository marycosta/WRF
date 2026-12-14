#!/bin/bash
#SBATCH --job-name=wrf-hip-sw
#SBATCH --account=CSC571
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=sw-%j.out
#SBATCH --error=sw-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh; ulimit -c 0
export GFORTRAN_CONVERT_UNIT=big_endian  # RRTMG_*_DATA are big-endian (WRF builds with -fconvert=big-endian)
WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./test_rrtmg_sw; echo "exit status: $?"
