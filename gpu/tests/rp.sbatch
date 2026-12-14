#!/bin/bash
#SBATCH --account=CSC571
#SBATCH --nodes=1
#SBATCH --time=00:10:00
#SBATCH --output=rp-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh >/dev/null 2>&1; module load rocprofiler-sdk 2>/dev/null
export GFORTRAN_CONVERT_UNIT=big_endian WRF_RRTMG_TIME=1
for t in test_rrtmg_sw test_rrtmg_lw; do
  rm -rf rp_$t; WRF_GPU_MODE=shadow srun -n1 --gpus=1 rocprofv3 --kernel-trace --stats -d rp_$t -o out -- ./$t > /dev/null 2>&1
  f=$(find rp_$t -name "*kernel_stats.csv" | head -1); head -5 $f | cut -c1-200
done
