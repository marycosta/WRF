#!/bin/bash
#SBATCH --job-name=wrf-hip-gpar
#SBATCH --account=CSC571
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=00:10:00
#SBATCH --output=gpar-%j.out
#SBATCH --error=gpar-%j.out
# A/B of the RRTMG kernels: g-point-parallel (default) vs one-thread-per-column (WRF_RRTMG_SERIAL)
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh; ulimit -c 0
export GFORTRAN_CONVERT_UNIT=big_endian WRF_RRTMG_TIME=1
for t in ${TESTS:-test_rrtmg_sw test_rrtmg_lw}; do
  for m in gpar serial; do
    echo "=== $t $m"
    if [ $m = serial ]; then export WRF_RRTMG_SERIAL=1; else unset WRF_RRTMG_SERIAL; fi
    WRF_GPU_MODE=shadow srun -n1 --gpus=1 ./$t > $t.$m.log 2>&1; echo "exit status: $?"
    grep WRF_RRTMG_TIME $t.$m.log | awk '{n++; s+=$(NF-1)} END {print n" calls, total "s" ms"}'
    grep WRF_RRTMG_TIME $t.$m.log | sort | uniq -c | sort -rn | head -3
    grep -E "PASS|FAIL|over 1e-4" $t.$m.log
  done
  grep -v WRF_RRTMG_TIME $t.gpar.log > a.tmp; grep -v WRF_RRTMG_TIME $t.serial.log > b.tmp
  cmp -s a.tmp b.tmp && echo "$t: gpar and serial test output identical" || { echo "$t: outputs differ"; diff a.tmp b.tmp | head -20; }
done
