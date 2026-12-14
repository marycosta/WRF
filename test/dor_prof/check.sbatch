#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:10:00 -o check-%j.out -e check-%j.out
# copy statistics per sync site (WRF_GPU_STATS=${STATS:-1} WRF_GPU_KEEP_CHECK=1), rank 0, resident 1h
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
export OMP_NUM_THREADS=1 WRF_GPU_MODE=resident WRF_GPU_STATS=${STATS:-1} WRF_GPU_KEEP_CHECK=${KC:-1} WRF_GPU_KC_DETAIL=1
rm -rf rsl.* wrfout*
srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest ./wrf.exe
grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END{print "resident 1h (stats on):", s}'
grep -h "ERROR" rsl.error.* | sed "s/at 0x[0-9a-f]*//" | sort | uniq -c | sort -nr | head -60
grep -h KCDETAIL rsl.error.* | sort | uniq -c | head -20
