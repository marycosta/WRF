#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:15:00 -o cpu56-%j.out -e cpu56-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
export OMP_NUM_THREADS=1 WRF_GPU_MODE=off
for np in 56 8; do rm -f rsl.* wrfout*; srun -N1 -n $np -c 1 --cpu-bind=cores ./wrf.exe >/dev/null 2>&1
grep "Timing for main" rsl.error.0000 | awk -v n=$np '{s+=$(NF-2)} END{print "cpu np=" n " 1h:", s}'; done
