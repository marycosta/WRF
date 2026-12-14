#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:15:00 -o perf-%j.out -e perf-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
export OMP_NUM_THREADS=1 WRF_GPU_MODE=resident
rm -f rsl.* wrfout* perf.data
srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest bash -c 'if [ $SLURM_PROCID = 0 ]; then perf record -F 499 -g -o perf.data ./wrf.exe; else ./wrf.exe; fi'
perf report -i perf.data --no-children --sort symbol --stdio 2>/dev/null | grep -E "^ +[0-9]" | head -45
