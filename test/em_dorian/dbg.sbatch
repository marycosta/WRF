#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:10:00 -o dbg-%j.out -e dbg-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
export OMP_NUM_THREADS=1 WRF_GPU_MODE=resident WRF_GPU_ABORT_DIRTY=1 WRF_GPU_VERBOSE=1
rm -rf dbg; mkdir dbg; rm -f rsl.*
srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest ./wrf.exe || true
mv rsl.* wrfout_d01_* dbg/ 2>/dev/null
