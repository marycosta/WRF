#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:20:00 -o prof-%j.out -e prof-%j.out
cd "$SLURM_SUBMIT_DIR"; source ../../env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
export OMP_NUM_THREADS=1 WRF_GPU_MODE=resident
rm -rf rsl.* wrfout* pr
srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest ./wrf.exe; grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END{print "plain resident 1h:", s}'
rm -f rsl.* wrfout*
srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest bash -c 'if [ $SLURM_PROCID = 0 ]; then rocprofv3 --kernel-trace --memory-copy-trace --stats -d pr -o r0 --output-format csv -- ./wrf.exe; else ./wrf.exe; fi'
grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END{print "profiled 1h:", s}'
WRF_GPU_MODE=off srun -N1 -n 8 -c 7 ./wrf.exe >/dev/null 2>&1; grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END{print "cpu 1h:", s}'
