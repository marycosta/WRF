#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:25:00 -o prof_full-%j.out -e prof_full-%j.out
source /lustre/orion/csc571/scratch/mtcosta/WRF-hip/env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
D=/lustre/orion/csc571/scratch/mtcosta/WRF-hip/test/dor_prof; P=$D/profile
run() { R=$P/run_$1; rm -rf $R; mkdir -p $R; cd $R
  for f in $D/*; do b=$(basename $f); case $b in rsl.*|wrfout*|exp|profile|pr|core|*.out|*.sbatch|wrf.exe|perf.data) ;; *) ln -s $f $b;; esac; done
  cp /lustre/orion/csc571/scratch/mtcosta/WRF-hip/main/${PEXE:-wrf_val_halo2.exe} wrf.exe; }
export OMP_NUM_THREADS=1 WRF_GPU_MODE=resident
S="srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest"
tsum() { grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END{print s}'; }
# 1 plain
run plain; /usr/bin/time -f "wall %e" $S ./wrf.exe; echo "plain 1h steps: $(tsum)"
# 2 stats
run stats; WRF_GPU_STATS=1 $S ./wrf.exe >/dev/null 2>&1; echo "stats 1h: $(tsum)"
# 3 rocprofv3 all ranks kernel+hip runtime+memcopy
run rocp; $S bash -c 'rocprofv3 --kernel-trace --hip-runtime-trace --memory-copy-trace --stats -d pr/r$SLURM_PROCID -o r --output-format csv -- ./wrf.exe'
echo "rocprof 1h: $(tsum)"
