#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:40:00 -o cmp-%j.out -e cmp-%j.out
# CPU vs GPU comparison, Dorian 1h. Each run in its own dir cmp/run_<tag>.
# Binaries: TEXE (timers candidate) and BEXE (reference binary).
W=/lustre/orion/csc571/scratch/mtcosta/WRF-hip
source $W/env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
D=$W/test/dor_prof; C=$D/cmp
TEXE=${TEXE:-wrf_cand_timers.exe}; BEXE=${BEXE:-wrf_val_halo2.exe}
export OMP_NUM_THREADS=1
mk() { R=$C/run_$1; rm -rf $R; mkdir -p $R; cd $R
  for f in $D/*; do b=$(basename $f); case $b in rsl.*|wrfout*|exp|profile|cmp|pr|core|*.out|*.sbatch|wrf.exe|perf.data|run_*) ;; *) ln -s $f $b;; esac; done
  cp $W/main/$2 wrf.exe; }
tsum() { grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END{printf "%.3f", s}'; }
G="srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest"
C8="srun -N1 -n 8 -c 7 --cpu-bind=cores"
C56="srun -N1 -n 56 -c 1 --cpu-bind=cores"
go() { tag=$1; exe=$2; launcher=$3; shift 3; mk $tag $exe; s=$(date +%s.%N)
  env "$@" $launcher ./wrf.exe > srun.log 2>&1; e=$(date +%s.%N)
  printf "%-14s %-26s steps=%s wall=%.2f %s\n" $tag $exe "$(tsum)" $(echo "$e - $s" | bc) "$(tail -1 rsl.error.0000 | tr -s ' ')"; }
for rep in 1 2; do
go gpu_base$rep  $BEXE "$G"  WRF_GPU_MODE=resident MPICH_GPU_SUPPORT_ENABLED=1
go gpu_toff$rep  $TEXE "$G"  WRF_GPU_MODE=resident MPICH_GPU_SUPPORT_ENABLED=1
go gpu_tim$rep   $TEXE "$G"  WRF_GPU_MODE=resident MPICH_GPU_SUPPORT_ENABLED=1 WRF_GPU_TIMERS=1
go cpu8_toff$rep $TEXE "$C8" WRF_GPU_MODE=off MPICH_GPU_SUPPORT_ENABLED=0
go cpu8_tim$rep  $TEXE "$C8" WRF_GPU_MODE=off MPICH_GPU_SUPPORT_ENABLED=0 WRF_GPU_TIMERS=1
go cpu56_toff$rep $TEXE "$C56" WRF_GPU_MODE=off MPICH_GPU_SUPPORT_ENABLED=0
go cpu56_tim$rep $TEXE "$C56" WRF_GPU_MODE=off MPICH_GPU_SUPPORT_ENABLED=0 WRF_GPU_TIMERS=1
done
go cpu8_base $BEXE "$C8" WRF_GPU_MODE=off MPICH_GPU_SUPPORT_ENABLED=0
cd $C
for t in gpu_base1 gpu_tim1 cpu56_toff1; do
  echo "=== diffwrf cpu8_toff1 vs $t"
  $W/external/io_netcdf/diffwrf run_cpu8_toff1/wrfout_d01_2019-09-04_12:00:00 run_$t/wrfout_d01_2019-09-04_12:00:00 2>&1 | head -60
done
