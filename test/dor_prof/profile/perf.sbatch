#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:15:00 -o perf-%j.out -e perf-%j.out
source /lustre/orion/csc571/scratch/mtcosta/WRF-hip/env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
D=/lustre/orion/csc571/scratch/mtcosta/WRF-hip/test/dor_prof; P=$D/profile; R=$P/run_perf
rm -rf $R; mkdir -p $R; cd $R
for f in $D/*; do b=$(basename $f); case $b in rsl.*|wrfout*|exp|profile|pr|core|*.out|*.sbatch|wrf.exe|perf.data) ;; *) ln -s $f $b;; esac; done
cp /lustre/orion/csc571/scratch/mtcosta/WRF-hip/main/wrf_val_rend.exe wrf.exe
export OMP_NUM_THREADS=1 WRF_GPU_MODE=resident
srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest bash -c 'if [ $SLURM_PROCID = 0 -o $SLURM_PROCID = 7 ]; then perf record -F 1999 -g -D 4300 -o perf$SLURM_PROCID.data ./wrf.exe; else ./wrf.exe; fi'
grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END{print "perf 1h:", s}'
for r in 0 7; do echo "#### rank $r dso"; perf report -i perf$r.data --no-children --sort dso --stdio 2>/dev/null | grep -E "^ +[0-9]" | head -15
echo "#### rank $r symbol"; perf report -i perf$r.data --no-children --sort dso,symbol --stdio 2>/dev/null | grep -E "^ +[0-9]" | head -60
echo "#### rank $r children (inclusive) top"; perf report -i perf$r.data --children --sort symbol --stdio -g none 2>/dev/null | grep -E "^ +[0-9]" | head -70; done
