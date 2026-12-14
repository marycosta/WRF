#!/bin/bash
#SBATCH -A CSC571 -p batch -N1 -t 00:12:00
# Experiment: resident 1h with STATS=2, KEEP_CHECK, DEVONLY_POISON, SKIP_SYNC=$SKIP, PHYPREP_DL=$DL, exe $EXE
# run dir: exp/run_$TAG (symlinks into dor_prof)
source /lustre/orion/csc571/scratch/mtcosta/WRF-hip/env_wrf_hip.sh >/dev/null 2>&1; ulimit -c 0
D=/lustre/orion/csc571/scratch/mtcosta/WRF-hip/test/dor_prof; R=$D/exp/run_$TAG
rm -rf $R; mkdir -p $R; cd $R
for f in $D/*; do b=$(basename $f); case $b in rsl.*|wrfout*|exp|core|*.out|wrf.exe) ;; *) ln -s $f $b;; esac; done
cp $EXE wrf.exe
export OMP_NUM_THREADS=1 WRF_GPU_MODE=resident WRF_GPU_STATS=${STATS:-2} WRF_GPU_DEVONLY_POISON=1; [ -n "$NOPOISON" ] && unset WRF_GPU_DEVONLY_POISON
[ -n "$KC" ] && export WRF_GPU_KEEP_CHECK=$KC
[ -n "$SKIP" ] && export WRF_GPU_SKIP_SYNC=$SKIP
[ -n "$DL" ] && export WRF_GPU_PHYPREP_DL=$DL
env | grep WRF_GPU
srun -N1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=closest ./wrf.exe
tail -1 rsl.error.0000
grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END{print "resident 1h:", s}'
echo "nan lines:"; grep -il nan rsl.out.* rsl.error.* | head
grep -h "ERROR\|host wrote\|SIGSEGV" rsl.error.* | sed "s/at 0x[0-9a-f]*//" | sort | uniq -c | sort -nr | head -40
grep "stats post_phy_prep\|stats-name post_phy_prep" rsl.error.0000
