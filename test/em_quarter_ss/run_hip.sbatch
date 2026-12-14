#!/bin/bash
#SBATCH --job-name=wrf-hip-qss
#SBATCH --account=CSC571
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=hip-%j.out
#SBATCH --error=hip-%j.out

# em_quarter_ss com o WRF-HIP: roda wrf.exe em cada modo pedido e compara com diffwrf.
# Uso: sbatch run_hip.sbatch                      (modos: off shadow resident)
#      NP=1 sbatch run_hip.sbatch                 (1 rank: sem troca de halo)
#      MODES="off resident" sbatch run_hip.sbatch
#      WRF_GPU_KERNELS=calc_p_rho sbatch run_hip.sbatch
# 8 ranks/nó, 1 GCD por rank.

set -e
cd "$SLURM_SUBMIT_DIR"
source /lustre/orion/csc571/scratch/mtcosta/WRF-hip/env_wrf_hip.sh
export OMP_NUM_THREADS=1
export WRF_GPU_KERNELS=${WRF_GPU_KERNELS:-all}
MODES=${MODES:-"off shadow resident"}
NP=${NP:-8}
TAG=${TAG:-}
SRUN="srun -N1 -n $NP -c 7 --gpus-per-task=1 --gpu-bind=closest"

if [ ! -f wrfinput_d01 ]; then
    srun -N1 -n 1 ./ideal.exe
    grep -q "SUCCESS COMPLETE IDEAL" rsl.error.0000 || { echo "ideal.exe falhou"; exit 1; }
fi

for MODE in $MODES; do
    echo "=== wrf.exe WRF_GPU_MODE=$MODE  kernels=$WRF_GPU_KERNELS  $(date)"
    rm -f rsl.* wrfout_d01_*
    WRF_GPU_ALLOW_HOST_FALLBACK=1 WRF_GPU_MODE=$MODE $SRUN ./wrf.exe || true
    grep -h "WRF_HIP" rsl.error.0000 | head -40
    if grep -q "SUCCESS COMPLETE WRF" rsl.error.0000; then echo "WRF SUCCESS ($MODE)"; else echo "WRF FAILED ($MODE)"; tail -30 rsl.error.0000; fi
    grep "Timing for main" rsl.error.0000 | awk '{s+=$(NF-2)} END {print "sum Timing for main:", s, "s"}'
    mkdir -p out_$MODE$TAG && mv rsl.* wrfout_d01_* out_$MODE$TAG/ 2>/dev/null || true
done

# compare each mode against the CPU run
if [ -d out_off ]; then
    for MODE in $MODES; do
        [ "$MODE" = off ] && continue
        f=$(ls out_off/wrfout_d01_* | tail -1); g=out_$MODE$TAG/$(basename $f)
        echo "=== diffwrf off vs $MODE ($(basename $f))"
        ../../external/io_netcdf/diffwrf $f $g | head -40 || true
    done
fi
