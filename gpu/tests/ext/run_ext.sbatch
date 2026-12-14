#!/bin/bash
#SBATCH --job-name=wrf-hip-ext
#SBATCH --account=CSC571
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=ext-%j.out
#SBATCH --error=ext-%j.out
# Standalone tests for the gpu/*_ext.hip kernels (no libwrfgpu.a, no wrf.exe). Build first: make -C gpu/tests/ext
cd "$SLURM_SUBMIT_DIR"
source ../../../env_wrf_hip.sh
ulimit -c 0
rc=0
for t in ${EXT_TESTS:-test_pbc test_km test_hd1}; do
  [ -x build/$t ] || { echo "=== $t: not built"; continue; }
  echo "=== $t"
  srun -n1 --gpus=1 ./build/$t; s=$?; echo "exit status: $s"; [ $s -ne 0 ] && rc=1
done
echo "ALL EXT TESTS: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
