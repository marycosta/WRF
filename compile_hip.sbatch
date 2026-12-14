#!/bin/bash
#SBATCH --job-name=wrf-hip-build
#SBATCH --account=CSC571
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=01:30:00
#SBATCH --output=build-hip-%j.out
#SBATCH --error=build-hip-%j.out

# Compila o WRF-HIP (GNU + hipcc gfx90a, opção 80) num compute node.
# Antes: ./configure no login node (source env_wrf_hip.sh; NETCDF_classic=1; opção 80).
# Uso: sbatch compile_hip.sbatch [caso]   (padrão: em_quarter_ss)

CASE=${1:-em_quarter_ss}
WRF_DIR=/lustre/orion/csc571/scratch/mtcosta/WRF-hip
cd "$WRF_DIR" || exit 1
source "$WRF_DIR/env_wrf_hip.sh"

if [ "$PE_ENV" != "GNU" ] || [ -z "$NETCDF" ] || [ -z "$ROCM_PATH" ]; then
    echo "ERRO: ambiente errado (PE_ENV=$PE_ENV NETCDF=$NETCDF ROCM_PATH=$ROCM_PATH)"; module list; exit 1
fi
if ! grep -q "Compiler choice: 80" configure.wrf; then
    echo "ERRO: configure.wrf não é a opção 80 (GNU + HIP)"; exit 1
fi

module list
echo "Compilando $CASE em $(hostname) - início: $(date)"
./compile "$CASE" -j 16 > compile.log 2>&1
echo "Fim: $(date)"
grep -n "Error: \|error:\|\] Error [0-9]" compile.log | head -30
ls -la gpu/libwrfgpu.a main/*.exe || { echo "FALHOU: nenhum executável gerado (ver compile.log)"; exit 1; }
