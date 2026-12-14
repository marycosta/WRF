# Ambiente WRF-HIP no Frontier: GNU (Fortran/C host) + hipcc (gfx90a) + Cray MPICH GPU-aware
# Pinado na CPE 24.11 (gcc-native/13.2, cray-mpich/8.1.31, rocm/6.2.4) como em ../WRF/env_wrf.sh
module swap PrgEnv-cray PrgEnv-gnu 2>/dev/null || module load PrgEnv-gnu
module load gcc-native/13.2 cray-mpich/8.1.31
module load craype-accel-amd-gfx90a rocm/6.2.4
module load cray-hdf5/1.14.3.3 cray-netcdf/4.9.0.15
export NETCDF=$NETCDF_DIR
export HDF5=$HDF5_DIR
export WRFIO_NCD_LARGE_FILE_SUPPORT=1
export MPICH_GPU_SUPPORT_ENABLED=1
export WRF_GTL_LIB=/opt/cray/pe/mpich/8.1.31/gtl/lib
# /opt/cray/pe/lib64 aponta para a CPE padrão (ROCm 7); usar a GTL da CPE fixada (ROCm 6)
export LD_LIBRARY_PATH=${WRF_GTL_LIB}:${CRAY_LD_LIBRARY_PATH}:${ROCM_PATH}/lib:${LD_LIBRARY_PATH}
