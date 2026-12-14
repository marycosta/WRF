# Standalone unit tests for the gpu/*_ext.hip kernels (independent of the main build).
# Reference = routines extracted from the pristine CPU tree ../WRF (see extract.py).
# Usage: source env_wrf_hip.sh; make -C gpu/tests/ext ; sbatch gpu/tests/ext/run_ext.sbatch
W       := ../../..
REF     := $(W)/../WRF
B       := build
FC      := gfortran
FFLAGS  := -O2 -ffree-line-length-none -fallow-argument-mismatch -J$(B) -I$(B)
CPP     := /lib/cpp -P -nostdinc -traditional-cpp
HIPCC   := hipcc
HIPFLAGS:= --offload-arch=gfx90a -O3 -ffp-contract=off -fPIC -std=c++17 -I$(W)/gpu
LIBS    := -L$(ROCM_PATH)/lib -lamdhip64 -lstdc++

all: $(B)/test_pbc $(B)/test_km $(B)/test_hd1

$(B)/%.o: %.F90
	$(FC) $(FFLAGS) -c $< -o $@
$(B)/%.o: $(W)/gpu/%.hip $(W)/gpu/wrf_gpu.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@
$(B)/test_drv.o: test_drv.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

$(B)/ref_bc.F90: $(REF)/share/module_bc.F extract.py ref_bc_hdr.inc
	python3 extract.py $< $(B)/ref_bc.F ref_bc ref_bc_hdr.inc set_physical_bc2d set_physical_bc3d && $(CPP) $(B)/ref_bc.F > $@
$(B)/ref_bc.o: $(B)/ref_bc.F90 $(B)/ext_config.o
	$(FC) $(FFLAGS) -c $< -o $@
$(B)/test_pbc.o: test_pbc.F90 $(B)/ref_bc.o $(B)/ext_util.o
$(B)/test_pbc: $(B)/test_pbc.o $(B)/ref_bc.o $(B)/ext_config.o $(B)/ext_util.o $(B)/bc_pbc_ext.o $(B)/test_drv.o
	$(FC) -o $@ $^ $(LIBS)

$(B)/ref_km.F90: $(REF)/dyn_em/module_diffusion_em.F extract.py ref_km_hdr.inc
	python3 extract.py $< $(B)/ref_km.F ref_km ref_km_hdr.inc tke_km smag_km calc_l_scale pthl pu && $(CPP) $(B)/ref_km.F > $@
$(B)/ref_km.o: $(B)/ref_km.F90 $(B)/ext_config.o
	$(FC) $(FFLAGS) -c $< -o $@
$(B)/test_km.o: test_km.F90 $(B)/ref_km.o $(B)/ext_util.o
$(B)/test_km: $(B)/test_km.o $(B)/ref_km.o $(B)/ext_config.o $(B)/ext_util.o $(B)/diffusion_km_ext.o $(B)/bc_pbc_ext.o $(B)/test_drv.o
	$(FC) -o $@ $^ $(LIBS)

$(B)/ref_hd1.F90: $(REF)/dyn_em/module_big_step_utilities_em.F extract.py ref_hd1_hdr.inc
	python3 extract.py $< $(B)/ref_hd1.F ref_hd1 ref_hd1_hdr.inc horizontal_diffusion && $(CPP) $(B)/ref_hd1.F > $@
$(B)/ref_hd1.o: $(B)/ref_hd1.F90 $(B)/ext_config.o
	$(FC) $(FFLAGS) -c $< -o $@
$(B)/test_hd1.o: test_hd1.F90 $(B)/ref_hd1.o $(B)/ext_util.o
$(B)/test_hd1: $(B)/test_hd1.o $(B)/ref_hd1.o $(B)/ext_config.o $(B)/ext_util.o $(B)/diffusion_hd1_ext.o $(B)/bc_pbc_ext.o $(B)/test_drv.o
	$(FC) -o $@ $^ $(LIBS)

clean:
	rm -rf $(B)/*
