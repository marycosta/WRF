# Standalone shadow-mode unit tests for the HIP kernels (no full WRF build needed).
# Usage (env_wrf_hip.sh loaded):  make -C gpu/tests && srun -n1 --gpus=1 env WRF_GPU_MODE=shadow gpu/tests/test_small_step
W       := ../..
FC      := gfortran
FFLAGS  := -O2 -ffree-line-length-none -fallow-argument-mismatch
CPP     := /lib/cpp -P -nostdinc -traditional-cpp -DWRF_HIP
HIPCC   := hipcc
HIPFLAGS:= --offload-arch=gfx90a -O3 -ffp-contract=off -fPIC -std=c++17 -I$(W)/gpu
LIBS    := -L$(ROCM_PATH)/lib -lamdhip64 -lstdc++
HIPSRC  := $(wildcard $(W)/gpu/*.hip)
HIPOBJ  := $(notdir $(HIPSRC:.hip=.o))

EM_TEST_ROUTINES := rk_update_scalar_pd q_diabatic_add q_diabatic_subtr
all: test_small_step test_bc test_resident test_big_step test_advect test_tend test_mp test_scalar_bdy test_ra test_sfc_pbl test_wsm6 test_noah test_rrtmg_lw test_rrtmg_sw test_gwdo test_diff_metrics test_diff_km test_hdiff test_phys_tend

%.o: $(W)/gpu/%.hip $(W)/gpu/wrf_gpu.h $(W)/gpu/wrf_gpu_protos.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

stubs.f90 module_state_description.F90: gen_stubs.py
	python3 gen_stubs.py
module_state_description.o: module_state_description.F90
	$(CPP) $< > module_state_description.f90 && $(FC) $(FFLAGS) -c module_state_description.f90
stubs.o: stubs.f90 module_state_description.o
	$(FC) $(FFLAGS) -c $<
module_gpu_state.o: $(W)/frame/module_gpu_state.F
	$(CPP) $< > module_gpu_state.f90 && $(FC) $(FFLAGS) -c module_gpu_state.f90
module_small_step_em.o: $(W)/dyn_em/module_small_step_em.F stubs.o module_gpu_state.o
	$(CPP) $< > module_small_step_em.f90 && $(FC) $(FFLAGS) -c module_small_step_em.f90
module_bc.o: $(W)/share/module_bc.F stubs.o module_gpu_state.o
	$(CPP) $< > module_bc.f90 && $(FC) $(FFLAGS) -c module_bc.f90
module_bc_em.o: $(W)/dyn_em/module_bc_em.F module_bc.o
	$(CPP) $< > module_bc_em.f90 && $(FC) $(FFLAGS) -c module_bc_em.f90
test_bc.o: test_bc.F90 module_bc_em.o
	$(FC) $(FFLAGS) -c $<
test_bc: test_bc.o module_bc_em.o module_bc.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
libmassv.o: $(W)/frame/libmassv.F
	$(CPP) -DNATIVE_MASSV $< > libmassv.f90 && $(FC) $(FFLAGS) -c libmassv.f90
module_llxy.o: $(W)/share/module_llxy.F stubs.o
	$(CPP) $< > module_llxy.f90 && $(FC) $(FFLAGS) -c module_llxy.f90
module_big_step_utilities_em.o: $(W)/dyn_em/module_big_step_utilities_em.F stubs.o module_gpu_state.o module_llxy.o
	$(CPP) $< > module_big_step_utilities_em.f90 && $(FC) $(FFLAGS) -c module_big_step_utilities_em.f90
test_big_step.o: test_big_step.F90 module_big_step_utilities_em.o
	$(FC) $(FFLAGS) -c $<
test_big_step: test_big_step.o module_big_step_utilities_em.o module_llxy.o libmassv.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
module_advect_em.o: $(W)/dyn_em/module_advect_em.F module_bc.o stubs.o module_gpu_state.o
	$(CPP) $< > module_advect_em.f90 && $(FC) $(FFLAGS) -c module_advect_em.f90
test_advect.o: test_advect.F90 module_advect_em.o
	$(FC) $(FFLAGS) -c $<
test_advect: test_advect.o module_advect_em.o module_bc.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
test_tend.o: test_tend.F90 module_big_step_utilities_em.o
	$(FC) $(FFLAGS) -c $<
test_tend: test_tend.o module_big_step_utilities_em.o module_llxy.o libmassv.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
module_mp_kessler.o: $(W)/phys/module_mp_kessler.F module_gpu_state.o
	$(CPP) $< > module_mp_kessler.f90 && $(FC) $(FFLAGS) -c module_mp_kessler.f90
test_mp.o: test_mp.F90 module_mp_kessler.o
	$(FC) $(FFLAGS) -c $<
test_mp: test_mp.o module_mp_kessler.o module_gpu_state.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
module_em_test.o: $(W)/dyn_em/module_em.F extract_em.py stubs.o module_gpu_state.o
	python3 extract_em.py $< module_em_test.F $(EM_TEST_ROUTINES) && $(CPP) module_em_test.F > module_em_test.f90 && $(FC) $(FFLAGS) -c module_em_test.f90
test_scalar_bdy.o: test_scalar_bdy.F90 module_em_test.o module_bc_em.o
	$(FC) $(FFLAGS) -c $<
test_scalar_bdy: test_scalar_bdy.o module_em_test.o module_bc_em.o module_bc.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
module_ra_sw.o: $(W)/phys/module_ra_sw.F module_gpu_state.o
	$(CPP) $< > module_ra_sw.f90 && $(FC) $(FFLAGS) -c module_ra_sw.f90
test_ra.o: test_ra.F90 module_ra_sw.o
	$(FC) $(FFLAGS) -c $<
test_ra: test_ra.o module_ra_sw.o module_gpu_state.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
ccpp_kind_types.o: $(W)/phys/ccpp_kind_types.F
	$(CPP) $< > ccpp_kind_types.f90 && $(FC) $(FFLAGS) -c ccpp_kind_types.f90
sf_sfclayrev.o: $(W)/phys/physics_mmm/sf_sfclayrev.F90 ccpp_kind_types.o
	$(CPP) $< > sf_sfclayrev.f90 && $(FC) $(FFLAGS) -c sf_sfclayrev.f90
module_sf_sfclayrev.o: $(W)/phys/module_sf_sfclayrev.F sf_sfclayrev.o module_gpu_state.o
	$(CPP) -DEM_CORE=1 $< > module_sf_sfclayrev.f90 && $(FC) $(FFLAGS) -c module_sf_sfclayrev.f90
module_sf_slab.o: $(W)/phys/module_sf_slab.F module_gpu_state.o
	$(CPP) $< > module_sf_slab.f90 && $(FC) $(FFLAGS) -c module_sf_slab.f90
bl_ysu.o: $(W)/phys/physics_mmm/bl_ysu.F90 ccpp_kind_types.o
	$(CPP) $< > bl_ysu.f90 && $(FC) $(FFLAGS) -c bl_ysu.f90
module_bl_ysu.o: $(W)/phys/module_bl_ysu.F bl_ysu.o module_gpu_state.o
	$(CPP) $< > module_bl_ysu.f90 && $(FC) $(FFLAGS) -c module_bl_ysu.f90
bl_gwdo.o: $(W)/phys/physics_mmm/bl_gwdo.F90 ccpp_kind_types.o
	$(CPP) $< > bl_gwdo.f90 && $(FC) $(FFLAGS) -c bl_gwdo.f90
module_bl_gwdo.o: $(W)/phys/module_bl_gwdo.F bl_gwdo.o module_gpu_state.o
	$(CPP) $< > module_bl_gwdo.f90 && $(FC) $(FFLAGS) -c module_bl_gwdo.f90
test_gwdo.o: test_gwdo.F90 module_bl_gwdo.o
	$(FC) $(FFLAGS) -c $<
test_gwdo: test_gwdo.o module_bl_gwdo.o bl_gwdo.o ccpp_kind_types.o module_gpu_state.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
YSU_OBJS := module_bl_ysu.o bl_ysu.o
YSU_DEF := -DTEST_YSU
SFCPBL_DEPS := module_sf_sfclayrev.o sf_sfclayrev.o ccpp_kind_types.o module_sf_slab.o $(YSU_OBJS)
test_sfc_pbl.o: test_sfc_pbl.F90 $(SFCPBL_DEPS) $(wildcard test_ysu_body.inc)
	$(FC) $(FFLAGS) -cpp $(YSU_DEF) -c $<
test_sfc_pbl: test_sfc_pbl.o $(SFCPBL_DEPS) module_gpu_state.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
test_resident.o: test_resident.F90 module_small_step_em.o
	$(FC) $(FFLAGS) -c $<
test_resident: test_resident.o module_small_step_em.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
test_small_step.o: test_small_step.F90 module_small_step_em.o
	$(FC) $(FFLAGS) -c $<
test_small_step: test_small_step.o module_small_step_em.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)

WSM6_OBJS := module_mp_wsm6.o mp_wsm6_effectRad.o mp_wsm6.o mp_radar.o module_libmassv.o ccpp_kind_types.o
module_libmassv.o: $(W)/phys/physics_mmm/module_libmassv.F90 ccpp_kind_types.o
	$(CPP) $< > module_libmassv.f90 && $(FC) $(FFLAGS) -c module_libmassv.f90
mp_radar.o: $(W)/phys/physics_mmm/mp_radar.F90 ccpp_kind_types.o
	$(CPP) $< > mp_radar.f90 && $(FC) $(FFLAGS) -c mp_radar.f90
mp_wsm6.o: $(W)/phys/physics_mmm/mp_wsm6.F90 module_libmassv.o mp_radar.o
	$(CPP) $< > mp_wsm6.f90 && $(FC) $(FFLAGS) -c mp_wsm6.f90
mp_wsm6_effectRad.o: $(W)/phys/physics_mmm/mp_wsm6_effectRad.F90 mp_wsm6.o
	$(CPP) $< > mp_wsm6_effectRad.f90 && $(FC) $(FFLAGS) -c mp_wsm6_effectRad.f90
module_mp_wsm6.o: $(W)/phys/module_mp_wsm6.F mp_wsm6_effectRad.o module_gpu_state.o
	$(CPP) $< > module_mp_wsm6.f90 && $(FC) $(FFLAGS) -c module_mp_wsm6.f90
test_wsm6.o: test_wsm6.F90 module_mp_wsm6.o
	$(FC) $(FFLAGS) -c $<
test_wsm6: test_wsm6.o $(WSM6_OBJS) module_gpu_state.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)

NOAH_OBJS := noah_test_drv.o module_sf_noahlsm_glacial_only.o module_sf_noahlsm.o
module_sf_noahlsm.o: $(W)/phys/module_sf_noahlsm.F stubs.o
	$(CPP) $< > module_sf_noahlsm.f90 && $(FC) $(FFLAGS) -c module_sf_noahlsm.f90
module_sf_noahlsm_glacial_only.o: $(W)/phys/module_sf_noahlsm_glacial_only.F module_sf_noahlsm.o
	$(CPP) $< > module_sf_noahlsm_glacial_only.f90 && $(FC) $(FFLAGS) -c module_sf_noahlsm_glacial_only.f90
noah_test_drv.o: $(W)/phys/module_sf_noahdrv.F extract_noah.py module_sf_noahlsm_glacial_only.o module_gpu_state.o
	python3 extract_noah.py $< noah_test_drv.F && $(CPP) noah_test_drv.F > noah_test_drv.f90 && $(FC) $(FFLAGS) -c noah_test_drv.f90
test_noah.o: test_noah.F90 $(NOAH_OBJS)
	$(FC) $(FFLAGS) -c $<
test_noah: test_noah.o $(NOAH_OBJS) module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)

RRTMG_DEFS := -DEM_CORE=1 -DWRF_CHEM=0 -DHWRF=0 -DIWORDSIZE=4 -DDWORDSIZE=8 -DRWORDSIZE=4 -DLWORDSIZE=4
module_ra_clWRF_support.o: $(W)/phys/module_ra_clWRF_support.F stubs.o
	$(CPP) $(RRTMG_DEFS) $< > module_ra_clWRF_support.f90 && $(FC) $(FFLAGS) -c module_ra_clWRF_support.f90
module_ra_rrtmg_lw.o: $(W)/phys/module_ra_rrtmg_lw.F $(W)/gpu/rrtmg_lw_upload.inc $(W)/gpu/rrtmg_lw_upload_exec.inc module_ra_clWRF_support.o module_gpu_state.o stubs.o
	$(CPP) $(RRTMG_DEFS) $< > module_ra_rrtmg_lw.f90 && $(FC) $(FFLAGS) -c module_ra_rrtmg_lw.f90
physics_rrtmg_lw.o: $(W)/gpu/rrtmg_lw_gen.inc
test_rrtmg_lw.o: test_rrtmg_lw.F90 module_ra_rrtmg_lw.o
	$(FC) $(FFLAGS) -c $<
test_rrtmg_lw: test_rrtmg_lw.o module_ra_rrtmg_lw.o module_ra_clWRF_support.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)

complex_number_module.o: $(W)/phys/complex_number_module.F
	$(CPP) $(RRTMG_DEFS) $< > complex_number_module.f90 && $(FC) $(FFLAGS) -c complex_number_module.f90
module_ra_rrtmg_aero_optical_util_cmaq.o: $(W)/phys/module_ra_rrtmg_aero_optical_util_cmaq.F complex_number_module.o
	$(CPP) $(RRTMG_DEFS) $< > module_ra_rrtmg_aero_optical_util_cmaq.f90 && $(FC) $(FFLAGS) -c module_ra_rrtmg_aero_optical_util_cmaq.f90
module_ra_rrtmg_sw.o: $(W)/phys/module_ra_rrtmg_sw.F module_ra_rrtmg_lw.o $(W)/gpu/rrtmg_sw_upload.inc $(W)/gpu/rrtmg_sw_upload_exec.inc module_ra_rrtmg_aero_optical_util_cmaq.o module_ra_clWRF_support.o module_gpu_state.o stubs.o
	$(CPP) $(RRTMG_DEFS) $< > module_ra_rrtmg_sw.f90 && $(FC) $(FFLAGS) -c module_ra_rrtmg_sw.f90
physics_rrtmg_sw.o: $(W)/gpu/rrtmg_sw_gen.inc
test_rrtmg_sw.o: test_rrtmg_sw.F90 module_ra_rrtmg_sw.o
	$(FC) $(FFLAGS) -c $<
test_rrtmg_sw: test_rrtmg_sw.o module_ra_rrtmg_sw.o module_ra_rrtmg_lw.o module_ra_rrtmg_aero_optical_util_cmaq.o complex_number_module.o module_ra_clWRF_support.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)

clean:
	rm -f *.o *.mod test_gwdo bl_gwdo.f90 test_noah test_rrtmg_lw test_rrtmg_sw noah_test_drv.F test_sfc_pbl ccpp_kind_types.f90 sf_sfclayrev.f90 bl_ysu.f90 test_small_step test_bc test_resident test_big_step test_advect test_tend test_mp test_scalar_bdy test_ra test_wsm6 module_libmassv.f90 mp_radar.f90 mp_wsm6.f90 mp_wsm6_effectRad.f90 module_state_description.F90 module_*.f90 stubs.f90 libmassv.f90

# ---- first_rk_step_part2 diffusion (diff_opt=2, km_opt=4) and physics-tendency kernels ----
module_diffusion_em.o: $(W)/dyn_em/module_diffusion_em.F module_bc.o module_big_step_utilities_em.o stubs.o module_gpu_state.o
	$(CPP) $< > module_diffusion_em.f90 && $(FC) $(FFLAGS) -c module_diffusion_em.f90
DIFF_DEPS := module_diffusion_em.o module_bc.o module_big_step_utilities_em.o module_llxy.o libmassv.o module_gpu_state.o stubs.o module_state_description.o
test_diff_metrics.o: test_diff_metrics.F90 module_diffusion_em.o
	$(FC) $(FFLAGS) -c $<
test_diff_metrics: test_diff_metrics.o $(DIFF_DEPS) $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
test_diff_km.o: test_diff_km.F90 module_diffusion_em.o
	$(FC) $(FFLAGS) -c $<
test_diff_km: test_diff_km.o $(DIFF_DEPS) $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
test_hdiff.o: test_hdiff.F90 module_diffusion_em.o
	$(FC) $(FFLAGS) -c $<
test_hdiff: test_hdiff.o $(DIFF_DEPS) $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
module_addt_test.o: $(W)/phys/module_physics_addtendc.F extract_em.py stubs.o module_gpu_state.o
	python3 extract_em.py $< module_addt_test.F add_a2a add_a2a_ph add_a2c_u add_a2c_v && sed -i 's/MODULE module_em_test/MODULE module_addt_test/I' module_addt_test.F && $(CPP) module_addt_test.F > module_addt_test.f90 && $(FC) $(FFLAGS) -c module_addt_test.f90
module_em_ptend.o: $(W)/dyn_em/module_em.F extract_em.py stubs.o module_gpu_state.o
	python3 extract_em.py $< module_em_ptend.F calculate_phy_tend && sed -i 's/MODULE module_em_test/MODULE module_em_ptend/I' module_em_ptend.F && $(CPP) module_em_ptend.F > module_em_ptend.f90 && $(FC) $(FFLAGS) -c module_em_ptend.f90
test_phys_tend.o: test_phys_tend.F90 module_addt_test.o module_em_ptend.o module_big_step_utilities_em.o
	$(FC) $(FFLAGS) -c $<
test_phys_tend: test_phys_tend.o module_addt_test.o module_em_ptend.o module_big_step_utilities_em.o module_llxy.o libmassv.o module_gpu_state.o stubs.o module_state_description.o $(HIPOBJ)
	$(FC) -o $@ $^ $(LIBS)
