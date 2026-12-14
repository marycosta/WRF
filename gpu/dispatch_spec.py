"""Routines with HIP ports. Consumed by gpu/tools/gen_dispatch.py.

extra_ints: Fortran integer expressions visible in the module (e.g. 'P_QV') passed as cxi(:).
gpu_if: Fortran logical expression ANDed into gpu_kernel_on (unsupported cases fall back).
resident_post: Fortran statements run after the launcher in resident mode (e.g. diagnostics).
Keys: file, routine, hip (launcher name; None = host-only routine that gets a coherence
fallback dispatcher for resident regions), checks {array: region or 'skip'} with region a
tuple of Fortran 'lo:hi' strings per dimension (locals ie/je/ke = MIN(ite,ide-1) etc.);
arrays not listed are checked over the default its:ie, kts:ke, jts:je.
no_copy_in: INOUT arrays whose input value is not used (only mapped, not copied).
unused: arrays the kernel never touches when gpu_if holds (not copied/acquired/checked).
read_only: INOUT dummies the routine only reads (acquired without marking device-dirty).
overwrite: arrays fully written before read whose host value is dead (caller automatics):
  resident mode skips their upload (acquire write=2, exact mirrors only).
"""
SMALL = 'dyn_em/module_small_step_em.F'
BC = 'share/module_bc.F'
BC_EM = 'dyn_em/module_bc_em.F'
BIG = 'dyn_em/module_big_step_utilities_em.F'
EM = 'dyn_em/module_em.F'
IEVA = 'dyn_em/module_ieva_em.F'
MP_KESSLER = 'phys/module_mp_kessler.F'
MP_WSM6 = 'phys/module_mp_wsm6.F'
RA_SW = 'phys/module_ra_sw.F'
SF_SFCLAYREV = 'phys/module_sf_sfclayrev.F'
SF_SLAB = 'phys/module_sf_slab.F'
GWDO = 'phys/module_bl_gwdo.F'
PBL_YSU = 'phys/module_bl_ysu.F'
NOAH = 'phys/module_sf_noahdrv.F'
DAMP = 'dyn_em/module_damping_em.F'
DIFF = 'dyn_em/module_diffusion_em.F'
ADDT = 'phys/module_physics_addtendc.F'
_DIFF_FLAGS = ['specified', 'nested', 'open_xs', 'open_xe', 'open_ys', 'open_ye', 'periodic_x']
# boundary routines write only the spec_zone strips; check the whole patch incl. staggering
_BDY3 = ('its:ite', 'kts:kte', 'jts:jte')

ADV = 'dyn_em/module_advect_em.F'
# order must match the PBC_* enum in gpu/bc_pbc_ext.hip
_PBC_FLAGS = ['open_xs', 'open_xe', 'open_ys', 'open_ye', 'specified', 'nested', 'polar',
              'periodic_x', 'periodic_y', 'symmetric_xs', 'symmetric_xe', 'symmetric_ys',
              'symmetric_ye']
# order must match make_cfg() in gpu/advect.hip
_ADV_FLAGS = ['periodic_x', 'periodic_y', 'symmetric_xs', 'symmetric_xe', 'symmetric_ys',
              'symmetric_ye', 'open_xs', 'open_xe', 'open_ys', 'open_ye', 'specified', 'nested']
# note: advect_w uses the scalar orders (as in the Fortran)
_ADV_MOM = ('config_flags%h_mom_adv_order == 5 .AND. config_flags%v_mom_adv_order == 3 '
            '.AND. .NOT. config_flags%polar')
# WSM6 module constants (phys/physics_mmm/mp_wsm6.F90, set by mp_wsm6_init); order = WSM6_MAIN_XR_*
_WSM6_XR = ['qc0', 'qck1', 'g6pbr', 'pvtr', 'pacrr', 'precr1', 'precr2', 'roqimax', 'pvts',
            'precs1', 'precs2', 'pidn0r', 'pidn0s', 'pidnc', 'pacrc', 'n0g', 'bvtg', 'pvtg',
            'pacrg', 'precg1', 'precg2', 'pidn0g', 'xlv1', 'pi', 'rslopermax', 'rslopesmax',
            'rslopegmax', 'rsloperbmax', 'rslopesbmax', 'rslopegbmax', 'rsloper2max',
            'rslopes2max', 'rslopeg2max', 'rsloper3max', 'rslopes3max', 'rslopeg3max']
_ADV_SCA = ('config_flags%h_sca_adv_order == 5 .AND. config_flags%v_sca_adv_order == 3 '
            '.AND. .NOT. config_flags%polar')

SPECS = [
    dict(file=SMALL, routine='calc_p_rho', hip='calc_p_rho_hip',
         checks={'ph': ('its:ie', 'kts:ke+1', 'jts:je')}),
    dict(file=SMALL, routine='calc_coef_w', hip='calc_coef_w_hip',
         checks={'a': ('its:ie', '2:kde', 'jts:je'),
                 'alpha': ('its:ie', '2:kde', 'jts:je'),
                 'gamma': ('its:ie', '1:kde', 'jts:je')}),
    dict(file=SMALL, routine='advance_uv', hip='advance_uv_hip',
         config_flags=['nested', 'specified', 'periodic_x', 'open_xs', 'open_xe', 'open_ys',
                       'open_ye', 'symmetric_xs', 'symmetric_xe', 'symmetric_ys',
                       'symmetric_ye', 'polar'],
         checks={'u': ('its:ite', 'kts:ke', 'jts:je'),
                 'v': ('its:ie', 'kts:ke', 'jts:jte')}),
    dict(file=SMALL, routine='advance_mu_t', hip='advance_mu_t_hip',
         config_flags=['periodic_x', 'specified', 'nested'],
         no_copy_in=['uam', 'vam', 'wwam'],
         checks={'uam': 'skip', 'vam': 'skip', 'wwam': 'skip'}),
    dict(file=SMALL, routine='advance_w', hip='advance_w_hip',
         config_flags=['periodic_x', 'specified', 'nested'],
         config_ints=['phi_adv_z', 'damp_opt'],
         config_reals=['dampcoef', 'zdamp'],
         checks={'w': ('its:ie', '1:kte', 'jts:je'),
                 'ph': ('its:ie', '1:kte', 'jts:je')}),
    dict(file=SMALL, routine='sumflux', hip='sumflux_hip',
         checks={'ru_m': ('its:ite', 'kts:kte', 'jts:jte'),
                 'rv_m': ('its:ite', 'kts:kte', 'jts:jte'),
                 'ww_m': ('its:ite', 'kts:kte', 'jts:jte')}),
    dict(file=SMALL, routine='small_step_prep', hip='small_step_prep_hip',
         checks={**{f: ('its:ite', 'kts:ke', 'jts:je') for f in ('u_1', 'u_2', 'u_save')},
                 **{f: ('its:ie', 'kts:ke', 'jts:jte') for f in ('v_1', 'v_2', 'v_save')},
                 **{f: ('its:ie', 'kts:kde', 'jts:je')
                    for f in ('w_1', 'w_2', 'w_save', 'ph_1', 'ph_2', 'ph_save', 'ww_save')},
                 'muus': ('its:ite', 'jts:je'), 'muvs': ('its:ie', 'jts:jte')}),
    dict(file=SMALL, routine='small_step_finish', hip='small_step_finish_hip',
         checks={'v_2': ('its:ie', 'kds:kde-1', 'jts:jte'),
                 'u_2': ('its:ite', 'kds:kde-1', 'jts:je'),
                 't_2': ('its:ie', 'kds:kde-1', 'jts:je'),
                 **{f: ('its:ie', 'kds:kde', 'jts:je') for f in ('w_2', 'ph_2', 'ww')}}),
    dict(file=BC, routine='spec_bdyupdate', hip='spec_bdyupdate_hip',
         config_flags=['periodic_x'], checks={'field': _BDY3}),
    dict(file=BC, routine='zero_grad_bdy', hip='zero_grad_bdy_hip',
         config_flags=['periodic_x'], checks={'field': _BDY3}),
    dict(file=BC_EM, routine='spec_bdyupdate_ph', hip='spec_bdyupdate_ph_hip',
         config_flags=['periodic_x'], checks={'field': _BDY3}),
    # ---- big-step utilities (rk_step_prep) ----
    dict(file=BIG, routine='couple_momentum', hip='couple_momentum_hip',
         checks={'ru': ('its:ite', 'kts:ke', 'jts:je'), 'rv': ('its:ie', 'kts:ke', 'jts:jte'),
                 'rw': ('its:ie', 'kts:kte', 'jts:je')}),
    dict(file=BIG, routine='calc_mu_uv', hip='calc_mu_uv_hip',
         config_flags=['periodic_x', 'periodic_y'],
         checks={'muu': ('its:ite', 'jts:je'), 'muv': ('its:ie', 'jts:jte')}),
    dict(file=BIG, routine='calc_alt', hip='calc_alt_hip'),
    dict(file=BIG, routine='calc_php', hip='calc_php_hip'),
    dict(file=BIG, routine='calculate_full', hip='calculate_full_hip',
         checks={'rfield': ('its-1:ie', 'kts:ke', 'jts-1:je')}),
    dict(file=BIG, routine='calc_ww_cp', hip='calc_ww_cp_hip',
         checks={'ww': ('its:ite', 'kts:kte', 'jts:je')}),
    dict(file=BIG, routine='calc_cq', hip='calc_cq_hip',
         checks={'cqu': ('its:ite', 'kts:ke', 'jts:je'), 'cqv': ('its:ie', 'kts:ke', 'jts:jte'),
                 'cqw': ('its:ie', 'kts+1:ke', 'jts:je')}),
    dict(file=BIG, routine='calc_p_rho_phi', hip='calc_p_rho_phi_hip', extra_ints=['P_QV'],
         checks={'ph': ('its:ie', 'kts:ke+1', 'jts:je')}),
    dict(file=BIG, routine='zero_tend', hip='zero_tend_hip',
         checks={'tendency': ('its:ite', 'kts:kte', 'jts:jte')}),
    dict(file=BIG, routine='zero_tend2d', hip='zero_tend2d_hip',
         checks={'tendency': ('its:ite', 'jts:jte')}),
    dict(file=BIG, routine='pg_buoy_w', hip='pg_buoy_w_hip',
         checks={'rw_tend': ('its:ie', '2:kde', 'jts:je'), 'cqw': ('its:ie', '2:kde-1', 'jts:je')}),
    dict(file=BIG, routine='diagnose_w', hip='diagnose_w_hip',
         checks={'w': ('its:ie', '1:kte', 'jts:je')}),
    dict(file=BIG, routine='horizontal_pressure_gradient', hip='horizontal_pressure_gradient_hip',
         config_flags=['specified', 'nested', 'open_xs', 'open_xe', 'open_ys', 'open_ye', 'polar',
                       'periodic_x'],
         checks={'ru_tend': ('its:ite', 'kts:ke', 'jts:je'),
                 'rv_tend': ('its:ie', 'kts:ke', 'jts:jte')}),
    dict(file=BIG, routine='coriolis', hip='coriolis_hip',
         config_flags=['specified', 'nested', 'open_xs', 'open_xe', 'open_ys', 'open_ye', 'polar',
                       'periodic_x'],
         checks={'ru_tend': ('its:ite', 'kts:ke', 'jts:je'),
                 'rv_tend': ('its:ie', 'kts:ke', 'jts:jte')}),
    # ---- module_em ----
    dict(file=EM, routine='rk_addtend_dry', hip='rk_addtend_dry_hip',
         checks={**{f: ('its:ite', 'kts:kte-1', 'jts:je') for f in ('ru_tend', 'ru_tendf')},
                 **{f: ('its:ie', 'kts:kte-1', 'jts:jte') for f in ('rv_tend', 'rv_tendf')},
                 **{f: ('its:ie', 'kts:kte', 'jts:je')
                    for f in ('rw_tend', 'rw_tendf', 'ph_tend', 'ph_tendf')},
                 **{f: ('its:ie', 'kts:kte-1', 'jts:je') for f in ('t_tend', 't_tendf')}}),
    # ---- advection (h_order 5 / v_order 3 only; other orders and polar stay on the CPU) ----
    *[dict(file=ADV, routine=r, hip=r + '_hip', config_flags=_ADV_FLAGS, gpu_if=g, checks=ck)
      for r, g, ck in (
          ('advect_u', _ADV_MOM, {'tendency': ('its:ite', 'kts:ke', 'jts:je')}),
          ('advect_v', _ADV_MOM, {'tendency': ('its:ie', 'kts:ke', 'jts:jte')}),
          ('advect_w', _ADV_SCA, {'tendency': ('its:ie', 'kts:kte', 'jts:je')}),
          ('advect_scalar', _ADV_SCA, {}),
          ('advect_scalar_pd', _ADV_SCA, {}))],
    dict(file=BIG, routine='rhs_ph', hip='rhs_ph_hip',
         config_flags=['specified', 'nested', 'open_xs', 'open_xe', 'open_ys', 'open_ye'],
         config_ints=['phi_adv_z', 'h_sca_adv_order'],
         gpu_if='config_flags%h_sca_adv_order >= 5 .AND. config_flags%h_sca_adv_order <= 6',
         checks={'ph_tend': ('its:ie', 'kts:kde', 'jts:je')}),
    dict(file=BIG, routine='w_damp', hip='w_damp_hip',
         config_ints=['w_damping', 'zadvect_implicit'], config_reals=['w_crit_cfl'],
         gpu_if='.NOT. config_flags%polar',
         resident_post=['CALL w_damp_hip_report( config_flags )'],
         checks={'rw_tend': ('its:ie', '2:kde-1', 'jts:je')}),
    dict(file=BIG, routine='curvature', hip='curvature_hip',
         config_flags=['specified', 'nested', 'open_xs', 'open_xe', 'open_ys', 'open_ye', 'polar',
                       'periodic_x'],
         config_ints=['map_proj'],
         checks={'ru_tend': ('its:ite', 'kts:ke', 'jts:je'),
                 'rv_tend': ('its:ie', 'kts:ke', 'jts:jte')}),
    dict(file=BIG, routine='rk_rayleigh_damp', hip='rk_rayleigh_damp_hip',
         checks={'ru_tendf': ('its:ite', 'kts:ke', 'jts:je'),
                 'rv_tendf': ('its:ie', 'kts:ke', 'jts:jte'),
                 'rw_tendf': ('its:ie', 'kts:kte', 'jts:je'),
                 't_tendf': ('its:ie', 'kts:ke', 'jts:je')}),
    dict(file=EM, routine='rk_update_scalar_pd', hip='rk_update_scalar_pd_hip',
         config_flags=['nested', 'specified', 'periodic_x']),
    dict(file=EM, routine='q_diabatic_add', hip='q_diabatic_add_hip', extra_ints=['P_QV', 'P_QC']),
    # diagnostics_driver update_phys_fields (after_all_rk_steps) on the device (region_end defer)
    dict(file=EM, routine='update_th_phy_m_t0', hip='update_th_phy_m_t0_hip',
         checks={'th_phy_m_t0': ('its:ie', 'kts:ke', 'jts:je')}),
    dict(file=EM, routine='q_diabatic_subtr', hip='q_diabatic_subtr_hip', extra_ints=['P_QV', 'P_QC']),
    dict(file=BC, routine='relax_bdytend_core', hip='relax_bdytend_core_hip',
         config_flags=['periodic_x'], checks={'field_tend': _BDY3}),
    dict(file=BC, routine='spec_bdy_final', hip='spec_bdy_final_hip',
         config_flags=['periodic_x'], checks={'field': _BDY3}),
    dict(file=BC_EM, routine='set_w_surface', hip='set_w_surface_hip',
         config_flags=['periodic_x', 'periodic_y'],
         checks={'w': ('its:ie', '1:1', 'jts:je')}),
    dict(file=BC, routine='spec_bdytend', hip='spec_bdytend_hip',
         config_flags=['periodic_x'], checks={'field_tend': _BDY3}),
    dict(file=BC, routine='flow_dep_bdy', hip='flow_dep_bdy_hip',
         config_flags=['periodic_x'], checks={'field': _BDY3}),
    dict(file=BC_EM, routine='mass_weight', hip='mass_weight_hip',
         checks={'rfield': ('its:ite', 'kts:kte', 'jts:jte')}),
    # ---- physics ----
    dict(file=MP_KESSLER, routine='kessler', 
         resident_post=['CALL gpu_release_args   ! args may be driver temporaries'], hip='kessler_hip',
         checks={**{f: ('its:ite', 'kts:kte', 'jts:jte') for f in ('t', 'qv', 'qc', 'qr')},
                 'rainnc': ('its:ite', 'jts:jte'), 'rainncv': ('its:ite', 'jts:jte')}),
    dict(file=MP_WSM6, routine='wsm6_main', hip='wsm6_main_hip', extra_reals=_WSM6_XR,
         # the radar-reflectivity diagnostic (history steps only) stays on the host
         gpu_if='.NOT. (diagflag .AND. do_radar_ref == 1)',
         # microphysics_driver passes solve_em fields straight through (no driver
         # temporaries for WSM6), so no host sync is needed after the kernel
         resident_post=["errmsg = 'mp_wsm6_run OK'", 'errflg = 0'],
         checks={**{f: ('its:ite', 'kts:kte', 'jts:jte') for f in
                    ('th', 'q', 'qc', 'qr', 'qi', 'qs', 'qg', 're_cloud', 're_ice', 're_snow')},
                 **{f: ('its:ite', 'jts:jte') for f in
                    ('rain', 'rainncv', 'sr', 'snow', 'snowncv', 'graupel', 'graupelncv')},
                 'refl_10cm': 'skip'}),
    dict(file=RA_SW, routine='swrad', 
         resident_post=['CALL gpu_release_args   ! args may be driver temporaries'], hip='swrad_hip', extra_reals=['cssca'],
         checks={'rthraten': ('its:ite', 'kts:kte', 'jts:jte'), 'gsw': ('its:ite', 'jts:jte')}),
    dict(file=SF_SFCLAYREV, routine='sfclayrev', hip='sfclayrev_hip',
         gpu_if='.NOT. kim_tofd',
         resident_post=["errmsg = 'sf_sfclayrev_run OK'", 'CALL gpu_release_args   ! args may be driver temporaries'],
         checks={f: ('its:ite', 'jts:jte') for f in ['lh', 'u10', 'v10', 'th2', 't2', 'q2', 'regime', 'hfx', 'qfx', 'qsfc', 'mol', 'rmol', 'gz1oz0', 'wspd', 'br', 'psim', 'psih', 'fm', 'fh', 'znt', 'zol', 'ust', 'cpm', 'chs2', 'cqs2', 'chs', 'flhc', 'flqc', 'qgh', 'ustm', 'ck', 'cka', 'cd', 'cda']}),
    dict(file=SF_SLAB, routine='slab', 
         resident_post=['CALL gpu_release_args   ! args may be driver temporaries'], hip='slab_hip',
         checks={**{f: ('its:ite', 'jts:jte') for f in
                    ('hfx', 'qfx', 'lh', 'capg', 'tsk', 'qsfc', 'chklowq', 'flhc', 'flqc')},
                 'tslb': ('its:ite', '1:num_soil_layers', 'jts:jte')}),
    dict(file=PBL_YSU, routine='ysu', hip='ysu_hip',
         gpu_if='.NOT. flag_bep',
         resident_post=["errmsg = 'bl_ysu_run OK'", 'CALL gpu_release_args   ! args may be driver temporaries'],
         checks={**{f: ('its:ite', 'kts:kte', 'jts:jte') for f in ['rublten', 'rvblten', 'rthblten', 'rqvblten', 'rqcblten', 'rqiblten', 'exch_h', 'exch_m']},
                 **{f: ('its:ite', 'jts:jte') for f in ['wstar', 'delta', 'u10', 'v10', 'hpbl']},
                 'kpbl2d': 'skip'}),
    # Gravity-wave drag (gwd_opt=1): module_bl_gwdo wrapper + physics_mmm bl_gwdo_run, one thread per column.
    dict(file=GWDO, routine='gwdo', hip='gwdo_hip',
         resident_post=["errmsg = 'bl_gwdo_run OK'", 'CALL gpu_release_args   ! args may be driver temporaries'],
         checks={**{f: ('its:ite', 'kts:kte', 'jts:jte') for f in ['rublten', 'rvblten', 'dtaux3d', 'dtauy3d']},
                 **{f: ('its:ite', 'jts:jte') for f in ['dusfcg', 'dvsfcg']}}),
    # driver glue before sfclay / YSU (wind copy + frame/ocean currents, PSFC, PBL tendency zeroing)
    dict(file=SF_SFCLAYREV, routine='sfc_uv_prep', hip='sfc_uv_prep_hip',
         overwrite=['u_phytmp', 'v_phytmp']),
    dict(file=PBL_YSU, routine='pbl_uv_prep', hip='pbl_uv_prep_hip',
         overwrite=['u_phytmp', 'v_phytmp'],
         checks={f: ('its:ie', 'kts:ke+1', 'jts:je') for f in
                 ['rthblten', 'rublten', 'rvblten', 'rqvblten', 'rqcblten', 'rqiblten']}),
    # Noah LSM (sf_surface_physics=2): non-urban, non-FASDAS, non-UA path of lsm (noah_lsm_tile).
    # Glacial points (SFLX_GLACIAL) and num_soil_layers /= 4 fall back to the host.
    dict(file=NOAH, routine='noah_lsm_tile', hip='noah_lsm_tile_hip',
         gpu_if='.NOT. has_glacial .AND. num_soil_layers == 4',
         resident_post=['CALL gpu_release_args   ! args may be driver temporaries'],
         checks={**{f: ('its:ite', 'jts:jte') for f in
                    ('tsk', 'hfx', 'qfx', 'lh', 'grdflx', 'smstav', 'smstot', 'sfcrunoff',
                     'udrunoff', 'albedo', 'albbck', 'znt', 'z0', 'emiss', 'snowc', 'qsfc',
                     'snow', 'canwat', 'chs2', 'chklowq', 'lai', 'snowh', 'snotime', 'acsnom',
                     'acsnow', 'snopcx', 'potevp', 'rib', 'noahres', 'flx4_2d', 'fvb_2d',
                     'fbur_2d', 'fgsn_2d', 'rc2', 'xlai2')},
                 **{f: ('its:ite', '1:num_soil_layers', 'jts:jte') for f in
                    ('smois', 'tslb', 'sh2o', 'smcrel')}}),
    # ---- first_rk_step_part2: physics tendency coupling + diff_opt=2 diffusion (km_opt=4) ----
    dict(file=EM, routine='calculate_phy_tend', hip='calculate_phy_tend_hip',
         extra_ints=['P_QV', 'P_QC', 'P_QI'],
         config_ints=['ra_lw_physics', 'ra_sw_physics', 'bl_pbl_physics'],
         gpu_if=('config_flags%cu_physics == 0 .AND. config_flags%shcu_physics == 0 .AND. '
                 'config_flags%grid_fdda == 0 .AND. config_flags%iau == 0 .AND. '
                 'num_scalar < PARAM_FIRST_SCALAR .AND. num_tracer < PARAM_FIRST_SCALAR'),
         unused=['muu', 'muv', 'rucuten', 'rvcuten', 'rthcuten', 'rqvcuten', 'rqccuten', 'rqrcuten',
                 'rqicuten', 'rqscuten', 'rushten', 'rvshten', 'rthshten', 'rqvshten', 'rqcshten',
                 'rqrshten', 'rqishten', 'rqsshten', 'rqgshten', 'rundgdten', 'rvndgdten',
                 'rthndgdten', 'rqvndgdten', 'rmundgdten', 'ruiauten', 'rviauten', 'rthiauten',
                 'rqviauten', 'rqciauten', 'rqriauten', 'rqiiauten', 'rqsiauten', 'rqgiauten',
                 'rmuiauten', 'rphiauten', 'u_iau', 'v_iau', 't_iau', 'ph_iau', 'mu_iau', 'qv_iau',
                 'qc_iau', 'qr_iau', 'qs_iau', 'qi_iau', 'qg_iau', 'scalar', 'scalar_tend',
                 'tracer', 'tracer_tend'],
         checks={f: _BDY3 for f in ('rthraten', 'rublten', 'rvblten', 'rthblten', 'rqvblten',
                                    'rqcblten', 'rqiblten')}),
    *[dict(file=ADDT, routine=r, hip=r + '_hip',
           config_flags=['specified', 'nested', 'periodic_x'], checks={'lvar': _BDY3})
      for r in ('add_a2a', 'add_a2a_ph', 'add_a2c_u', 'add_a2c_v')],
    dict(file=BIG, routine='conv_t_tendf_to_moist', hip='conv_t_tendf_to_moist_hip',
         checks={'t_tendf': _BDY3}),
    # phy_prep_part2: decouple radiation + PBL tendencies (divide by column mass) before
    # the time-split microphysics; cumulus/shallow-cu/FDDA cases fall back to the host
    dict(file=BIG, routine='phy_prep_part2', hip='phy_prep_part2_hip',
         extra_ints=['P_QV', 'P_QC', 'P_QI'],
         config_ints=['ra_lw_physics', 'ra_sw_physics', 'bl_pbl_physics'],
         gpu_if=('config_flags%cu_physics == 0 .AND. config_flags%shcu_physics == 0 .AND. '
                 'config_flags%grid_fdda == 0'),
         unused=['muu', 'muv', 'c1f', 'c2f', 'rucuten', 'rvcuten', 'rthcuten', 'rqvcuten',
                 'rqccuten', 'rqrcuten', 'rqicuten', 'rqscuten', 'rushten', 'rvshten', 'rthshten',
                 'rqvshten', 'rqcshten', 'rqrshten', 'rqishten', 'rqsshten', 'rqgshten',
                 'rthften', 'rqvften', 'rundgdten', 'rvndgdten', 'rthndgdten', 'rphndgdten',
                 'rqvndgdten', 'rmundgdten', 't_new', 'th_phy', 'qv'],
         checks={**{f: 'skip' for f in ('rucuten', 'rvcuten', 'rthcuten', 'rqvcuten',
                 'rqccuten', 'rqrcuten', 'rqicuten', 'rqscuten', 'rushten', 'rvshten', 'rthshten',
                 'rqvshten', 'rqcshten', 'rqrshten', 'rqishten', 'rqsshten', 'rqgshten',
                 'rthften', 'rqvften', 'rundgdten', 'rvndgdten', 'rthndgdten', 'rphndgdten',
                 'rqvndgdten', 'rmundgdten', 'th_phy')}}),
    # microphysics glue around microphysics_driver in solve_em (pointwise)
    dict(file=BIG, routine='moist_physics_prep_em', hip='moist_physics_prep_em_hip',
         extra_ints=['P_QV'], config_ints=['use_theta_m'],
         unused=['t_old'], read_only=['t_new'],
         checks={'t_old': 'skip', 'z_at_w': ('its:ie', 'kts:kte', 'jts:je'),
                 'dz8w': ('its:ie', 'kts:kte', 'jts:je'),
                 'p8w': ('its:ie', 'kts:kde', 'jts:je')}),
    dict(file=BIG, routine='moist_physics_finish_em', hip='moist_physics_finish_em_hip',
         extra_ints=['P_QV'], config_ints=['use_theta_m', 'no_mp_heating'],
         config_reals=['mp_tend_lim'], unused=['mut', 't_old'],
         read_only=['th_phy'], checks={'mut': 'skip', 't_old': 'skip'}),
    # phy_prep: diagnostics for the physics drivers (first_rk_step_part1), pointwise per column
    dict(file=BIG, routine='phy_prep', hip='phy_prep_hip',
         extra_ints=['P_QV'], config_ints=['use_theta_m'],
         unused=['muu', 'muv', 'c1f', 'c2f', 'znw'],
         checks={'muu': 'skip', 'muv': 'skip',
                 'z_at_w': ('its:ie', 'kts:kte', 'jts:je'),
                 'dz8w': ('its:ie', 'kts:kte', 'jts:je'),
                 'p_hyd_w': ('its:ie', 'kts:kte', 'jts:je'),
                 'p8w': ('its:ie', 'kts:kde', 'jts:je'),
                 't8w': ('its:ie', 'kts:kde', 'jts:je')}),
    dict(file=DIFF, routine='compute_diff_metrics', hip='compute_diff_metrics_hip',
         config_flags=['periodic_x', 'periodic_y'],
         checks={f: _BDY3 for f in ('z', 'rdz', 'rdzw', 'zx', 'zy')}),
    dict(file=DIFF, routine='cal_deform_and_div', hip='cal_deform_and_div_hip',
         config_flags=['mix_full_fields', 'nested', 'open_xe', 'open_xs', 'open_ye', 'open_ys',
                       'periodic_x', 'periodic_y', 'polar', 'specified'],
         gpu_if='config_flags%sfs_opt == 0 .AND. .NOT. config_flags%periodic_y', unused=['nba_rij'],
         checks={f: _BDY3 for f in ('div', 'defor11', 'defor22', 'defor33', 'defor12',
                                    'defor13', 'defor23')}),
    dict(file=DIFF, routine='calculate_N2', hip='calculate_n2_hip',
         config_flags=_DIFF_FLAGS, extra_ints=['P_QV', 'P_QC', 'P_QI'], read_only=['moist'],
         checks={'bn2': _BDY3}),
    dict(file=DIFF, routine='smag2d_km', hip='smag2d_km_hip',
         config_flags=_DIFF_FLAGS, config_ints=['diff_opt'], config_reals=['c_s'],
         checks={f: _BDY3 for f in ('xkmh', 'xkmv', 'xkhh', 'xkhv')}),
    *[dict(file=DIFF, routine=r, hip=r + '_hip', config_flags=_DIFF_FLAGS,
           gpu_if='config_flags%sfs_opt == 0 .AND. config_flags%m_opt == 0', unused=['nba_mij'],
           checks={'tendency': _BDY3})
      for r in ('horizontal_diffusion_u_2', 'horizontal_diffusion_v_2', 'horizontal_diffusion_w_2')],
    dict(file=DIFF, routine='horizontal_diffusion_s', hip='horizontal_diffusion_s_hip',
         config_flags=_DIFF_FLAGS, checks={'tendency': _BDY3}),
    # km_opt=2 (TKE, isotropic 0/1; km_opt=5 stays on the host) and km_opt=3 (3D Smagorinsky):
    # gpu/diffusion_km_ext.hip
    dict(file=DIFF, routine='tke_km', hip='tke_km_hip', config_flags=_DIFF_FLAGS,
         config_ints=['km_opt', 'isfflx', 'diff_opt', 'bl_pbl_physics'],
         config_reals=['c_k', 'tke_drag_coefficient', 'tke_heat_flux'],
         gpu_if='config_flags%km_opt == 2',
         unused=['hpbl', 'dlk', 'xkmv_meso', 'defor11', 'defor22', 'defor12', 'zx', 'zy'],
         checks={**{f: _BDY3 for f in ('xkmh', 'xkmv', 'xkhh', 'xkhv')}, 'xkmv_meso': 'skip'}),
    dict(file=DIFF, routine='smag_km', hip='smag_km_hip', config_flags=_DIFF_FLAGS,
         config_reals=['c_s'], unused=['div'],
         checks={f: _BDY3 for f in ('xkmh', 'xkmv', 'xkhh', 'xkhv')}),
    # host-only diffusion paths not used by diff_opt=2/km_opt=4 with a PBL scheme
    *[dict(file=DIFF, routine=r, hip=None)
      for r in ('isotropic_km', 'cal_dampkm', 'vertical_diffusion_2',
                'vertical_diffusion_implicit', 'tke_rhs', 'cal_helicity', 'nonlocal_flux',
                'free_atmos_length', 'meso_length_scale')],
    # ---- host-only (not yet ported): coherence fallback in resident regions ----
    dict(file=BC, routine='set_physical_bc2d', hip='set_physical_bc2d_full_hip',   # gpu/bc_pbc_ext.hip: all branches
         config_flags=_PBC_FLAGS,
         checks={'dat': 'skip'}),
    dict(file=BC, routine='set_physical_bc3d', hip='set_physical_bc3d_full_hip',   # gpu/bc_pbc_ext.hip: all branches
         config_flags=_PBC_FLAGS,
         checks={'dat': 'skip'}),
    dict(file=BIG, routine='calc_mu_uv_1', hip='calc_mu_uv_1_hip', config_flags=['periodic_x', 'periodic_y'],
         checks={'muu': 'skip', 'muv': 'skip'}),
    # host-only routines called inside the RK-step residency region (rk_tendency, rk_scalar_tend,
    # RK loop): fallbacks keep host/device coherent until they are ported
    # diff_opt=1 horizontal diffusion: gpu/diffusion_hd1_ext.hip
    dict(file=BIG, routine='horizontal_diffusion', hip='horizontal_diffusion_hip',
         config_flags=_DIFF_FLAGS + ['polar'], checks={'tendency': _BDY3}),
    dict(file=BIG, routine='horizontal_diffusion_3dmp', hip=None),
    dict(file=BIG, routine='vertical_diffusion', hip=None),
    dict(file=BIG, routine='vertical_diffusion_u', hip=None),
    dict(file=BIG, routine='vertical_diffusion_v', hip=None),
    dict(file=BIG, routine='vertical_diffusion_3dmp', hip=None),
    dict(file=BIG, routine='vertical_diffusion_mp', hip=None),
    dict(file=BIG, routine='sixth_order_diffusion', hip=None),
    dict(file=BIG, routine='set_tend', hip=None),
    dict(file=BIG, routine='theta_relaxation', hip=None),
    dict(file=BIG, routine='perturbation_coriolis', hip=None),
    dict(file=IEVA, routine='calc_mut_new', hip=None),
    # wwE/wwI are automatics of rk_tendency / rk_scalar_tend, first written here
    dict(file=IEVA, routine='ww_split', hip='ww_split_hip', gpu_if='.NOT. CHK_IEVA(config_flags, rk_step)',
         overwrite=['wwe', 'wwi'], checks={'wwe': 'skip', 'wwi': 'skip'}),
    dict(file=IEVA, routine='advect_u_implicit', hip=None),
    dict(file=IEVA, routine='advect_v_implicit', hip=None),
    dict(file=IEVA, routine='advect_w_implicit', hip=None),
    dict(file=IEVA, routine='advect_s_implicit', hip=None),
    dict(file=IEVA, routine='advect_ph_implicit', hip=None),
    dict(file=DAMP, routine='held_suarez_damp', hip=None),
    dict(file=EM, routine='rk_update_scalar', hip='rk_update_scalar_hip',
         config_flags=['nested', 'specified', 'periodic_x'],
         gpu_if='.NOT. PRESENT(advh_t)',
         checks={'scalar_1': 'skip', 'scalar_2': ('its:ie', 'kts:ke', 'jts:je', 'scs:sce')}),
    dict(file=ADV, routine='advect_scalar_mono', hip=None),
    dict(file=ADV, routine='advect_scalar_weno', hip=None),
    dict(file=ADV, routine='advect_scalar_wenopd', hip=None),
    dict(file=ADV, routine='advect_weno_u', hip=None),
    dict(file=ADV, routine='advect_weno_v', hip=None),
    dict(file=ADV, routine='advect_weno_w', hip=None),
    dict(file=EM, routine='bound_tke', hip=None),
    dict(file=EM, routine='bound_qna', hip=None),
    dict(file=BC, routine='flow_dep_bdy_qnn', hip=None),
    dict(file=BC, routine='flow_dep_bdy_fixed_inflow', hip=None),
]

# RRTMG LW (ra_lw_physics=4) is NOT generated from this spec: rrtmg_lw has assumed-shape
# dummies and reads ~140 module tables, so its dispatcher is hand-written (module rrtmg_lw_gpu
# in phys/module_ra_rrtmg_lw.F; kernel gpu/physics_rrtmg_lw.hip, body generated by
# gpu/tools/gen_rrtmg.sh). Kernel name for WRF_GPU_KERNELS: rrtmg_lw. It follows the same
# resident_post convention: CALL gpu_host_sync_all   ! args may be driver temporaries
# RRTMG SW (ra_sw_physics=4) likewise: module rrtmg_sw_gpu in phys/module_ra_rrtmg_sw.F, kernel
# gpu/physics_rrtmg_sw.hip (scratch slot 46), kernel name rrtmg_sw. RRTMG_SWRAD batches only sunlit
# columns, and keeps the CPU path when the WRF-CMAQ (sw_zbbcddir...) or ssib (swvisdir...) outputs
# are present.
