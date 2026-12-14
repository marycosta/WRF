
!WRF:MODEL_LAYER:DYNAMICS
!

MODULE module_em

#ifdef WRF_HIP
   USE module_gpu_state, ONLY: gpu_forget_r, gpu_drop_r
#endif
   USE module_model_constants
   
   USE module_advect_em, only: advect_u, advect_v, advect_w, advect_scalar, advect_scalar_pd, advect_scalar_mono, &
        advect_weno_u, advect_weno_v, advect_weno_w, advect_scalar_weno,  advect_scalar_wenopd
   
   USE module_big_step_utilities_em, only: grid_config_rec_type, calculate_full, couple_momentum, calc_mu_uv, calc_mu_uv_1, &
        calc_ww_cp, calc_cq, calc_alt, calc_php, set_tend, rhs_ph, horizontal_pressure_gradient, pg_buoy_w, w_damp, &
        perturbation_coriolis, coriolis, curvature, horizontal_diffusion, horizontal_diffusion_3dmp, &
        vertical_diffusion_u, vertical_diffusion_v, vertical_diffusion, vertical_diffusion_3dmp, sixth_order_diffusion, & 
        rk_rayleigh_damp, theta_relaxation, vertical_diffusion_mp, zero_tend, zero_tend2d

  USE module_ieva_em, only: advect_u_implicit, advect_v_implicit, advect_w_implicit, advect_s_implicit, advect_ph_implicit, &
                            chk_ieva, ww_split, calc_mut_new
  USE module_state_description, only: param_first_scalar, p_qr, p_qv, p_qc, p_qg, p_qi, p_qs, tiedtkescheme,ntiedtkescheme, heldsuarez, &
        positivedef, gdscheme, g3scheme, gflscheme, kfetascheme, mskfscheme, monotonic, wenopd_scalar, weno_scalar, weno_mom

   USE module_damping_em, only: held_suarez_damp

   USE module_dm

   USE module_llxy

   USE module_domain, ONLY : domain, get_ijk_from_grid

   USE module_configure, ONLY: grid_config_rec_type, model_config_rec, model_to_grid_config_rec

CONTAINS

!------------------------------------------------------------------------

SUBROUTINE rk_step_prep  ( config_flags, rk_step,           &
                           u, v, w, t, ph, mu,              &
                           c1h, c2h, c1f, c2f, moist,       &
                           ru, rv, rw, ww, php, alt,        &
                           muu, muv,                        &
                           mub, mut, phb, pb, p, al, alb,   &
                           cqu, cqv, cqw,                   &
                           msfux, msfuy,                    &
                           msfvx, msfvx_inv, msfvy,         &
                           msftx, msfty,                    &
                           fnm, fnp, dnw, rdx, rdy,         &
                           n_moist,                         &
                           ids, ide, jds, jde, kds, kde,    &
                           ims, ime, jms, jme, kms, kme,    &
                           its, ite, jts, jte, kts, kte    )

   IMPLICIT NONE


   !  Input data.

   TYPE(grid_config_rec_type   ) ,   INTENT(IN   ) :: config_flags

   INTEGER ,       INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                    ims, ime, jms, jme, kms, kme, &
                                    its, ite, jts, jte, kts, kte

   INTEGER ,       INTENT(IN   ) :: n_moist, rk_step

   REAL ,          INTENT(IN   ) :: rdx, rdy

   REAL , DIMENSION(  ims:ime , kms:kme, jms:jme ) ,                      &
                                               INTENT(IN   ) ::  u,       &
                                                                 v,       &
                                                                 w,       &
                                                                 t,       &
                                                                 ph,      &
                                                                 phb,     &
                                                                 pb,      &
                                                                 al,      &
                                                                 alb

   REAL , DIMENSION( ims:ime , kms:kme , jms:jme  ) ,                     &
                                               INTENT(  OUT) ::  ru,      &
                                                                 rv,      &
                                                                 rw,      &
                                                                 ww,      &
                                                                 php,     &
                                                                 cqu,     &
                                                                 cqv,     &
                                                                 cqw,     &
                                                                 alt

   REAL , DIMENSION(  ims:ime , kms:kme, jms:jme ) ,                      &
                                               INTENT(IN   ) ::  p
                                                                 



   REAL , DIMENSION( ims:ime, kms:kme, jms:jme, n_moist ), INTENT(   IN) :: &
                                                           moist

   REAL , DIMENSION( ims:ime , jms:jme ) ,    INTENT(IN   ) :: msftx,     &
                                                               msfty,     &
                                                               msfux,     &
                                                               msfuy,     &
                                                               msfvx,     &
                                                               msfvx_inv, &
                                                               msfvy,     &
                                                               mu,        &
                                                               mub

   REAL , DIMENSION( ims:ime , jms:jme ) ,    INTENT(  OUT) :: muu,    &
                                                               muv,    &
                                                               mut

   REAL , DIMENSION( kms:kme ) ,    INTENT(IN   ) :: fnm, fnp, dnw
   REAL , DIMENSION( kms:kme ) ,    INTENT(IN   ) :: c1h, c2h, c1f, c2f

   integer :: k


!<DESCRIPTION>
!
!  rk_step_prep prepares a number of diagnostic quantities
!  in preperation for a Runge-Kutta timestep.  subroutines called
!  by rk_step_prep calculate
!
!  (1) total column dry air mass (mut, call to calculate_full)
!
!  (2) total column dry air mass at u and v points
!      (muu, muv, call to calculate_mu_uv)
!
!  (3) mass-coupled velocities for advection
!      (ru, rv, and rw, call to couple_momentum)
!
!  (4) omega (call to calc_ww_cp)
!
!  (5) moisture coefficients (cqu, cqv, cqw, call to calc_cq)
!
!  (6) inverse density (alt, call to calc_alt)
!
!  (7) geopotential at pressure points (php, call to calc_php)
!
!</DESCRIPTION>

   CALL calculate_full( mut, mub, mu,             &
                        ids, ide, jds, jde, 1, 2, &
                        ims, ime, jms, jme, 1, 1, &
                        its, ite, jts, jte, 1, 1 )

   CALL calc_mu_uv ( config_flags,                  &
                     mu, mub, muu, muv,             &
                     ids, ide, jds, jde, kds, kde,  &
                     ims, ime, jms, jme, kms, kme,  &
                     its, ite, jts, jte, kts, kte  )

   CALL couple_momentum( muu, ru, u, msfuy,             &
                         muv, rv, v, msfvx, msfvx_inv,  &
                         mut, rw, w, msfty,             &
                         c1h, c2h, c1f, c2f,            &
                         ids, ide, jds, jde, kds, kde,  &
                         ims, ime, jms, jme, kms, kme,  &
                         its, ite, jts, jte, kts, kte  )

!  new call, couples V with mu, also has correct map factors.  WCS, 3 june 2001
   CALL calc_ww_cp ( u, v, mu, mub, c1h, c2h, ww,     &
                     rdx, rdy, msftx, msfty,          &
                     msfux, msfuy, msfvx, msfvx_inv,  &
                     msfvy, dnw,                      &
                     ids, ide, jds, jde, kds, kde,    &
                     ims, ime, jms, jme, kms, kme,    &
                     its, ite, jts, jte, kts, kte    )

   CALL calc_cq ( moist, cqu, cqv, cqw, n_moist, &
                  ids, ide, jds, jde, kds, kde,  &
                  ims, ime, jms, jme, kms, kme,  &
                  its, ite, jts, jte, kts, kte  )

   CALL calc_alt ( alt, al, alb,                 &
                   ids, ide, jds, jde, kds, kde, &
                   ims, ime, jms, jme, kms, kme, &
                   its, ite, jts, jte, kts, kte )

   CALL calc_php ( php, ph, phb,                 &
                   ids, ide, jds, jde, kds, kde, &
                   ims, ime, jms, jme, kms, kme, &
                   its, ite, jts, jte, kts, kte )

END SUBROUTINE rk_step_prep

!-------------------------------------------------------------------------------

SUBROUTINE rk_tendency ( config_flags, rk_step,                           &
                         ru_tend, rv_tend, rw_tend, ph_tend, t_tend,      &
                         ru_tendf, rv_tendf, rw_tendf, ph_tendf, t_tendf, &
                         mu_tend, u_save, v_save, w_save, ph_save,        &
                         t_save, mu_save, RTHFTEN,                        &
                         ru, rv, rw, ww, wwE, wwI,                        &
                         u, v, w, t, ph,                                  &
                         u_old, v_old, w_old, t_old, ph_old,              &
                         h_diabatic, phb,t_init,                          &
                         mu_old, mu, mut, muu, muv, mub,                  &
                         c1h, c2h, c1f, c2f,                              &
                         al, ht, alt, p, pb, php, cqu, cqv, cqw,          &
                         u_base, v_base, t_base, qv_base, z_base,         &
                         msfux, msfuy, msfvx, msfvx_inv,                  &
                         msfvy, msftx, msfty,                             &
                         clat, f, e, sina, cosa,                          &
                         fnm, fnp, rdn, rdnw,                             &
                         dt, rdx, rdy, khdif, kvdif, xkmhd, xkhh,         &
                         diff_6th_opt, diff_6th_factor,                   &
                         adv_opt,                                         &
                         dampcoef,zdamp,damp_opt,rad_nudge,               &
                         cf1, cf2, cf3, cfn, cfn1, n_moist,               &
                         non_hydrostatic, top_lid,                        &
                         u_frame, v_frame,                                &
                         ids, ide, jds, jde, kds, kde,                    &
                         ims, ime, jms, jme, kms, kme,                    &
                         its, ite, jts, jte, kts, kte,                    &
                         max_vert_cfl, max_horiz_cfl)

   IMPLICIT NONE

   !  Input data.

   TYPE(grid_config_rec_type)    ,           INTENT(IN   ) :: config_flags

   INTEGER ,               INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                            ims, ime, jms, jme, kms, kme, &
                                            its, ite, jts, jte, kts, kte

   LOGICAL ,               INTENT(IN   ) :: non_hydrostatic, top_lid

   INTEGER ,               INTENT(IN   ) :: n_moist, rk_step

   REAL , DIMENSION( ims:ime , kms:kme, jms:jme  ) ,              &
                                        INTENT(IN   ) :: ru,      &
                                                         rv,      &
                                                         rw,      &
                                                         ww,      &
                                                         u,       &
                                                         v,       &
                                                         w,       &
                                                         t,       &
                                                         ph,      &
                                                         u_old,   &
                                                         v_old,   &
                                                         w_old,   &
                                                         t_old,   &
                                                         ph_old,  &
                                                         phb,     &
                                                         al,      &
                                                         alt,     &
                                                         p,       &
                                                         pb,      &
                                                         php,     &
                                                         cqu,     &
                                                         cqv,     &
                                                         t_init,  &
                                                         xkmhd,   &
                                                         xkhh,    &
                                                         h_diabatic

   REAL , DIMENSION( ims:ime , kms:kme, jms:jme  ) ,              &
                                        INTENT(OUT  ) :: ru_tend, &
                                                         rv_tend, &
                                                         rw_tend, &
                                                         t_tend,  &
                                                         ph_tend, &
                                                         RTHFTEN, &
                                                          u_save, &
                                                          v_save, &
                                                          w_save, &
                                                         ph_save, &
                                                          t_save

   REAL , DIMENSION( ims:ime , kms:kme, jms:jme  ) ,               &
                                        INTENT(INOUT) :: ru_tendf, &
                                                         rv_tendf, &
                                                         rw_tendf, &
                                                         t_tendf,  &
                                                         ph_tendf, &
                                                         cqw

   REAL , DIMENSION( ims:ime , jms:jme ) ,         INTENT(  OUT) :: mu_tend, &
                                                                    mu_save

   REAL , DIMENSION( ims:ime , jms:jme ) ,         INTENT(IN   ) :: msfux,   &
                                                                    msfuy,   &
                                                                    msfvx,   &
                                                                    msfvx_inv,   &
                                                                    msfvy,   &
                                                                    msftx,   &
                                                                    msfty,   &
                                                                    clat,    &
                                                                    f,       &
                                                                    e,       &
                                                                    sina,    &
                                                                    cosa,    &
                                                                    mu_old,  &
                                                                    mu,      &
                                                                    mut,     &
                                                                    mub,     &
                                                                    muu,     &
                                                                    muv,     &
                                                                    ht             

   REAL , DIMENSION( kms:kme ) ,                 INTENT(IN   ) :: fnm,     &
                                                                  fnp,     &
                                                                  rdn,     &
                                                                  rdnw,    &
                                                                  u_base,  &
                                                                  v_base,  &
                                                                  t_base,  &
                                                                  qv_base, &
                                                                  z_base,  &
                                                                  c1h,     &
                                                                  c2h,     &
                                                                  c1f,     &
                                                                  c2f

   REAL ,                                      INTENT(IN   ) :: rdx,     &
                                                                rdy,     &
                                                                dt,      &
                                                                u_frame, &
                                                                v_frame, &
                                                                khdif,   &
                                                                kvdif
   INTEGER, INTENT( IN ) :: diff_6th_opt
   REAL,    INTENT( IN ) :: diff_6th_factor
   INTEGER, INTENT( IN ) :: adv_opt

   INTEGER, INTENT( IN ) :: damp_opt, rad_nudge

   REAL, INTENT( IN ) :: zdamp, dampcoef

   REAL, INTENT( OUT ) :: max_horiz_cfl
   REAL, INTENT( OUT ) :: max_vert_cfl

   REAL    :: kdift, khdq, kvdq, cfn, cfn1, cf1, cf2, cf3
   INTEGER :: i,j,k
   INTEGER :: time_step
   INTEGER :: rk_order
   REAL    :: dt_step

! IEVA declarations
   REAL , DIMENSION( ims:ime, kms:kme, jms:jme ) :: wwE, wwI  
   REAL , DIMENSION( ims:ime , jms:jme )         :: mut_old, mut_new                                                              
   REAL , DIMENSION( ims:ime , jms:jme )         :: muu_old, muu_new                                                              
   REAL , DIMENSION( ims:ime , jms:jme )         :: muv_old, muv_new                                                              
   LOGICAL                                       :: ieva
   
!<DESCRIPTION>
!
!  rk_tendency computes the large-timestep tendency terms in the
!  momentum, thermodynamic (theta), and geopotential equations.  
!  These terms include:
!
!  (1) advection (for u, v, w, theta - calls to advect_u, advect_v,
!                 advect_w, and advact_scalar).
!
!  (2) geopotential equation terms (advection and "gw" - call to rhs_ph).
!
!  (3) buoyancy term in vertical momentum equation (call to pg_buoy_w).
!
!  (4) Coriolis and curvature terms in u,v,w momentum equations
!      (calls to subroutines coriolis, curvature)
!
!  (5) 3D diffusion on coordinate surfaces.
!
!</DESCRIPTION>

   CALL zero_tend ( ru_tend,                      &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( rv_tend,                      &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( rw_tend,                      &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( t_tend,                       &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( ph_tend,                      &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( u_save,                       &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( v_save,                       &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( w_save,                       &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( ph_save,                       &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend ( t_save,                       &
                    ids, ide, jds, jde, kds, kde, &
                    ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte )

   CALL zero_tend2d( mu_tend,                  &
                    ids, ide, jds, jde, 1, 1, &
                    ims, ime, jms, jme, 1, 1, &
                    its, ite, jts, jte, 1, 1 )

   CALL zero_tend2d( mu_save,                  &
                    ids, ide, jds, jde, 1, 1, &
                    ims, ime, jms, jme, 1, 1, &
                    its, ite, jts, jte, 1, 1 )

   CALL nl_get_time_step ( 1, time_step )

   rk_order = config_flags%rk_ord
   dt_step  = dt / (rk_order - rk_step + 1)   ! needed for calculations using sub-rk step

                        
! Code for splitting vertical velocity into ex/im parts

   CALL WW_SPLIT(wwE, wwI,                         &
                 u,  v,  ww,                       &
                 mut, rdnw, msfty,                 &
                 c1f, c2f,                         &
                 rdx, rdy, msfux, msfuy,           &
                 msfvx, msfvy, dt,                 &
                 config_flags, rk_step,            &
                 ids, ide, jds, jde, kds, kde,     &
                 ims, ime, jms, jme, kms, kme,     &
                 its, ite, jts, jte, kts, kte )              

! IEVA ON/OFF
   
   ieva = CHK_IEVA( config_flags, rk_step ) 

   IF( ieva ) THEN
   
! Need an estimate of the mut at the original ('n') time level...

   CALL calculate_full( mut_old,  mub, mu_old,     &
                        ids, ide, jds, jde, 1, 2,  &
                        ims, ime, jms, jme, 1, 1,  &
                        its, ite, jts, jte, 1, 1 )

! Estimate new temporary column mass
                        
   CALL calc_mut_new ( u, v, c1h, c2h,                      &
                       mut_old, muu, muv, mut_new,          &
                       dt, rdx, rdy, msftx, msfty,          &
                       msfux, msfuy, msfvx, msfvx_inv,      &
                       msfvy, rdnw,                         &
                       ids, ide, jds, jde, kds, kde,        &
                       ims, ime, jms, jme, kms, kme,        &
                       its, ite, jts, jte, kts, kte    )
                         
! Create staggered mass values for u and v points

   CALL calc_mu_uv_1 ( config_flags,                 &
                       mut_old, muu_old, muv_old,    &
                       ids, ide, jds, jde, kds, kde, &
                       ims, ime, jms, jme, kms, kme, &
                       its, ite, jts, jte, kts, kte )
                      
   CALL calc_mu_uv_1 ( config_flags,                 &
                       mut_new, muu_new, muv_new,    &
                       ids, ide, jds, jde, kds, kde, &
                       ims, ime, jms, jme, kms, kme, &
                       its, ite, jts, jte, kts, kte )

   ENDIF

! Okay do normal advection now....using the wwE array

   IF( (rk_step == rk_order) .and. ( adv_opt == WENO_MOM ) ) THEN

     CALL advect_weno_u ( u, u , ru_tend, ru, rv, wwE,  &
                          c1h, c2h,                     &
                          mut, time_step, config_flags, &
                          msfux, msfuy, msfvx, msfvy,   &
                          msftx, msfty,                 &
                          fnm, fnp, rdx, rdy, rdnw,     &
                          ids, ide, jds, jde, kds, kde, &
                          ims, ime, jms, jme, kms, kme, &
                          its, ite, jts, jte, kts, kte )

   ELSE

     CALL advect_u ( u, u , ru_tend, ru, rv, wwE,  &
                     c1h, c2h,                     &
                     mut, time_step, config_flags, &
                     msfux, msfuy, msfvx, msfvy,   &
                     msftx, msfty,                 &
                     fnm, fnp, rdx, rdy, rdnw,     &
                     ids, ide, jds, jde, kds, kde, &
                     ims, ime, jms, jme, kms, kme, &
                     its, ite, jts, jte, kts, kte )
   ENDIF

   IF( ieva ) THEN

     CALL advect_u_implicit ( u, u_old, ru_tend, ru, rv, wwI,  &
                              c1h, c2h,                        &
                              muu_old, muu, muu_new,           &
                              config_flags,                    &
                              msfux, msfuy, msfvx, msfvy,      &
                              msftx, msfty,                    &
                              fnm, fnp,                        &
                              dt_step,                         &
                              rdx, rdy, rdnw,                  &
                              ids, ide, jds, jde, kds, kde,    &
                              ims, ime, jms, jme, kms, kme,    &
                              its, ite, jts, jte, kts, kte )
   ENDIF

   IF( (rk_step == rk_order) .and. ( adv_opt == WENO_MOM ) ) THEN

      CALL advect_weno_v ( v, v , rv_tend, ru, rv, wwE,  &
                           c1h, c2h,                     &
                           mut, time_step, config_flags, &
                           msfux, msfuy, msfvx, msfvy,   &
                           msftx, msfty,                 &
                           fnm, fnp, rdx, rdy, rdnw,     &
                           ids, ide, jds, jde, kds, kde, &
                           ims, ime, jms, jme, kms, kme, &
                           its, ite, jts, jte, kts, kte )

   ELSE

     CALL advect_v ( v, v , rv_tend, ru, rv, wwE,  &
                     c1h, c2h,                     &
                     mut, time_step, config_flags, &
                     msfux, msfuy, msfvx, msfvy,   &
                     msftx, msfty,                 &
                     fnm, fnp, rdx, rdy, rdnw,     &
                     ids, ide, jds, jde, kds, kde, &
                     ims, ime, jms, jme, kms, kme, &
                     its, ite, jts, jte, kts, kte )
   ENDIF

   IF( ieva ) THEN
     
     CALL advect_v_implicit ( v, v_old, rv_tend, ru, rv, wwI,  &
                              c1h, c2h,                        &
                              muv_old, muv, muv_new,           &
                              config_flags,                    &
                              msfux, msfuy, msfvx, msfvy,      &
                              msftx, msfty,                    &
                              fnm, fnp,                        &
                              dt_step,                         &
                              rdx, rdy, rdnw,                  &
                              ids, ide, jds, jde, kds, kde,    &
                              ims, ime, jms, jme, kms, kme,    &
                              its, ite, jts, jte, kts, kte )
   ENDIF

   IF (non_hydrostatic) THEN

     IF( (rk_step == rk_order) .and. ( adv_opt == WENO_MOM ) ) THEN

       CALL advect_weno_w ( w, w, rw_tend, ru, rv, wwE,   &
                            c1h, c2h,                     &
                            mut, time_step, config_flags, &
                            msfux, msfuy, msfvx, msfvy,   &
                            msftx, msfty,                 &
                            fnm, fnp, rdx, rdy, rdn,      &
                            ids, ide, jds, jde, kds, kde, &
                            ims, ime, jms, jme, kms, kme, &
                            its, ite, jts, jte, kts, kte )

     ELSE
     
       CALL advect_w ( w, w, rw_tend, ru, rv, wwE,   &
                       c1h, c2h,                     &
                       mut, time_step, config_flags, &
                       msfux, msfuy, msfvx, msfvy,   &
                       msftx, msfty,                 &
                       fnm, fnp, rdx, rdy, rdn,      &
                       ids, ide, jds, jde, kds, kde, &
                       ims, ime, jms, jme, kms, kme, &
                       its, ite, jts, jte, kts, kte )
     ENDIF

   ENDIF  ! non-hydrostatic

!  theta flux divergence

! 11/2016 ERM: Use WENO for theta flux on 3rd RK step if using WENO_SCALAR or WENOPD_SCALAR
! to be consistent with other scalar fluxes
   IF(  ( config_flags%scalar_adv_opt == WENO_SCALAR      &
     .or. config_flags%scalar_adv_opt == WENOPD_SCALAR    &
     .or. config_flags%moist_adv_opt == WENO_SCALAR       &
     .or. config_flags%moist_adv_opt == WENOPD_SCALAR )   &
     .and. (rk_step == rk_order) ) THEN
     
! also use weno for monotonic scalar option so that the h_ and z_tendency arrays are not needed

     CALL advect_scalar_weno ( t, t, t_tend, ru, rv, wwE,     &
                               c1h, c2h, mut, time_step,      &
                               config_flags,                  &
                               msfux, msfuy, msfvx, msfvy,    &
                               msftx, msfty, fnm, fnp,        &
                               rdx, rdy, rdnw,                &
                               ids, ide, jds, jde, kds, kde,  &
                               ims, ime, jms, jme, kms, kme,  &
                               its, ite, jts, jte, kts, kte  )
   ELSE

     CALL advect_scalar ( t, t, t_tend, ru, rv, wwE,    &
                          c1h, c2h,                     &
                          mut, time_step, config_flags, &
                          msfux, msfuy, msfvx, msfvy,   &
                          msftx, msfty, fnm, fnp,       &
                          rdx, rdy, rdnw,               &
                          ids, ide, jds, jde, kds, kde, &
                          ims, ime, jms, jme, kms, kme, &
                          its, ite, jts, jte, kts, kte )

   ENDIF

   IF( ieva ) THEN
      
     CALL advect_s_implicit ( t, t_old, t_tend, ru, rv, wwI,  &
                              c1h, c2h,                       &
                              mut_old, mut, mut_new,          &
                              config_flags,                   &
                              msfux, msfuy, msfvx, msfvy,     &
                              msftx, msfty,                   &
                              fnm, fnp,                       &
                              dt_step,                        &
                              rdx, rdy, rdnw,                 &
                              ids, ide, jds, jde, kds, kde,   &
                              ims, ime, jms, jme, kms, kme,   &
                              its, ite, jts, jte, kts, kte )

   ENDIF
     
   IF ( config_flags%cu_physics == GDSCHEME  .OR.     &
        config_flags%cu_physics == GFLSCHEME  .OR.    &
        config_flags%cu_physics == G3SCHEME  .OR.     &
        config_flags%cu_physics == NTIEDTKESCHEME )  THEN     ! NTiedtke

     ! theta advection only:

     CALL set_tend( RTHFTEN, t_tend, msfty,          &
                    ids, ide, jds, jde, kds, kde,    &
                    ims, ime, jms, jme, kms, kme,    &
                    its, ite, jts, jte, kts, kte     )

   END IF

   CALL rhs_ph( ph_tend, u, v, wwE, ph, ph, phb, w, &
                mut, muu, muv,                     &
                c1f, c2f,                          &
                fnm, fnp,                          &
                rdnw, cfn, cfn1, rdx, rdy,         &
                msfux, msfuy, msfvx,               &
                msfvx_inv, msfvy,                  &
                msftx, msfty,                      &
                non_hydrostatic,                   &
                config_flags,                      &
                ids, ide, jds, jde, kds, kde,      &
                ims, ime, jms, jme, kms, kme,      &
                its, ite, jts, jte, kts, kte      )

    IF( ieva ) THEN
      
        CALL advect_ph_implicit ( ph, ph_old, ph_tend, phb,       &
                                  ru, rv, wwE, wwI, w,            & 
                                  c1f, c2f,                       &
                                  mut, config_flags,              &
                                  msfux, msfuy, msfvx, msfvy,     &
                                  msftx, msfty,                   &
                                  fnm, fnp,                       &
                                  dt_step,                        &
                                  rdx, rdy, rdnw,                 &
                                  ids, ide, jds, jde, kds, kde,   &
                                  ims, ime, jms, jme, kms, kme,   &
                                  its, ite, jts, jte, kts, kte )

     IF (non_hydrostatic) THEN
      
       CALL advect_w_implicit ( w, w_old, rw_tend,              &
                                ru_tend, rv_tend, ht, wwI,      &
                                ph, ph_old, ph_tend,            &
                                c1f, c2f, cf1, cf2, cf3,        &
                                mut_old, mut, mut_new,          &
                                config_flags,                   &
                                msfux, msfuy, msfvx, msfvy,     &
                                msftx, msfty,                   &
                                fnm, fnp,                       &
                                dt_step,                        &
                                rdx, rdy, rdn,                  &
                                ids, ide, jds, jde, kds, kde,   &
                                ims, ime, jms, jme, kms, kme,   &
                                its, ite, jts, jte, kts, kte )
     ENDIF
     
   ENDIF  ! IEVA

   CALL horizontal_pressure_gradient( ru_tend,rv_tend,                 &
                                       ph,alt,p,pb,al,php,cqu,cqv,     &
                                       muu,muv,mu,c1h,c2h,fnm,fnp,rdnw,&
                                       cf1,cf2,cf3,cfn,cfn1,           &
                                       rdx,rdy,msfux,msfuy,            &
                                       msfvx,msfvy,msftx,msfty,        &
                                       config_flags, non_hydrostatic,  &
                                       top_lid,                        &
                                       ids, ide, jds, jde, kds, kde,   &
                                       ims, ime, jms, jme, kms, kme,   &
                                       its, ite, jts, jte, kts, kte   )

   IF (non_hydrostatic) THEN
        CALL pg_buoy_w( rw_tend, p, cqw, mu, mub,       &
                        c1f,c2f,                        &
                        rdnw, rdn, g, msftx, msfty,     &
                        ids, ide, jds, jde, kds, kde,   &
                        ims, ime, jms, jme, kms, kme,   &
                        its, ite, jts, jte, kts, kte   )
   ENDIF

   CALL w_damp   ( rw_tend, max_vert_cfl,             &
                    max_horiz_cfl,                    &
                    u, v, ww, w, mut, c1f, c2f, rdnw, &
                    rdx, rdy, msfux, msfuy, msfvx,    &
                    msfvy, dt, config_flags,          &
                    ids, ide, jds, jde, kds, kde,     &
                    ims, ime, jms, jme, kms, kme,     &
                    its, ite, jts, jte, kts, kte     )

   IF(config_flags%pert_coriolis) THEN

        CALL perturbation_coriolis ( ru, rv, rw,                   &
                                     ru_tend,  rv_tend,  rw_tend,  &
                                     config_flags,                 &
                                     u_base, v_base, z_base,       &
                                     muu, muv, c1h, c2h, phb, ph,  &
                                     msftx, msfty, msfux, msfuy,   &
                                     msfvx, msfvy,                 &
                                     f, e, sina, cosa, fnm, fnp,   &
                                     ids, ide, jds, jde, kds, kde, &
                                     ims, ime, jms, jme, kms, kme, &
                                     its, ite, jts, jte, kts, kte )
   ELSE
        CALL coriolis ( ru, rv, rw,                   &
                        ru_tend,  rv_tend,  rw_tend,  &
                        config_flags,                 &
                        msftx, msfty, msfux, msfuy,   &
                        msfvx, msfvy,                 &
                        f, e, sina, cosa, fnm, fnp,   &
                        ids, ide, jds, jde, kds, kde, &
                        ims, ime, jms, jme, kms, kme, &
                        its, ite, jts, jte, kts, kte )

   END IF

   CALL curvature ( ru, rv, rw, u, v, w,            &
                     ru_tend,  rv_tend,  rw_tend,    &
                     config_flags,                   &
                     msfux, msfuy, msfvx, msfvy,     &
                     msftx, msfty,                   &
                     clat, fnm, fnp, rdx, rdy,       &
                     ids, ide, jds, jde, kds, kde,   &
                     ims, ime, jms, jme, kms, kme,   &
                     its, ite, jts, jte, kts, kte   )

! Damping option added for Held-Suarez test (also uses lw option HELDSUAREZ)

    IF (config_flags%ra_lw_physics == HELDSUAREZ) THEN
       CALL held_suarez_damp ( ru_tend, rv_tend,               &   
                               ru,rv,p,pb,                     &
                               ids, ide, jds, jde, kds, kde,   &
                               ims, ime, jms, jme, kms, kme,   &
                               its, ite, jts, jte, kts, kte   )
    END IF

!**************************************************************
!
!  Next, the terms that we integrate only with forward-in-time
!  (evaluate with time t variables).
!
!**************************************************************

  forward_step: IF( rk_step == 1 ) THEN

    diff_opt1 : IF (config_flags%diff_opt .eq. 1) THEN
   
        CALL horizontal_diffusion ('u', u, ru_tendf, mut,               &
                                        c1h, c2h, config_flags,         &
                                        msfux, msfuy, msfvx, msfvx_inv, &
                                        msfvy,msftx, msfty,             &
                                        khdif, xkmhd, rdx, rdy,         &
                                        ids, ide, jds, jde, kds, kde,   &
                                        ims, ime, jms, jme, kms, kme,   &
                                        its, ite, jts, jte, kts, kte   )

        CALL horizontal_diffusion ('v', v, rv_tendf, mut,               &
                                        c1h, c2h, config_flags,         &
                                        msfux, msfuy, msfvx, msfvx_inv, &
                                        msfvy,msftx, msfty,             &
                                        khdif, xkmhd, rdx, rdy,         &
                                        ids, ide, jds, jde, kds, kde,   &
                                        ims, ime, jms, jme, kms, kme,   &
                                        its, ite, jts, jte, kts, kte   )

        CALL horizontal_diffusion ('w', w, rw_tendf, mut,               &
                                        c1f, c2f, config_flags,         &
                                        msfux, msfuy, msfvx, msfvx_inv, &
                                        msfvy,msftx, msfty,             &
                                        khdif, xkmhd, rdx, rdy,         &
                                        ids, ide, jds, jde, kds, kde,   &
                                        ims, ime, jms, jme, kms, kme,   &
                                        its, ite, jts, jte, kts, kte   )

        khdq = 3.*khdif
        CALL horizontal_diffusion_3dmp ( 'm', t, t_tendf, mut,            &
                                         c1h, c2h,                        &
                                         config_flags, t_init,            &
                                         msfux, msfuy, msfvx, msfvx_inv,  &
                                         msfvy, msftx, msfty,             &
                                         khdq , xkhh, rdx, rdy,           &
                                         ids, ide, jds, jde, kds, kde,    &
                                         ims, ime, jms, jme, kms, kme,    &
                                         its, ite, jts, jte, kts, kte    )

        pbl_test : IF (config_flags%bl_pbl_physics .eq. 0) THEN

          CALL vertical_diffusion_u ( u, ru_tendf, config_flags,      &
                                      u_base, c1h, c2h,               &
                                      alt, muu, rdn, rdnw, kvdif,     &
                                      ids, ide, jds, jde, kds, kde,   &
                                      ims, ime, jms, jme, kms, kme,   &
                                      its, ite, jts, jte, kts, kte   )

          CALL vertical_diffusion_v ( v, rv_tendf, config_flags,      &
                                      v_base, c1h, c2h,               &
                                      alt, muv, rdn, rdnw, kvdif,     &
                                      ids, ide, jds, jde, kds, kde,   &
                                      ims, ime, jms, jme, kms, kme,   &
                                      its, ite, jts, jte, kts, kte   )

          IF (non_hydrostatic)                                           &
          CALL vertical_diffusion ( 'w', w, rw_tendf, config_flags,      &
                                    c1f, c2f,                            &
                                    alt, mut, rdn, rdnw, kvdif,          &
                                    ids, ide, jds, jde, kds, kde,        &
                                    ims, ime, jms, jme, kms, kme,        &
                                    its, ite, jts, jte, kts, kte        )

          kvdq = 3.*kvdif
          CALL vertical_diffusion_3dmp ( t, t_tendf, config_flags, t_init,     &
                                         c1h, c2h,                             &
                                         alt, mut, rdn, rdnw, kvdq ,           &
                                         ids, ide, jds, jde, kds, kde,         &
                                         ims, ime, jms, jme, kms, kme,         &
                                         its, ite, jts, jte, kts, kte         )

        ENDIF pbl_test

   !  Theta tendency computations.

    END IF diff_opt1

    IF ( diff_6th_opt .NE. 0 ) THEN

      CALL sixth_order_diffusion( 'u', u, ru_tendf, mut, dt,          &
                                       config_flags, c1h, c2h,        &
                                       diff_6th_opt, diff_6th_factor, &
                                       phb, ph,                       &
                                       rdx, rdy,                      &
                                       msftx, msfty,                  &
                                       msfux, msfuy,                  &
                                       msfvx, msfvy,                  &
                                       ids, ide, jds, jde, kds, kde,  &
                                       ims, ime, jms, jme, kms, kme,  &
                                       its, ite, jts, jte, kts, kte )

      CALL sixth_order_diffusion( 'v', v, rv_tendf, mut, dt,          &
                                       config_flags, c1h, c2h,        &
                                       diff_6th_opt, diff_6th_factor, &
                                       phb, ph,                       &
                                       rdx, rdy,                      &
                                       msftx, msfty,                  &
                                       msfux, msfuy,                  &
                                       msfvx, msfvy,                  &
                                       ids, ide, jds, jde, kds, kde,  &
                                       ims, ime, jms, jme, kms, kme,  &
                                       its, ite, jts, jte, kts, kte )

      IF (non_hydrostatic)                                            &
      CALL sixth_order_diffusion( 'w', w, rw_tendf, mut, dt,          &
                                       config_flags, c1f, c2f,        &
                                       diff_6th_opt, diff_6th_factor, &
                                       phb, ph,                       &
                                       rdx, rdy,                      &
                                       msftx, msfty,                  &
                                       msfux, msfuy,                  &
                                       msfvx, msfvy,                  &
                                       ids, ide, jds, jde, kds, kde,  &
                                       ims, ime, jms, jme, kms, kme,  &
                                       its, ite, jts, jte, kts, kte )

      CALL sixth_order_diffusion( 'm', t,  t_tendf, mut, dt,          &
                                       config_flags, c1h, c2h,        &
                                       diff_6th_opt, diff_6th_factor, &
                                       phb, ph,                       &
                                       rdx, rdy,                      &
                                       msftx, msfty,                  &
                                       msfux, msfuy,                  &
                                       msfvx, msfvy,                  &
                                       ids, ide, jds, jde, kds, kde,  &
                                       ims, ime, jms, jme, kms, kme,  &
                                       its, ite, jts, jte, kts, kte )

    ENDIF

    IF( damp_opt .eq. 2 )                                      &
       CALL rk_rayleigh_damp( ru_tendf, rv_tendf,              &
                              rw_tendf, t_tendf,               &
                              u, v, w, t, t_init,              &
                              c1h, c2h, c1f, c2f,              &
                              mut, muu, muv, ph, phb,          &
                              u_base, v_base, t_base, z_base,  &
                              dampcoef, zdamp,                 &
                              ids, ide, jds, jde, kds, kde,    &
                              ims, ime, jms, jme, kms, kme,    &
                              its, ite, jts, jte, kts, kte   )

    IF( rad_nudge .eq. 1 )                                     &
       CALL theta_relaxation( t_tendf, t, t_init,              &
                              mut, c1h, c2h, ph, phb,          &
                              t_base, z_base,                  &
                              ids, ide, jds, jde, kds, kde,    &
                              ims, ime, jms, jme, kms, kme,    &
                              its, ite, jts, jte, kts, kte   )

  END IF forward_step

#ifdef WRF_HIP
   CALL gpu_drop_r(wwE, SIZE(wwE))
   CALL gpu_drop_r(wwI, SIZE(wwI))
   CALL gpu_drop_r(mut_old, SIZE(mut_old))
   CALL gpu_drop_r(mut_new, SIZE(mut_new))
   CALL gpu_drop_r(muu_old, SIZE(muu_old))
   CALL gpu_drop_r(muu_new, SIZE(muu_new))
   CALL gpu_drop_r(muv_old, SIZE(muv_old))
   CALL gpu_drop_r(muv_new, SIZE(muv_new))
#endif
END SUBROUTINE rk_tendency

!-------------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH rk_addtend_dry (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE rk_addtend_dry (ru_tend, rv_tend, rw_tend, ph_tend, t_tend, ru_tendf, rv_tendf, &
     rw_tendf, ph_tendf, t_tendf, u_save, v_save, w_save, ph_save, t_save, mu_tend, &
     mu_tendf, rk_step, c1, c2, h_diabatic, mut, msftx, msfty, msfux, msfuy, msfvx, &
     msfvx_inv, msfvy, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, &
     ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: rk_step
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: ru_tend
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rv_tend
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rw_tend
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: ph_tend
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: t_tend
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: ru_tendf
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rv_tendf
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rw_tendf
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: ph_tendf
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: t_tendf
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: u_save
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: v_save
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: w_save
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: ph_save
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: t_save
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(INOUT) :: mu_tend
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(INOUT) :: mu_tendf
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c1
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c2
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: h_diabatic
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mut
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msftx
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msfty
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msfux
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msfuy
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msfvx
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msfvx_inv
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msfvy
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE rk_addtend_dry_hip (ru_tend, rv_tend, rw_tend, ph_tend, t_tend, ru_tendf, &
     rv_tendf, rw_tendf, ph_tendf, t_tendf, u_save, v_save, w_save, ph_save, t_save, &
     mu_tend, mu_tendf, rk_step, c1, c2, h_diabatic, mut, msftx, msfty, msfux, msfuy, &
     msfvx, msfvx_inv, msfvy, ips, ipe, jps, jpe, kps, kpe, d) BIND(C, NAME='rk_addtend_dry_hip')
      IMPORT :: gpu_dims
      REAL :: ru_tend(*)
      REAL :: rv_tend(*)
      REAL :: rw_tend(*)
      REAL :: ph_tend(*)
      REAL :: t_tend(*)
      REAL :: ru_tendf(*)
      REAL :: rv_tendf(*)
      REAL :: rw_tendf(*)
      REAL :: ph_tendf(*)
      REAL :: t_tendf(*)
      REAL :: u_save(*)
      REAL :: v_save(*)
      REAL :: w_save(*)
      REAL :: ph_save(*)
      REAL :: t_save(*)
      REAL :: mu_tend(*)
      REAL :: mu_tendf(*)
      INTEGER :: rk_step
      REAL :: c1(*)
      REAL :: c2(*)
      REAL :: h_diabatic(*)
      REAL :: mut(*)
      REAL :: msftx(*)
      REAL :: msfty(*)
      REAL :: msfux(*)
      REAL :: msfuy(*)
      REAL :: msfvx(*)
      REAL :: msfvx_inv(*)
      REAL :: msfvy(*)
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: kps
      INTEGER :: kpe
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  CHARACTER(LEN=*), PARAMETER :: kn = 'rk_addtend_dry'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(ru_tend, SIZE(ru_tend), 'ru_tend')
      CALL gpu_in_r(rv_tend, SIZE(rv_tend), 'rv_tend')
      CALL gpu_in_r(rw_tend, SIZE(rw_tend), 'rw_tend')
      CALL gpu_in_r(ph_tend, SIZE(ph_tend), 'ph_tend')
      CALL gpu_in_r(t_tend, SIZE(t_tend), 't_tend')
      CALL gpu_in_r(ru_tendf, SIZE(ru_tendf), 'ru_tendf')
      CALL gpu_in_r(rv_tendf, SIZE(rv_tendf), 'rv_tendf')
      CALL gpu_in_r(rw_tendf, SIZE(rw_tendf), 'rw_tendf')
      CALL gpu_in_r(ph_tendf, SIZE(ph_tendf), 'ph_tendf')
      CALL gpu_in_r(t_tendf, SIZE(t_tendf), 't_tendf')
      CALL gpu_in_r(u_save, SIZE(u_save), 'u_save')
      CALL gpu_in_r(v_save, SIZE(v_save), 'v_save')
      CALL gpu_in_r(w_save, SIZE(w_save), 'w_save')
      CALL gpu_in_r(ph_save, SIZE(ph_save), 'ph_save')
      CALL gpu_in_r(t_save, SIZE(t_save), 't_save')
      CALL gpu_in_r(mu_tend, SIZE(mu_tend), 'mu_tend')
      CALL gpu_in_r(mu_tendf, SIZE(mu_tendf), 'mu_tendf')
      CALL gpu_in_r(c1, SIZE(c1), 'c1')
      CALL gpu_in_r(c2, SIZE(c2), 'c2')
      CALL gpu_in_r(h_diabatic, SIZE(h_diabatic), 'h_diabatic')
      CALL gpu_in_r(mut, SIZE(mut), 'mut')
      CALL gpu_in_r(msftx, SIZE(msftx), 'msftx')
      CALL gpu_in_r(msfty, SIZE(msfty), 'msfty')
      CALL gpu_in_r(msfux, SIZE(msfux), 'msfux')
      CALL gpu_in_r(msfuy, SIZE(msfuy), 'msfuy')
      CALL gpu_in_r(msfvx, SIZE(msfvx), 'msfvx')
      CALL gpu_in_r(msfvx_inv, SIZE(msfvx_inv), 'msfvx_inv')
      CALL gpu_in_r(msfvy, SIZE(msfvy), 'msfvy')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(ru_tend, SIZE(ru_tend), 'ru_tend', 1)
      CALL gpu_acquire_r(rv_tend, SIZE(rv_tend), 'rv_tend', 1)
      CALL gpu_acquire_r(rw_tend, SIZE(rw_tend), 'rw_tend', 1)
      CALL gpu_acquire_r(ph_tend, SIZE(ph_tend), 'ph_tend', 1)
      CALL gpu_acquire_r(t_tend, SIZE(t_tend), 't_tend', 1)
      CALL gpu_acquire_r(ru_tendf, SIZE(ru_tendf), 'ru_tendf', 1)
      CALL gpu_acquire_r(rv_tendf, SIZE(rv_tendf), 'rv_tendf', 1)
      CALL gpu_acquire_r(rw_tendf, SIZE(rw_tendf), 'rw_tendf', 1)
      CALL gpu_acquire_r(ph_tendf, SIZE(ph_tendf), 'ph_tendf', 1)
      CALL gpu_acquire_r(t_tendf, SIZE(t_tendf), 't_tendf', 1)
      CALL gpu_acquire_r(u_save, SIZE(u_save), 'u_save', 0)
      CALL gpu_acquire_r(v_save, SIZE(v_save), 'v_save', 0)
      CALL gpu_acquire_r(w_save, SIZE(w_save), 'w_save', 0)
      CALL gpu_acquire_r(ph_save, SIZE(ph_save), 'ph_save', 0)
      CALL gpu_acquire_r(t_save, SIZE(t_save), 't_save', 0)
      CALL gpu_acquire_r(mu_tend, SIZE(mu_tend), 'mu_tend', 1)
      CALL gpu_acquire_r(mu_tendf, SIZE(mu_tendf), 'mu_tendf', 1)
      CALL gpu_acquire_r(c1, SIZE(c1), 'c1', 0)
      CALL gpu_acquire_r(c2, SIZE(c2), 'c2', 0)
      CALL gpu_acquire_r(h_diabatic, SIZE(h_diabatic), 'h_diabatic', 0)
      CALL gpu_acquire_r(mut, SIZE(mut), 'mut', 0)
      CALL gpu_acquire_r(msftx, SIZE(msftx), 'msftx', 0)
      CALL gpu_acquire_r(msfty, SIZE(msfty), 'msfty', 0)
      CALL gpu_acquire_r(msfux, SIZE(msfux), 'msfux', 0)
      CALL gpu_acquire_r(msfuy, SIZE(msfuy), 'msfuy', 0)
      CALL gpu_acquire_r(msfvx, SIZE(msfvx), 'msfvx', 0)
      CALL gpu_acquire_r(msfvx_inv, SIZE(msfvx_inv), 'msfvx_inv', 0)
      CALL gpu_acquire_r(msfvy, SIZE(msfvy), 'msfvy', 0)
    END IF
    CALL rk_addtend_dry_hip(ru_tend, rv_tend, rw_tend, ph_tend, t_tend, ru_tendf, rv_tendf, &
         rw_tendf, ph_tendf, t_tendf, u_save, v_save, w_save, ph_save, t_save, mu_tend, &
         mu_tendf, rk_step, c1, c2, h_diabatic, mut, msftx, msfty, msfux, msfuy, msfvx, &
         msfvx_inv, msfvy, ips, ipe, jps, jpe, kps, kpe, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_rk_addtend_dry')
    CALL gpu_host_read_r(ru_tend, SIZE(ru_tend))
    CALL gpu_host_read_r(rv_tend, SIZE(rv_tend))
    CALL gpu_host_read_r(rw_tend, SIZE(rw_tend))
    CALL gpu_host_read_r(ph_tend, SIZE(ph_tend))
    CALL gpu_host_read_r(t_tend, SIZE(t_tend))
    CALL gpu_host_read_r(ru_tendf, SIZE(ru_tendf))
    CALL gpu_host_read_r(rv_tendf, SIZE(rv_tendf))
    CALL gpu_host_read_r(rw_tendf, SIZE(rw_tendf))
    CALL gpu_host_read_r(ph_tendf, SIZE(ph_tendf))
    CALL gpu_host_read_r(t_tendf, SIZE(t_tendf))
    CALL gpu_host_read_r(u_save, SIZE(u_save))
    CALL gpu_host_read_r(v_save, SIZE(v_save))
    CALL gpu_host_read_r(w_save, SIZE(w_save))
    CALL gpu_host_read_r(ph_save, SIZE(ph_save))
    CALL gpu_host_read_r(t_save, SIZE(t_save))
    CALL gpu_host_read_r(mu_tend, SIZE(mu_tend))
    CALL gpu_host_read_r(mu_tendf, SIZE(mu_tendf))
    CALL gpu_host_read_r(c1, SIZE(c1))
    CALL gpu_host_read_r(c2, SIZE(c2))
    CALL gpu_host_read_r(h_diabatic, SIZE(h_diabatic))
    CALL gpu_host_read_r(mut, SIZE(mut))
    CALL gpu_host_read_r(msftx, SIZE(msftx))
    CALL gpu_host_read_r(msfty, SIZE(msfty))
    CALL gpu_host_read_r(msfux, SIZE(msfux))
    CALL gpu_host_read_r(msfuy, SIZE(msfuy))
    CALL gpu_host_read_r(msfvx, SIZE(msfvx))
    CALL gpu_host_read_r(msfvx_inv, SIZE(msfvx_inv))
    CALL gpu_host_read_r(msfvy, SIZE(msfvy))
    CALL rk_addtend_dry_cpu(ru_tend, rv_tend, rw_tend, ph_tend, t_tend, ru_tendf, rv_tendf, &
         rw_tendf, ph_tendf, t_tendf, u_save, v_save, w_save, ph_save, t_save, mu_tend, &
         mu_tendf, rk_step, c1, c2, h_diabatic, mut, msftx, msfty, msfux, msfuy, msfvx, &
         msfvx_inv, msfvy, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, &
         ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(ru_tend, SIZE(ru_tend))
    CALL gpu_host_wrote_r(rv_tend, SIZE(rv_tend))
    CALL gpu_host_wrote_r(rw_tend, SIZE(rw_tend))
    CALL gpu_host_wrote_r(ph_tend, SIZE(ph_tend))
    CALL gpu_host_wrote_r(t_tend, SIZE(t_tend))
    CALL gpu_host_wrote_r(ru_tendf, SIZE(ru_tendf))
    CALL gpu_host_wrote_r(rv_tendf, SIZE(rv_tendf))
    CALL gpu_host_wrote_r(rw_tendf, SIZE(rw_tendf))
    CALL gpu_host_wrote_r(ph_tendf, SIZE(ph_tendf))
    CALL gpu_host_wrote_r(t_tendf, SIZE(t_tendf))
    CALL gpu_host_wrote_r(mu_tend, SIZE(mu_tend))
    CALL gpu_host_wrote_r(mu_tendf, SIZE(mu_tendf))
    GO TO 9999
  END IF
#endif
  CALL rk_addtend_dry_cpu(ru_tend, rv_tend, rw_tend, ph_tend, t_tend, ru_tendf, rv_tendf, &
       rw_tendf, ph_tendf, t_tendf, u_save, v_save, w_save, ph_save, t_save, mu_tend, &
       mu_tendf, rk_step, c1, c2, h_diabatic, mut, msftx, msfty, msfux, msfuy, msfvx, &
       msfvx_inv, msfvy, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, &
       ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'ru_tend', ru_tend, ims,ime,kms,kme,jms,jme, its,ite, kts,kte-1, jts,je)
    CALL gpu_check3(kn, 'rv_tend', rv_tend, ims,ime,kms,kme,jms,jme, its,ie, kts,kte-1, jts,jte)
    CALL gpu_check3(kn, 'rw_tend', rw_tend, ims,ime,kms,kme,jms,jme, its,ie, kts,kte, jts,je)
    CALL gpu_check3(kn, 'ph_tend', ph_tend, ims,ime,kms,kme,jms,jme, its,ie, kts,kte, jts,je)
    CALL gpu_check3(kn, 't_tend', t_tend, ims,ime,kms,kme,jms,jme, its,ie, kts,kte-1, jts,je)
    CALL gpu_check3(kn, 'ru_tendf', ru_tendf, ims,ime,kms,kme,jms,jme, its,ite, kts,kte-1, jts,je)
    CALL gpu_check3(kn, 'rv_tendf', rv_tendf, ims,ime,kms,kme,jms,jme, its,ie, kts,kte-1, jts,jte)
    CALL gpu_check3(kn, 'rw_tendf', rw_tendf, ims,ime,kms,kme,jms,jme, its,ie, kts,kte, jts,je)
    CALL gpu_check3(kn, 'ph_tendf', ph_tendf, ims,ime,kms,kme,jms,jme, its,ie, kts,kte, jts,je)
    CALL gpu_check3(kn, 't_tendf', t_tendf, ims,ime,kms,kme,jms,jme, its,ie, kts,kte-1, jts,je)
    CALL gpu_check2(kn, 'mu_tend', mu_tend, ims,ime,jms,jme, its,ie, jts,je)
    CALL gpu_check2(kn, 'mu_tendf', mu_tendf, ims,ime,jms,jme, its,ie, jts,je)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('rk_addtend_dry')
#endif
END SUBROUTINE rk_addtend_dry
!=== END GPU DISPATCH rk_addtend_dry ===
SUBROUTINE rk_addtend_dry_cpu ( ru_tend, rv_tend, rw_tend, ph_tend, t_tend,      &
                            ru_tendf, rv_tendf, rw_tendf, ph_tendf, t_tendf, &
                            u_save, v_save, w_save, ph_save, t_save,         &
                            mu_tend, mu_tendf, rk_step, c1, c2,              &
                            h_diabatic, mut, msftx, msfty, msfux, msfuy,     &
                            msfvx, msfvx_inv, msfvy,                         &
                            ids,ide, jds,jde, kds,kde,                       &
                            ims,ime, jms,jme, kms,kme,                       &
                            ips,ipe, jps,jpe, kps,kpe,                       &
                            its,ite, jts,jte, kts,kte                       )

   IMPLICIT NONE

   !  Input data.

   INTEGER ,               INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                            ims, ime, jms, jme, kms, kme, &
                                            ips, ipe, jps, jpe, kps, kpe, &
                                            its, ite, jts, jte, kts, kte
   INTEGER ,               INTENT(IN   ) :: rk_step

   REAL , DIMENSION( ims:ime , kms:kme, jms:jme  ) , INTENT(INOUT) :: ru_tend, &
                                                                      rv_tend, &
                                                                      rw_tend, &
                                                                      ph_tend, &
                                                                      t_tend,  &
                                                                      ru_tendf, &
                                                                      rv_tendf, &
                                                                      rw_tendf, &
                                                                      ph_tendf, &
                                                                      t_tendf

   REAL , DIMENSION( ims:ime , jms:jme  ) , INTENT(INOUT) :: mu_tend, &
                                                             mu_tendf

   REAL , DIMENSION( ims:ime , kms:kme, jms:jme  ) , INTENT(IN   ) ::  u_save,  &
                                                                       v_save,  &
                                                                       w_save,  &
                                                                      ph_save,  &
                                                                       t_save,  &
                                                                      h_diabatic

   REAL , DIMENSION( ims:ime , jms:jme ) ,         INTENT(IN   ) :: mut,       &
                                                                    msftx,     &
                                                                    msfty,     &
                                                                    msfux,     &
                                                                    msfuy,     &
                                                                    msfvx,     &
                                                                    msfvx_inv, &
                                                                    msfvy

   REAL , DIMENSION( kms:kme ) ,         INTENT(IN   ) :: c1, c2

! Local
   INTEGER :: i, j, k

!<DESCRIPTION>
!
! rk_addtend_dry constructs the full large-timestep tendency terms for
! momentum (u,v,w), theta and geopotential equations.   This is accomplished
! by combining the physics tendencies (in *tendf; these are computed
! the first RK substep, held fixed thereafter) with the RK tendencies
! (in *tend, these include advection, pressure gradient, etc;
! these change each rk substep).  Output is in *tend.
!
!</DESCRIPTION>

!  Finally, add the forward-step tendency to the rk_tendency

! u/v/w/save contain bc tendency that needs to be multiplied by msf
! (u by msfuy, v by msfvx)
!  before adding it to physics tendency (*tendf)
! For momentum we need the final tendency to include an inverse msf
! physics/bc tendency needs to be divided, advection tendency already has it

! For scalars we need the final tendency to include an inverse msf (msfty)
! advection tendency is OK, physics/bc tendency needs to be divided by msf

   DO j = jts,MIN(jte,jde-1)
   DO k = kts,kte-1
   DO i = its,ite
     ! multiply by my to uncouple u
     IF(rk_step == 1)ru_tendf(i,k,j) = ru_tendf(i,k,j) +  u_save(i,k,j)*msfuy(i,j)
     ! divide by my to couple u
     ru_tend(i,k,j) = ru_tend(i,k,j) + ru_tendf(i,k,j)/msfuy(i,j)
   ENDDO
   ENDDO
   ENDDO

   DO j = jts,jte
   DO k = kts,kte-1
   DO i = its,MIN(ite,ide-1)
     ! multiply by mx to uncouple v
     IF(rk_step == 1)rv_tendf(i,k,j) = rv_tendf(i,k,j) +  v_save(i,k,j)*msfvx(i,j)
     ! divide by mx to couple v
     rv_tend(i,k,j) = rv_tend(i,k,j) + rv_tendf(i,k,j)*msfvx_inv(i,j)
   ENDDO
   ENDDO
   ENDDO

   DO j = jts,MIN(jte,jde-1)
   DO k = kts,kte
   DO i = its,MIN(ite,ide-1)
     ! multiply by my to uncouple w
     IF(rk_step == 1)rw_tendf(i,k,j) = rw_tendf(i,k,j) +  w_save(i,k,j)*msfty(i,j)
     ! divide by my to couple w
     rw_tend(i,k,j) = rw_tend(i,k,j) + rw_tendf(i,k,j)/msfty(i,j)
     IF(rk_step == 1)ph_tendf(i,k,j) = ph_tendf(i,k,j) +  ph_save(i,k,j)
     ! divide by my to couple scalar
     ph_tend(i,k,j) = ph_tend(i,k,j) + ph_tendf(i,k,j)/msfty(i,j)
   ENDDO
   ENDDO
   ENDDO

   DO j = jts,MIN(jte,jde-1)
   DO k = kts,kte-1
   DO i = its,MIN(ite,ide-1)
     IF(rk_step == 1)t_tendf(i,k,j) = t_tendf(i,k,j) +  t_save(i,k,j)
     ! divide by my to couple theta
      t_tend(i,k,j) =  t_tend(i,k,j) +  t_tendf(i,k,j)/msfty(i,j)  &
                                     +  (c1(k)*mut(i,j)+c2(k))*h_diabatic(i,k,j)/msfty(i,j)
     ! divide by my to couple heating
   ENDDO
   ENDDO
   ENDDO

   DO j = jts,MIN(jte,jde-1)
   DO i = its,MIN(ite,ide-1)
! mu tendencies not coupled with 1/msf
      MU_TEND(i,j) =  MU_TEND(i,j) +  MU_TENDF(i,j)
   ENDDO
   ENDDO

END SUBROUTINE rk_addtend_dry_cpu

!-------------------------------------------------------------------------------

SUBROUTINE rk_scalar_tend ( scs, sce, config_flags,          &
                            tenddec,                         &
                            rk_step, dt_step,                &
                            ru, rv, ww, wwE, wwI,            &  
                            u_old, v_old,                    &  
                            mut, mub, mu_old,                &
                            c1h, c2h, c1f, c2f, alt,         &
                            scalar_old, scalar,              &
                            scalar_tends, advect_tend,       &
                            h_tendency, z_tendency,          &
                            RQVFTEN,                         &
                            base, moist_step, fnm, fnp,      &
                            msfux, msfuy, msfvx, msfvx_inv,  &
                            msfvy, msftx, msfty,             &
                            rdx, rdy, rdn, rdnw,             &
                            khdif, kvdif, xkmhd,             &
                            diff_6th_opt, diff_6th_factor,   &
                            adv_opt,                         &
                            phb, ph,                         &
                            mix2_off, mix6_off,              &
                            ids, ide, jds, jde, kds, kde,    &
                            ims, ime, jms, jme, kms, kme,    &
                            its, ite, jts, jte, kts, kte    )

   IMPLICIT NONE

   !  Input data.

   TYPE(grid_config_rec_type   ) ,   INTENT(IN   ) :: config_flags

   LOGICAL ,                INTENT(IN   ) :: tenddec ! tendency term

   INTEGER ,                INTENT(IN   ) :: rk_step, scs, sce
   INTEGER ,                INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                             ims, ime, jms, jme, kms, kme, &
                                             its, ite, jts, jte, kts, kte

   LOGICAL , INTENT(IN   ) :: moist_step

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme , scs:sce ),                &
                                         INTENT(IN   )  :: scalar, scalar_old

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme , scs:sce ),                      &
                                         INTENT(INOUT)  :: scalar_tends
                                                    
   REAL, DIMENSION(ims:ime, kms:kme, jms:jme  ), INTENT(INOUT) :: advect_tend
   REAL, DIMENSION(ims:ime, kms:kme, jms:jme  ), INTENT(  OUT) :: h_tendency, z_tendency

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme  ), INTENT(OUT  ) :: RQVFTEN

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme  ), INTENT(IN   ) ::     ru,     &
                                                                      rv,     &
                                                                      ww,     &
                                                                      u_old,  &
                                                                      v_old,  &
                                                                      xkmhd,  &
                                                                      alt,    &
                                                                      phb,    &
                                                                      ph

   REAL , DIMENSION( kms:kme ) ,                 INTENT(IN   ) :: fnm,  &
                                                                  fnp,  &
                                                                  rdn,  &
                                                                  rdnw, &
                                                                  base

   REAL , DIMENSION( kms:kme ) ,                 INTENT(IN   ) :: c1h, c2h
   REAL , DIMENSION( kms:kme ) ,                 INTENT(IN   ) :: c1f, c2f

   REAL , DIMENSION( ims:ime , jms:jme ) ,       INTENT(IN   ) :: msfux,    &
                                                                  msfuy,    &
                                                                  msfvx,    &
                                                                  msfvx_inv,    &
                                                                  msfvy,    &
                                                                  msftx,    &
                                                                  msfty,    &
                                                                  mub,     &
                                                                  mut,     &
                                                                  mu_old

   REAL ,                                        INTENT(IN   ) :: rdx,     &
                                                                  rdy,     &
                                                                  khdif,   &
                                                                  kvdif

   INTEGER, INTENT( IN ) :: diff_6th_opt
   REAL,    INTENT( IN ) :: diff_6th_factor

   REAL,    INTENT(IN   ) :: dt_step    ! This is the local dt for each RK sub-step

   INTEGER, INTENT(IN   ) :: adv_opt          
   LOGICAL, INTENT(IN   ) :: mix2_off, mix6_off

   ! Local data
  
   INTEGER :: im, i,j,k
   INTEGER :: time_step
   INTEGER :: rk_order
   REAL    :: dt         ! This is the large time step computed below

   REAL    :: khdq, kvdq, tendency

! IEVA variables
   REAL, DIMENSION( ims:ime, kms:kme, jms:jme ) :: wwE, wwI  
   REAL, DIMENSION( ims:ime, jms:jme )          :: mut_old  
   LOGICAL                                      :: ieva

!<DESCRIPTION>
!
! rk_scalar_tend calls routines that computes scalar tendency from advection
! and 3D mixing (TKE or fixed eddy viscosities).
!
!</DESCRIPTION>

   khdq = khdif/prandtl
   kvdq = kvdif/prandtl

   rk_order = config_flags%rk_ord
   dt       = dt_step * (rk_order - rk_step + 1)    ! need large time step

! IEVA
                         
   ieva = CHK_IEVA( config_flags, rk_step )

! Code for splitting vertical velocity into ex/im parts

   CALL WW_SPLIT(wwE, wwI,                         &
                 u_old,   v_old,    ww,            &
                 mut, rdnw, msfty,                 &
                 c1f, c2f,                         &
                 rdx, rdy, msfux, msfuy,           &
                 msfvx, msfvy, dt,                 &
                 config_flags, rk_step,            &
                 ids, ide, jds, jde, kds, kde,     &
                 ims, ime, jms, jme, kms, kme,     &
                 its, ite, jts, jte, kts, kte )
                 
                 
   IF( ieva ) THEN
   
! Need an estimate of the mut at the original ('n') time level...

    CALL calculate_full( mut_old,  mub, mu_old,     &
                         ids, ide, jds, jde, 1, 2,  &
                         ims, ime, jms, jme, 1, 1,  &
                         its, ite, jts, jte, 1, 1 )
   ENDIF
   
   CALL nl_get_time_step ( 1, time_step )

   scalar_loop : DO im = scs, sce

     CALL zero_tend ( advect_tend(ims,kms,jms),     &
                      ids, ide, jds, jde, kds, kde, &
                      ims, ime, jms, jme, kms, kme, &
                      its, ite, jts, jte, kts, kte )

     CALL zero_tend ( h_tendency(ims,kms,jms),      &
                      ids, ide, jds, jde, kds, kde, &
                      ims, ime, jms, jme, kms, kme, &
                      its, ite, jts, jte, kts, kte )

     CALL zero_tend ( z_tendency(ims,kms,jms),      &
                      ids, ide, jds, jde, kds, kde, &
                      ims, ime, jms, jme, kms, kme, &
                      its, ite, jts, jte, kts, kte )

     CALL nl_get_time_step ( 1, time_step )

      IF( (rk_step == rk_order) .and. (adv_opt == POSITIVEDEF) ) THEN

        CALL advect_scalar_pd       ( scalar(ims,kms,jms,im),             &
                                      scalar_old(ims,kms,jms,im),         &
                                      advect_tend(ims,kms,jms),           &
                                      h_tendency(ims,kms,jms),            &
                                      z_tendency(ims,kms,jms),            &
                                      ru, rv, wwE, c1h, c2h,              &
                                      mut, mub, mu_old,                   &
                                      time_step, config_flags, tenddec,   &
                                      msfux, msfuy, msfvx, msfvy,         &
                                      msftx, msfty, fnm, fnp,             &
                                      rdx, rdy, rdnw, dt_step,            &  
                                      ids, ide, jds, jde, kds, kde,       &
                                      ims, ime, jms, jme, kms, kme,       &
                                      its, ite, jts, jte, kts, kte     )

      ELSE IF( (rk_step == rk_order) .and. (adv_opt == MONOTONIC) ) THEN

        CALL advect_scalar_mono       ( scalar(ims,kms,jms,im),             &
                                        scalar_old(ims,kms,jms,im),         &
                                        advect_tend(ims,kms,jms),           &
                                        h_tendency(ims,kms,jms),            &
                                        z_tendency(ims,kms,jms),            &
                                        ru, rv, wwE, wwI, c1h, c2h,         &
                                        mut, mub, mu_old,                   &
                                        config_flags, tenddec,              &
                                        msfux, msfuy, msfvx, msfvy,         &
                                        msftx, msfty, fnm, fnp,             &
                                        rdx, rdy, rdnw, dt_step,            &
                                        ids, ide, jds, jde, kds, kde,       &
                                        ims, ime, jms, jme, kms, kme,       &
                                        its, ite, jts, jte, kts, kte     )

      ELSE IF( (rk_step == rk_order) .and. (adv_opt == WENO_SCALAR) ) THEN

        CALL advect_scalar_weno ( scalar(ims,kms,jms,im),        &
                                  scalar(ims,kms,jms,im),        &
                                  advect_tend(ims,kms,jms),      &
                                  ru, rv, wwE, c1h, c2h,         &
                                  mut, time_step,                &
                                  config_flags,                  &
                                  msfux, msfuy, msfvx, msfvy,    &
                                  msftx, msfty, fnm, fnp,        &
                                  rdx, rdy, rdnw,                &
                                  ids, ide, jds, jde, kds, kde,  &
                                  ims, ime, jms, jme, kms, kme,  &
                                  its, ite, jts, jte, kts, kte  )

      ELSEIF( (rk_step == rk_order) .and. (adv_opt == WENOPD_SCALAR) ) THEN

        CALL advect_scalar_wenopd   ( scalar(ims,kms,jms,im),             &
                                      scalar_old(ims,kms,jms,im),         &
                                      advect_tend(ims,kms,jms),           &
                                      ru, rv, wwE, c1h, c2h,              &
                                      mut, mub, mu_old,                   &
                                      time_step, config_flags,            &
                                      msfux, msfuy, msfvx, msfvy,         &
                                      msftx, msfty, fnm, fnp,             &
                                      rdx, rdy, rdnw, dt_step,            &  ! dt_step == dt
                                      ids, ide, jds, jde, kds, kde,       &
                                      ims, ime, jms, jme, kms, kme,       &
                                      its, ite, jts, jte, kts, kte     )

      ELSE

        CALL advect_scalar     ( scalar(ims,kms,jms,im),        &
                                 scalar(ims,kms,jms,im),        &
                                 advect_tend(ims,kms,jms),      &
                                 ru, rv, wwE, c1h, c2h,         &
                                 mut, time_step,                &
                                 config_flags,                  &
                                 msfux, msfuy, msfvx, msfvy,    &
                                 msftx, msfty, fnm, fnp,        &
                                 rdx, rdy, rdnw,                &
                                 ids, ide, jds, jde, kds, kde,  &
                                 ims, ime, jms, jme, kms, kme,  &
                                 its, ite, jts, jte, kts, kte  )

      END IF

      IF( ieva ) THEN
     
       CALL advect_s_implicit ( scalar(ims,kms,jms,im),         &
                                scalar_old(ims,kms,jms,im),     &
                                advect_tend(ims,kms,jms),       &
                                ru, rv, wwI,                    &
                                c1h, c2h,                       &
                                mut_old, mut, mut,              &
                                config_flags,                   &
                                msfux, msfuy, msfvx, msfvy,     &
                                msftx, msfty,                   &
                                fnm, fnp,                       &
                                dt_step,                        &
                                rdx, rdy, rdnw,                 &
                                ids, ide, jds, jde, kds, kde,   &
                                ims, ime, jms, jme, kms, kme,   &
                                its, ite, jts, jte, kts, kte )
                               
     ENDIF
    
     IF((config_flags%cu_physics == GDSCHEME .OR. config_flags%cu_physics == G3SCHEME .OR. &
         config_flags%cu_physics == GFLSCHEME .OR.    &
         config_flags%cu_physics == KFETASCHEME .OR. config_flags%cu_physics == MSKFSCHEME .OR. &
         config_flags%cu_physics == TIEDTKESCHEME .OR. config_flags%cu_physics == NTIEDTKESCHEME  ) &      ! Tiedtke
                     .and. moist_step .and. ( im == P_QV) ) THEN

        CALL set_tend( RQVFTEN, advect_tend, msfty,    &
                       ids, ide, jds, jde, kds, kde,   &
                       ims, ime, jms, jme, kms, kme,   &
                       its, ite, jts, jte, kts, kte      )
     ENDIF

     rk_step_1: IF( rk_step == 1 ) THEN

       diff_opt1 : IF (config_flags%diff_opt .eq. 1) THEN

         IF (.not. mix2_off)                                                   &
           CALL horizontal_diffusion ( 'm', scalar(ims,kms,jms,im),            &
                                            scalar_tends(ims,kms,jms,im), mut, &
                                            c1h, c2h, config_flags,            &
                                            msfux, msfuy, msfvx, msfvx_inv,    &
                                            msfvy, msftx, msfty,               &
                                            khdq , xkmhd, rdx, rdy,            &
                                            ids, ide, jds, jde, kds, kde,      &
                                            ims, ime, jms, jme, kms, kme,      &
                                            its, ite, jts, jte, kts, kte      )

         pbl_test : IF (config_flags%bl_pbl_physics .eq. 0) THEN

           IF( (moist_step) .and. ( im == P_QV)) THEN

              CALL vertical_diffusion_mp ( scalar(ims,kms,jms,im),       &
                                           scalar_tends(ims,kms,jms,im), &
                                           config_flags, base, c1h, c2h, &
                                           alt, mut, rdn, rdnw, kvdq ,   &
                                           ids, ide, jds, jde, kds, kde, &
                                           ims, ime, jms, jme, kms, kme, &
                                           its, ite, jts, jte, kts, kte )

           ELSE

              CALL vertical_diffusion (  'm', scalar(ims,kms,jms,im),       &
                                              scalar_tends(ims,kms,jms,im), &
                                              config_flags, c1h, c2h,       &
                                              alt, mut, rdn, rdnw, kvdq,    &
                                              ids, ide, jds, jde, kds, kde, &
                                              ims, ime, jms, jme, kms, kme, &
                                              its, ite, jts, jte, kts, kte )

           END IF

         ENDIF pbl_test

       ENDIF diff_opt1

       IF ( (diff_6th_opt .NE. 0) .and. (.not. mix6_off) ) THEN

         CALL sixth_order_diffusion( 'm', scalar(ims,kms,jms,im),        &
                                          scalar_tends(ims,kms,jms,im),  &
                                          mut, dt_step,                  &
                                          config_flags, c1h, c2h,        &
                                          diff_6th_opt, diff_6th_factor, &
                                          phb, ph,                       &
                                          rdx, rdy,                      &
                                          msftx, msfty,                  &
                                          msfux, msfuy,                  &
                                          msfvx, msfvy,                  &
                                          ids, ide, jds, jde, kds, kde,  &
                                          ims, ime, jms, jme, kms, kme,  &
                                          its, ite, jts, jte, kts, kte )
       ENDIF
       
     ENDIF rk_step_1

   END DO scalar_loop

#ifdef WRF_HIP
   CALL gpu_drop_r(wwE, SIZE(wwE))
   CALL gpu_drop_r(wwI, SIZE(wwI))
   CALL gpu_drop_r(mut_old, SIZE(mut_old))
#endif
END SUBROUTINE rk_scalar_tend

!-------------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH q_diabatic_add (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE q_diabatic_add (scs, sce, dt, mut, c1, c2, qv_diabatic, qc_diabatic, &
     scalar_tends, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, &
     jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: scs
  INTEGER, INTENT(IN) :: sce
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, INTENT(IN) :: dt
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mut
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c1
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c2
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qv_diabatic
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qc_diabatic
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,scs:sce), INTENT(INOUT) :: scalar_tends
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE q_diabatic_add_hip (scs, sce, dt, mut, c1, c2, qv_diabatic, qc_diabatic, &
     scalar_tends, cxi, d) BIND(C, NAME='q_diabatic_add_hip')
      IMPORT :: gpu_dims
      INTEGER :: scs
      INTEGER :: sce
      REAL :: dt
      REAL :: mut(*)
      REAL :: c1(*)
      REAL :: c2(*)
      REAL :: qv_diabatic(*)
      REAL :: qc_diabatic(*)
      REAL :: scalar_tends(*)
      INTEGER :: cxi(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: gpu_n
  INTEGER :: cxi(2)
  CHARACTER(LEN=*), PARAMETER :: kn = 'q_diabatic_add'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cxi(1) = P_QV
    cxi(2) = P_QC
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(mut, SIZE(mut), 'mut')
      CALL gpu_in_r(c1, SIZE(c1), 'c1')
      CALL gpu_in_r(c2, SIZE(c2), 'c2')
      CALL gpu_in_r(qv_diabatic, SIZE(qv_diabatic), 'qv_diabatic')
      CALL gpu_in_r(qc_diabatic, SIZE(qc_diabatic), 'qc_diabatic')
      CALL gpu_in_r(scalar_tends, SIZE(scalar_tends), 'scalar_tends')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(mut, SIZE(mut), 'mut', 0)
      CALL gpu_acquire_r(c1, SIZE(c1), 'c1', 0)
      CALL gpu_acquire_r(c2, SIZE(c2), 'c2', 0)
      CALL gpu_acquire_r(qv_diabatic, SIZE(qv_diabatic), 'qv_diabatic', 0)
      CALL gpu_acquire_r(qc_diabatic, SIZE(qc_diabatic), 'qc_diabatic', 0)
      CALL gpu_acquire_r(scalar_tends, SIZE(scalar_tends), 'scalar_tends', 1)
    END IF
    CALL q_diabatic_add_hip(scs, sce, dt, mut, c1, c2, qv_diabatic, qc_diabatic, &
         scalar_tends, cxi, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_q_diabatic_add')
    CALL gpu_host_read_r(mut, SIZE(mut))
    CALL gpu_host_read_r(c1, SIZE(c1))
    CALL gpu_host_read_r(c2, SIZE(c2))
    CALL gpu_host_read_r(qv_diabatic, SIZE(qv_diabatic))
    CALL gpu_host_read_r(qc_diabatic, SIZE(qc_diabatic))
    CALL gpu_host_read_r(scalar_tends, SIZE(scalar_tends))
    CALL q_diabatic_add_cpu(scs, sce, dt, mut, c1, c2, qv_diabatic, qc_diabatic, &
         scalar_tends, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, &
         ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(scalar_tends, SIZE(scalar_tends))
    GO TO 9999
  END IF
#endif
  CALL q_diabatic_add_cpu(scs, sce, dt, mut, c1, c2, qv_diabatic, qc_diabatic, &
       scalar_tends, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, &
       jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    DO gpu_n = scs, sce
      CALL gpu_check3(kn, 'scalar_tends', scalar_tends(ims,kms,jms,gpu_n), ims,ime,kms,kme,jms,jme, &
                      its,ie, kts,ke, jts,je)
    END DO
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('q_diabatic_add')
#endif
END SUBROUTINE q_diabatic_add
!=== END GPU DISPATCH q_diabatic_add ===
SUBROUTINE q_diabatic_add_cpu ( scs, sce,                        &
                            dt, mut, c1, c2,                 &
                            qv_diabatic, qc_diabatic,        &
                            scalar_tends,                    &
                            ids, ide, jds, jde, kds, kde,    &
                            ims, ime, jms, jme, kms, kme,    &
                            its, ite, jts, jte, kts, kte    )

   IMPLICIT NONE

   !  Input data.

   INTEGER ,                INTENT(IN   ) :: scs, sce
   INTEGER ,                INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                             ims, ime, jms, jme, kms, kme, &
                                             its, ite, jts, jte, kts, kte

   REAL,     DIMENSION( ims:ime, jms:jme )                        , &
             INTENT(IN   )   ::                                 mut

   REAL , DIMENSION( kms:kme ) , INTENT(IN   ) :: c1, c2

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme ),                &
                                         INTENT(IN   )  :: qv_diabatic, qc_diabatic

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme , scs:sce ),                &
                                         INTENT(INOUT)  :: scalar_tends

   REAL ,                                        INTENT(IN   ) :: dt

   ! Local data
  
   INTEGER :: im, i,j,k

!<DESCRIPTION>
!
!</DESCRIPTION>

!!!       print *,'  q_diab add: '
!!!       print *,its,MIN(ite,ide-1)
!!!       print *,jts,MIN(jte,jde-1)
!!!       print *,kts,kte-1

   scalar_loop : DO im = scs, sce

     IF( im.eq.p_qv )THEN
!!!       print *,'  qv '
       DO j = jts,MIN(jte,jde-1)
       DO k = kts,kte-1
       DO i = its,MIN(ite,ide-1)
         scalar_tends(i,k,j,im) = scalar_tends(i,k,j,im) + qv_diabatic(i,k,j)*(c1(k)*mut(I,J)+c2(k))
       ENDDO
       ENDDO
       ENDDO
     ENDIF
     IF( im.eq.p_qc )THEN
!!!       print *,'  qc '
       DO j = jts,MIN(jte,jde-1)
       DO k = kts,kte-1
       DO i = its,MIN(ite,ide-1)
         scalar_tends(i,k,j,im) = scalar_tends(i,k,j,im) + qc_diabatic(i,k,j)*(c1(k)*mut(I,J)+c2(k))
       ENDDO
       ENDDO
       ENDDO
     ENDIF

   END DO scalar_loop

END SUBROUTINE q_diabatic_add_cpu

!-------------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH q_diabatic_subtr (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE q_diabatic_subtr (scs, sce, dt, qv_diabatic, qc_diabatic, scalar, ids, ide, jds, &
     jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: scs
  INTEGER, INTENT(IN) :: sce
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, INTENT(IN) :: dt
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qv_diabatic
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qc_diabatic
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,scs:sce), INTENT(INOUT) :: scalar
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE q_diabatic_subtr_hip (scs, sce, dt, qv_diabatic, qc_diabatic, scalar, cxi, d) BIND(C, NAME='q_diabatic_subtr_hip')
      IMPORT :: gpu_dims
      INTEGER :: scs
      INTEGER :: sce
      REAL :: dt
      REAL :: qv_diabatic(*)
      REAL :: qc_diabatic(*)
      REAL :: scalar(*)
      INTEGER :: cxi(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: gpu_n
  INTEGER :: cxi(2)
  CHARACTER(LEN=*), PARAMETER :: kn = 'q_diabatic_subtr'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cxi(1) = P_QV
    cxi(2) = P_QC
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(qv_diabatic, SIZE(qv_diabatic), 'qv_diabatic')
      CALL gpu_in_r(qc_diabatic, SIZE(qc_diabatic), 'qc_diabatic')
      CALL gpu_in_r(scalar, SIZE(scalar), 'scalar')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(qv_diabatic, SIZE(qv_diabatic), 'qv_diabatic', 0)
      CALL gpu_acquire_r(qc_diabatic, SIZE(qc_diabatic), 'qc_diabatic', 0)
      CALL gpu_acquire_r(scalar, SIZE(scalar), 'scalar', 1)
    END IF
    CALL q_diabatic_subtr_hip(scs, sce, dt, qv_diabatic, qc_diabatic, scalar, cxi, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_q_diabatic_subtr')
    CALL gpu_host_read_r(qv_diabatic, SIZE(qv_diabatic))
    CALL gpu_host_read_r(qc_diabatic, SIZE(qc_diabatic))
    CALL gpu_host_read_r(scalar, SIZE(scalar))
    CALL q_diabatic_subtr_cpu(scs, sce, dt, qv_diabatic, qc_diabatic, scalar, ids, ide, &
         jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(scalar, SIZE(scalar))
    GO TO 9999
  END IF
#endif
  CALL q_diabatic_subtr_cpu(scs, sce, dt, qv_diabatic, qc_diabatic, scalar, ids, ide, jds, &
       jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    DO gpu_n = scs, sce
      CALL gpu_check3(kn, 'scalar', scalar(ims,kms,jms,gpu_n), ims,ime,kms,kme,jms,jme, &
                      its,ie, kts,ke, jts,je)
    END DO
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('q_diabatic_subtr')
#endif
END SUBROUTINE q_diabatic_subtr
!=== END GPU DISPATCH q_diabatic_subtr ===
SUBROUTINE q_diabatic_subtr_cpu( scs, sce,                       &
                            dt,                     &
                            qv_diabatic, qc_diabatic,        &
                            scalar,              &
                            ids, ide, jds, jde, kds, kde,    &
                            ims, ime, jms, jme, kms, kme,    &
                            its, ite, jts, jte, kts, kte    )

   IMPLICIT NONE

   !  Input data.

   INTEGER ,                INTENT(IN   ) :: scs, sce
   INTEGER ,                INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                             ims, ime, jms, jme, kms, kme, &
                                             its, ite, jts, jte, kts, kte

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme ),                &
                                         INTENT(IN   )  :: qv_diabatic, qc_diabatic

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme , scs:sce ),                &
                                         INTENT(INOUT)  :: scalar

   REAL ,                                        INTENT(IN   ) :: dt

   ! Local data
  
   INTEGER :: im, i,j,k

!<DESCRIPTION>
!
!</DESCRIPTION>


!!!       print *,'  q_diab subtr, dt = : ',dt
!!!       print *,its,MIN(ite,ide-1)
!!!       print *,jts,MIN(jte,jde-1)
!!!       print *,kts,kte-1

   scalar_loop : DO im = scs, sce

     IF( im.eq.p_qv )THEN
!!!       print *,'  qv '
       DO j = jts,MIN(jte,jde-1)
       DO k = kts,kte-1
       DO i = its,MIN(ite,ide-1)
         scalar(i,k,j,im) = scalar(i,k,j,im) - dt*qv_diabatic(i,k,j)
       ENDDO
       ENDDO
       ENDDO
     ENDIF
     IF( im.eq.p_qc )THEN
!!!       print *,'  qc '
       DO j = jts,MIN(jte,jde-1)
       DO k = kts,kte-1
       DO i = its,MIN(ite,ide-1)
         scalar(i,k,j,im) = scalar(i,k,j,im) - dt*qc_diabatic(i,k,j)
       ENDDO
       ENDDO
       ENDDO
     ENDIF

   END DO scalar_loop

END SUBROUTINE q_diabatic_subtr_cpu


!-------------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH rk_update_scalar (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE rk_update_scalar (scs, sce, scalar_1, scalar_2, sc_tend, advh_t, advz_t, &
     advect_tend, h_tendency, z_tendency, msftx, msfty, c1, c2, mu_old, mu_new, mu_base, &
     rk_step, dt, spec_zone, config_flags, tenddec, ids, ide, jds, jde, kds, kde, ims, ime, &
     jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: scs
  INTEGER, INTENT(IN) :: sce
  INTEGER, INTENT(IN) :: rk_step
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,scs:sce), INTENT(INOUT) :: scalar_1
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,scs:sce), INTENT(INOUT) :: scalar_2
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,scs:sce), INTENT(IN) :: sc_tend
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT), OPTIONAL :: advh_t
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT), OPTIONAL :: advz_t
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: advect_tend
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: h_tendency
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: z_tendency
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msftx
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msfty
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c1
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c2
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mu_old
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mu_new
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mu_base
  REAL, INTENT(IN) :: dt
  type(grid_config_rec_type), INTENT(IN) :: config_flags
  LOGICAL, INTENT(IN) :: tenddec
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE rk_update_scalar_hip (scs, sce, scalar_1, scalar_2, sc_tend, advh_t, advz_t, &
     advect_tend, h_tendency, z_tendency, msftx, msfty, c1, c2, mu_old, mu_new, mu_base, &
     rk_step, dt, spec_zone, tenddec, cfl, d) BIND(C, NAME='rk_update_scalar_hip')
      IMPORT :: gpu_dims
      INTEGER :: scs
      INTEGER :: sce
      REAL :: scalar_1(*)
      REAL :: scalar_2(*)
      REAL :: sc_tend(*)
      REAL, OPTIONAL :: advh_t(*)
      REAL, OPTIONAL :: advz_t(*)
      REAL :: advect_tend(*)
      REAL :: h_tendency(*)
      REAL :: z_tendency(*)
      REAL :: msftx(*)
      REAL :: msfty(*)
      REAL :: c1(*)
      REAL :: c2(*)
      REAL :: mu_old(*)
      REAL :: mu_new(*)
      REAL :: mu_base(*)
      INTEGER :: rk_step
      REAL :: dt
      INTEGER :: spec_zone
      LOGICAL :: tenddec
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: gpu_n
  INTEGER :: cfl(3)
  CHARACTER(LEN=*), PARAMETER :: kn = 'rk_update_scalar'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) gon = ( .NOT. PRESENT(advh_t) )
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%nested)
    cfl(2) = MERGE(1, 0, config_flags%specified)
    cfl(3) = MERGE(1, 0, config_flags%periodic_x)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(scalar_1, SIZE(scalar_1), 'scalar_1')
      CALL gpu_in_r(scalar_2, SIZE(scalar_2), 'scalar_2')
      CALL gpu_in_r(sc_tend, SIZE(sc_tend), 'sc_tend')
      IF ( PRESENT(advh_t) ) CALL gpu_in_r(advh_t, SIZE(advh_t), 'advh_t')
      IF ( PRESENT(advz_t) ) CALL gpu_in_r(advz_t, SIZE(advz_t), 'advz_t')
      CALL gpu_in_r(advect_tend, SIZE(advect_tend), 'advect_tend')
      CALL gpu_in_r(h_tendency, SIZE(h_tendency), 'h_tendency')
      CALL gpu_in_r(z_tendency, SIZE(z_tendency), 'z_tendency')
      CALL gpu_in_r(msftx, SIZE(msftx), 'msftx')
      CALL gpu_in_r(msfty, SIZE(msfty), 'msfty')
      CALL gpu_in_r(c1, SIZE(c1), 'c1')
      CALL gpu_in_r(c2, SIZE(c2), 'c2')
      CALL gpu_in_r(mu_old, SIZE(mu_old), 'mu_old')
      CALL gpu_in_r(mu_new, SIZE(mu_new), 'mu_new')
      CALL gpu_in_r(mu_base, SIZE(mu_base), 'mu_base')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(scalar_1, SIZE(scalar_1), 'scalar_1', 1)
      CALL gpu_acquire_r(scalar_2, SIZE(scalar_2), 'scalar_2', 1)
      CALL gpu_acquire_r(sc_tend, SIZE(sc_tend), 'sc_tend', 0)
      IF ( PRESENT(advh_t) ) CALL gpu_acquire_r(advh_t, SIZE(advh_t), 'advh_t', 1)
      IF ( PRESENT(advz_t) ) CALL gpu_acquire_r(advz_t, SIZE(advz_t), 'advz_t', 1)
      CALL gpu_acquire_r(advect_tend, SIZE(advect_tend), 'advect_tend', 0)
      CALL gpu_acquire_r(h_tendency, SIZE(h_tendency), 'h_tendency', 0)
      CALL gpu_acquire_r(z_tendency, SIZE(z_tendency), 'z_tendency', 0)
      CALL gpu_acquire_r(msftx, SIZE(msftx), 'msftx', 0)
      CALL gpu_acquire_r(msfty, SIZE(msfty), 'msfty', 0)
      CALL gpu_acquire_r(c1, SIZE(c1), 'c1', 0)
      CALL gpu_acquire_r(c2, SIZE(c2), 'c2', 0)
      CALL gpu_acquire_r(mu_old, SIZE(mu_old), 'mu_old', 0)
      CALL gpu_acquire_r(mu_new, SIZE(mu_new), 'mu_new', 0)
      CALL gpu_acquire_r(mu_base, SIZE(mu_base), 'mu_base', 0)
    END IF
    CALL rk_update_scalar_hip(scs, sce, scalar_1, scalar_2, sc_tend, advh_t, advz_t, &
         advect_tend, h_tendency, z_tendency, msftx, msfty, c1, c2, mu_old, mu_new, &
         mu_base, rk_step, dt, spec_zone, tenddec, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_rk_update_scalar')
    CALL gpu_host_read_r(scalar_1, SIZE(scalar_1))
    CALL gpu_host_read_r(scalar_2, SIZE(scalar_2))
    CALL gpu_host_read_r(sc_tend, SIZE(sc_tend))
    IF ( PRESENT(advh_t) ) CALL gpu_host_read_r(advh_t, SIZE(advh_t))
    IF ( PRESENT(advz_t) ) CALL gpu_host_read_r(advz_t, SIZE(advz_t))
    CALL gpu_host_read_r(advect_tend, SIZE(advect_tend))
    CALL gpu_host_read_r(h_tendency, SIZE(h_tendency))
    CALL gpu_host_read_r(z_tendency, SIZE(z_tendency))
    CALL gpu_host_read_r(msftx, SIZE(msftx))
    CALL gpu_host_read_r(msfty, SIZE(msfty))
    CALL gpu_host_read_r(c1, SIZE(c1))
    CALL gpu_host_read_r(c2, SIZE(c2))
    CALL gpu_host_read_r(mu_old, SIZE(mu_old))
    CALL gpu_host_read_r(mu_new, SIZE(mu_new))
    CALL gpu_host_read_r(mu_base, SIZE(mu_base))
    CALL rk_update_scalar_cpu(scs, sce, scalar_1, scalar_2, sc_tend, advh_t, advz_t, &
         advect_tend, h_tendency, z_tendency, msftx, msfty, c1, c2, mu_old, mu_new, &
         mu_base, rk_step, dt, spec_zone, config_flags, tenddec, ids, ide, jds, jde, kds, &
         kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(scalar_1, SIZE(scalar_1))
    CALL gpu_host_wrote_r(scalar_2, SIZE(scalar_2))
    IF ( PRESENT(advh_t) ) CALL gpu_host_wrote_r(advh_t, SIZE(advh_t))
    IF ( PRESENT(advz_t) ) CALL gpu_host_wrote_r(advz_t, SIZE(advz_t))
    GO TO 9999
  END IF
#endif
  CALL rk_update_scalar_cpu(scs, sce, scalar_1, scalar_2, sc_tend, advh_t, advz_t, &
       advect_tend, h_tendency, z_tendency, msftx, msfty, c1, c2, mu_old, mu_new, mu_base, &
       rk_step, dt, spec_zone, config_flags, tenddec, ids, ide, jds, jde, kds, kde, ims, &
       ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    DO gpu_n = scs, sce
      CALL gpu_check3(kn, 'scalar_2', scalar_2(ims,kms,jms,gpu_n), ims,ime,kms,kme,jms,jme, &
                      its,ie, kts,ke, jts,je)
    END DO
    IF ( PRESENT(advh_t) ) THEN
      CALL gpu_check3(kn, 'advh_t', advh_t, ims,ime,kms,kme,jms,jme, its,ie, kts,ke, jts,je)
    END IF
    IF ( PRESENT(advz_t) ) THEN
      CALL gpu_check3(kn, 'advz_t', advz_t, ims,ime,kms,kme,jms,jme, its,ie, kts,ke, jts,je)
    END IF
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('rk_update_scalar')
#endif
END SUBROUTINE rk_update_scalar
!=== END GPU DISPATCH rk_update_scalar ===
SUBROUTINE rk_update_scalar_cpu( scs, sce,                      &
                             scalar_1, scalar_2, sc_tend,   &
                             advh_t, advz_t,                &
                             advect_tend,                   &
                             h_tendency, z_tendency,        &
                             msftx, msfty, c1, c2,          &
                             mu_old, mu_new, mu_base,       &
                             rk_step, dt, spec_zone,        &
                             config_flags,                  &
                             tenddec,                      &
                             ids, ide, jds, jde, kds, kde,  &
                             ims, ime, jms, jme, kms, kme,  &
                             its, ite, jts, jte, kts, kte  )

   IMPLICIT NONE

   !  Input data.

   TYPE(grid_config_rec_type   ) ,   INTENT(IN   ) :: config_flags

   LOGICAL ,                INTENT(IN   ) :: tenddec

   INTEGER ,                INTENT(IN   ) :: scs, sce, rk_step, spec_zone
   INTEGER ,                INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                             ims, ime, jms, jme, kms, kme, &
                                             its, ite, jts, jte, kts, kte

   REAL,                    INTENT(IN   ) :: dt

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme , scs:sce),                &
         INTENT(INOUT)                                  :: scalar_1,    &
                                                           scalar_2

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme , scs:sce),                &
         INTENT(IN)                                     :: sc_tend

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme ),                &
         INTENT(IN)                                  :: advect_tend

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme ), INTENT(INOUT) , OPTIONAL :: advh_t,  advz_t ! accumulating for output
   REAL, DIMENSION(ims:ime, kms:kme, jms:jme ), INTENT(IN   ) :: h_tendency, z_tendency ! from rk_scalar_tend

   REAL, DIMENSION(ims:ime, jms:jme  ), INTENT(IN   ) ::  mu_old,  &
                                                          mu_new,  &
                                                          mu_base, &
                                                          msftx,   &
                                                          msfty

   REAL, DIMENSION(kms:kme ), INTENT(IN   ) ::  c1, c2

   INTEGER :: i,j,k,im
   REAL    :: sc_middle, msfsq
   REAL, DIMENSION(its:ite) :: muold, munew

   REAL, DIMENSION(its:ite, kts:kte, jts:jte  ) :: tendency

   INTEGER :: i_start,i_end,j_start,j_end,k_start,k_end
   INTEGER :: i_start_spc,i_end_spc,j_start_spc,j_end_spc,k_start_spc,k_end_spc

!<DESCRIPTION>
!
!  rk_scalar_update advances the scalar equation given the time t value
!  of the scalar and the scalar tendency.  
!
!</DESCRIPTION>


!
!  set loop limits.

      i_start = its
      i_end   = min(ite,ide-1)
      j_start = jts
      j_end   = min(jte,jde-1)
      k_start = kts
      k_end   = kte-1

      i_start_spc = i_start
      i_end_spc   = i_end
      j_start_spc = j_start
      j_end_spc   = j_end
      k_start_spc = k_start
      k_end_spc   = k_end

    IF( config_flags%nested .or. config_flags%specified ) THEN
      IF( .NOT. config_flags%periodic_x)i_start = max( its,ids+spec_zone )
      IF( .NOT. config_flags%periodic_x)i_end   = min( ite,ide-spec_zone-1 )
      j_start = max( jts,jds+spec_zone )
      j_end   = min( jte,jde-spec_zone-1 )
      k_start = kts
      k_end   = min( kte, kde-1 )
    ENDIF

    IF ( rk_step == 1 ) THEN

      !  replace t-dt values (in scalar_1) with t values scalar_2,
      !  then compute new values by adding tendency to values at t

      DO  im = scs,sce

       DO  j = jts, min(jte,jde-1)
       DO  k = kts, min(kte,kde-1)
       DO  i = its, min(ite,ide-1)
           tendency(i,k,j) = 0.
       ENDDO
       ENDDO
       ENDDO
   
       DO  j = j_start,j_end
       DO  k = k_start,k_end
       DO  i = i_start,i_end
          ! scalar was coupled with my
           tendency(i,k,j) = advect_tend(i,k,j) * msfty(i,j)
       ENDDO
       ENDDO
       ENDDO
   
       DO  j = j_start_spc,j_end_spc
       DO  k = k_start_spc,k_end_spc
       DO  i = i_start_spc,i_end_spc
           tendency(i,k,j) = tendency(i,k,j) + sc_tend(i,k,j,im)
       ENDDO
       ENDDO
       ENDDO
   
      DO  j = jts, min(jte,jde-1)

      DO  i = its, min(ite,ide-1)
        MUOLD(i) = MU_OLD(i,j) + MU_BASE(i,j)
        MUNEW(i) = MU_NEW(i,j) + MU_BASE(i,j)
      ENDDO

      DO  k = kts, min(kte,kde-1)
      DO  i = its, min(ite,ide-1)

        scalar_1(i,k,j,im) = scalar_2(i,k,j,im)
        scalar_2(i,k,j,im) = ((c1(k)*muold(i)+c2(k))*scalar_1(i,k,j,im)   &
                             + dt*tendency(i,k,j))/(c1(k)*munew(i)+c2(k))

      ENDDO
      ENDDO
      ENDDO

      ENDDO

    ELSE

      !  just compute new values, scalar_1 already at time t.

      DO  im = scs, sce

       DO  j = jts, min(jte,jde-1)
       DO  k = kts, min(kte,kde-1)
       DO  i = its, min(ite,ide-1)
           tendency(i,k,j) = 0.
       ENDDO
       ENDDO
       ENDDO
   
       DO  j = j_start,j_end
       DO  k = k_start,k_end
       DO  i = i_start,i_end
           ! scalar was coupled with my
           tendency(i,k,j) = advect_tend(i,k,j) * msfty(i,j)
       ENDDO
       ENDDO
       ENDDO
   
       DO  j = j_start_spc,j_end_spc
       DO  k = k_start_spc,k_end_spc
       DO  i = i_start_spc,i_end_spc
           tendency(i,k,j) = tendency(i,k,j) + sc_tend(i,k,j,im)
       ENDDO
       ENDDO
       ENDDO

      DO  j = jts, min(jte,jde-1)

      DO  i = its, min(ite,ide-1)
        MUOLD(i) = MU_OLD(i,j) + MU_BASE(i,j)
        MUNEW(i) = MU_NEW(i,j) + MU_BASE(i,j)
      ENDDO

      DO  k = kts, min(kte,kde-1)
      DO  i = its, min(ite,ide-1)

        scalar_2(i,k,j,im) = ((c1(k)*muold(i)+c2(k))*scalar_1(i,k,j,im)   &
                             + dt*tendency(i,k,j))/(c1(k)*munew(i)+c2(k))

      ENDDO
      ENDDO

      ! This is separated from the k/i-loop above for better performance
      IF ( PRESENT(advh_t) .AND. PRESENT(advz_t) ) THEN
        IF(tenddec.and.rk_step.eq.config_flags%rk_ord) THEN
          DO  k = kts, min(kte,kde-1)
          DO  i = its, min(ite,ide-1)

            advh_t(i,k,j) = advh_t(i,k,j) + (dt*h_tendency(i,k,j)* msfty(i,j))/(c1(k)*munew(i)+c2(k))
            advz_t(i,k,j) = advz_t(i,k,j) + (dt*z_tendency(i,k,j)* msfty(i,j))/(c1(k)*munew(i)+c2(k))

          ENDDO
          ENDDO
        END IF
      END IF
      
      ENDDO

      ENDDO

    END IF

END SUBROUTINE rk_update_scalar_cpu

!-------------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH rk_update_scalar_pd (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE rk_update_scalar_pd (scs, sce, scalar, sc_tend, c1, c2, mu_old, mu_new, mu_base, &
     rk_step, dt, spec_zone, config_flags, ids, ide, jds, jde, kds, kde, ims, ime, jms, &
     jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: scs
  INTEGER, INTENT(IN) :: sce
  INTEGER, INTENT(IN) :: rk_step
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,scs:sce), INTENT(INOUT) :: scalar
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,scs:sce), INTENT(INOUT) :: sc_tend
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c1
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c2
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mu_old
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mu_new
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mu_base
  REAL, INTENT(IN) :: dt
  type(grid_config_rec_type), INTENT(IN) :: config_flags
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE rk_update_scalar_pd_hip (scs, sce, scalar, sc_tend, c1, c2, mu_old, mu_new, &
     mu_base, rk_step, dt, spec_zone, cfl, d) BIND(C, NAME='rk_update_scalar_pd_hip')
      IMPORT :: gpu_dims
      INTEGER :: scs
      INTEGER :: sce
      REAL :: scalar(*)
      REAL :: sc_tend(*)
      REAL :: c1(*)
      REAL :: c2(*)
      REAL :: mu_old(*)
      REAL :: mu_new(*)
      REAL :: mu_base(*)
      INTEGER :: rk_step
      REAL :: dt
      INTEGER :: spec_zone
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: gpu_n
  INTEGER :: cfl(3)
  CHARACTER(LEN=*), PARAMETER :: kn = 'rk_update_scalar_pd'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%nested)
    cfl(2) = MERGE(1, 0, config_flags%specified)
    cfl(3) = MERGE(1, 0, config_flags%periodic_x)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(scalar, SIZE(scalar), 'scalar')
      CALL gpu_in_r(sc_tend, SIZE(sc_tend), 'sc_tend')
      CALL gpu_in_r(c1, SIZE(c1), 'c1')
      CALL gpu_in_r(c2, SIZE(c2), 'c2')
      CALL gpu_in_r(mu_old, SIZE(mu_old), 'mu_old')
      CALL gpu_in_r(mu_new, SIZE(mu_new), 'mu_new')
      CALL gpu_in_r(mu_base, SIZE(mu_base), 'mu_base')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(scalar, SIZE(scalar), 'scalar', 1)
      CALL gpu_acquire_r(sc_tend, SIZE(sc_tend), 'sc_tend', 1)
      CALL gpu_acquire_r(c1, SIZE(c1), 'c1', 0)
      CALL gpu_acquire_r(c2, SIZE(c2), 'c2', 0)
      CALL gpu_acquire_r(mu_old, SIZE(mu_old), 'mu_old', 0)
      CALL gpu_acquire_r(mu_new, SIZE(mu_new), 'mu_new', 0)
      CALL gpu_acquire_r(mu_base, SIZE(mu_base), 'mu_base', 0)
    END IF
    CALL rk_update_scalar_pd_hip(scs, sce, scalar, sc_tend, c1, c2, mu_old, mu_new, &
         mu_base, rk_step, dt, spec_zone, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_rk_update_scalar_pd')
    CALL gpu_host_read_r(scalar, SIZE(scalar))
    CALL gpu_host_read_r(sc_tend, SIZE(sc_tend))
    CALL gpu_host_read_r(c1, SIZE(c1))
    CALL gpu_host_read_r(c2, SIZE(c2))
    CALL gpu_host_read_r(mu_old, SIZE(mu_old))
    CALL gpu_host_read_r(mu_new, SIZE(mu_new))
    CALL gpu_host_read_r(mu_base, SIZE(mu_base))
    CALL rk_update_scalar_pd_cpu(scs, sce, scalar, sc_tend, c1, c2, mu_old, mu_new, &
         mu_base, rk_step, dt, spec_zone, config_flags, ids, ide, jds, jde, kds, kde, ims, &
         ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(scalar, SIZE(scalar))
    CALL gpu_host_wrote_r(sc_tend, SIZE(sc_tend))
    GO TO 9999
  END IF
#endif
  CALL rk_update_scalar_pd_cpu(scs, sce, scalar, sc_tend, c1, c2, mu_old, mu_new, mu_base, &
       rk_step, dt, spec_zone, config_flags, ids, ide, jds, jde, kds, kde, ims, ime, jms, &
       jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    DO gpu_n = scs, sce
      CALL gpu_check3(kn, 'scalar', scalar(ims,kms,jms,gpu_n), ims,ime,kms,kme,jms,jme, &
                      its,ie, kts,ke, jts,je)
    END DO
    DO gpu_n = scs, sce
      CALL gpu_check3(kn, 'sc_tend', sc_tend(ims,kms,jms,gpu_n), ims,ime,kms,kme,jms,jme, &
                      its,ie, kts,ke, jts,je)
    END DO
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('rk_update_scalar_pd')
#endif
END SUBROUTINE rk_update_scalar_pd
!=== END GPU DISPATCH rk_update_scalar_pd ===
SUBROUTINE rk_update_scalar_pd_cpu( scs, sce,                      &
                                scalar, sc_tend,               &
                                c1, c2,                        &
                                mu_old, mu_new, mu_base,       &
                                rk_step, dt, spec_zone,        &
                                config_flags,                  &
                                ids, ide, jds, jde, kds, kde,  &
                                ims, ime, jms, jme, kms, kme,  &
                                its, ite, jts, jte, kts, kte  )

   IMPLICIT NONE

   !  Input data.

   TYPE(grid_config_rec_type   ) ,   INTENT(IN   ) :: config_flags

   INTEGER ,                INTENT(IN   ) :: scs, sce, rk_step, spec_zone
   INTEGER ,                INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                             ims, ime, jms, jme, kms, kme, &
                                             its, ite, jts, jte, kts, kte

   REAL,                    INTENT(IN   ) :: dt

   REAL, DIMENSION(ims:ime, kms:kme, jms:jme , scs:sce),                &
         INTENT(INOUT)                                  :: scalar,      &
                                                           sc_tend

   REAL, DIMENSION(ims:ime, jms:jme  ), INTENT(IN   ) ::  mu_old,  &
                                                          mu_new,  &
                                                          mu_base

   REAL, DIMENSION(kms:kme ), INTENT(IN   ) ::  c1, c2

   INTEGER :: i,j,k,im
   REAL    :: sc_middle, msfsq
   REAL, DIMENSION(its:ite) :: muold, munew

   REAL, DIMENSION(its:ite, kts:kte, jts:jte  ) :: tendency

   INTEGER :: i_start,i_end,j_start,j_end,k_start,k_end
   INTEGER :: i_start_spc,i_end_spc,j_start_spc,j_end_spc,k_start_spc,k_end_spc

!<DESCRIPTION>
!
!  rk_scalar_update advances the scalar equation given the time t value
!  of the scalar and the scalar tendency.  
!
!</DESCRIPTION>


!
!  set loop limits.

      i_start = its
      i_end   = min(ite,ide-1)
      j_start = jts
      j_end   = min(jte,jde-1)
      k_start = kts
      k_end   = kte-1

      i_start_spc = i_start
      i_end_spc   = i_end
      j_start_spc = j_start
      j_end_spc   = j_end
      k_start_spc = k_start
      k_end_spc   = k_end

    IF( config_flags%nested .or. config_flags%specified ) THEN
      IF( .NOT. config_flags%periodic_x)i_start = max( its,ids+spec_zone )
      IF( .NOT. config_flags%periodic_x)i_end   = min( ite,ide-spec_zone-1 )
      j_start = max( jts,jds+spec_zone )
      j_end   = min( jte,jde-spec_zone-1 )
      k_start = kts
      k_end   = min( kte, kde-1 )
    ENDIF

      DO  im = scs, sce

       DO  j = jts, min(jte,jde-1)
       DO  k = kts, min(kte,kde-1)
       DO  i = its, min(ite,ide-1)
           tendency(i,k,j) = 0.
       ENDDO
       ENDDO
       ENDDO
   
       DO  j = j_start_spc,j_end_spc
       DO  k = k_start_spc,k_end_spc
       DO  i = i_start_spc,i_end_spc
           tendency(i,k,j) = tendency(i,k,j) + sc_tend(i,k,j,im)
           sc_tend(i,k,j,im) = 0.
       ENDDO
       ENDDO
       ENDDO

      DO  j = jts, min(jte,jde-1)

      DO  i = its, min(ite,ide-1)
        MUOLD(i) = MU_OLD(i,j) + MU_BASE(i,j)
        MUNEW(i) = MU_NEW(i,j) + MU_BASE(i,j)
      ENDDO

      DO  k = kts, min(kte,kde-1)
      DO  i = its, min(ite,ide-1)

        scalar(i,k,j,im) = ((c1(k)*muold(i)+c2(k))*scalar(i,k,j,im)   &
                             + dt*tendency(i,k,j))/(c1(k)*munew(i)+c2(k))
      ENDDO
      ENDDO
      ENDDO

      ENDDO

END SUBROUTINE rk_update_scalar_pd_cpu

!------------------------------------------------------------

SUBROUTINE init_zero_tendency(ru_tendf, rv_tendf, rw_tendf, ph_tendf,  &
                              t_tendf,  tke_tendf, mu_tendf,           &
                              moist_tendf,chem_tendf,scalar_tendf,     &
                              tracer_tendf,n_tracer,                   &
                              n_moist,n_chem,n_scalar,rk_step,         &
                              ids, ide, jds, jde, kds, kde,            &
                              ims, ime, jms, jme, kms, kme,            &
                              its, ite, jts, jte, kts, kte             )
!-----------------------------------------------------------------------
   IMPLICIT NONE
!-----------------------------------------------------------------------

   INTEGER ,       INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                    ims, ime, jms, jme, kms, kme, &
                                    its, ite, jts, jte, kts, kte

   INTEGER ,       INTENT(IN   ) :: n_moist,n_chem,n_scalar,n_tracer,rk_step

   REAL , DIMENSION( ims:ime , kms:kme, jms:jme  ) , INTENT(INOUT) ::  &
                                                             ru_tendf, &
                                                             rv_tendf, &
                                                             rw_tendf, &
                                                             ph_tendf, &
                                                              t_tendf, &
                                                            tke_tendf

   REAL , DIMENSION( ims:ime , jms:jme  ) , INTENT(INOUT) ::  mu_tendf

   REAL , DIMENSION(ims:ime, kms:kme, jms:jme, n_moist),INTENT(INOUT)::&
                                                          moist_tendf

   REAL , DIMENSION(ims:ime, kms:kme, jms:jme, n_chem ),INTENT(INOUT)::&
                                                          chem_tendf
   REAL , DIMENSION(ims:ime, kms:kme, jms:jme, n_tracer ),INTENT(INOUT)::&
                                                          tracer_tendf

   REAL , DIMENSION(ims:ime, kms:kme, jms:jme, n_scalar ),INTENT(INOUT)::&
                                                          scalar_tendf

! LOCAL VARS

   INTEGER :: im, ic, is

!<DESCRIPTION>
!
! init_zero_tendency
! sets tendency arrays to zero for all prognostic variables.
!
!</DESCRIPTION>


   CALL zero_tend ( ru_tendf,                        &
                    ids, ide, jds, jde, kds, kde,    &
                    ims, ime, jms, jme, kms, kme,    &
                    its, ite, jts, jte, kts, kte     )

   CALL zero_tend ( rv_tendf,                        &
                    ids, ide, jds, jde, kds, kde,    &
                    ims, ime, jms, jme, kms, kme,    &
                    its, ite, jts, jte, kts, kte     )

   CALL zero_tend ( rw_tendf,                        &
                    ids, ide, jds, jde, kds, kde,    &
                    ims, ime, jms, jme, kms, kme,    &
                    its, ite, jts, jte, kts, kte     )

   CALL zero_tend ( ph_tendf,                        &
                    ids, ide, jds, jde, kds, kde,    &
                    ims, ime, jms, jme, kms, kme,    &
                    its, ite, jts, jte, kts, kte     )

   CALL zero_tend ( t_tendf,                         &
                    ids, ide, jds, jde, kds, kde,    &
                    ims, ime, jms, jme, kms, kme,    &
                    its, ite, jts, jte, kts, kte     )

   CALL zero_tend ( tke_tendf,                       &
                    ids, ide, jds, jde, kds, kde,    &
                    ims, ime, jms, jme, kms, kme,    &
                    its, ite, jts, jte, kts, kte     )

   CALL zero_tend2d( mu_tendf,                        &
                    ids, ide, jds, jde, kds, kds,    &
                    ims, ime, jms, jme, kms, kms,    &
                    its, ite, jts, jte, kts, kts     )

!   DO im=PARAM_FIRST_SCALAR,n_moist
   DO im=1,n_moist                      ! make sure first one is zero too
      CALL zero_tend ( moist_tendf(ims,kms,jms,im),  &
                       ids, ide, jds, jde, kds, kde, &
                       ims, ime, jms, jme, kms, kme, &
                       its, ite, jts, jte, kts, kte  )
   ENDDO

!   DO ic=PARAM_FIRST_SCALAR,n_chem
   DO ic=1,n_chem                       ! make sure first one is zero too
      CALL zero_tend ( chem_tendf(ims,kms,jms,ic),   &
                       ids, ide, jds, jde, kds, kde, &
                       ims, ime, jms, jme, kms, kme, &
                       its, ite, jts, jte, kts, kte  )
   ENDDO

!   DO ic=PARAM_FIRST_SCALAR,n_tracer
   DO ic=1,n_tracer                     ! make sure first one is zero too
      CALL zero_tend ( tracer_tendf(ims,kms,jms,ic), &
                       ids, ide, jds, jde, kds, kde, &
                       ims, ime, jms, jme, kms, kme, &
                       its, ite, jts, jte, kts, kte  )
   ENDDO

!   DO ic=PARAM_FIRST_SCALAR,n_scalar
   DO ic=1,n_scalar                       ! make sure first one is zero too
      CALL zero_tend ( scalar_tendf(ims,kms,jms,ic),   &
                       ids, ide, jds, jde, kds, kde, &
                       ims, ime, jms, jme, kms, kme, &
                       its, ite, jts, jte, kts, kte  )
   ENDDO

END SUBROUTINE init_zero_tendency

!===================================================================


SUBROUTINE dump_data( a, field, io_unit,            &
                      ims, ime, jms, jme, kms, kme, &
                      ids, ide, jds, jde, kds, kde )
implicit none
integer ::  ims, ime, jms, jme, kms, kme, &
            ids, ide, jds, jde, kds, kde
real, dimension(ims:ime, kms:kme, jds:jde) :: a
character :: field
integer :: io_unit

integer :: is,ie,js,je,ks,ke

!<DESCRIPTION
!
! quick and dirty debug io utility
!
!</DESCRIPTION

is = ids
ie = ide-1
js = jds
je = jde-1
ks = kds
ke = kde-1

if(field == 'u') ie = ide
if(field == 'v') je = jde
if(field == 'w') ke = kde

write(io_unit) is,ie,ks,ke,js,je
write(io_unit) a(is:ie, ks:ke, js:je)

end subroutine dump_data

!-----------------------------------------------------------------------

!=== BEGIN GPU DISPATCH calculate_phy_tend (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE calculate_phy_tend (config_flags, c1, c2, mut, muu, muv, pi3d, rthraten, &
     rublten, rvblten, rthblten, rqvblten, rqcblten, rqiblten, rucuten, rvcuten, rthcuten, &
     rqvcuten, rqccuten, rqrcuten, rqicuten, rqscuten, rushten, rvshten, rthshten, &
     rqvshten, rqcshten, rqrshten, rqishten, rqsshten, rqgshten, rundgdten, rvndgdten, &
     rthndgdten, rqvndgdten, rmundgdten, ruiauten, rviauten, rthiauten, rqviauten, &
     rqciauten, rqriauten, rqiiauten, rqsiauten, rqgiauten, rmuiauten, rphiauten, u_iau, &
     v_iau, t_iau, ph_iau, mu_iau, qv_iau, qc_iau, qr_iau, qi_iau, qs_iau, qg_iau, &
     itimestep, scalar, scalar_tend, num_scalar, tracer, tracer_tend, num_tracer, ids, ide, &
     jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER :: itimestep
  INTEGER, INTENT(IN) :: num_scalar
  INTEGER, INTENT(IN) :: num_tracer
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  type(grid_config_rec_type), INTENT(IN) :: config_flags
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c1
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c2
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mut
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: muu
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: muv
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: pi3d
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rthraten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rublten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rvblten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rthblten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqvblten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqcblten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqiblten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rucuten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rvcuten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rthcuten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqvcuten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqccuten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqrcuten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqicuten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqscuten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rushten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rvshten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rthshten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqvshten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqcshten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqrshten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqishten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqsshten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqgshten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rundgdten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rvndgdten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rthndgdten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqvndgdten
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(INOUT) :: rmundgdten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: ruiauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rviauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rthiauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqviauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqciauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqriauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqiiauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqsiauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rqgiauten
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(INOUT) :: rmuiauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: rphiauten
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: u_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: v_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: t_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: ph_iau
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mu_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qv_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qc_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qr_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qi_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qs_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qg_iau
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,num_scalar), INTENT(INOUT) :: scalar
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,num_scalar), INTENT(INOUT) :: scalar_tend
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,num_tracer), INTENT(INOUT) :: tracer
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme,num_tracer), INTENT(INOUT) :: tracer_tend
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE calculate_phy_tend_hip (c1, c2, mut, muu, muv, pi3d, rthraten, rublten, &
     rvblten, rthblten, rqvblten, rqcblten, rqiblten, rucuten, rvcuten, rthcuten, rqvcuten, &
     rqccuten, rqrcuten, rqicuten, rqscuten, rushten, rvshten, rthshten, rqvshten, &
     rqcshten, rqrshten, rqishten, rqsshten, rqgshten, rundgdten, rvndgdten, rthndgdten, &
     rqvndgdten, rmundgdten, ruiauten, rviauten, rthiauten, rqviauten, rqciauten, &
     rqriauten, rqiiauten, rqsiauten, rqgiauten, rmuiauten, rphiauten, u_iau, v_iau, t_iau, &
     ph_iau, mu_iau, qv_iau, qc_iau, qr_iau, qi_iau, qs_iau, qg_iau, itimestep, scalar, &
     scalar_tend, num_scalar, tracer, tracer_tend, num_tracer, cfi, cxi, d) BIND(C, NAME='calculate_phy_tend_hip')
      IMPORT :: gpu_dims
      REAL :: c1(*)
      REAL :: c2(*)
      REAL :: mut(*)
      REAL :: muu(*)
      REAL :: muv(*)
      REAL :: pi3d(*)
      REAL :: rthraten(*)
      REAL :: rublten(*)
      REAL :: rvblten(*)
      REAL :: rthblten(*)
      REAL :: rqvblten(*)
      REAL :: rqcblten(*)
      REAL :: rqiblten(*)
      REAL :: rucuten(*)
      REAL :: rvcuten(*)
      REAL :: rthcuten(*)
      REAL :: rqvcuten(*)
      REAL :: rqccuten(*)
      REAL :: rqrcuten(*)
      REAL :: rqicuten(*)
      REAL :: rqscuten(*)
      REAL :: rushten(*)
      REAL :: rvshten(*)
      REAL :: rthshten(*)
      REAL :: rqvshten(*)
      REAL :: rqcshten(*)
      REAL :: rqrshten(*)
      REAL :: rqishten(*)
      REAL :: rqsshten(*)
      REAL :: rqgshten(*)
      REAL :: rundgdten(*)
      REAL :: rvndgdten(*)
      REAL :: rthndgdten(*)
      REAL :: rqvndgdten(*)
      REAL :: rmundgdten(*)
      REAL :: ruiauten(*)
      REAL :: rviauten(*)
      REAL :: rthiauten(*)
      REAL :: rqviauten(*)
      REAL :: rqciauten(*)
      REAL :: rqriauten(*)
      REAL :: rqiiauten(*)
      REAL :: rqsiauten(*)
      REAL :: rqgiauten(*)
      REAL :: rmuiauten(*)
      REAL :: rphiauten(*)
      REAL :: u_iau(*)
      REAL :: v_iau(*)
      REAL :: t_iau(*)
      REAL :: ph_iau(*)
      REAL :: mu_iau(*)
      REAL :: qv_iau(*)
      REAL :: qc_iau(*)
      REAL :: qr_iau(*)
      REAL :: qi_iau(*)
      REAL :: qs_iau(*)
      REAL :: qg_iau(*)
      INTEGER :: itimestep
      REAL :: scalar(*)
      REAL :: scalar_tend(*)
      INTEGER :: num_scalar
      REAL :: tracer(*)
      REAL :: tracer_tend(*)
      INTEGER :: num_tracer
      INTEGER :: cfi(*)
      INTEGER :: cxi(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfi(3)
  INTEGER :: cxi(3)
  CHARACTER(LEN=*), PARAMETER :: kn = 'calculate_phy_tend'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) gon = ( config_flags%cu_physics == 0 .AND. config_flags%shcu_physics == 0 .AND. config_flags%grid_fdda == 0 .AND. config_flags%iau == 0 .AND. num_scalar < PARAM_FIRST_SCALAR .AND. num_tracer < PARAM_FIRST_SCALAR )
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfi(1) = config_flags%ra_lw_physics
    cfi(2) = config_flags%ra_sw_physics
    cfi(3) = config_flags%bl_pbl_physics
    cxi(1) = P_QV
    cxi(2) = P_QC
    cxi(3) = P_QI
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(c1, SIZE(c1), 'c1')
      CALL gpu_in_r(c2, SIZE(c2), 'c2')
      CALL gpu_in_r(mut, SIZE(mut), 'mut')
      CALL gpu_in_r(pi3d, SIZE(pi3d), 'pi3d')
      CALL gpu_in_r(rthraten, SIZE(rthraten), 'rthraten')
      CALL gpu_in_r(rublten, SIZE(rublten), 'rublten')
      CALL gpu_in_r(rvblten, SIZE(rvblten), 'rvblten')
      CALL gpu_in_r(rthblten, SIZE(rthblten), 'rthblten')
      CALL gpu_in_r(rqvblten, SIZE(rqvblten), 'rqvblten')
      CALL gpu_in_r(rqcblten, SIZE(rqcblten), 'rqcblten')
      CALL gpu_in_r(rqiblten, SIZE(rqiblten), 'rqiblten')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(c1, SIZE(c1), 'c1', 0)
      CALL gpu_acquire_r(c2, SIZE(c2), 'c2', 0)
      CALL gpu_acquire_r(mut, SIZE(mut), 'mut', 0)
      CALL gpu_acquire_r(pi3d, SIZE(pi3d), 'pi3d', 0)
      CALL gpu_acquire_r(rthraten, SIZE(rthraten), 'rthraten', 1)
      CALL gpu_acquire_r(rublten, SIZE(rublten), 'rublten', 1)
      CALL gpu_acquire_r(rvblten, SIZE(rvblten), 'rvblten', 1)
      CALL gpu_acquire_r(rthblten, SIZE(rthblten), 'rthblten', 1)
      CALL gpu_acquire_r(rqvblten, SIZE(rqvblten), 'rqvblten', 1)
      CALL gpu_acquire_r(rqcblten, SIZE(rqcblten), 'rqcblten', 1)
      CALL gpu_acquire_r(rqiblten, SIZE(rqiblten), 'rqiblten', 1)
    END IF
    CALL calculate_phy_tend_hip(c1, c2, mut, muu, muv, pi3d, rthraten, rublten, rvblten, &
         rthblten, rqvblten, rqcblten, rqiblten, rucuten, rvcuten, rthcuten, rqvcuten, &
         rqccuten, rqrcuten, rqicuten, rqscuten, rushten, rvshten, rthshten, rqvshten, &
         rqcshten, rqrshten, rqishten, rqsshten, rqgshten, rundgdten, rvndgdten, &
         rthndgdten, rqvndgdten, rmundgdten, ruiauten, rviauten, rthiauten, rqviauten, &
         rqciauten, rqriauten, rqiiauten, rqsiauten, rqgiauten, rmuiauten, rphiauten, &
         u_iau, v_iau, t_iau, ph_iau, mu_iau, qv_iau, qc_iau, qr_iau, qi_iau, qs_iau, &
         qg_iau, itimestep, scalar, scalar_tend, num_scalar, tracer, tracer_tend, &
         num_tracer, cfi, cxi, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_calculate_phy_tend')
    CALL gpu_host_read_r(c1, SIZE(c1))
    CALL gpu_host_read_r(c2, SIZE(c2))
    CALL gpu_host_read_r(mut, SIZE(mut))
    CALL gpu_host_read_r(muu, SIZE(muu))
    CALL gpu_host_read_r(muv, SIZE(muv))
    CALL gpu_host_read_r(pi3d, SIZE(pi3d))
    CALL gpu_host_read_r(rthraten, SIZE(rthraten))
    CALL gpu_host_read_r(rublten, SIZE(rublten))
    CALL gpu_host_read_r(rvblten, SIZE(rvblten))
    CALL gpu_host_read_r(rthblten, SIZE(rthblten))
    CALL gpu_host_read_r(rqvblten, SIZE(rqvblten))
    CALL gpu_host_read_r(rqcblten, SIZE(rqcblten))
    CALL gpu_host_read_r(rqiblten, SIZE(rqiblten))
    CALL gpu_host_read_r(rucuten, SIZE(rucuten))
    CALL gpu_host_read_r(rvcuten, SIZE(rvcuten))
    CALL gpu_host_read_r(rthcuten, SIZE(rthcuten))
    CALL gpu_host_read_r(rqvcuten, SIZE(rqvcuten))
    CALL gpu_host_read_r(rqccuten, SIZE(rqccuten))
    CALL gpu_host_read_r(rqrcuten, SIZE(rqrcuten))
    CALL gpu_host_read_r(rqicuten, SIZE(rqicuten))
    CALL gpu_host_read_r(rqscuten, SIZE(rqscuten))
    CALL gpu_host_read_r(rushten, SIZE(rushten))
    CALL gpu_host_read_r(rvshten, SIZE(rvshten))
    CALL gpu_host_read_r(rthshten, SIZE(rthshten))
    CALL gpu_host_read_r(rqvshten, SIZE(rqvshten))
    CALL gpu_host_read_r(rqcshten, SIZE(rqcshten))
    CALL gpu_host_read_r(rqrshten, SIZE(rqrshten))
    CALL gpu_host_read_r(rqishten, SIZE(rqishten))
    CALL gpu_host_read_r(rqsshten, SIZE(rqsshten))
    CALL gpu_host_read_r(rqgshten, SIZE(rqgshten))
    CALL gpu_host_read_r(rundgdten, SIZE(rundgdten))
    CALL gpu_host_read_r(rvndgdten, SIZE(rvndgdten))
    CALL gpu_host_read_r(rthndgdten, SIZE(rthndgdten))
    CALL gpu_host_read_r(rqvndgdten, SIZE(rqvndgdten))
    CALL gpu_host_read_r(rmundgdten, SIZE(rmundgdten))
    CALL gpu_host_read_r(ruiauten, SIZE(ruiauten))
    CALL gpu_host_read_r(rviauten, SIZE(rviauten))
    CALL gpu_host_read_r(rthiauten, SIZE(rthiauten))
    CALL gpu_host_read_r(rqviauten, SIZE(rqviauten))
    CALL gpu_host_read_r(rqciauten, SIZE(rqciauten))
    CALL gpu_host_read_r(rqriauten, SIZE(rqriauten))
    CALL gpu_host_read_r(rqiiauten, SIZE(rqiiauten))
    CALL gpu_host_read_r(rqsiauten, SIZE(rqsiauten))
    CALL gpu_host_read_r(rqgiauten, SIZE(rqgiauten))
    CALL gpu_host_read_r(rmuiauten, SIZE(rmuiauten))
    CALL gpu_host_read_r(rphiauten, SIZE(rphiauten))
    CALL gpu_host_read_r(u_iau, SIZE(u_iau))
    CALL gpu_host_read_r(v_iau, SIZE(v_iau))
    CALL gpu_host_read_r(t_iau, SIZE(t_iau))
    CALL gpu_host_read_r(ph_iau, SIZE(ph_iau))
    CALL gpu_host_read_r(mu_iau, SIZE(mu_iau))
    CALL gpu_host_read_r(qv_iau, SIZE(qv_iau))
    CALL gpu_host_read_r(qc_iau, SIZE(qc_iau))
    CALL gpu_host_read_r(qr_iau, SIZE(qr_iau))
    CALL gpu_host_read_r(qi_iau, SIZE(qi_iau))
    CALL gpu_host_read_r(qs_iau, SIZE(qs_iau))
    CALL gpu_host_read_r(qg_iau, SIZE(qg_iau))
    CALL gpu_host_read_r(scalar, SIZE(scalar))
    CALL gpu_host_read_r(scalar_tend, SIZE(scalar_tend))
    CALL gpu_host_read_r(tracer, SIZE(tracer))
    CALL gpu_host_read_r(tracer_tend, SIZE(tracer_tend))
    CALL calculate_phy_tend_cpu(config_flags, c1, c2, mut, muu, muv, pi3d, rthraten, &
         rublten, rvblten, rthblten, rqvblten, rqcblten, rqiblten, rucuten, rvcuten, &
         rthcuten, rqvcuten, rqccuten, rqrcuten, rqicuten, rqscuten, rushten, rvshten, &
         rthshten, rqvshten, rqcshten, rqrshten, rqishten, rqsshten, rqgshten, rundgdten, &
         rvndgdten, rthndgdten, rqvndgdten, rmundgdten, ruiauten, rviauten, rthiauten, &
         rqviauten, rqciauten, rqriauten, rqiiauten, rqsiauten, rqgiauten, rmuiauten, &
         rphiauten, u_iau, v_iau, t_iau, ph_iau, mu_iau, qv_iau, qc_iau, qr_iau, qi_iau, &
         qs_iau, qg_iau, itimestep, scalar, scalar_tend, num_scalar, tracer, tracer_tend, &
         num_tracer, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, &
         jts, jte, kts, kte)
    CALL gpu_host_wrote_r(rthraten, SIZE(rthraten))
    CALL gpu_host_wrote_r(rublten, SIZE(rublten))
    CALL gpu_host_wrote_r(rvblten, SIZE(rvblten))
    CALL gpu_host_wrote_r(rthblten, SIZE(rthblten))
    CALL gpu_host_wrote_r(rqvblten, SIZE(rqvblten))
    CALL gpu_host_wrote_r(rqcblten, SIZE(rqcblten))
    CALL gpu_host_wrote_r(rqiblten, SIZE(rqiblten))
    CALL gpu_host_wrote_r(rucuten, SIZE(rucuten))
    CALL gpu_host_wrote_r(rvcuten, SIZE(rvcuten))
    CALL gpu_host_wrote_r(rthcuten, SIZE(rthcuten))
    CALL gpu_host_wrote_r(rqvcuten, SIZE(rqvcuten))
    CALL gpu_host_wrote_r(rqccuten, SIZE(rqccuten))
    CALL gpu_host_wrote_r(rqrcuten, SIZE(rqrcuten))
    CALL gpu_host_wrote_r(rqicuten, SIZE(rqicuten))
    CALL gpu_host_wrote_r(rqscuten, SIZE(rqscuten))
    CALL gpu_host_wrote_r(rushten, SIZE(rushten))
    CALL gpu_host_wrote_r(rvshten, SIZE(rvshten))
    CALL gpu_host_wrote_r(rthshten, SIZE(rthshten))
    CALL gpu_host_wrote_r(rqvshten, SIZE(rqvshten))
    CALL gpu_host_wrote_r(rqcshten, SIZE(rqcshten))
    CALL gpu_host_wrote_r(rqrshten, SIZE(rqrshten))
    CALL gpu_host_wrote_r(rqishten, SIZE(rqishten))
    CALL gpu_host_wrote_r(rqsshten, SIZE(rqsshten))
    CALL gpu_host_wrote_r(rqgshten, SIZE(rqgshten))
    CALL gpu_host_wrote_r(rundgdten, SIZE(rundgdten))
    CALL gpu_host_wrote_r(rvndgdten, SIZE(rvndgdten))
    CALL gpu_host_wrote_r(rthndgdten, SIZE(rthndgdten))
    CALL gpu_host_wrote_r(rqvndgdten, SIZE(rqvndgdten))
    CALL gpu_host_wrote_r(rmundgdten, SIZE(rmundgdten))
    CALL gpu_host_wrote_r(ruiauten, SIZE(ruiauten))
    CALL gpu_host_wrote_r(rviauten, SIZE(rviauten))
    CALL gpu_host_wrote_r(rthiauten, SIZE(rthiauten))
    CALL gpu_host_wrote_r(rqviauten, SIZE(rqviauten))
    CALL gpu_host_wrote_r(rqciauten, SIZE(rqciauten))
    CALL gpu_host_wrote_r(rqriauten, SIZE(rqriauten))
    CALL gpu_host_wrote_r(rqiiauten, SIZE(rqiiauten))
    CALL gpu_host_wrote_r(rqsiauten, SIZE(rqsiauten))
    CALL gpu_host_wrote_r(rqgiauten, SIZE(rqgiauten))
    CALL gpu_host_wrote_r(rmuiauten, SIZE(rmuiauten))
    CALL gpu_host_wrote_r(rphiauten, SIZE(rphiauten))
    CALL gpu_host_wrote_r(scalar, SIZE(scalar))
    CALL gpu_host_wrote_r(scalar_tend, SIZE(scalar_tend))
    CALL gpu_host_wrote_r(tracer, SIZE(tracer))
    CALL gpu_host_wrote_r(tracer_tend, SIZE(tracer_tend))
    GO TO 9999
  END IF
#endif
  CALL calculate_phy_tend_cpu(config_flags, c1, c2, mut, muu, muv, pi3d, rthraten, rublten, &
       rvblten, rthblten, rqvblten, rqcblten, rqiblten, rucuten, rvcuten, rthcuten, &
       rqvcuten, rqccuten, rqrcuten, rqicuten, rqscuten, rushten, rvshten, rthshten, &
       rqvshten, rqcshten, rqrshten, rqishten, rqsshten, rqgshten, rundgdten, rvndgdten, &
       rthndgdten, rqvndgdten, rmundgdten, ruiauten, rviauten, rthiauten, rqviauten, &
       rqciauten, rqriauten, rqiiauten, rqsiauten, rqgiauten, rmuiauten, rphiauten, u_iau, &
       v_iau, t_iau, ph_iau, mu_iau, qv_iau, qc_iau, qr_iau, qi_iau, qs_iau, qg_iau, &
       itimestep, scalar, scalar_tend, num_scalar, tracer, tracer_tend, num_tracer, ids, &
       ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'rthraten', rthraten, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'rublten', rublten, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'rvblten', rvblten, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'rthblten', rthblten, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'rqvblten', rqvblten, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'rqcblten', rqcblten, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'rqiblten', rqiblten, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('calculate_phy_tend')
#endif
END SUBROUTINE calculate_phy_tend
!=== END GPU DISPATCH calculate_phy_tend ===
SUBROUTINE calculate_phy_tend_cpu (config_flags,c1,c2,                     &
                     mut,muu,muv,pi3d,                                 &
                     RTHRATEN,                                         &
                     RUBLTEN,RVBLTEN,RTHBLTEN,                         &
                     RQVBLTEN,RQCBLTEN,RQIBLTEN,                       &
                     RUCUTEN,RVCUTEN,RTHCUTEN,                         &
                     RQVCUTEN,RQCCUTEN,RQRCUTEN,                       &
                     RQICUTEN,RQSCUTEN,                                &
                     RUSHTEN,RVSHTEN,RTHSHTEN,                         &
                     RQVSHTEN,RQCSHTEN,RQRSHTEN,                       &
                     RQISHTEN,RQSSHTEN,RQGSHTEN,                       &
                     RUNDGDTEN,RVNDGDTEN,RTHNDGDTEN,RQVNDGDTEN,        &
                     RMUNDGDTEN,                                       &
                     ruiauten,rviauten,rthiauten,                      &
                     rqviauten,rqciauten,rqriauten,                    &
                     rqiiauten,rqsiauten,rqgiauten,                    &
                     rmuiauten,rphiauten,                              &
                     u_iau,v_iau,t_iau,ph_iau,                         &
                     mu_iau,qv_iau,qc_iau,qr_iau,                      &
                     qi_iau,qs_iau,qg_iau,                             &
                     itimestep,                                        &
                     scalar, scalar_tend, num_scalar,                  &
                     tracer, tracer_tend, num_tracer,                  &
                     ids,ide, jds,jde, kds,kde,                        &
                     ims,ime, jms,jme, kms,kme,                        &
                     its,ite, jts,jte, kts,kte                         )
!-----------------------------------------------------------------------
      IMPLICIT NONE

      TYPE(grid_config_rec_type), INTENT(IN)     ::      config_flags

      INTEGER,  INTENT(IN   )   ::          num_scalar, num_tracer
      INTEGER,  INTENT(IN   )   ::          ids,ide, jds,jde, kds,kde, &
                                            ims,ime, jms,jme, kms,kme, &
                                            its,ite, jts,jte, kts,kte

      REAL,     DIMENSION( ims:ime, kms:kme, jms:jme )               , &
                INTENT(IN   )   ::                               pi3d

      REAL,     DIMENSION( kms:kme )                                 , &
                INTENT(IN   )   ::                               c1, c2
                                                                 
      REAL,     DIMENSION( ims:ime, jms:jme )                        , &
                INTENT(IN   )   ::                                mut, &
                                                                  muu, &
                                                                  muv
      
                                                           
! radiation

      REAL,     DIMENSION( ims:ime, kms:kme, jms:jme ),                &
                INTENT(INOUT)   ::                           RTHRATEN

! cumulus

      REAL,     DIMENSION( ims:ime , kms:kme , jms:jme ),              &
                INTENT(INOUT)   ::                                     &
                                                              RUCUTEN, &
                                                              RVCUTEN, &
                                                             RTHCUTEN, &
                                                             RQVCUTEN, &
                                                             RQCCUTEN, &
                                                             RQRCUTEN, &
                                                             RQICUTEN, &
                                                             RQSCUTEN, &
                                                              RUSHTEN, &
                                                              RVSHTEN, &
                                                             RTHSHTEN, &
                                                             RQVSHTEN, &
                                                             RQCSHTEN, &
                                                             RQRSHTEN, &
                                                             RQISHTEN, &
                                                             RQSSHTEN, &
                                                             RQGSHTEN

! pbl

      REAL,     DIMENSION( ims:ime, kms:kme, jms:jme )               , &
                INTENT(INOUT)   ::                            RUBLTEN, &
                                                              RVBLTEN, &
                                                             RTHBLTEN, &
                                                             RQVBLTEN, &
                                                             RQCBLTEN, &
                                                             RQIBLTEN

! fdda

      REAL,     DIMENSION( ims:ime, kms:kme, jms:jme )               , &
                INTENT(INOUT)   ::                            RUNDGDTEN, &
                                                              RVNDGDTEN, &
                                                             RTHNDGDTEN, &
                                                             RQVNDGDTEN
      REAL,     DIMENSION( ims:ime, jms:jme )               , &
                INTENT(INOUT)   ::                           RMUNDGDTEN

! iau
      REAL,     DIMENSION( ims:ime , kms:kme , jms:jme ),              &
                INTENT(INOUT)   ::                           RUIAUTEN, &
                                                             RVIAUTEN, &
                                                            RTHIAUTEN, &
                                                            RPHIAUTEN, &
                                                            RQVIAUTEN, &
                                                            RQCIAUTEN, &
                                                            RQRIAUTEN, &
                                                            RQIIAUTEN, &
                                                            RQSIAUTEN, &
                                                            RQGIAUTEN   

      REAL,     DIMENSION( ims:ime, jms:jme ),                         &
                INTENT(INOUT)   ::                          RMUIAUTEN

      REAL,     DIMENSION( ims:ime , kms:kme , jms:jme ),              &
                INTENT(IN   )   ::                                     &
                                                                u_iau, &
                                                                v_iau, &
                                                                t_iau, &
                                                               ph_iau, &
                                                               qv_iau, &
                                                               qc_iau, &
                                                               qr_iau, &
                                                               qs_iau, &
                                                               qi_iau, &
                                                               qg_iau   

      REAL,     DIMENSION( ims:ime, jms:jme ),                         &
                INTENT(IN   )   ::                             mu_iau

! 4d arrays

    REAL    ,DIMENSION(ims:ime,kms:kme,jms:jme,num_tracer),INTENT(INOUT)   :: tracer
    REAL    ,DIMENSION(ims:ime,kms:kme,jms:jme,num_tracer),INTENT(INOUT)   :: tracer_tend
    REAL    ,DIMENSION(ims:ime,kms:kme,jms:jme,num_scalar),INTENT(INOUT)   :: scalar
    REAL    ,DIMENSION(ims:ime,kms:kme,jms:jme,num_scalar),INTENT(INOUT)   :: scalar_tend

      INTEGER :: itimestep
      INTEGER :: i,k,j, im
      INTEGER :: itf,ktf,jtf,itsu,jtsv

! local
    real   :: wgt_iau

!-----------------------------------------------------------------------

!<DESCRIPTION>
!
!  calculate_phy_tend couples the physics tendencies to the column mass (mu),
!  because prognostic equations are in flux form, but physics tendencies are
!  computed for uncoupled variables.
!
!</DESCRIPTION>

      itf=MIN(ite,ide-1)
      jtf=MIN(jte,jde-1)
      ktf=MIN(kte,kde-1)
      itsu=MAX(its,ids+1)
      jtsv=MAX(jts,jds+1)

! radiation

   IF (config_flags%ra_lw_physics .gt. 0 .or. config_flags%ra_sw_physics .gt. 0) THEN

      DO J=jts,jtf
      DO K=kts,ktf
      DO I=its,itf
         RTHRATEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RTHRATEN(I,K,J)
      ENDDO
      ENDDO
      ENDDO

   ENDIF

! cumulus

   IF (config_flags%cu_physics .gt. 0) THEN

      DO J=jts,jtf
      DO K=kts,ktf
      DO I=its,itf
         RUCUTEN(I,K,J) =(c1(k)*mut(I,J)+c2(k))*RUCUTEN(I,K,J)
         RVCUTEN(I,K,J) =(c1(k)*mut(I,J)+c2(k))*RVCUTEN(I,K,J)
         RTHCUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RTHCUTEN(I,K,J)
         RQVCUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQVCUTEN(I,K,J)
      ENDDO
      ENDDO
      ENDDO

      IF (P_QC .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQCCUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQCCUTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF (P_QR .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQRCUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQRCUTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF (P_QI .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQICUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQICUTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF(P_QS .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQSCUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQSCUTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

   ENDIF

! shallow cumulus

   IF (config_flags%shcu_physics .gt. 0) THEN

      DO J=jts,jtf
      DO K=kts,ktf
      DO I=its,itf
         RUSHTEN(I,K,J) =(c1(k)*mut(I,J)+c2(k))*RUSHTEN(I,K,J)
         RVSHTEN(I,K,J) =(c1(k)*mut(I,J)+c2(k))*RVSHTEN(I,K,J)
         RTHSHTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RTHSHTEN(I,K,J)
         RQVSHTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQVSHTEN(I,K,J)
      ENDDO
      ENDDO
      ENDDO

      IF (P_QC .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQCSHTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQCSHTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF (P_QR .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQRSHTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQRSHTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF (P_QI .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQISHTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQISHTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF(P_QS .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQSSHTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQSSHTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF(P_QG .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQGSHTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQGSHTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

   ENDIF

! pbl

   IF (config_flags%bl_pbl_physics .gt. 0) THEN

      DO J=jts,jtf
      DO K=kts,ktf
      DO I=its,itf
         RUBLTEN(I,K,J) =(c1(k)*mut(I,J)+c2(k))*RUBLTEN(I,K,J)
         RVBLTEN(I,K,J) =(c1(k)*mut(I,J)+c2(k))*RVBLTEN(I,K,J)
         RTHBLTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RTHBLTEN(I,K,J)
      ENDDO
      ENDDO
      ENDDO

      IF (P_QV .ge. PARAM_FIRST_SCALAR) THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQVBLTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQVBLTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF (P_QC .ge. PARAM_FIRST_SCALAR) THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
           RQCBLTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQCBLTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF (P_QI .ge. PARAM_FIRST_SCALAR) THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQIBLTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQIBLTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

    ENDIF

! fdda
! note fdda u and v tendencies are staggered, also only interior points have muu/muv,
!   so only couple those

   IF (config_flags%grid_fdda .gt. 0) THEN

      DO J=jts,jtf
      DO K=kts,ktf
      DO I=itsu,itf
!     if( i == itf/2 .AND. j == jtf/2 .AND. k == ktf/2 ) &
!     write(*,'(a,3i6,e15.5)') 'u_ten before=',i,k,j, RUNDGDTEN(i,k,j)
         RUNDGDTEN(I,K,J) =(c1(k)*muu(I,J)+c2(k))*RUNDGDTEN(I,K,J)
!        if( i == itf/2 .AND. j == jtf/2 .AND. k==ktf/2 ) &
!          write(*,'(a,2f15.5)') 'mu, muu=',(c1(k)*mut(I,J)+c2(k)), (c1(k)*muu(i,j)+c2(k))
!     if( i == itf/2 .AND. j == jtf/2 .AND. k == ktf/2 ) &
!     write(*,'(a,3i6,e15.5)') 'u_ten after=',i,k,j, RUNDGDTEN(i,k,j)
!     if( RUNDGDTEN(i,k,j) > 30.0 ) write(*,*) 'IKJ=',i,k,j
      ENDDO
      ENDDO
      ENDDO
!     write(*,'(a,e15.5)') 'u_ten MAXIMUM after=', maxval(RUNDGDTEN)
      DO J=jtsv,jtf
      DO K=kts,ktf
      DO I=its,itf
         RVNDGDTEN(I,K,J) =(c1(k)*muv(I,J)+c2(k))*RVNDGDTEN(I,K,J)
      ENDDO
      ENDDO
      ENDDO
      DO J=jts,jtf
      DO K=kts,ktf
      DO I=its,itf
!     if( i == itf/2 .AND. j == jtf/2 .AND. k == ktf/2 ) &
!     write(*,'(a,3i6,e15.5)') 'th before=',i,k,j, RTHNDGDTEN(I,K,J)
         RTHNDGDTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RTHNDGDTEN(I,K,J)
!        RMUNDGDTEN(I,J) - no coupling
!     if( i == itf/2 .AND. j == jtf/2 .AND. k == ktf/2 ) &
!     write(*,'(a,3i6,e15.5)') 'th after=',i,k,j, RTHNDGDTEN(I,K,J)
      ENDDO
      ENDDO
      ENDDO

      IF (P_QV .ge. PARAM_FIRST_SCALAR) THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQVNDGDTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*RQVNDGDTEN(I,K,J)
         ENDDO
         ENDDO
         ENDDO
      ENDIF

    ENDIF

! 4d couple scalar tendencies that have only uncoupled physics tendencies at this point

   DO im = PARAM_FIRST_SCALAR,num_scalar
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            scalar_tend(I,K,J,im)=(c1(k)*mut(I,J)+c2(k))*scalar_tend(I,K,J,im)
         ENDDO
         ENDDO
         ENDDO
   ENDDO

   DO im = PARAM_FIRST_SCALAR,num_tracer
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            tracer_tend(I,K,J,im)=(c1(k)*mut(I,J)+c2(k))*tracer_tend(I,K,J,im)
         ENDDO
         ENDDO
         ENDDO
   ENDDO

! IAU (Incremental Analysis Updates)

   IF (config_flags%iau .gt. 0) THEN

      wgt_iau = iau_coef(config_flags%iau_time_window_sec,config_flags%dt,itimestep)

      DO J=jts,jtf
      DO K=kts,ktf
      DO I=its,itf
         RUIAUTEN(I,K,J) =(c1(k)*mut(I,J)+c2(k))*U_IAU(I,K,J)*WGT_IAU
         RVIAUTEN(I,K,J) =(c1(k)*mut(I,J)+c2(k))*V_IAU(I,K,J)*WGT_IAU
         RTHIAUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*T_IAU(I,K,J)*WGT_IAU
         RQVIAUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*QV_IAU(I,K,J)*WGT_IAU
      ENDDO
      ENDDO
      ENDDO

      DO J=jts,jtf
      DO K=kts,ktf+1
      DO I=its,itf
         RPHIAUTEN(I,K,J)=PH_IAU(I,K,J)*WGT_IAU
      ENDDO 
      ENDDO
      ENDDO

      DO J=jts,jtf
      DO I=its,itf
         RMUIAUTEN(I,J) =MU_IAU(I,J)*WGT_IAU
      ENDDO
      ENDDO

      IF (P_QC .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQCIAUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*QC_IAU(I,K,J)*WGT_IAU
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF (P_QR .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQRIAUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*QR_IAU(I,K,J)*WGT_IAU
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF (P_QI .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQIIAUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*QI_IAU(I,K,J)*WGT_IAU
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF(P_QS .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQSIAUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*QS_IAU(I,K,J)*WGT_IAU
         ENDDO
         ENDDO
         ENDDO
      ENDIF

      IF(P_QG .ge. PARAM_FIRST_SCALAR)THEN
         DO J=jts,jtf
         DO K=kts,ktf
         DO I=its,itf
            RQGIAUTEN(I,K,J)=(c1(k)*mut(I,J)+c2(k))*QG_IAU(I,K,J)*WGT_IAU
         ENDDO
         ENDDO
         ENDDO
      ENDIF

   ENDIF

END SUBROUTINE calculate_phy_tend_cpu

!-----------------------------------------------------------------------

SUBROUTINE positive_definite_filter ( a,                          &
                                      ids,ide, jds,jde, kds,kde,  &
                                      ims,ime, jms,jme, kms,kme,  &
                                      its,ite, jts,jte, kts,kte  )

  IMPLICIT NONE

  INTEGER,  INTENT(IN   )   ::          ids,ide, jds,jde, kds,kde, &
                                        ims,ime, jms,jme, kms,kme, &
                                        its,ite, jts,jte, kts,kte

  REAL, DIMENSION( ims:ime , kms:kme , jms:jme  ), INTENT(INOUT) :: a

  INTEGER :: i,k,j

!<DESCRIPTION>
!
! debug and testing code for bounding a variable
!
!</DESCRIPTION>

  DO j=jts,min(jte,jde-1)
  DO k=kts,kte-1
  DO i=its,min(ite,ide-1)
!    a(i,k,j) = max(a(i,k,j),0.)
    a(i,k,j) = min(1000.,max(a(i,k,j),0.))
  ENDDO
  ENDDO
  ENDDO

  END SUBROUTINE positive_definite_filter

!-----------------------------------------------------------------------

!=== BEGIN GPU DISPATCH bound_tke (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE bound_tke (tke, tke_upper_bound, ids, ide, jds, jde, kds, kde, ims, ime, jms, &
     jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: tke
  REAL, INTENT(IN) :: tke_upper_bound
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
#ifdef WRF_HIP
  IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
    CALL gpu_site('fb_bound_tke')
    CALL gpu_host_read_r(tke, SIZE(tke))
    CALL bound_tke_cpu(tke, tke_upper_bound, ids, ide, jds, jde, kds, kde, ims, ime, jms, &
         jme, kms, kme, its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(tke, SIZE(tke))
    GO TO 9999
  END IF
#endif
  CALL bound_tke_cpu(tke, tke_upper_bound, ids, ide, jds, jde, kds, kde, ims, ime, jms, &
       jme, kms, kme, its, ite, jts, jte, kts, kte)
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('bound_tke')
#endif
END SUBROUTINE bound_tke
!=== END GPU DISPATCH bound_tke ===
SUBROUTINE bound_tke_cpu ( tke, tke_upper_bound,       &
                       ids,ide, jds,jde, kds,kde,  &
                       ims,ime, jms,jme, kms,kme,  &
                       its,ite, jts,jte, kts,kte  )

  IMPLICIT NONE

  INTEGER,  INTENT(IN   )   ::          ids,ide, jds,jde, kds,kde, &
                                        ims,ime, jms,jme, kms,kme, &
                                        its,ite, jts,jte, kts,kte

  REAL, DIMENSION( ims:ime , kms:kme , jms:jme  ), INTENT(INOUT) :: tke
  REAL, INTENT(   IN) :: tke_upper_bound

  INTEGER :: i,k,j

!<DESCRIPTION>
!
! bounds tke between zero and tke_upper_bound.
!
!</DESCRIPTION>

  DO j=jts,min(jte,jde-1)
  DO k=kts,kte-1
  DO i=its,min(ite,ide-1)
    tke(i,k,j) = min(tke_upper_bound,max(tke(i,k,j),0.))
  ENDDO
  ENDDO
  ENDDO

  END SUBROUTINE bound_tke_cpu

!-----------------------------------------------------------------------

!=== BEGIN GPU DISPATCH bound_qna (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE bound_qna (qna, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, &
     ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: qna
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
#ifdef WRF_HIP
  IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
    CALL gpu_site('fb_bound_qna')
    CALL gpu_host_read_r(qna, SIZE(qna))
    CALL bound_qna_cpu(qna, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(qna, SIZE(qna))
    GO TO 9999
  END IF
#endif
  CALL bound_qna_cpu(qna, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, &
       ite, jts, jte, kts, kte)
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('bound_qna')
#endif
END SUBROUTINE bound_qna
!=== END GPU DISPATCH bound_qna ===
SUBROUTINE bound_qna_cpu ( qna,                        &
                       ids,ide, jds,jde, kds,kde,  &
                       ims,ime, jms,jme, kms,kme,  &
                       its,ite, jts,jte, kts,kte  )

  IMPLICIT NONE

  INTEGER,  INTENT(IN   )   ::          ids,ide, jds,jde, kds,kde, &
                                        ims,ime, jms,jme, kms,kme, &
                                        its,ite, jts,jte, kts,kte

  REAL, DIMENSION( ims:ime , kms:kme , jms:jme  ), INTENT(INOUT) :: qna

  INTEGER :: i,k,j

!<DESCRIPTION>
!
! bounds aerosol between zero and current value
!
!</DESCRIPTION>

  DO j=jts,min(jte,jde-1)
  DO k=kts,kte-1
  DO i=its,min(ite,ide-1)
    qna(i,k,j) = max(qna(i,k,j),0.)
  ENDDO
  ENDDO
  ENDDO

  END SUBROUTINE bound_qna_cpu

!----------------------------------------------------------------------------------
!cyl: Implement the forward Lagrangian trajectory calculation in WRF
!Chiaying Lee RSMAS/UM
!----------------------------------------------------------------------------------
subroutine trajectory (     grid,config_flags,               &
                            dt,itimestep,ru_m, rv_m, ww_m,   &
                            mut,muu,muv,c1h,c2h,c1f,c2f,     &
                            rdx, rdy, rdn, rdnw,rdzw,        &
                            traj_i,traj_j,traj_k,            &
                            traj_long,traj_lat,              &
                            xlong,xlat,                      &
                            msft,msfu,msfv,                  &
                            ids, ide, jds, jde, kds, kde,    &
                            ims, ime, jms, jme, kms, kme,    &
                            its, ite, jts, jte, kts, kte    )

!---------------------------------------------------------------------------------------------------

  use module_date_time
  use module_utility
  use module_domain, only  : domain_clock_get
  use module_trajectory, only  : traject, traj_cnt

  implicit none
!---------------------------------------------------------------------------------------------------
! Subroutine trajectory calculates forward Lagrangian trajectory  
! of the selecting points. The trajectory of each point is subjected to u, v, and w.
! (Lee and Chen 2013, MWR).     
!
! The trajectories is initialized with given longitude (degree), latitude (degree), and height(eta level).
!
!--traj_i grid number in x direction (on mass grid), float
!--traj_j grid number in y direction (on mass grid), float
!--traj_k grid number in z direction (on mass grid), float
!--traj_long longitude of trajectories, float
!--traj_lat longitude of trajectories, float
!
!--------------------------------------------------------------------------------------------------
  TYPE(proj_info) :: proj
  TYPE(domain), INTENT(IN) :: grid
  TYPE (grid_config_rec_type) , INTENT(IN)          :: config_flags
  INTEGER ,                INTENT(IN   ) :: ids, ide, jds, jde, kds, kde, &
                                             ims, ime, jms, jme, kms, kme, &
                                             its, ite, jts, jte, kts, kte
   INTEGER ,                                      INTENT(IN   ) :: itimestep
   REAL ,                                      INTENT(IN   ) :: rdx,     &
                                                                rdy,     &
                                                                dt
   REAL , DIMENSION( kms:kme ) ,               INTENT(IN   ) :: rdn,     &
                                                                rdnw

   REAL , DIMENSION( kms:kme ) ,               INTENT(IN   ) :: c1h, c2h, c1f, c2f

   REAL , DIMENSION( ims:ime , kms:kme, jms:jme  ) ,              &
                                        INTENT(IN   ) :: ru_m,     &
                                                         rv_m,     &
                                                         ww_m
   REAL , DIMENSION( ims:ime , jms:jme  ) ,              &
                                        INTENT(IN   ) ::xlong, xlat

  real, dimension(1:config_flags%num_traj), intent(inout) :: traj_i,traj_j,traj_k
  real, dimension(1:config_flags%num_traj), intent(inout) :: traj_long,traj_lat
  real, dimension(ims:ime,kms:kme,jms:jme),intent(in) :: rdzw
  real, dimension(ims:ime,kms:kme,jms:jme)::u,v,w
  real, dimension(ims:ime,jms:jme),intent(in)::msft,msfu,msfv
  real, dimension(ims:ime,jms:jme),intent(in)::muu,muv,mut
  integer :: j,k
  integer :: i_beg,i_end
  integer :: i_traj,j_traj,k_traj,tjk
  integer :: dm
  real :: traj_u,traj_v,traj_w
  real :: rdx_grid,rdy_grid,rdz_grid
  real :: deltx, delty, deltz,ax
  real :: const1
  real :: temp_i,temp_j
  integer :: i_u,j_v,k_w
  real :: u_a,u_b,u_c,u_d,v_a,v_b,v_c,v_d,w_a,w_b,w_c,w_d
  real :: d_a,d_b,d_c,d_d
  real :: u_temp_upper,u_temp_lower
  real :: v_temp_upper,v_temp_lower
  real :: w_temp_upper,w_temp_lower
  real :: eta_old, eta_new
  integer :: keta, keta_temp
  character(len=19)  :: current_timestr, next_timestr, wrk_timestr
  character(len=256) :: dbg_mes
  logical :: has_proj_map
! varalbe for map projectory
  real:: known_lat, known_lon
  TYPE (grid_config_rec_type) :: config_flags_temp
  TYPE(WRFU_Time) :: current_time, next_time
  TYPE(WRFU_Time) :: start_time, stop_time

  config_flags_temp = config_flags
  call trajmapproj(grid, config_flags_temp,proj)


! convert ru_m, rv_m and ww_m in u,v,w
   const1=1.0/2.0/sqrt(2.0)

   dm = grid%id

   write(dbg_mes,'(''trajectory('',i2.2,''): Entering trajectory'')') dm
   call wrf_debug(200,trim(dbg_mes) )

   i_beg = max( 1,its-1 )
   i_end = min( ite+2,ide-1 )
   do j=max(1,jts-1),min(jte+2,jde-1)
     do k=kms,kme-1
       u(its:i_end,k,j)=ru_m(its:i_end,k,j)/(c1h(k)*MUU(its:i_end,j)+c2h(k))*msfu(its:i_end,j)
       v(its:i_end,k,j)=rv_m(its:i_end,k,j)/(c1h(k)*MUV(its:i_end,j)+c2h(k))*msfv(its:i_end,j)
     enddo
     do k=kms,kme
       w(its:i_end,k,j)=ww_m(its:i_end,k,j)/(c1f(k)*MUT(its:i_end,j)+c2f(k))*msft(its:i_end,j)
     enddo
   enddo
          has_proj_map  = &
           ( proj%code .EQ. PROJ_LC           ) .OR. &
           ( proj%code .EQ. PROJ_PS_WGS84     ) .OR. &
           ( proj%code .EQ. PROJ_ALBERS_NAD83 ) .OR. &
           ( proj%code .EQ. PROJ_MERC         ) .OR. &
           ( proj%code .EQ. PROJ_LATLON       ) .OR. &
           ( proj%code .EQ. PROJ_CYL          ) .OR. &
           ( proj%code .EQ. PROJ_CASSINI      ) .OR. &
           ( proj%code .EQ. PROJ_GAUSS        ) .OR. &
           ( proj%code .EQ. PROJ_ROTLL        )

traj_loop: &
do tjk = 1,traj_cnt(dm)
!do tjk = 1,config_flags%num_traj
traj_is_active: &
    if (traj_i(tjk) .ne. -9999.0) then
      eta_old = 0.0
      eta_new = 0.0
      keta      = 0
      keta_temp = 0
      if( has_proj_map ) then
        call latlon_to_ij (proj, &
traj_lat(tjk),traj_long(tjk),traj_i(tjk),traj_j(tjk))
      end if

      i_traj = floor(traj_i(tjk)) ! find the lower_left_bottom corner for
!trajectory
      j_traj = floor(traj_j(tjk)) !
      k_traj = floor(traj_k(tjk)) !
traj_in_domain: &
      if ((i_traj .ge. its .and. i_traj .le. ite .and. i_traj .lt. ide) .and. &
          (j_traj .ge. jts .and. j_traj .le. jte .and. j_traj .lt. jde) .and. &
          (k_traj .le. kte .and. k_traj .lt. kde)) then
!-----------------------------------------------------------------------------
!  is trajectory in time interval?
!-----------------------------------------------------------------------------
         call domain_clock_get( grid, current_time=current_time, &
current_timestr=current_timestr)
         call geth_newdate( next_timestr, current_timestr, int(grid%dt) )
         call wrf_atotime( next_timestr, next_time )
         wrk_timestr(1:19) = traject(tjk,dm)%start_time(1:19)
!        write(*,*) ' '
!        write(*,*) traject(tjk,dm)
!        write(dbg_mes,'(''trajectory('',i2,2,''): tjk,start_time = '',i3,1x,a)') &
!                     dm,tjk,wrk_timestr
!        call wrf_debug( 200,trim(dbg_mes) )
         call wrf_atotime( wrk_timestr(1:19), start_time )
         wrk_timestr(1:19) = traject(tjk,dm)%stop_time(1:19)
         call wrf_atotime( wrk_timestr(1:19), stop_time )
is_in_time_interval: &
         if( next_time .ge. start_time .and. next_time .le. stop_time &
                                       .and. .not. traject(tjk,dm)%is_stationary ) then
! for u : check x stagger
        if (traj_i(tjk)-real(floor(traj_i(tjk))) .ge. 0.5 ) then
          i_u=floor(traj_i(tjk)) + 1
        else
          i_u=floor(traj_i(tjk))
        endif
! for layer k_traj
      if (k_traj .ge. 1 ) then
        u_a=u(i_u  ,k_traj,j_traj+1)
        u_b=u(i_u  ,k_traj,j_traj  )
        u_c=u(i_u+1,k_traj,j_traj  )
        u_d=u(i_u+1,k_traj,j_traj+1)
      else
        u_a=0.0
        u_b=0.0
        u_c=0.0
        u_d=0.0
      endif
        d_a=abs((real(i_u+1)-(traj_i(tjk)+0.5))*(real(j_traj  )-traj_j(tjk)))
        d_b=abs((real(i_u+1)-(traj_i(tjk)+0.5))*(real(j_traj+1)-traj_j(tjk)))
        d_c=abs((real(i_u  )-(traj_i(tjk)+0.5))*(real(j_traj+1)-traj_j(tjk)))
        d_d=abs((real(i_u  )-(traj_i(tjk)+0.5))*(real(j_traj  )-traj_j(tjk)))
        u_temp_lower=(u_a*d_a+u_b*d_b+u_c*d_c+u_d*d_d)/(d_a+d_b+d_c+d_d)

!for layer k_traj+1
        u_a=u(i_u  ,k_traj+1,j_traj+1)
        u_b=u(i_u  ,k_traj+1,j_traj  )
        u_c=u(i_u+1,k_traj+1,j_traj  )
        u_d=u(i_u+1,k_traj+1,j_traj+1)
        d_a=abs((real(i_u+1)-(traj_i(tjk)+0.5))*(real(j_traj  )-traj_j(tjk)))
        d_b=abs((real(i_u+1)-(traj_i(tjk)+0.5))*(real(j_traj+1)-traj_j(tjk)))
        d_c=abs((real(i_u  )-(traj_i(tjk)+0.5))*(real(j_traj+1)-traj_j(tjk)))
        d_d=abs((real(i_u  )-(traj_i(tjk)+0.5))*(real(j_traj  )-traj_j(tjk)))
        u_temp_upper=(u_a*d_a+u_b*d_b+u_c*d_c+u_d*d_d)/(d_a+d_b+d_c+d_d)

        traj_u=u_temp_upper*abs(real(k_traj)-traj_k(tjk))+u_temp_lower*abs(real(k_traj+1)-traj_k(tjk))

! for v: check y-stagger
        if (traj_j(tjk)-real(floor(traj_j(tjk))) .ge. 0.5 ) then
          j_v=floor(traj_j(tjk)) + 1
        else
          j_v=floor(traj_j(tjk))
        endif
! for layer k_traj
      if (k_traj .ge. 1 ) then
        v_a=v(i_traj  ,k_traj,j_v+1)
        v_b=v(i_traj  ,k_traj,j_v  )
        v_c=v(i_traj+1,k_traj,j_v  )
        v_d=v(i_traj+1,k_traj,j_v+1)
      else
        v_a=0.0
        v_b=0.0
        v_c=0.0
        v_d=0.0
      endif
        d_a=abs((real(i_traj+1)-traj_i(tjk))*(real(j_v  )-(traj_j(tjk)+0.5)))
        d_b=abs((real(i_traj+1)-traj_i(tjk))*(real(j_v+1)-(traj_j(tjk)+0.5)))
        d_c=abs((real(i_traj  )-traj_i(tjk))*(real(j_v+1)-(traj_j(tjk)+0.5)))
        d_d=abs((real(i_traj  )-traj_i(tjk))*(real(j_v  )-(traj_j(tjk)+0.5)))
        v_temp_lower=(v_a*d_a+v_b*d_b+v_c*d_c+v_d*d_d)/(d_a+d_b+d_c+d_d)
!for layer k_traj+1
        v_a=v(i_traj  ,k_traj+1,j_v+1)
        v_b=v(i_traj  ,k_traj+1,j_v  )
        v_c=v(i_traj+1,k_traj+1,j_v  )
        v_d=v(i_traj+1,k_traj+1,j_v+1)
        d_a=abs((real(i_traj+1)-traj_i(tjk))*(real(j_v  )-(traj_j(tjk)+0.5)))
        d_b=abs((real(i_traj+1)-traj_i(tjk))*(real(j_v+1)-(traj_j(tjk)+0.5)))
        d_c=abs((real(i_traj  )-traj_i(tjk))*(real(j_v+1)-(traj_j(tjk)+0.5)))
        d_d=abs((real(i_traj  )-traj_i(tjk))*(real(j_v  )-(traj_j(tjk)+0.5)))
        v_temp_upper=(v_a*d_a+v_b*d_b+v_c*d_c+v_d*d_d)/(d_a+d_b+d_c+d_d)

        traj_v=v_temp_upper*abs(real(k_traj)-traj_k(tjk))+v_temp_lower*abs(real(k_traj+1)-traj_k(tjk))


!for w: check for z-stagger
        if (traj_k(tjk)-real(floor(traj_k(tjk))) .ge. 0.5 ) then
          k_w=floor(traj_k(tjk)) + 1
        else
          k_w=floor(traj_k(tjk))
        endif
!for layer j_traj
        if (k_w .ge. 1) then
          w_b=w(i_traj  ,k_w  ,j_traj)
          w_c=w(i_traj+1,k_w  ,j_traj)
        else
          w_b=0.0
          w_c=0.0
        endif
        w_a=w(i_traj  ,k_w+1,j_traj)
        w_d=w(i_traj+1,k_w+1,j_traj)
        d_a=abs((real(i_traj+1)-traj_i(tjk))*(real(k_w  )-(traj_k(tjk)+0.5)))
        d_b=abs((real(i_traj+1)-traj_i(tjk))*(real(k_w+1)-(traj_k(tjk)+0.5)))
        d_c=abs((real(i_traj  )-traj_i(tjk))*(real(k_w+1)-(traj_k(tjk)+0.5)))
        d_d=abs((real(i_traj  )-traj_i(tjk))*(real(k_w  )-(traj_k(tjk)+0.5)))
        w_temp_lower=(w_a*d_a+w_b*d_b+w_c*d_c+w_d*d_d)/(d_a+d_b+d_c+d_d)
!for layer j_traj+1
        if (k_w .ge. 1) then
          w_b=w(i_traj  ,k_w  ,j_traj+1)
          w_c=w(i_traj+1,k_w  ,j_traj+1)
        else
          w_b=0.0
          w_c=0.0
        endif
        w_a=w(i_traj  ,k_w+1,j_traj+1)
        w_d=w(i_traj+1,k_w+1,j_traj+1)
        d_a=abs((real(i_traj+1)-traj_i(tjk))*(real(k_w  )-(traj_k(tjk)+0.5)))
        d_b=abs((real(i_traj+1)-traj_i(tjk))*(real(k_w+1)-(traj_k(tjk)+0.5)))
        d_c=abs((real(i_traj  )-traj_i(tjk))*(real(k_w+1)-(traj_k(tjk)+0.5)))
        d_d=abs((real(i_traj  )-traj_i(tjk))*(real(k_w  )-(traj_k(tjk)+0.5)))
        w_temp_upper=(w_a*d_a+w_b*d_b+w_c*d_c+w_d*d_d)/(d_a+d_b+d_c+d_d)

        traj_w=w_temp_upper*abs(real(j_traj)-traj_j(tjk))+w_temp_lower*abs(real(j_traj+1)-traj_j(tjk))
!get old eta
        eta_old=grid%znw(k_w+1)*abs(traj_k(tjk)+0.5-real(k_w))+grid%znw(k_w)*abs(traj_k(tjk)+0.5-real(k_w+1))

        rdx_grid=rdx*msft(i_traj,j_traj)! 1/(dx/msft)
        rdy_grid=rdy*msft(i_traj,j_traj)
        rdz_grid=rdnw(k_traj)
        deltx=traj_u*DT
        delty=traj_v*DT
        deltz=traj_w*DT
        traj_i(tjk)=traj_i(tjk)+deltx*rdx_grid
        traj_j(tjk)=traj_j(tjk)+delty*rdy_grid
        eta_new=eta_old+deltz
! get new traj_k(tjk)
        keta_temp = 0
        do keta=1, kme-1
          if (eta_new .le. grid%znw(keta) .and. eta_new .gt. grid%znw(keta+1)) then
           keta_temp=keta
          endif
        enddo
        if (keta_temp .eq. 0)  then
            traj_k(tjk) = traj_k(tjk)
        else
            traj_k(tjk) = (real(keta_temp)*abs(eta_new-grid%znw(keta_temp+1))+ &
                           real(keta_temp+1)*abs(eta_new-grid%znw(keta_temp))) &
                           /(grid%znw(keta_temp)-grid%znw(keta_temp+1))
            traj_k(tjk) = traj_k(tjk)-0.5
        endif
!! convert i,j,k into lon, lat
        if( has_proj_map ) then
          call ij_to_latlon (proj, traj_i(tjk), &
                             traj_j(tjk),traj_lat(tjk),traj_long(tjk))
        endif
      endif is_in_time_interval
     else traj_in_domain
        traj_i(tjk) = -9999.0
        traj_j(tjk) = -9999.0
        traj_k(tjk) = -9999.0
        traj_long(tjk) = -9999.0
        traj_lat(tjk) = -9999.0
     endif traj_in_domain
 endif traj_is_active
     traj_i(tjk) = wrf_dm_max_real(traj_i(tjk))
     traj_j(tjk) = wrf_dm_max_real(traj_j(tjk))
     traj_k(tjk) = wrf_dm_max_real(traj_k(tjk))
     traj_long(tjk) = wrf_dm_max_real(traj_long(tjk))
     traj_lat(tjk)  = wrf_dm_max_real(traj_lat(tjk))
enddo traj_loop
!end trajectory

END SUBROUTINE trajectory
!------------------------------------------------------------------------
!cyl:Implement the map prpjection code for trajectory calculation
!                                    Chiaying Lee  RSMAS/UM        
!------------------------------------------------------------------------
subroutine trajmapproj (grid,config_flags,ts_proj)
!------------------------------------------------------------------------
!!! This code calculates map-projection of trajectories. It is from share/wrf_timeseries.F
!------------------------------------------------------------------------

   IMPLICIT NONE


   ! Arguments
   TYPE (domain), INTENT(IN) :: grid
   TYPE (grid_config_rec_type) , INTENT(IN)  :: config_flags
   ! Externals
   LOGICAL, EXTERNAL :: wrf_dm_on_monitor
   INTEGER, EXTERNAL :: get_unused_unit


   ! Local variables
   INTEGER :: ntsloc_temp
   INTEGER :: i, k, iunit
   REAL :: ts_rx, ts_ry, ts_xlat, ts_xlong, ts_hgt
   REAL :: known_lat, known_lon
   CHARACTER (LEN=132) :: message
   TYPE (PROJ_INFO), INTENT(out) :: ts_proj


   INTEGER :: ids, ide, jds, jde, kds, kde,        &
              ims, ime, jms, jme, kms, kme,        &
              ips, ipe, jps, jpe, kps, kpe,        &
              imsx, imex, jmsx, jmex, kmsx, kmex,  &
              ipsx, ipex, jpsx, jpex, kpsx, kpex,  &
              imsy, imey, jmsy, jmey, kmsy, kmey,  &
              ipsy, ipey, jpsy, jpey, kpsy, kpey
   TYPE (grid_config_rec_type)               :: config_flags_temp


   config_flags_temp = config_flags

     CALL get_ijk_from_grid ( grid ,                               &
                               ids, ide, jds, jde, kds, kde,        &
                               ims, ime, jms, jme, kms, kme,        &
                               ips, ipe, jps, jpe, kps, kpe,        &
                               imsx, imex, jmsx, jmex, kmsx, kmex,  &
                               ipsx, ipex, jpsx, jpex, kpsx, kpex,  &
                               imsy, imey, jmsy, jmey, kmsy, kmey,  &
                               ipsy, ipey, jpsy, jpey, kpsy, kpey )

     CALL model_to_grid_config_rec ( grid%id , model_config_rec , config_flags_temp )


      ! Set up map transformation structure
      CALL map_init(ts_proj)


      IF (ips <= 1 .AND. 1 <= ipe .AND. &
          jps <= 1 .AND. 1 <= jpe) THEN
         known_lat = grid%xlat(1,1)
         known_lon = grid%xlong(1,1)
      ELSE
         known_lat = 9999.
         known_lon = 9999.
      END IF
      known_lat = wrf_dm_min_real(known_lat)
      known_lon = wrf_dm_min_real(known_lon)


      ! Mercator
      IF (config_flags%map_proj == PROJ_MERC) THEN
         CALL map_set(PROJ_MERC, ts_proj,               &
                      truelat1 = config_flags%truelat1, &
                      lat1     = known_lat,             &
                      lon1     = known_lon,             &
                      knowni   = 1.,                    &
                      knownj   = 1.,                    &
                      dx       = config_flags%dx)
      ! Lambert conformal
      ELSE IF (config_flags%map_proj == PROJ_LC) THEN
      CALL map_set(PROJ_LC, ts_proj,                  &
                      truelat1 = config_flags%truelat1,  &
                      truelat2 = config_flags%truelat2,  &
                      stdlon   = config_flags%stand_lon, &
                      lat1     = known_lat,              &
                      lon1     = known_lon,              &
                      knowni   = 1.,                     &
                      knownj   = 1.,                     &
                      dx       = config_flags%dx)
      ! Polar stereographic
      ELSE IF (config_flags%map_proj == PROJ_PS) THEN
         CALL map_set(PROJ_PS, ts_proj,                  &
                      truelat1 = config_flags%truelat1,  &
                      stdlon   = config_flags%stand_lon, &
                      lat1     = known_lat,              &
                      lon1     = known_lon,              &
                      knowni   = 1.,                     &
                      knownj   = 1.,                     &
                      dx       = config_flags%dx)


      ! Cassini (global ARW)
      ELSE IF (config_flags%map_proj == PROJ_CASSINI) THEN
         CALL map_set(PROJ_CASSINI, ts_proj,                            &
                      latinc   = grid%dy*360.0/(2.0*EARTH_RADIUS_M*PI), &
                      loninc   = grid%dx*360.0/(2.0*EARTH_RADIUS_M*PI), &
                      lat1     = known_lat,                             &
                      lon1     = known_lon,                             &
! We still need to get POLE_LAT and POLE_LON metadata variables before
!   this will work for rotated poles.
                      lat0     = 90.0,                                  &
                      lon0     = 0.0,                                   &
                      knowni   = 1.,                                    &
                      knownj   = 1.,                                    &
                      stdlon   = config_flags%stand_lon)


      ! Rotated latitude-longitude
      ELSE IF (config_flags%map_proj == PROJ_ROTLL) THEN
         CALL map_set(PROJ_ROTLL, ts_proj,                      &
! I have no idea how this should work for NMM nested domains
                      ixdim    = grid%e_we-1,                   &
                      jydim    = grid%e_sn-1,                   &
                      phi      = real(grid%e_sn-2)*grid%dy/2.0, &
                      lambda   = real(grid%e_we-2)*grid%dx,     &
                      lat1     = config_flags%cen_lat,          &
                      lon1     = config_flags%cen_lon,          &
                      latinc   = grid%dy,                       &
                      loninc   = grid%dx,                       &
                      stagger  = HH)


      END IF


end subroutine trajmapproj

FUNCTION iau_coef (iau_time_window_sec, dt, itimestep)  result(wgt_iau)

  implicit none

! This function returns the coeficient for IAU

      INTEGER :: itimestep
      INTEGER :: nsteps_iau
      REAL    :: wgt_iau, iau_time_window_sec, dt

      wgt_iau = 0.
      nsteps_iau = nint(iau_time_window_sec / dt)
      if (itimestep <= nsteps_iau) then
         wgt_iau = 1.0/iau_time_window_sec
      endif

END FUNCTION iau_coef

!-------------------------------------------------------------------------------
! th_phy_m_t0 update of diagnostics_driver/update_phys_fields (host diagnostic after the RK
! step), as a dispatchable tile routine so resident mode can run it on the device.
! Called with its:ite = ips:ipe, kts:kte = kps:kpe (loops clip to ide-1 / kde-1).
!=== BEGIN GPU DISPATCH update_th_phy_m_t0 (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE update_th_phy_m_t0 (use_theta_m, th_phy_m_t0, t_2, qv, ids, ide, jds, jde, kds, &
     kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: use_theta_m
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: th_phy_m_t0
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: t_2
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: qv
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE update_th_phy_m_t0_hip (use_theta_m, th_phy_m_t0, t_2, qv, d) BIND(C, NAME='update_th_phy_m_t0_hip')
      IMPORT :: gpu_dims
      INTEGER :: use_theta_m
      REAL :: th_phy_m_t0(*)
      REAL :: t_2(*)
      REAL :: qv(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  CHARACTER(LEN=*), PARAMETER :: kn = 'update_th_phy_m_t0'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(th_phy_m_t0, SIZE(th_phy_m_t0), 'th_phy_m_t0')
      CALL gpu_in_r(t_2, SIZE(t_2), 't_2')
      CALL gpu_in_r(qv, SIZE(qv), 'qv')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(th_phy_m_t0, SIZE(th_phy_m_t0), 'th_phy_m_t0', 1)
      CALL gpu_acquire_r(t_2, SIZE(t_2), 't_2', 0)
      CALL gpu_acquire_r(qv, SIZE(qv), 'qv', 0)
    END IF
    CALL update_th_phy_m_t0_hip(use_theta_m, th_phy_m_t0, t_2, qv, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_update_th_phy_m_t0')
    CALL gpu_host_read_r(th_phy_m_t0, SIZE(th_phy_m_t0))
    CALL gpu_host_read_r(t_2, SIZE(t_2))
    CALL gpu_host_read_r(qv, SIZE(qv))
    CALL update_th_phy_m_t0_cpu(use_theta_m, th_phy_m_t0, t_2, qv, ids, ide, jds, jde, kds, &
         kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(th_phy_m_t0, SIZE(th_phy_m_t0))
    GO TO 9999
  END IF
#endif
  CALL update_th_phy_m_t0_cpu(use_theta_m, th_phy_m_t0, t_2, qv, ids, ide, jds, jde, kds, &
       kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'th_phy_m_t0', th_phy_m_t0, ims,ime,kms,kme,jms,jme, its,ie, kts,ke, jts,je)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('update_th_phy_m_t0')
#endif
END SUBROUTINE update_th_phy_m_t0
!=== END GPU DISPATCH update_th_phy_m_t0 ===
SUBROUTINE update_th_phy_m_t0_cpu ( use_theta_m, th_phy_m_t0, t_2, qv,      &
                                ids, ide, jds, jde, kds, kde,          &
                                ims, ime, jms, jme, kms, kme,          &
                                its, ite, jts, jte, kts, kte )
   IMPLICIT NONE
   INTEGER , INTENT(IN) :: use_theta_m
   INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                           its, ite, jts, jte, kts, kte
   REAL, DIMENSION(ims:ime, kms:kme, jms:jme), INTENT(INOUT) :: th_phy_m_t0
   REAL, DIMENSION(ims:ime, kms:kme, jms:jme), INTENT(IN) :: t_2, qv
   INTEGER :: i, j, k
   IF ( use_theta_m .EQ. 1 ) THEN
      DO j = jts, MIN(jde-1, jte)
      DO k = kts, kde-1
      DO i = its, MIN(ide-1, ite)
         th_phy_m_t0(i,k,j) = (t_2(i,k,j)+T0) / (1.+(R_v/R_d)*qv(i,k,j)) - T0
      END DO
      END DO
      END DO
   ELSE
      DO j = jts, MIN(jde-1, jte)
      DO k = kts, kde-1
      DO i = its, MIN(ide-1, ite)
         th_phy_m_t0(i,k,j) = t_2(i,k,j)
      END DO
      END DO
      END DO
   END IF
END SUBROUTINE update_th_phy_m_t0_cpu

END MODULE module_em
