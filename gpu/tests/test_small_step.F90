! Unit test for the HIP ports in dyn_em/module_small_step_em.F (run with WRF_GPU_MODE=shadow).
! Synthetic but physically-scaled fields; every dispatcher compares HIP vs CPU and records the
! worst relative error. Exit status 1 if any comparison exceeded WRF_GPU_TOL.
program test_small_step
  use module_configure
  use module_gpu_state
  use module_small_step_em
  implicit none
  integer, parameter :: ids=1, ide=48, jds=1, jde=40, kds=1, kde=42
  integer, parameter :: ims=ids-4, ime=ide+4, jms=jds-4, jme=jde+4, kms=kds, kme=kde
  integer, parameter :: its=ids, ite=ide, jts=jds, jte=jde, kts=kds, kte=kde
  real, dimension(ims:ime,kms:kme,jms:jme) :: al, p, ph, alt, t_2, t_1, c2a, pm1, cqw, &
       a, alpha, gamma, u, v, ru_tend, rv_tend, pb, php, cqu, cqv, &
       ww, ww_1, u_1, v_1, uam, vam, wwam, t, t_ave, ft, &
       w, rw_tend, w_save, t_2ave, ph_1, phb, ph_tend, ph0, &
       ru_m, rv_m, ww_m, u_lin, v_lin, ww_lin, &
       u_2, v_2, w_1, w_2, t_2b, ph_2, u_save, v_save, t_save, ph_save, ww_save, h_diab
  real, dimension(ims:ime,jms:jme) :: mu, mut, muu, muv, mudf, msfux, msfuy, msfvx, msfvx_inv, msfvy, &
       muave, muts, msftx, msfty, mu_tend, ht, &
       mub, mu_1, mu_2, muus, muvs, mu_save
  real, dimension(kms:kme) :: fnm, fnp
  type(grid_config_rec_type) :: cf
  integer :: ic, it, nsm, rk
  real, dimension(kms:kme) :: c1h, c2h, c1f, c2f, c3h, c4h, c3f, c4f, znu, rdnw, dnw, rdn
  real :: t0v, smdiv, dts, epssm
  integer :: k, step, ih, il, nfail
  logical :: nh, lid

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) then
     print *, 'set WRF_GPU_MODE=shadow'; stop 2
  end if
  call random_seed(put=[(12345+k, k=1,64)])

  ! vertical coordinate (hybrid), eta levels
  do k = kms, kme
     znu(k) = 1. - (real(k)-.5)/real(kde-1)
     c1h(k) = znu(k)**1.5 ; c2h(k) = (1.-c1h(k))*(1.e5-5.e3)
     c1f(k) = (1. - real(k-1)/real(kde-1))**1.5 ; c2f(k) = (1.-c1f(k))*(1.e5-5.e3)
     c3h(k) = c1h(k) ; c4h(k) = c2h(k) ; c3f(k) = c1f(k) ; c4f(k) = c2f(k)
     dnw(k) = -1./real(kde-1) ; rdnw(k) = 1./dnw(k) ; rdn(k) = rdnw(k)
  end do
  call fill2(mut, 9.0e4, 3.e3) ; call fill2(mu, 0., 150.)
  call fill3(alt, 1.0, 0.3)    ; call fill3(t_1, 10., 8.)   ; call fill3(t_2, 0., 50.)
  call fill3(c2a, 1.2e5, 2.e4) ; call fill3(pm1, 0., 30.)   ; call fill3(cqw, 1.0, 0.01)
  call fill3(ph, 0., 200.)
  t0v = 300. ; smdiv = 0.1 ; dts = 2.0 ; epssm = 0.1

  do ih = 0, 1
     nh = (ih == 1)
     do step = 0, 1
        call calc_p_rho(al, p, ph, alt, t_2, t_1, c2a, pm1, mu, mut, c1h, c2h, c1f, c2f, &
                        c3h, c4h, c3f, c4f, znu, t0v, rdnw, dnw, smdiv, nh, step, &
                        ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                        its, ite, jts, jte, kts, kte)
     end do
  end do
  do il = 0, 1
     lid = (il == 1)
     a = 0. ; alpha = 0. ; gamma = 0.
     call calc_coef_w(a, alpha, gamma, mut, c1h, c2h, c1f, c2f, c3h, c4h, c3f, c4f, cqw, &
                      rdn, rdnw, c2a, dts, 9.81, epssm, lid, &
                      ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                      its, ite, jts, jte, kts, kte)
  end do

  ! ---- advance_uv: default bounds, then specified lateral BC with spec_zone=1 ----
  fnm = 0.5 ; fnp = 0.5
  call fill2(muu, 9.0e4, 3.e3) ; call fill2(muv, 9.0e4, 3.e3) ; call fill2(mudf, 0., 50.)
  call fill2(msfux, 1.0, 0.05) ; call fill2(msfuy, 1.0, 0.05)
  call fill2(msfvx, 1.0, 0.05) ; call fill2(msfvy, 1.0, 0.05) ; msfvx_inv = 1./msfvx
  call fill3(ru_tend, 0., 1.e-2) ; call fill3(rv_tend, 0., 1.e-2)
  call fill3(pb, 5.e4, 4.e4) ; call fill3(php, 1.e4, 9.e3)
  call fill3(cqu, 1.0, 0.01) ; call fill3(cqv, 1.0, 0.01)
  do ic = 0, 3
     call fill3(u, 0., 20.) ; call fill3(v, 0., 20.)
     cf%specified = (ic >= 2)
     lid = (mod(ic,2) == 1)
     call advance_uv(u, ru_tend, v, rv_tend, p, pb, ph, php, alt, al, mu, &
                     muu, cqu, muv, cqv, mudf, c1h, c2h, c1f, c2f, c3h, c4h, c3f, c4f, &
                     msfux, msfuy, msfvx, msfvx_inv, msfvy, 1./2000., 1./2000., dts, &
                     1.5, -0.6, 0.1, fnm, fnp, 0.01, rdnw, cf, 1, .true., lid, &
                     ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                     its, ite, jts, jte, kts, kte)
  end do

  ! ---- advance_mu_t ----
  call fill2(msftx, 1.0, 0.05) ; call fill2(msfty, 1.0, 0.05) ; call fill2(mu_tend, 0., 0.5)
  call fill3(u_1, 0., 20.) ; call fill3(v_1, 0., 20.) ; call fill3(ww_1, 0., 0.5)
  call fill3(ft, 0., 1.e-3)
  do ic = 0, 1
     cf%specified = (ic == 1)
     call fill3(ww, 0., 0.5) ; call fill3(t, 0., 5.) ; call fill2(mu, 0., 150.)
     muave = 0. ; muts = 0. ; mudf = 0. ; t_ave = 0. ; uam = 0. ; vam = 0. ; wwam = 0.
     call advance_mu_t(ww, ww_1, u, u_1, v, v_1, mu, mut, muave, muts, muu, muv, mudf, &
                       c1h, c2h, c1f, c2f, c3h, c4h, c3f, c4f, uam, vam, wwam, t, t_1, &
                       t_ave, ft, mu_tend, 1./2000., 1./2000., dts, epssm, dnw, fnm, fnp, rdnw, &
                       msfux, msfuy, msfvx, msfvx_inv, msfvy, msftx, msfty, 1, cf, &
                       ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                       its, ite, jts, jte, kts, kte)
  end do

  ! ---- advance_w: phi_adv_z 1/2 x damp_opt 0/3 x top_lid x specified ----
  call fill3(rw_tend, 0., 1.e-2) ; call fill3(w_save, 0., 1.) ; call fill3(ph_tend, 0., 1.)
  call fill3(ph_1, 0., 50.) ; call fill2(ht, 300., 300.)
  do k = kms, kme
     phb(:,k,:) = 9.81*1.6e4*real(k-1)/real(kde-1)   ! ~16 km top, increasing with k
  end do
  call fill3(ph0, 0., 200.)
  cf%dampcoef = 0.2 ; cf%zdamp = 5000.
  do ic = 0, 15
     cf%phi_adv_z = 1 + mod(ic,2)
     cf%damp_opt  = 3*mod(ic/2,2)
     lid          = (mod(ic/4,2) == 1)
     cf%specified = (ic >= 8)
     call fill3(w, 0., 1.) ; call fill3(t_2ave, 0., 5.) ; ph = ph0
     call advance_w(w, rw_tend, ww, w_save, u, v, mu, mut, muave, muts, &
                    c1h, c2h, c1f, c2f, c3h, c4h, c3f, c4f, t_2ave, t_2, t_1, &
                    ph, ph_1, phb, ph_tend, ht, c2a, cqw, alt, alt, a, alpha, gamma, &
                    1./2000., 1./2000., dts, t0v, epssm, dnw, fnm, fnp, rdnw, rdn, &
                    1.5, -0.6, 0.1, msftx, msfty, cf, lid, &
                    ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                    its, ite, jts, jte, kts, kte)
  end do

  ! ---- sumflux over a full acoustic sequence ----
  nsm = 4
  call fill3(u_lin, 0., 10.) ; call fill3(v_lin, 0., 10.) ; call fill3(ww_lin, 0., 1.)
  do it = 1, nsm
     call fill3(ru_m, 0., 1.) ; call fill3(rv_m, 0., 1.) ; call fill3(ww_m, 0., 1.)
     call sumflux(u, v, ww, u_lin, v_lin, ww_lin, muu, muv, c1h, c2h, c1f, c2f, c3h, c4h, c3f, c4f, &
                  ru_m, rv_m, ww_m, epssm, msfux, msfuy, msfvx, msfvx_inv, msfvy, it, nsm, &
                  ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                  its, ite, jts, jte, kts, kte)
  end do
  ! ---- small_step_prep for rk_step 1..3, then small_step_finish ----
  call fill2(mub, 9.0e4, 3.e3)
  do rk = 1, 3
     call fill3(u_1, 0., 20.) ; call fill3(u_2, 0., 20.) ; call fill3(v_1, 0., 20.) ; call fill3(v_2, 0., 20.)
     call fill3(w_1, 0., 1.) ; call fill3(w_2, 0., 1.) ; call fill3(t_1, 10., 8.) ; call fill3(t_2b, 10., 8.)
     call fill3(ph_1, 0., 50.) ; call fill3(ph_2, 0., 50.) ; call fill2(mu_1, 0., 150.) ; call fill2(mu_2, 0., 150.)
     call fill3(ww_save, 0., 1.)
     call small_step_prep(u_1, u_2, v_1, v_2, w_1, w_2, t_1, t_2b, ph_1, ph_2, mub, mu_1, mu_2, &
                          muu, muus, muv, muvs, mut, muts, mudf, c1h, c2h, c1f, c2f, c3h, c4h, c3f, c4f, &
                          u_save, v_save, w_save, t_save, ph_save, mu_save, ww, ww_save, &
                          c2a, pb, p, alt, msfux, msfuy, msfvx, msfvx_inv, msfvy, msftx, msfty, &
                          1./2000., 1./2000., rk, &
                          ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                          its, ite, jts, jte, kts, kte)
     call fill3(h_diab, 0., 1.e-3)
     call small_step_finish(u_2, u_1, v_2, v_1, w_2, w_1, t_2b, t_1, ph_2, ph_1, ww, ww_1, &
                            mu_2, mu_1, mut, muts, muu, muus, muv, muvs, &
                            c1h, c2h, c1f, c2f, c3h, c4h, c3f, c4f, &
                            u_save, v_save, w_save, t_save, ph_save, mu_save, &
                            msfux, msfuy, msfvx, msfvy, msftx, msfty, h_diab, nsm, dts, rk, 3, &
                            ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                            its, ite, jts, jte, kts, kte)
  end do

  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (nfail > 0) stop 1
contains
  subroutine fill3(x, base, amp)
    real, intent(out) :: x(ims:ime,kms:kme,jms:jme)
    real, intent(in) :: base, amp
    call random_number(x) ; x = base + amp*(2.*x-1.)
  end subroutine
  subroutine fill2(x, base, amp)
    real, intent(out) :: x(ims:ime,jms:jme)
    real, intent(in) :: base, amp
    call random_number(x) ; x = base + amp*(2.*x-1.)
  end subroutine
end program
