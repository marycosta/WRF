! Unit test (shadow mode) for the first_rk_step_part2 physics-tendency kernels:
! calculate_phy_tend (radiation + PBL couplings), add_a2a, add_a2a_ph, add_a2c_u, add_a2c_v
! (update_phy_ten leaves) and conv_t_tendf_to_moist.
program test_phys_tend
  use module_configure
  use module_gpu_state
  use module_state_description, only : p_qv, p_qc, p_qi
  use module_em_ptend
  use module_addt_test, only : add_a2a, add_a2a_ph, add_a2c_u, add_a2c_v
  use module_big_step_utilities_em, only : conv_t_tendf_to_moist, phy_prep_part2, &
       moist_physics_prep_em, moist_physics_finish_em
  use module_model_constants, only : t0, p0
  implicit none
  integer, parameter :: ids=1, ide=44, jds=1, jde=38, kds=1, kde=30
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  integer :: ipatch, ibc, k, nfail, itimestep
  real, allocatable, dimension(:,:,:) :: rth, rub, rvb, rthb, rqv, rqc, rqi, dum, pi3d, &
       lv, rv, t1, qv, qvt
  real, allocatable, dimension(:,:) :: mut, dum2
  real, allocatable, dimension(:,:,:,:) :: sc
  real, allocatable, dimension(:) :: cc1, cc2
  ! moist_physics_prep_em / finish_em
  real, allocatable, dimension(:,:,:) :: al, alb, pp, pb, ph, phb, rho, p8w, th, pii, pf, zz, &
       zw, dz, hd, qvd, qcd, qc, thm
  real, allocatable, dimension(:) :: fzm, fzp
  integer :: itm
  type(grid_config_rec_type) :: cf

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  itimestep = 1
  do ipatch = 1, 3
    select case (ipatch)
    case (1) ; its = ids ; ite = ide ; jts = jds ; jte = jde
    case (2) ; its = 12  ; ite = 30  ; jts = 9   ; jte = 26
    case (3) ; its = ids ; ite = 20  ; jts = jds ; jte = 17
    end select
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(rth)) deallocate(rth, rub, rvb, rthb, rqv, rqc, rqi, dum, pi3d, lv, rv, t1, qv, &
        qvt, mut, dum2, sc, cc1, cc2, al, alb, pp, pb, ph, phb, rho, p8w, th, pii, pf, zz, zw, &
        dz, hd, qvd, qcd, qc, thm, fzm, fzp)
    allocate(rth(ims:ime,kms:kme,jms:jme))
    allocate(rub, rvb, rthb, rqv, rqc, rqi, dum, pi3d, lv, rv, t1, qv, qvt, mold=rth)
    allocate(mut(ims:ime,jms:jme), dum2(ims:ime,jms:jme), sc(ims:ime,kms:kme,jms:jme,1))
    allocate(cc1(kms:kme), cc2(kms:kme), fzm(kms:kme), fzp(kms:kme))
    allocate(al, alb, pp, pb, ph, phb, rho, p8w, th, pii, pf, zz, zw, dz, hd, qvd, qcd, qc, thm, &
             mold=rth)
    al = 0. ; alb = 0. ; pp = 0. ; pb = 0. ; ph = 0. ; phb = 0. ; rho = 0. ; p8w = 0. ; th = 0.
    pii = 0. ; pf = 0. ; zz = 0. ; zw = 0. ; dz = 0. ; hd = 0. ; qvd = 0. ; qcd = 0. ; qc = 0.
    thm = 0.
    dum = 0. ; dum2 = 0. ; sc = 0. ; pi3d = 1.
    do ibc = 1, 4
      cf%specified = ibc == 1 ; cf%nested = ibc == 2 ; cf%periodic_x = ibc == 3
      cf%ra_lw_physics = merge(4, 0, ibc /= 4) ; cf%ra_sw_physics = merge(4, 0, ibc == 2)
      cf%bl_pbl_physics = 1 ; cf%cu_physics = 0 ; cf%shcu_physics = 0 ; cf%grid_fdda = 0 ; cf%iau = 0
      do k = kms, kme
        cc1(k) = (1.-(real(k)-.5)/real(kde-1))**1.5 ; cc2(k) = (1.-cc1(k))*9.5e4
      end do
      call rnd2(mut, 9.e4, 5.e3)
      call rnd3(rth, 0., 1.e-4) ; call rnd3(rub, 0., 1.e-3) ; call rnd3(rvb, 0., 1.e-3)
      call rnd3(rthb, 0., 1.e-4) ; call rnd3(rqv, 0., 1.e-7) ; call rnd3(rqc, 0., 1.e-8)
      call rnd3(rqi, 0., 1.e-9)
      call calculate_phy_tend(cf, cc1, cc2, mut, dum2, dum2, pi3d, rth, rub, rvb, rthb, rqv, &
           rqc, rqi, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, &
           dum, dum, dum, dum, dum, dum, dum, dum2, dum, dum, dum, dum, dum, dum, dum, dum, &
           dum, dum2, dum, dum, dum, dum, dum, dum2, dum, dum, dum, dum, dum, dum, itimestep, &
           sc, sc, 1, sc, sc, 1, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
           its, min(ite,ide-1), jts, min(jte,jde-1), kts, min(kte,kde-1))
      ! update_phy_ten leaves
      call rnd3(lv, 0., 1.) ; call rnd3(rv, 0., 1.e-2)
      call add_a2a(lv, rv, cf, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                   its, ite, jts, jte, kts, kte)
      call add_a2a_ph(lv, rv, cf, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                   its, ite, jts, jte, kts, kte)
      call add_a2c_u(lv, rv, cf, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                   its, ite, jts, jte, kts, kte)
      call add_a2c_v(lv, rv, cf, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                   its, ite, jts, jte, kts, kte)
      ! moist theta conversion
      call rnd3(t1, 0., 10.) ; call rnd3(qv, 1.e-2, 1.e-2) ; call rnd3(qvt, 0., 1.e-6)
      call rnd3(lv, 0., 1.e-3)
      call conv_t_tendf_to_moist(t1, qv, lv, qvt, ids, ide, jds, jde, kds, kde, ims, ime, jms, &
                                 jme, kms, kme, its, ite, jts, jte, kts, kte)
      ! phy_prep_part2: decouple radiation + PBL tendencies (patch range as in solve_em)
      call rnd3(rth, 0., 1.e1) ; call rnd3(rub, 0., 1.e2) ; call rnd3(rvb, 0., 1.e2)
      call rnd3(rthb, 0., 1.e1) ; call rnd3(rqv, 0., 1.e-3) ; call rnd3(rqc, 0., 1.e-4)
      call rnd3(rqi, 0., 1.e-5)
      call phy_prep_part2(cf, mut, dum2, dum2, cc1, cc2, cc1, cc2, rth, rthb, rub, rvb, rqv, &
           rqc, rqi, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, dum, &
           dum, dum, dum, dum, dum, dum, dum, dum, dum, dum2, t1, thm, qv, ids, ide, jds, jde, kds, &
           kde, ims, ime, jms, jme, kms, kme, its, min(ite,ide-1), jts, min(jte,jde-1), kts, kte)
      ! moist_physics_prep_em / moist_physics_finish_em (theta_m on/off, heating on/off)
      do itm = 0, 1
        cf%use_theta_m = itm ; cf%no_mp_heating = merge(1, 0, ibc == 4) ; cf%mp_tend_lim = 10.
        do k = kms, kme
          fzm(k) = 0.5 + 0.01*k ; fzp(k) = 1. - fzm(k)
          pb(:,k,:) = 1.e5*exp(-real(k-1)/9.) ; phb(:,k,:) = 9.81*400.*real(k-1)
        end do
        call rnd3(t1, 0., 10.) ; call rnd3(qv, 1.e-2, 1.e-2) ; call rnd3(qc, 1.e-4, 1.e-4)
        call rnd3(al, 0., 1.e-2) ; call rnd3(alb, 1., 0.1) ; call rnd3(pp, 0., 100.)
        call rnd3(ph, 0., 10.) ; call rnd3(hd, 0., 1.)
        call moist_physics_prep_em(t1, rv, t0, rho, al, alb, pp, p8w, p0, pb, ph, phb, th, pii, &
             pf, zz, zw, dz, 60., hd, qv, qvd, qc, qcd, cf, fzm, fzp, ids, ide, jds, jde, kds, &
             kde, ims, ime, jms, jme, kms, kme, its, min(ite,ide-1), jts, min(jte,jde-1), kts, kte)
        ! microphysics stand-in: perturb th_phy, qv, qc
        call rnd3(lv, 0., 2.) ; th = th + lv
        call rnd3(lv, 0., 1.e-4) ; qv = qv + lv
        call rnd3(lv, 0., 1.e-5) ; qc = qc + lv
        call moist_physics_finish_em(t1, rv, t0, mut, th, hd, 60., qv, qvd, qc, qcd, thm, cf, &
             ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, min(ite,ide-1), &
             jts, min(jte,jde-1), kts, kte)
      end do
    end do
  end do
  call gpu_total_failures(nfail)
  call wrf_gpu_finalize
  print *, 'test_phys_tend failures:', nfail
  if (nfail > 0) stop 1
contains
  subroutine rnd3(x, base, amp)
    real, intent(out) :: x(:,:,:)
    real, intent(in) :: base, amp
    call random_number(x) ; x = base + amp*(2.*x-1.)
  end subroutine
  subroutine rnd2(x, base, amp)
    real, intent(out) :: x(:,:)
    real, intent(in) :: base, amp
    call random_number(x) ; x = base + amp*(2.*x-1.)
  end subroutine
end program test_phys_tend
