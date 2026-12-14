! Unit test (shadow mode) for the rk_step_prep ports in dyn_em/module_big_step_utilities_em.F:
! couple_momentum, calc_mu_uv, calc_alt, calc_php, calculate_full, calc_ww_cp, calc_cq.
! Patches: whole domain, and an interior patch (no domain edges), periodic on/off.
program test_big_step
  use module_configure
  use module_gpu_state
  use module_big_step_utilities_em
  use module_state_description, only : p_qv
  implicit none
  integer, parameter :: ids=1, ide=40, jds=1, jde=34, kds=1, kde=28, nmoist=5
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte, ipatch, ip, nfail
  real, allocatable :: u(:,:,:), v(:,:,:), w(:,:,:), ru(:,:,:), rv(:,:,:), rw(:,:,:), al(:,:,:), &
       alb(:,:,:), alt(:,:,:), ph(:,:,:), phb(:,:,:), php(:,:,:), ww(:,:,:), cqu(:,:,:), &
       cqv(:,:,:), cqw(:,:,:), moist(:,:,:,:)
  real, allocatable :: mu(:,:), mub(:,:), muu(:,:), muv(:,:), mut(:,:), msf(:,:), msfi(:,:)
  real, allocatable :: c1h(:), c2h(:), c1f(:), c2f(:), dnw(:)
  type(grid_config_rec_type) :: cf
  integer :: k, ih, ihy, itm, inm
  real, allocatable :: pp(:,:,:), pb(:,:,:), t(:,:,:), al2(:,:,:), ph2(:,:,:), phb2(:,:,:)
  real, allocatable :: c3h(:), c4h(:), c3f(:), c4f(:), znu(:), znw(:), rdnw(:), rdn(:)
  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  do ipatch = 1, 2
    if (ipatch == 1) then
      its = ids ; ite = ide ; jts = jds ; jte = jde
    else
      its = 9 ; ite = 26 ; jts = 7 ; jte = 21
    end if
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(u)) deallocate(u, v, w, ru, rv, rw, al, alb, alt, ph, phb, php, ww, cqu, cqv, cqw, &
                                 moist, mu, mub, muu, muv, mut, msf, msfi, c1h, c2h, c1f, c2f, dnw, &
                                 pp, pb, t, al2, ph2, phb2, c3h, c4h, c3f, c4f, znu, znw, rdnw, rdn)
    allocate(u(ims:ime,kms:kme,jms:jme))
    allocate(v, w, ru, rv, rw, al, alb, alt, ph, phb, php, ww, cqu, cqv, cqw, mold=u)
    v = 0. ; w = 0. ; ru = 0. ; rv = 0. ; rw = 0. ; al = 0. ; alb = 0. ; alt = 0. ; ph = 0. ; phb = 0. ; php = 0. ; ww = 0. ; cqu = 0. ; cqv = 0. ; cqw = 0.
    allocate(pp, pb, t, al2, ph2, phb2, mold=u)
    pp = 0. ; pb = 0. ; t = 0. ; al2 = 0. ; ph2 = 0. ; phb2 = 0.
    allocate(moist(ims:ime,kms:kme,jms:jme,nmoist))
    allocate(mu(ims:ime,jms:jme)) ; allocate(mub, muu, muv, mut, msf, msfi, mold=mu)
    mu = 0. ; mub = 0. ; muu = 0. ; muv = 0. ; mut = 0. ; msf = 0. ; msfi = 0.
    allocate(c1h(kms:kme)) ; allocate(c2h, c1f, c2f, dnw, c3h, c4h, c3f, c4f, znu, znw, rdnw, rdn, mold=c1h)
    c1h = 0. ; c2h = 0. ; c1f = 0. ; c2f = 0. ; dnw = 0. ; c3h = 0. ; c4h = 0. ; c3f = 0. ; c4f = 0. ; znu = 0. ; znw = 0. ; rdnw = 0. ; rdn = 0.
    call rnd3(u, 0., 20.) ; call rnd3(v, 0., 20.) ; call rnd3(w, 0., 1.)
    call rnd3(al, 0., .01) ; call rnd3(alb, 1., .3) ; call rnd3(ph, 0., 50.) ; call rnd3(phb, 5.e4, 4.e4)
    call random_number(moist) ; moist = 1.e-3*moist
    call rnd2(mu, 0., 150.) ; call rnd2(mub, 9.e4, 3.e3) ; call rnd2(mut, 9.e4, 3.e3)
    call rnd2(msf, 1., .05) ; msfi = 1./msf
    do k = kms, kme
      c1h(k) = (1.-real(k-1)/real(kde))**1.5 ; c2h(k) = (1.-c1h(k))*9.5e4
      c1f(k) = c1h(k)*0.99 ; c2f(k) = (1.-c1f(k))*9.5e4 ; dnw(k) = -1./real(kde-1)
      znw(k) = 1. - real(k-1)/real(kde-1) ; znu(k) = znw(k) - 0.5/real(kde-1)
      c3f(k) = znw(k) ; c4f(k) = 0. ; c3h(k) = znu(k) ; c4h(k) = 0.   ! sigma-like: p decreases upward
      rdnw(k) = 1./dnw(k) ; rdn(k) = rdnw(k)
    end do
    call rnd3(pb, 5.e4, 4.e4) ; call rnd3(t, 10., 8.)
    do k = kms, kme
      phb2(:,k,:) = 9.81*1.6e4*real(k-1)/real(kde-1)
    end do
    do ip = 0, 1
      cf%periodic_x = (ip == 1) ; cf%periodic_y = (ip == 1)
      call rnd2(muu, 9.e4, 1.) ; call rnd2(muv, 9.e4, 1.)
      call calc_mu_uv(cf, mu, mub, muu, muv, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                      its,ite, jts,jte, kts,kte)
      call couple_momentum(muu, ru, u, msf, muv, rv, v, msf, msfi, mut, rw, w, msf, c1h, c2h, c1f, c2f, &
                           ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      call calc_alt(alt, al, alb, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      call calc_php(php, ph, phb, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      call calculate_full(alt, alb, al, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                          its,ite, jts,jte, kts,kte)
      call calc_ww_cp(u, v, mu, mub, c1h, c2h, ww, 1./3000., 1./3000., msf, msf, msf, msf, msf, msfi, msf, dnw, &
                      ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      call calc_cq(moist, cqu, cqv, cqw, nmoist, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                   its,ite, jts,jte, kts,kte)
      call calc_cq(moist, cqu, cqv, cqw, 1, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                   its,ite, jts,jte, kts,kte)
    end do
    ! calc_p_rho_phi: non-hydrostatic/hydrostatic x hypsometric 1/2 x theta_m 0/1 x moist/dry
    p_qv = 2
    do ih = 0, 1
    do ihy = 1, 2
    do itm = 0, 1
    do inm = 0, 1
      al2 = 0. ; pp = 0. ; ph2 = ph ; phb = phb2
      call calc_p_rho_phi(moist, merge(nmoist, 1, inm == 0), ihy, al2, alb, mu, mut, c1h, c2h, &
                          c3h, c4h, c3f, c4f, ph2, phb, pp, pb, t, 1.e5, 300., 5000., znu, znw, &
                          dnw, rdnw, rdn, ih == 1, itm, &
                          ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    end do
    end do
    end do
    end do
    ! zero_tend(2d), pg_buoy_w, diagnose_w
    call rnd3(ru, 0., 1.) ; call zero_tend(ru, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                                           its,ite, jts,jte, kts,kte)
    call rnd2(muu, 0., 1.) ; call zero_tend2d(muu, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                                              its,ite, jts,jte, kts,kte)
    call rnd3(rw, 0., 1.e-2) ; cqw = 1.e-3 ; call rnd3(pp, 0., 30.)
    call pg_buoy_w(rw, pp, cqw, mu, mub, c1f, c2f, rdnw, rdn, 9.81, msf, msf, &
                   ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    call rnd3(ph2, 0., 50.) ; call rnd3(alt, 0., 10.) ; mut = mub
    call diagnose_w(alt, ph2, ph, w, mut, c1f, c2f, 2.0, u, v, mub, 1.5, -0.6, 0.1, 1./3000., 1./3000., &
                    msf, msf, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    ! horizontal_pressure_gradient: nonhydro x top_lid x (open | specified | periodic_x)
    do ih = 0, 1
    do itm = 0, 1
    do inm = 0, 2
      cf%open_xs = (inm == 0) ; cf%open_xe = (inm == 0) ; cf%open_ys = (inm == 0) ; cf%open_ye = (inm == 0)
      cf%specified = (inm == 1) ; cf%periodic_x = (inm == 2)
      call rnd3(ru, 0., 1.e-2) ; call rnd3(rv, 0., 1.e-2) ; call rnd3(pp, 0., 30.)
      call horizontal_pressure_gradient(ru, rv, ph, alb, pp, pb, al, phb, cqu, cqv, muu, muv, mu, &
           c1h, c2h, c1h, c2h, rdnw, 1.5, -0.6, 0.1, 1.4, -0.4, 1./3000., 1./3000., &
           msf, msf, msf, msf, msf, msf, cf, ih == 1, itm == 1, &
           ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    end do
    end do
    end do
    ! coriolis: open | specified | periodic_x
    do inm = 0, 2
      cf%open_xs = (inm == 0) ; cf%open_xe = (inm == 0) ; cf%open_ys = (inm == 0) ; cf%open_ye = (inm == 0)
      cf%specified = (inm == 1) ; cf%periodic_x = (inm == 2)
      call rnd3(ru, 0., 1.e-2) ; call rnd3(rv, 0., 1.e-2) ; call rnd3(rw, 0., 1.e-2)
      call rnd2(muu, 1.e-4, 2.e-5) ; call rnd2(muv, 1.e-4, 2.e-5)
      call coriolis(u, v, w, ru, rv, rw, cf, msf, msf, msf, msf, msf, msf, muu, muv, msfi, msf, c1h, c2h, &
                    ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    end do
    cf%open_xs = .false. ; cf%open_xe = .false. ; cf%open_ys = .false. ; cf%open_ye = .false.
    cf%specified = .false. ; cf%periodic_x = .false.
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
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
end program
