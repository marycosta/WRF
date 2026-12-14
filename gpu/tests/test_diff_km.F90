! Unit test for calculate_N2 and smag2d_km (dyn_em/module_diffusion_em.F) in shadow mode.
program test_diff_km
  use module_configure
  use module_gpu_state
  use module_state_description
  use module_diffusion_em
  implicit none
  integer, parameter :: ids=1, ide=40, jds=1, jde=36, kds=1, kde=30, nm=7
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  integer :: ipatch, ibc, iw, ido, i, j, k, nfail
  real, allocatable, dimension(:,:,:) :: bn2, theta, t, p, p8w, t8w, rdz, rdzw, &
       xkmh, xkmv, xkhh, xkhv, d11, d22, d12, zx, zy
  real, allocatable :: moist(:,:,:,:), msftx(:,:), msfty(:,:), dnw(:), dn(:)
  real :: es, qs, x, cf1, cf2, cf3
  type(grid_config_rec_type) :: cf

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  P_qv = 2 ; P_qc = 3 ; P_qr = 4 ; P_qi = 5 ; P_qs = 6 ; P_qg = 7
  cf1 = 1.6 ; cf2 = -0.75 ; cf3 = 0.15
  do ipatch = 1, 3
    select case (ipatch)
    case (1) ; its = ids ; ite = ide ; jts = jds ; jte = jde
    case (2) ; its = 11  ; ite = 28  ; jts = 9   ; jte = 25
    case (3) ; its = 22  ; ite = ide ; jts = 20  ; jte = jde      ! north-east corner
    end select
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(bn2)) deallocate(bn2, theta, t, p, p8w, t8w, rdz, rdzw, xkmh, xkmv, xkhh, xkhv, &
         d11, d22, d12, zx, zy, moist, msftx, msfty, dnw, dn)
    allocate(bn2(ims:ime,kms:kme,jms:jme), theta(ims:ime,kms:kme,jms:jme), t(ims:ime,kms:kme,jms:jme), &
         p(ims:ime,kms:kme,jms:jme), p8w(ims:ime,kms:kme,jms:jme), t8w(ims:ime,kms:kme,jms:jme), &
         rdz(ims:ime,kms:kme,jms:jme), rdzw(ims:ime,kms:kme,jms:jme), xkmh(ims:ime,kms:kme,jms:jme), &
         xkmv(ims:ime,kms:kme,jms:jme), xkhh(ims:ime,kms:kme,jms:jme), xkhv(ims:ime,kms:kme,jms:jme), &
         d11(ims:ime,kms:kme,jms:jme), d22(ims:ime,kms:kme,jms:jme), d12(ims:ime,kms:kme,jms:jme), &
         zx(ims:ime,kms:kme,jms:jme), zy(ims:ime,kms:kme,jms:jme), moist(ims:ime,kms:kme,jms:jme,nm), &
         msftx(ims:ime,jms:jme), msfty(ims:ime,jms:jme), dnw(kms:kme), dn(kms:kme))
    bn2 = 0. ; theta = 0. ; t = 0. ; p = 0. ; p8w = 0. ; t8w = 0. ; rdz = 0. ; rdzw = 0.
    moist = 0. ; dnw = 0. ; dn = 0.
    do k = kms, kme
      dnw(k) = -1./real(kde-1) * (1. + 0.1*sin(real(k)))
      dn(k)  = -1./real(kde-1) * (1. + 0.1*cos(real(k)))
    end do
    do j = jms, jme
    do k = kms, kme
    do i = ims, ime
      call random_number(x)
      p(i,k,j)   = 1.e5 - (8.e4)*real(k-1)/real(kde-1) + 500.*(2.*x-1.)
      p8w(i,k,j) = 1.e5 - (8.e4)*(real(k)-1.5)/real(kde-1) + 300.*(2.*x-1.)
      if (k == kms) p8w(i,k,j) = 1.0e5 + 800.*(2.*x-1.)
      t(i,k,j)   = 300. - 80.*real(k-1)/real(kde-1) + 3.*(2.*x-1.)
      t8w(i,k,j) = t(i,k,j) + 1.5
      theta(i,k,j) = t(i,k,j) * (1.e5/p(i,k,j))**(287./1004.5)
      call random_number(x)
      rdz(i,k,j)  = 1./(200. + 800.*x)
      call random_number(x)
      rdzw(i,k,j) = 1./(200. + 800.*x)
      es = 611.2*exp(17.67*(t(i,k,j)-273.15)/(t(i,k,j)-29.65))
      qs = 0.622*es/(p(i,k,j)-es)
      call random_number(x)
      moist(i,k,j,P_qv) = qs*(0.6 + 0.6*x)            ! both sub- and super-saturated
      call random_number(x)
      moist(i,k,j,P_qc) = merge(2.e-4*x, 0., x > 0.6)  ! some cloudy points
      call random_number(x) ; moist(i,k,j,P_qr) = 1.e-4*x
      call random_number(x) ; moist(i,k,j,P_qi) = merge(1.e-4*x, 0., k > 15)
      call random_number(x) ; moist(i,k,j,P_qs) = 1.e-4*x
      call random_number(x) ; moist(i,k,j,P_qg) = 1.e-5*x
    end do
    end do
    end do
    call rnd3(d11, 0., 2.e-3) ; call rnd3(d22, 0., 2.e-3) ; call rnd3(d12, 0., 3.e-3)
    call rnd3(zx, 0., 0.3) ; call rnd3(zy, 0., 0.3)
    d12(ims+2,5,jms+3) = 0.5   ! large deformation somewhere
    call rnd2(msftx, 1., .05) ; call rnd2(msfty, 1., .05)
    do ibc = 0, 3
      cf%open_xs = (ibc == 0) ; cf%open_xe = (ibc == 0)
      cf%open_ys = (ibc == 0 .or. ibc == 3) ; cf%open_ye = (ibc == 0 .or. ibc == 3)
      cf%specified = (ibc == 1) ; cf%nested = .false. ; cf%periodic_x = (ibc >= 2)
      do iw = 0, 1
        bn2 = -7.
        call calculate_N2(cf, bn2, moist, theta, t, p, p8w, t8w, dnw, dn, rdz, rdzw, nm, &
             cf1, cf2, cf3, iw == 1, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
             its,ite, jts,jte, kts,kte)
      end do
      do ido = 1, 2
        cf%diff_opt = ido ; cf%c_s = 0.25
        xkmh = -1. ; xkmv = -2. ; xkhh = -3. ; xkhv = -4.
        call smag2d_km(cf, xkmh, xkmv, xkhh, xkhv, d11, d22, d12, rdzw, 3000., 3000., msftx, msfty, &
             zx, zy, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      end do
    end do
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
subroutine wrf_error_fatal(s)
  character(len=*) :: s
  print *, s
  stop 1
end subroutine
