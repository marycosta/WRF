! Unit test for the 2nd-order horizontal diffusion ports (dyn_em/module_diffusion_em.F):
! horizontal_diffusion_u_2, _v_2, _w_2, horizontal_diffusion_s (shadow mode: HIP vs CPU).
program test_hdiff
  use module_configure
  use module_gpu_state
  use module_diffusion_em
  implicit none
  integer, parameter :: ids=1, ide=44, jds=1, jde=38, kds=1, kde=30
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  integer :: ipatch, ibc, itke, k, nfail
  real, allocatable, dimension(:,:,:) :: tend, d11, d22, d33, d12, d13, d23, div, tke, xkmh, xkmv, &
       xkhh, rho, zx, zy, rdz, rdzw, var
  real, allocatable :: nba(:,:,:,:)
  real, allocatable, dimension(:,:) :: msftx, msfty, msfux, msfuy, msfvx, msfvy
  real, allocatable, dimension(:) :: fnm, fnp, dnw, dn
  real :: rdx, rdy, cf1, cf2, cf3
  type(grid_config_rec_type) :: cf

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  rdx = 1./3000. ; rdy = 1./3000.
  cf1 = 1.5 ; cf2 = -0.6 ; cf3 = 0.1
  cf%sfs_opt = 0 ; cf%m_opt = 0
  do ipatch = 1, 3
    select case (ipatch)
    case (1) ; its = ids ; ite = ide ; jts = jds ; jte = jde      ! whole domain
    case (2) ; its = 12  ; ite = 30  ; jts = 9   ; jte = 26       ! interior
    case (3) ; its = 25  ; ite = ide ; jts = 20  ; jte = jde      ! north-east corner
    end select
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(tend)) deallocate(tend, d11, d22, d33, d12, d13, d23, div, tke, xkmh, xkmv, xkhh, &
        rho, zx, zy, rdz, rdzw, var, nba, msftx, msfty, msfux, msfuy, msfvx, msfvy, fnm, fnp, dnw, dn)
    allocate(tend(ims:ime,kms:kme,jms:jme))
    allocate(d11, d22, d33, d12, d13, d23, div, tke, xkmh, xkmv, xkhh, rho, zx, zy, rdz, rdzw, var, mold=tend)
    tend = 0. ; d11 = 0. ; d22 = 0. ; d33 = 0. ; d12 = 0. ; d13 = 0. ; d23 = 0. ; div = 0. ; tke = 0.
    xkmh = 0. ; xkmv = 0. ; xkhh = 0. ; rho = 0. ; zx = 0. ; zy = 0. ; rdz = 0. ; rdzw = 0. ; var = 0.
    allocate(nba(ims:ime,kms:kme,jms:jme,1)) ; nba = 0.
    allocate(msftx(ims:ime,jms:jme)) ; allocate(msfty, msfux, msfuy, msfvx, msfvy, mold=msftx)
    allocate(fnm(kms:kme)) ; allocate(fnp, dnw, dn, mold=fnm)
    call rnd3(d11, 0., 1.e-3) ; call rnd3(d22, 0., 1.e-3) ; call rnd3(d33, 0., 1.e-3)
    call rnd3(d12, 0., 1.e-3) ; call rnd3(d13, 0., 1.e-2) ; call rnd3(d23, 0., 1.e-2)
    call rnd3(div, 0., 1.e-4) ; call rnd3(tke, 0.5, 0.4)
    call rnd3(xkmh, 550., 450.) ; call rnd3(xkmv, 550., 450.) ; call rnd3(xkhh, 550., 450.)
    call rnd3(rho, 1., 0.2) ; call rnd3(zx, 0., 0.05) ; call rnd3(zy, 0., 0.05)
    call rnd3(rdz, 1./600., 1./1500.) ; call rnd3(rdzw, 1./600., 1./1500.)
    call rnd3(var, 300., 5.)
    call rnd2(msftx, 1., .05) ; call rnd2(msfty, 1., .05) ; call rnd2(msfux, 1., .05)
    call rnd2(msfuy, 1., .05) ; call rnd2(msfvx, 1., .05) ; call rnd2(msfvy, 1., .05)
    do k = kms, kme
      fnm(k) = 0.5 + 0.01*sin(real(k)) ; fnp(k) = 1. - fnm(k)
      dnw(k) = -1./real(kde-1) * (1. + 0.1*cos(real(k))) ; dn(k) = -1./real(kde-1) * (1. + 0.1*sin(real(k)))
    end do
    do ibc = 0, 4
      cf%specified = (ibc == 0) ; cf%nested = (ibc == 1) ; cf%periodic_x = (ibc == 2)
      cf%open_xs = (ibc == 3) ; cf%open_xe = .false.
      cf%open_ys = (ibc == 2) ; cf%open_ye = (ibc == 2 .or. ibc == 3)
      call rnd3(tend, 0., 1.e-2)
      call horizontal_diffusion_u_2(tend, cf, d11, d12, div, nba, 1, tke, msfux, msfuy, xkmh, rdx, rdy, &
           fnm, fnp, dnw, zx, zy, rdzw, rho, &
           ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      call rnd3(tend, 0., 1.e-2)
      call horizontal_diffusion_v_2(tend, cf, d12, d22, div, nba, 1, tke, msfvx, msfvy, xkmh, rdx, rdy, &
           fnm, fnp, dnw, zx, zy, rdzw, rho, &
           ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      call rnd3(tend, 0., 1.e-2)
      call horizontal_diffusion_w_2(tend, cf, d13, d23, div, nba, 1, tke, msftx, msfty, xkmv, rdx, rdy, &
           fnm, fnp, dn, zx, zy, rdz, rho, &
           ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      do itke = 0, 1
        call rnd3(tend, 0., 1.e-2)
        call horizontal_diffusion_s(tend, cf, var, msftx, msfty, msfux, msfuy, msfvx, msfvy, xkhh, &
             rdx, rdy, fnm, fnp, cf1, cf2, cf3, zx, zy, rdz, rdzw, dnw, dn, rho, itke == 1, &
             ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      end do
    end do
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  print *, 'test_hdiff total failures:', nfail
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
