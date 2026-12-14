! Unit test (shadow mode) for the diffusion-metric ports in dyn_em/module_diffusion_em.F:
! compute_diff_metrics and cal_deform_and_div (sfs_opt = 0).
! Patches: whole domain, interior, south-west corner, north-east corner; boundary configs:
! specified, periodic_x, periodic_x+open_y, open, nested, polar(+periodic_x), periodic_y
! (interior patch only, see note), each with mix_full_fields on/off.
program test_diff_metrics
  use module_configure
  use module_gpu_state
  use module_diffusion_em
  implicit none
  integer, parameter :: ids=1, ide=44, jds=1, jde=38, kds=1, kde=30
  real, parameter :: gg = 9.81
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  integer :: ipatch, ibc, imix, i, j, k, nfail
  real, allocatable, dimension(:,:,:) :: u, v, w, ph, phb, z, rdz, rdzw, zx, zy, div, &
       d11, d22, d33, d12, d13, d23
  real, allocatable :: nba(:,:,:,:)
  real, allocatable, dimension(:,:) :: msfux, msfuy, msfvx, msfvy, msftx, msfty, hs
  real, allocatable, dimension(:) :: ub, vb, dn, dnw, fnm, fnp, eta
  real :: rdx, rdy, cf1, cf2, cf3
  type(grid_config_rec_type) :: cf

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  rdx = 1./3000. ; rdy = 1./3000.
  cf1 = 1.6 ; cf2 = -0.75 ; cf3 = 0.15
  do ipatch = 1, 4
    select case (ipatch)
    case (1) ; its = ids ; ite = ide ; jts = jds ; jte = jde      ! whole domain
    case (2) ; its = 12  ; ite = 30  ; jts = 9   ; jte = 26       ! interior
    case (3) ; its = ids ; ite = 20  ; jts = jds ; jte = 17       ! south-west corner
    case (4) ; its = 21  ; ite = ide ; jts = 18  ; jte = jde      ! north-east corner
    end select
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(u)) deallocate(u, v, w, ph, phb, z, rdz, rdzw, zx, zy, div, d11, d22, d33, &
        d12, d13, d23, nba, msfux, msfuy, msfvx, msfvy, msftx, msfty, hs, ub, vb, dn, dnw, fnm, fnp, eta)
    allocate(u(ims:ime,kms:kme,jms:jme))
    allocate(v, w, ph, phb, z, rdz, rdzw, zx, zy, div, d11, d22, d33, d12, d13, d23, mold=u)
    u = 0. ; v = 0. ; w = 0. ; ph = 0. ; phb = 0. ; z = 0. ; rdz = 0. ; rdzw = 0. ; zx = 0. ; zy = 0.
    div = 0. ; d11 = 0. ; d22 = 0. ; d33 = 0. ; d12 = 0. ; d13 = 0. ; d23 = 0.
    allocate(nba(ims:ime,kms:kme,jms:jme,1)) ; nba = 0.
    allocate(msfux(ims:ime,jms:jme)) ; allocate(msfuy, msfvx, msfvy, msftx, msfty, hs, mold=msfux)
    allocate(ub(kms:kme)) ; allocate(vb, dn, dnw, fnm, fnp, eta, mold=ub)
    ! vertical coordinate
    do k = kms, kme
      eta(k) = 1. - (real(k-1)/real(kde-1))**1.2
    end do
    do k = kms, kme-1
      dnw(k) = eta(k+1) - eta(k)
    end do
    dnw(kme) = dnw(kme-1)
    dn(1) = dnw(1)
    do k = 2, kme
      dn(k) = 0.5*(dnw(k) + dnw(k-1))
    end do
    do k = kms, kme
      fnm(k) = 0.5*dnw(max(k-1,1))/dn(k) ; fnp(k) = 1. - fnm(k)
      ub(k) = 8. + 0.4*real(k) ; vb(k) = -3. + 0.25*real(k)
    end do
    ! smooth terrain, terrain-following phb, small perturbation ph
    do j = jms, jme
      do i = ims, ime
        hs(i,j) = 600. + 400.*sin(0.21*real(i))*cos(0.17*real(j)) + 100.*cos(0.5*real(i+j))
      end do
    end do
    call rnd3(ph, 0., 20.)
    do j = jms, jme
      do k = kms, kme
        do i = ims, ime
          phb(i,k,j) = gg*(hs(i,j) + (2.0e4 - hs(i,j))*(1.-eta(k)))
        end do
      end do
    end do
    call rnd2(msfux, 1., .03) ; call rnd2(msfuy, 1., .03) ; call rnd2(msfvx, 1., .03)
    call rnd2(msfvy, 1., .03) ; call rnd2(msftx, 1., .03) ; call rnd2(msfty, 1., .03)
    call rnd3(u, 10., 15.) ; call rnd3(v, -2., 15.) ; call rnd3(w, 0., 2.)

    do ibc = 0, 6
      cf%specified = (ibc == 0)
      cf%periodic_x = (ibc == 1 .or. ibc == 2 .or. ibc == 5)
      cf%open_xs = (ibc == 3) ; cf%open_xe = (ibc == 3)
      cf%open_ys = (ibc == 2 .or. ibc == 3) ; cf%open_ye = (ibc == 2 .or. ibc == 3)
      cf%nested = (ibc == 4)
      cf%polar = (ibc == 5)
      cf%periodic_y = (ibc == 6)
      ! periodic_y: cal_deform_and_div_cpu reads an unset hat(i_start-1,:,jde) temporary on
      ! tiles with jte == jde, so that combination is only tested on the interior patch
      if (ibc == 6 .and. ipatch /= 2) then
        call compute_diff_metrics(cf, ph, phb, z, rdz, rdzw, zx, zy, rdx, rdy, &
             ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        cycle
      end if
      do imix = 0, 1
        cf%mix_full_fields = (imix == 1)
        call compute_diff_metrics(cf, ph, phb, z, rdz, rdzw, zx, zy, rdx, rdy, &
             ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        ! metrics are needed in the halo for the deformation stencils: fill outside the tile
        call fill_halo(rdz) ; call fill_halo(rdzw) ; call fill_halo(zx) ; call fill_halo(zy)
        call rnd3(d12, 0., 1.e-3) ; call rnd3(d13, 0., 1.e-3) ; call rnd3(d23, 0., 1.e-3)
        call cal_deform_and_div(cf, u, v, w, div, d11, d22, d33, d12, d13, d23, nba, 1, &
             ub, vb, msfux, msfuy, msfvx, msfvy, msftx, msfty, rdx, rdy, dn, dnw, rdz, rdzw, &
             fnm, fnp, cf1, cf2, cf3, zx, zy, &
             ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      end do
    end do
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  print *, 'test_diff_metrics: total failures =', nfail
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
  ! replace points outside the computed region by the nearest computed value (crude halo)
  subroutine fill_halo(x)
    real, intent(inout) :: x(ims:ime,kms:kme,jms:jme)
    integer :: ie, je, ii, jj
    ie = min(ite, ide-1) ; je = min(jte, jde-1)
    do jj = jms, jme
      do ii = ims, ime
        if (ii < its .or. ii > ie .or. jj < jts .or. jj > je) &
          x(ii,:,jj) = x(max(its,min(ie,ii)),:,max(jts,min(je,jj)))
      end do
    end do
  end subroutine
end program
subroutine wrf_error_fatal(s)
  character(len=*) :: s
  print *, s
  stop 1
end subroutine
