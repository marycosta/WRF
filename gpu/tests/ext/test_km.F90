! Shadow-style unit test: GPU tke_km (km_opt=2) and smag_km (km_opt=3) launchers in
! gpu/diffusion_km_ext.hip vs the pristine Fortran (../WRF/dyn_em/module_diffusion_em.F).
! 100x100x40 domain, halo 5, isotropic 0/1, several boundary configurations and patches.
program test_km
  use iso_c_binding
  use ext_config
  use ref_km
  use ext_util
  implicit none
  integer, parameter :: ids=1, ide=101, jds=1, jde=101, kds=1, kde=41, hw=5
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  real, allocatable, dimension(:,:,:) :: xkmh, xkmv, xkhh, xkhv, gkmh, gkmv, gkhh, gkhv, bn2, tke, &
       p8w, t8w, theta, rdz, rdzw, dlk, xkmv_meso, d11, d22, d33, d12, d13, d23, zx, zy, div, zz
  real, allocatable :: msftx(:,:), msfty(:,:), hpbl(:,:)
  type(grid_config_rec_type) :: cf
  type(wdims) :: d
  integer :: ip, ic, iso, nfail, cfl(7), cfi(4), k
  real :: cfr(3), cfrs(1)
  real, parameter :: dx = 1000., dy = 1000., dt = 6., mub = 0.1
  character(len=64) :: tag
  interface
    subroutine tke_km_hip(xkmh, xkmv, xkhh, xkhv, bn2, tke, p8w, t8w, theta, rdz, rdzw, dx, dy, dt, &
         isotropic, mub, msftx, msfty, hpbl, dlk, xkmv_meso, d11, d22, d12, zx, zy, cfl, cfi, cfr, d) &
         bind(C, name='tke_km_hip')
      import
      real :: xkmh(*), xkmv(*), xkhh(*), xkhv(*), bn2(*), tke(*), p8w(*), t8w(*), theta(*), rdz(*), &
              rdzw(*), msftx(*), msfty(*), hpbl(*), dlk(*), xkmv_meso(*), d11(*), d22(*), d12(*), zx(*), zy(*)
      real :: dx, dy, dt, mub, cfr(*)
      integer :: isotropic, cfl(*), cfi(*)
      type(wdims) :: d
    end subroutine
    subroutine smag_km_hip(xkmh, xkmv, xkhh, xkhv, bn2, div, d11, d22, d33, d12, d13, d23, rdzw, &
         dx, dy, dt, isotropic, mub, msftx, msfty, cfl, cfr, d) bind(C, name='smag_km_hip')
      import
      real :: xkmh(*), xkmv(*), xkhh(*), xkhv(*), bn2(*), div(*), d11(*), d22(*), d33(*), d12(*), &
              d13(*), d23(*), rdzw(*), msftx(*), msfty(*)
      real :: dx, dy, dt, mub, cfr(*)
      integer :: isotropic, cfl(*)
      type(wdims) :: d
    end subroutine
  end interface
  nfail = 0
  do ip = 1, 2
    if (ip == 1) then ; its=ids ; ite=ide ; jts=jds ; jte=jde
    else ; its=31 ; ite=80 ; jts=ids ; jte=60 ; end if
    kts=kds ; kte=kde ; ims=its-hw ; ime=ite+hw ; jms=jts-hw ; jme=jte+hw ; kms=kds ; kme=kde
    call set_dims(d, ids,ide,jds,jde,kds,kde, ims,ime,jms,jme,kms,kme, its,ite,jts,jte,kts,kte)
    if (allocated(xkmh)) deallocate(xkmh, xkmv, xkhh, xkhv, gkmh, gkmv, gkhh, gkhv, bn2, tke, p8w, t8w, &
         theta, rdz, rdzw, dlk, xkmv_meso, d11, d22, d33, d12, d13, d23, zx, zy, div, zz, msftx, msfty, hpbl)
    allocate(xkmh(ims:ime,kms:kme,jms:jme))
    allocate(xkmv, xkhh, xkhv, gkmh, gkmv, gkhh, gkhv, bn2, tke, p8w, t8w, theta, rdz, rdzw, dlk, &
             xkmv_meso, d11, d22, d33, d12, d13, d23, zx, zy, div, zz, mold=xkmh)
    allocate(msftx(ims:ime,jms:jme), msfty(ims:ime,jms:jme), hpbl(ims:ime,jms:jme))
    ! stretched grid: dz from 40 m (surface) to ~600 m (top), +-5% noise
    call random_number(zz)
    do k = kms, kme
      rdzw(:,k,:) = 1. / ((40. + 560.*real(k-1)/real(kde-1)) * (0.95 + 0.1*zz(:,k,:)))
    end do
    call random_number(zz)
    do k = kms, kme
      rdz(:,k,:) = 1. / ((40. + 560.*(real(k)-1.5)/real(kde-1)) * (0.95 + 0.1*zz(:,k,:)))
      zz(:,k,:) = 12000.*real(k-1)/real(kde-1)       ! approximate height (m)
    end do
    call random_number(theta) ; theta = 290. + 4.e-3*zz + 1.5*(theta - 0.5)   ! stable + noise (some unstable)
    call random_number(t8w)   ; t8w = 288. - 6.5e-3*zz + (t8w - 0.5)
    call random_number(p8w)   ; p8w = 1.e5*exp(-zz/8000.) * (1. + 1.e-3*(p8w - 0.5))
    call random_number(tke)   ; tke = 3.*tke**2 ; where (tke < 0.05) tke = 0.
    call random_number(bn2)   ; bn2 = 4.e-4*bn2 - 1.e-4
    call random_number(d11) ; d11 = 2.e-2*(d11-0.5) ; call random_number(d22) ; d22 = 2.e-2*(d22-0.5)
    call random_number(d33) ; d33 = 2.e-2*(d33-0.5) ; call random_number(d12) ; d12 = 2.e-2*(d12-0.5)
    call random_number(d13) ; d13 = 2.e-2*(d13-0.5) ; call random_number(d23) ; d23 = 2.e-2*(d23-0.5)
    call random_number(msftx) ; msftx = 0.95 + 0.1*msftx ; call random_number(msfty) ; msfty = 0.95 + 0.1*msfty
    hpbl = 1000. ; dlk = 100. ; zx = 0. ; zy = 0. ; div = 0. ; xkmv_meso = 0.
    do ic = 1, 3
      cf = grid_config_rec_type()
      select case (ic)
      case (1) ; cf%specified = .true.
      case (2) ; cf%periodic_x = .true. ; cf%open_ys = .true. ; cf%open_ye = .true.
      case (3) ; cf%isfflx = 1 ; cf%bl_pbl_physics = 1      ! tke_seed = 0 path
      end select
      cfl = merge(1, 0, [cf%specified, cf%nested, cf%open_xs, cf%open_xe, cf%open_ys, cf%open_ye, cf%periodic_x])
      do iso = 0, 1
        ! ---- km_opt = 2: tke_km
        cf%km_opt = 2
        cfi = [cf%km_opt, cf%isfflx, cf%diff_opt, cf%bl_pbl_physics]
        cfr = [cf%c_k, cf%tke_drag_coefficient, cf%tke_heat_flux]
        xkmh = 0. ; xkmv = 0. ; xkhh = 0. ; xkhv = 0. ; gkmh = 0. ; gkmv = 0. ; gkhh = 0. ; gkhv = 0.
        call tke_km(cf, xkmh, xkmv, xkhh, xkhv, bn2, tke, p8w, t8w, theta, rdz, rdzw, dx, dy, dt, iso, &
                    mub, msftx, msfty, hpbl, dlk, xkmv_meso, d11, d22, d12, zx, zy, &
                    ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        call put_all()
        call tke_km_hip(gkmh, gkmv, gkhh, gkhv, bn2, tke, p8w, t8w, theta, rdz, rdzw, dx, dy, dt, iso, &
                        mub, msftx, msfty, hpbl, dlk, xkmv_meso, d11, d22, d12, zx, zy, cfl, cfi, cfr, d)
        call get_k()
        write (tag, '(a,3i2)') 'tke_km patch/case/iso', ip, ic, iso
        print '(a)', trim(tag)
        call cmp_k()
        ! ---- km_opt = 3: smag_km
        cfrs = [cf%c_s]
        xkmh = 0. ; xkmv = 0. ; xkhh = 0. ; xkhv = 0. ; gkmh = 0. ; gkmv = 0. ; gkhh = 0. ; gkhv = 0.
        call smag_km(cf, xkmh, xkmv, xkhh, xkhv, bn2, div, d11, d22, d33, d12, d13, d23, rdzw, dx, dy, &
                     dt, iso, mub, msftx, msfty, &
                     ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        call put_all()
        call smag_km_hip(gkmh, gkmv, gkhh, gkhv, bn2, div, d11, d22, d33, d12, d13, d23, rdzw, dx, dy, &
                         dt, iso, mub, msftx, msfty, cfl, cfrs, d)
        call get_k()
        write (tag, '(a,3i2)') 'smag_km patch/case/iso', ip, ic, iso
        print '(a)', trim(tag)
        call cmp_k()
      end do
    end do
  end do
  if (nfail > 0) then
    print *, 'test_km: FAIL', nfail ; stop 1
  end if
  print *, 'test_km: PASS'
contains
  subroutine put_all()
    integer(c_long) :: n3, n2
    n3 = 4_c_long*size(xkmh, kind=c_long) ; n2 = 4_c_long*size(msftx, kind=c_long)
    call ext_put(gkmh, n3) ; call ext_put(gkmv, n3) ; call ext_put(gkhh, n3) ; call ext_put(gkhv, n3)
    call ext_put(bn2, n3) ; call ext_put(tke, n3) ; call ext_put(p8w, n3) ; call ext_put(t8w, n3)
    call ext_put(theta, n3) ; call ext_put(rdz, n3) ; call ext_put(rdzw, n3)
    call ext_put(d11, n3) ; call ext_put(d22, n3) ; call ext_put(d33, n3) ; call ext_put(d12, n3)
    call ext_put(d13, n3) ; call ext_put(d23, n3) ; call ext_put(msftx, n2) ; call ext_put(msfty, n2)
  end subroutine
  subroutine get_k()
    integer(c_long) :: n3
    n3 = 4_c_long*size(xkmh, kind=c_long)
    call ext_get(gkmh, n3) ; call ext_get(gkmv, n3) ; call ext_get(gkhh, n3) ; call ext_get(gkhv, n3)
    call ext_free_all()
  end subroutine
  subroutine cmp_k()
    call cmp3('xkmh', xkmh, gkmh, nfail, 1.e-6)
    call cmp3('xkmv', xkmv, gkmv, nfail, 1.e-6)
    call cmp3('xkhh', xkhh, gkhh, nfail, 1.e-6)
    call cmp3('xkhv', xkhv, gkhv, nfail, 1.e-6)
  end subroutine
end program test_km
