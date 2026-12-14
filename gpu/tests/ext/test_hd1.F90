! Shadow-style unit test: GPU horizontal_diffusion (diff_opt=1, gpu/diffusion_hd1_ext.hip)
! vs the pristine Fortran (../WRF/dyn_em/module_big_step_utilities_em.F), names u/v/w/t,
! 100x100x40 domain with halo 5, several boundary configurations and patches.
program test_hd1
  use iso_c_binding
  use ext_config
  use ref_hd1
  use ext_util
  implicit none
  integer, parameter :: ids=1, ide=101, jds=1, jde=101, kds=1, kde=41, hw=5
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  real, allocatable, dimension(:,:,:) :: field, tend, gtend, xk
  real, allocatable, dimension(:,:) :: mut, msfux, msfuy, msfvx, msfvx_inv, msfvy, msftx, msfty
  real, allocatable :: c1(:), c2(:)
  type(grid_config_rec_type) :: cf
  type(wdims) :: d
  integer :: ip, ic, iv, nfail, cfl(8), k
  integer(c_long) :: n3, n2, n1
  real, parameter :: rdx = 1./3000., rdy = 1./3000., khdif = 0.
  character(len=4), parameter :: names = 'uvwt'
  interface
    subroutine horizontal_diffusion_hip(name, field, tend, mut, c1, c2, msfux, msfuy, msfvx, msfvx_inv, &
         msfvy, msftx, msfty, khdif, xk, rdx, rdy, cfl, d) bind(C, name='horizontal_diffusion_hip')
      import
      integer :: name, cfl(*)
      real :: field(*), tend(*), mut(*), c1(*), c2(*), msfux(*), msfuy(*), msfvx(*), msfvx_inv(*), &
              msfvy(*), msftx(*), msfty(*), xk(*)
      real :: khdif, rdx, rdy
      type(wdims) :: d
    end subroutine
  end interface
  nfail = 0
  do ip = 1, 2
    if (ip == 1) then ; its=ids ; ite=ide ; jts=jds ; jte=jde
    else ; its=31 ; ite=80 ; jts=51 ; jte=jde ; end if
    kts=kds ; kte=kde ; ims=its-hw ; ime=ite+hw ; jms=jts-hw ; jme=jte+hw ; kms=kds ; kme=kde
    call set_dims(d, ids,ide,jds,jde,kds,kde, ims,ime,jms,jme,kms,kme, its,ite,jts,jte,kts,kte)
    if (allocated(field)) deallocate(field, tend, gtend, xk, mut, msfux, msfuy, msfvx, msfvx_inv, msfvy, msftx, msfty, c1, c2)
    allocate(field(ims:ime,kms:kme,jms:jme)) ; allocate(tend, gtend, xk, mold=field)
    allocate(mut(ims:ime,jms:jme)) ; allocate(msfux, msfuy, msfvx, msfvx_inv, msfvy, msftx, msfty, mold=mut)
    allocate(c1(kms:kme), c2(kms:kme))
    do k = kms, kme
      c1(k) = real(kde-k)/real(kde-kds) ; c2(k) = (1.-c1(k))*9.e4*0.1
    end do
    call random_number(mut) ; mut = 9.e4 + 2.e3*mut
    call random_number(msfux) ; msfux = 0.95+0.1*msfux ; call random_number(msfuy) ; msfuy = 0.95+0.1*msfuy
    call random_number(msfvx) ; msfvx = 0.95+0.1*msfvx ; msfvx_inv = 1./msfvx
    call random_number(msfvy) ; msfvy = 0.95+0.1*msfvy
    call random_number(msftx) ; msftx = 0.95+0.1*msftx ; call random_number(msfty) ; msfty = 0.95+0.1*msfty
    call random_number(xk) ; xk = 50. + 400.*xk
    do ic = 1, 3
      cf = grid_config_rec_type()
      select case (ic)
      case (1) ; cf%specified = .true.
      case (2) ; cf%periodic_x = .true. ; cf%open_ys = .true. ; cf%open_ye = .true.
      case (3) ; cf%open_xs = .true. ; cf%open_xe = .true. ; cf%polar = .true.
      end select
      cfl = merge(1, 0, [cf%specified, cf%nested, cf%open_xs, cf%open_xe, cf%open_ys, cf%open_ye, &
                         cf%periodic_x, cf%polar])
      do iv = 1, 4
        call random_number(field) ; field = 280. + 20.*field
        call random_number(tend) ; tend = 1.e-3*(tend-0.5)*9.e4 ; gtend = tend
        call horizontal_diffusion(names(iv:iv), field, tend, mut, c1, c2, cf, msfux, msfuy, msfvx, msfvx_inv, &
             msfvy, msftx, msfty, khdif, xk, rdx, rdy, &
             ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        n3 = 4_c_long*size(field, kind=c_long) ; n2 = 4_c_long*size(mut, kind=c_long) ; n1 = 4_c_long*size(c1, kind=c_long)
        call ext_put(field, n3) ; call ext_put(gtend, n3) ; call ext_put(xk, n3) ; call ext_put(mut, n2)
        call ext_put(c1, n1) ; call ext_put(c2, n1) ; call ext_put(msfux, n2) ; call ext_put(msfuy, n2)
        call ext_put(msfvx, n2) ; call ext_put(msfvx_inv, n2) ; call ext_put(msfvy, n2)
        call ext_put(msftx, n2) ; call ext_put(msfty, n2)
        call horizontal_diffusion_hip(ichar(names(iv:iv)), field, gtend, mut, c1, c2, msfux, msfuy, msfvx, &
             msfvx_inv, msfvy, msftx, msfty, khdif, xk, rdx, rdy, cfl, d)
        call ext_get(gtend, n3) ; call ext_free_all()
        print '(a,3i2,1x,a)', 'horizontal_diffusion patch/case/name', ip, ic, iv, names(iv:iv)
        call cmp3('tendency', tend, gtend, nfail, 1.e-6)
      end do
    end do
  end do
  if (nfail > 0) then
    print *, 'test_hd1: FAIL', nfail ; stop 1
  end if
  print *, 'test_hd1: PASS'
end program test_hd1
