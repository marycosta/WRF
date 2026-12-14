! Shadow-style unit test: GPU set_physical_bc2d/3d (gpu/bc_pbc_ext.hip, all branches) vs the
! pristine Fortran (../WRF/share/module_bc.F). Exact (bitwise) comparison over the whole memory
! patch, every variable code, 8 boundary-flag combinations, 3 patch layouts, 100x100x40 domain.
program test_pbc
  use iso_c_binding
  use ext_config
  use ref_bc
  use ext_util
  implicit none
  integer, parameter :: ids=1, ide=101, jds=1, jde=101, kds=1, kde=41, hw=5
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  real, allocatable :: a(:,:,:), b(:,:,:), a2(:,:), b2(:,:)
  type(grid_config_rec_type) :: cf
  type(wdims) :: d
  character(len=13), parameter :: vars = 'uvwtdexyfrphm'
  integer :: ip, ic, iv, nfail, ncase, cfl(13), nd
  real :: md
  nfail = 0 ; ncase = 0
  do ip = 1, 3
    select case (ip)
    case (1) ; its=ids ; ite=ide ; jts=jds ; jte=jde      ! whole domain
    case (2) ; its=51  ; ite=ide ; jts=51  ; jte=jde      ! NE patch
    case (3) ; its=ids ; ite=50  ; jts=31  ; jte=70       ! W edge patch
    end select
    kts=kds ; kte=kde ; ims=its-hw ; ime=ite+hw ; jms=jts-hw ; jme=jte+hw ; kms=kds ; kme=kde
    if (allocated(a)) deallocate(a, b, a2, b2)
    allocate(a(ims:ime,kms:kme,jms:jme), b(ims:ime,kms:kme,jms:jme), a2(ims:ime,jms:jme), b2(ims:ime,jms:jme))
    call set_dims(d, ids,ide,jds,jde,kds,kde, ims,ime,jms,jme,kms,kme, its,ite,jts,jte,kts,kte)
    do ic = 1, 8
      cf = grid_config_rec_type()
      select case (ic)
      case (1) ; cf%periodic_x=.true. ; cf%periodic_y=.true.
      case (2) ; cf%periodic_x=.true. ; cf%symmetric_ys=.true. ; cf%symmetric_ye=.true.
      case (3) ; cf%symmetric_xs=.true. ; cf%symmetric_xe=.true. ; cf%symmetric_ys=.true. ; cf%symmetric_ye=.true.
      case (4) ; cf%periodic_y=.true. ; cf%open_xs=.true. ; cf%open_xe=.true.
      case (5) ; cf%specified=.true.
      case (6) ; cf%open_xs=.true. ; cf%open_xe=.true. ; cf%open_ys=.true. ; cf%open_ye=.true. ; cf%polar=.true.
      case (7) ; cf%nested=.true. ; cf%periodic_x=.true.
      case (8) ; cf%symmetric_xs=.true. ; cf%open_xe=.true. ; cf%periodic_y=.true.
      end select
      cfl = 0
      cfl = merge(1, 0, [cf%open_xs, cf%open_xe, cf%open_ys, cf%open_ye, cf%specified, cf%nested, &
            cf%polar, cf%periodic_x, cf%periodic_y, cf%symmetric_xs, cf%symmetric_xe, cf%symmetric_ys, cf%symmetric_ye])
      do iv = 1, len(vars)
        call random_number(a) ; a = 600.*a - 300. ; b = a
        call set_physical_bc3d(a, vars(iv:iv), cf, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                               its,ite, jts,jte, kts,kte, its,ite, jts,jte, kts,kte)
        call pbc_test_run(b, int(size(b),c_long), ichar(vars(iv:iv)), 1, cfl, its, ite, jts, jte, d)
        nd = count(a /= b) ; md = maxval(abs(a-b)) ; ncase = ncase + 1
        if (nd > 0) then
          nfail = nfail + 1 ; print '(a,3i3,a,a,i8,es12.3)', 'FAIL 3d patch/case/var ', ip, ic, iv, ' ', vars(iv:iv), nd, md
        end if
        call random_number(a2) ; a2 = 600.*a2 - 300. ; b2 = a2
        call set_physical_bc2d(a2, vars(iv:iv), cf, ids,ide, jds,jde, ims,ime, jms,jme, &
                               its,ite, jts,jte, its,ite, jts,jte)
        call pbc_test_run(b2, int(size(b2),c_long), ichar(vars(iv:iv)), 0, cfl, its, ite, jts, jte, d)
        nd = count(a2 /= b2) ; md = maxval(abs(a2-b2)) ; ncase = ncase + 1
        if (nd > 0) then
          nfail = nfail + 1 ; print '(a,3i3,a,a,i8,es12.3)', 'FAIL 2d patch/case/var ', ip, ic, iv, ' ', vars(iv:iv), nd, md
        end if
      end do
    end do
  end do
  print '(a,i5,a,i5,a)', 'test_pbc: ', ncase - nfail, ' / ', ncase, ' cases bitwise identical'
  if (nfail > 0) then
    print *, 'test_pbc: FAIL' ; stop 1
  end if
  print *, 'test_pbc: PASS (max rel diff 0)'
end program test_pbc
