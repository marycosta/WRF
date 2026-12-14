! Unit test for the lateral-boundary HIP ports (run with WRF_GPU_MODE=shadow): spec_bdyupdate,
! zero_grad_bdy (share/module_bc.F) and spec_bdyupdate_ph (dyn_em/module_bc_em.F), for every
! staggering, spec_zone 1 and 4, periodic_x on/off, and both a full-domain patch and an
! interior patch that touches only one boundary.
program test_bc
  use module_configure
  use module_gpu_state
  use module_bc
  use module_bc_em
  implicit none
  integer, parameter :: ids=1, ide=36, jds=1, jde=30, kds=1, kde=20
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  real, allocatable :: f(:,:,:), ft(:,:,:), phs(:,:,:), m2(:,:,:), mt2(:,:,:), mut(:,:), mutend(:,:)
  real, allocatable :: cc1(:), cc2(:)
  type(grid_config_rec_type) :: cf
  character :: vars(5) = ['u', 'v', 't', 'w', 'h']
  integer, parameter :: bw = 5
  real, allocatable :: bxs(:,:,:), bxe(:,:,:), bys(:,:,:), bye(:,:,:), txs(:,:,:), txe(:,:,:), &
       tys(:,:,:), tye(:,:,:), ht(:,:), msf(:,:), msf2(:,:), u3(:,:,:), v3(:,:,:)
  integer :: iv, isz, ip, ipatch, sz, nfail
  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  do ipatch = 1, 2
    if (ipatch == 1) then        ! whole domain on one patch
      its = ids ; ite = ide ; jts = jds ; jte = jde
    else                         ! south-west corner patch (touches two boundaries)
      its = ids ; ite = 20 ; jts = jds ; jte = 14
    end if
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(f)) deallocate(f, ft, phs, mut, mutend, cc1, cc2)
    allocate(f(ims:ime,kms:kme,jms:jme), ft(ims:ime,kms:kme,jms:jme), phs(ims:ime,kms:kme,jms:jme))
    allocate(mut(ims:ime,jms:jme), mutend(ims:ime,jms:jme), cc1(kms:kme), cc2(kms:kme))
    call random_number(ft) ; ft = 2.*ft-1. ; call random_number(phs) ; phs = 100.*phs
    call random_number(mut) ; mut = 9.e4 + 1.e3*mut ; call random_number(mutend) ; mutend = mutend - .5
    call random_number(cc1) ; cc2 = (1.-cc1)*9.5e4
    if (allocated(bxs)) deallocate(bxs, bxe, bys, bye, txs, txe, tys, tye, ht, msf, msf2, u3, v3)
    allocate(bxs(jms:jme,kds:kde,bw), bxe(jms:jme,kds:kde,bw), txs(jms:jme,kds:kde,bw), &
             txe(jms:jme,kds:kde,bw), bys(ims:ime,kds:kde,bw), bye(ims:ime,kds:kde,bw), &
             tys(ims:ime,kds:kde,bw), tye(ims:ime,kds:kde,bw), ht(ims:ime,jms:jme), &
             msf(ims:ime,jms:jme), msf2(ims:ime,jms:jme), u3(ims:ime,kms:kme,jms:jme), &
             v3(ims:ime,kms:kme,jms:jme))
    call random_number(bxs) ; call random_number(bxe) ; call random_number(bys)
    call random_number(bye) ; call random_number(txs) ; call random_number(txe)
    call random_number(tys) ; call random_number(tye) ; bxs = 1.e3*bxs ; bys = 1.e3*bys
    call random_number(ht) ; ht = 2.e3*ht ; call random_number(msf) ; msf = 0.9 + 0.2*msf
    call random_number(msf2) ; msf2 = 0.9 + 0.2*msf2
    call random_number(u3) ; u3 = 40.*u3 - 20. ; call random_number(v3) ; v3 = 40.*v3 - 20.
    do isz = 1, 2
      sz = merge(1, 4, isz == 1)
      do ip = 0, 1
        cf%periodic_x = (ip == 1)
        do iv = 1, size(vars)
          call random_number(f) ; f = 50.*f
          call spec_bdyupdate(f, ft, 2.0, vars(iv), cf, sz, ids,ide, jds,jde, kds,kde, &
                              ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte, &
                              its,ite, jts,jte, kts,kte)
          call random_number(f) ; f = 50.*f
          call zero_grad_bdy(f, vars(iv), cf, sz, ids,ide, jds,jde, kds,kde, &
                             ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte, &
                             its,ite, jts,jte, kts,kte)
          call random_number(f) ; f = 1.e3*f
          call spec_bdyupdate_ph(phs, f, ft, mutend, mut, cc1, cc2, 2.0, vars(iv), cf, sz, &
                                 ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                                 its,ite, jts,jte, kts,kte, its,ite, jts,jte, kts,kte)
          call random_number(f) ; f = 50.*f
          call spec_bdy_final(f, mut, cc1, cc2, msf, bxs, bxe, bys, bye, txs, txe, tys, tye, &
                              vars(iv), cf, bw, sz, 3.0, ids,ide, jds,jde, kds,kde, &
                              ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte, &
                              its,ite, jts,jte, kts,kte)
        end do
        ! 'm' (2D field as a k=1 slab, no mu coupling)
        call random_number(mutend)
        call spec_bdy_final(mutend, mut, cc1, cc2, msf, bxs, bxe, bys, bye, txs, txe, tys, tye, &
                            'm', cf, bw, sz, 3.0, ids,ide, jds,jde, 1,1, ims,ime, jms,jme, 1,1, &
                            its,ite, jts,jte, 1,1, its,ite, jts,jte, 1,1)
        call random_number(f)
        call set_w_surface(cf, cc1, .false., f, ht, u3, v3, 1.8, -1.0, 0.2, 1./3000., 1./3000., &
                           msf, msf2, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                           its,min(ite,ide-1), jts,min(jte,jde-1), kts,kte)
      end do
    end do
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (nfail > 0) stop 1
end program
