! Unit test (shadow mode) for gpu/scalar_bdy.hip: rk_update_scalar_pd, q_diabatic_add/subtr
! (module_em, extracted into module_em_test), relax_bdytend(_tile) -> relax_bdytend_core,
! spec_bdytend, flow_dep_bdy (module_bc) and mass_weight (module_bc_em).
! Patches: whole domain, interior, south-west corner; spec_zone=1 with relax_zone 4/5
! (spec_bdy_width 5/6); periodic_x on/off; staggerings u, v, t, w, m, h.
program test_scalar_bdy
  use module_configure
  use module_gpu_state
  use module_state_description, only : p_qv, p_qc
  use module_bc, only : relax_bdytend, relax_bdytend_tile, spec_bdytend, flow_dep_bdy
  use module_bc_em, only : mass_weight
  use module_em_test
  implicit none
  integer, parameter :: ids=1, ide=38, jds=1, jde=33, kds=1, kde=24, scs=1, sce=5
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  integer :: ipatch, ip, iz, iv, sbw, rz, nfail, irk, k
  real, allocatable :: f(:,:,:), ft(:,:,:), u(:,:,:), v(:,:,:), ftile(:,:,:), rf(:,:,:)
  real, allocatable :: bxs(:,:,:), bxe(:,:,:), bys(:,:,:), bye(:,:,:)
  real, allocatable :: txs(:,:,:), txe(:,:,:), tys(:,:,:), tye(:,:,:)
  real, allocatable :: sc(:,:,:,:), sct(:,:,:,:), qvd(:,:,:), qcd(:,:,:)
  real, allocatable :: mut(:,:), muo(:,:), mun(:,:), mub(:,:), fcx(:), gcx(:), cc1(:), cc2(:)
  type(grid_config_rec_type) :: cf
  character :: vars(6) = ['u', 'v', 't', 'w', 'm', 'h']

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  p_qv = 2 ; p_qc = 3
  do ipatch = 1, 3
    select case (ipatch)
    case (1) ; its = ids ; ite = ide ; jts = jds ; jte = jde
    case (2) ; its = 9   ; ite = 27  ; jts = 8   ; jte = 22
    case (3) ; its = ids ; ite = 19  ; jts = jds ; jte = 15
    end select
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(f)) deallocate(f, ft, u, v, ftile, rf, sc, sct, qvd, qcd, mut, muo, mun, mub, cc1, cc2)
    allocate(f(ims:ime,kms:kme,jms:jme)) ; f = 0.
    allocate(ft, u, v, qvd, qcd, mold=f)
    ft = 0. ; u = 0. ; v = 0. ; qvd = 0. ; qcd = 0.
    allocate(ftile(its-1:ite+1,kts:kte,jts-1:jte+1)) ; ftile = 0.
    allocate(rf(its-1:ite+1,kts:kte,jts-1:jte+1)) ; rf = 0.
    allocate(sc(ims:ime,kms:kme,jms:jme,scs:sce)) ; sc = 0.
    allocate(sct, mold=sc) ; sct = 0.
    allocate(mut(ims:ime,jms:jme)) ; mut = 0.
    allocate(muo, mun, mub, mold=mut) ; muo = 0. ; mun = 0. ; mub = 0.
    allocate(cc1(kms:kme), cc2(kms:kme))
    do k = kms, kme
      cc1(k) = (1.-real(k-1)/real(kde))**1.5 ; cc2(k) = (1.-cc1(k))*9.5e4
    end do
    call rnd2(mut, 9.e4, 3.e3) ; call rnd2(muo, 0., 150.) ; call rnd2(mun, 0., 150.)
    call rnd2(mub, 9.e4, 3.e3)
    call rnd3(u, 0., 15.) ; call rnd3(v, 0., 15.)

    ! ---- lateral-boundary tendencies ----
    do iz = 1, 2
      rz = 3 + iz ; sbw = rz + 1
      if (allocated(bxs)) deallocate(bxs, bxe, bys, bye, txs, txe, tys, tye, fcx, gcx)
      allocate(bxs(jms:jme,kds:kde,sbw)) ; allocate(bxe, txs, txe, mold=bxs)
      allocate(bys(ims:ime,kds:kde,sbw)) ; allocate(bye, tys, tye, mold=bys)
      allocate(fcx(sbw), gcx(sbw))
      call random_number(bxs) ; call random_number(bxe) ; call random_number(bys) ; call random_number(bye)
      bxs = 300.+10.*bxs ; bxe = 300.+10.*bxe ; bys = 300.+10.*bys ; bye = 300.+10.*bye
      call random_number(txs) ; call random_number(txe) ; call random_number(tys) ; call random_number(tye)
      txs = 1.e-3*(txs-.5) ; txe = 1.e-3*(txe-.5) ; tys = 1.e-3*(tys-.5) ; tye = 1.e-3*(tye-.5)
      call random_number(fcx) ; call random_number(gcx) ; fcx = 0.1*fcx ; gcx = 0.02*gcx
      do ip = 0, 1
        cf%periodic_x = (ip == 1)
        do iv = 1, size(vars)
          call rnd3(f, 300., 10.) ; call rnd3(ft, 0., 1.e-3)
          call relax_bdytend(f, ft, bxs, bxe, bys, bye, txs, txe, tys, tye, vars(iv), cf, &
                             sbw, 1, rz, 30., fcx, gcx, ids,ide, jds,jde, kds,kde, &
                             ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte, &
                             its,ite, jts,jte, kts,kte)
          ftile = f(its-1:ite+1,:,jts-1:jte+1)
          call rnd3(ft, 0., 1.e-3)
          call relax_bdytend_tile(ftile, ft, bxs, bxe, bys, bye, txs, txe, tys, tye, vars(iv), cf, &
                                  sbw, 1, rz, 30., fcx, gcx, ids,ide, jds,jde, kds,kde, &
                                  ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte, &
                                  its,ite, jts,jte, kts,kte, its-1,ite+1, jts-1,jte+1, kts,kte)
          call rnd3(ft, 0., 1.e-3)
          call spec_bdytend(ft, bxs, bxe, bys, bye, txs, txe, tys, tye, vars(iv), cf, sbw, 1, &
                            ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                            its,ite, jts,jte, kts,kte, its,ite, jts,jte, kts,kte)
        end do
        call rnd3(f, 1.e-3, 1.e-3)
        call flow_dep_bdy(f, u, v, cf, 1, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                          its,ite, jts,jte, kts,kte, its,ite, jts,jte, kts,kte)
      end do
    end do

    ! ---- mass_weight onto a tile-extended array ----
    call rnd3(f, 300., 10.)
    call mass_weight(f, mut, rf, cc1, cc2, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                     its-1,ite+1, jts-1,jte+1, kts,kte, its-1,ite+1, jts-1,jte+1, kts,kte)

    ! ---- scalar update (positive definite) and diabatic q terms ----
    do irk = 0, 1
      cf%specified = (irk == 1) ; cf%periodic_x = .false.
      call rnd4(sc, 5.e-3) ; call rnd4(sct, 1.e-1)
      sct = sct - 0.03
      call rk_update_scalar_pd(scs, sce, sc, sct, cc1, cc2, muo, mun, mub, irk+1, 6.0, 1, cf, &
                               ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                               its,ite, jts,jte, kts,kte)
    end do
    call rnd3(qvd, 0., 1.e-6) ; call rnd3(qcd, 0., 1.e-6) ; call rnd4(sct, 1.e-1)
    call q_diabatic_add(scs, sce, 6.0, mut, cc1, cc2, qvd, qcd, sct, &
                        ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    call rnd4(sc, 5.e-3)
    call q_diabatic_subtr(scs, sce, 6.0, qvd, qcd, sc, &
                          ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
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
  subroutine rnd4(x, amp)   ! non-negative with ~1/3 exact zeros
    real, intent(out) :: x(:,:,:,:)
    real, intent(in) :: amp
    call random_number(x)
    where (x < 0.33)
      x = 0.
    elsewhere
      x = amp*x
    end where
  end subroutine
end program
