! Unit test (shadow mode) for the advection HIP ports (dyn_em/module_advect_em.F):
! advect_u, advect_v, advect_w, advect_scalar, advect_scalar_pd with h_order 5 / v_order 3.
! Patches: whole domain, an interior patch and a south-west corner patch; lateral BCs:
! specified (spec_zone 1, relax_zone 4), open on all sides, periodic_x with specified or open y;
! time_step >= 0 and < 0; tenddec on/off. A 3rd-order case checks the gpu_if CPU fallback.
program test_advect
  use module_configure
  use module_gpu_state
  use module_advect_em
  implicit none
  integer, parameter :: ids=1, ide=44, jds=1, jde=38, kds=1, kde=30
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  integer :: ipatch, ibc, its_step, itd, k, nfail
  real, allocatable, dimension(:,:,:) :: u, v, w, q, uo, vo, wo, qo, ru, rv, rom, tu, tv, tw, tq, tp, ht, zt
  real, allocatable, dimension(:,:) :: mut, mub, muo, msf, msfi
  real, allocatable, dimension(:) :: cc1, cc2, fzm, fzp, rdzw, rdzu
  type(grid_config_rec_type) :: cf
  logical :: td

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  call random_seed(put=[(4242+k, k=1,64)])
  cf%h_mom_adv_order = 5 ; cf%v_mom_adv_order = 3
  cf%h_sca_adv_order = 5 ; cf%v_sca_adv_order = 3
  cf%spec_zone = 1 ; cf%relax_zone = 4
  do ipatch = 1, 3
    select case (ipatch)
    case (1) ; its = ids ; ite = ide ; jts = jds ; jte = jde      ! whole domain
    case (2) ; its = 11 ; ite = 30 ; jts = 9 ; jte = 26           ! interior
    case (3) ; its = ids ; ite = 22 ; jts = jds ; jte = 17        ! south-west corner
    end select
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(u)) deallocate(u, v, w, q, uo, vo, wo, qo, ru, rv, rom, tu, tv, tw, tq, tp, ht, zt, &
                                 mut, mub, muo, msf, msfi, cc1, cc2, fzm, fzp, rdzw, rdzu)
    allocate(u(ims:ime,kms:kme,jms:jme))
    allocate(v, w, q, uo, vo, wo, qo, ru, rv, rom, tu, tv, tw, tq, tp, ht, zt, mold=u)
    v = 0. ; w = 0. ; q = 0. ; uo = 0. ; vo = 0. ; wo = 0. ; qo = 0. ; ru = 0. ; rv = 0. ; rom = 0. ; tu = 0. ; tv = 0. ; tw = 0. ; tq = 0. ; tp = 0. ; ht = 0. ; zt = 0.
    allocate(mut(ims:ime,jms:jme)) ; allocate(mub, muo, msf, msfi, mold=mut)
    mut = 0. ; mub = 0. ; muo = 0. ; msf = 0. ; msfi = 0.
    allocate(cc1(kms:kme)) ; allocate(cc2, fzm, fzp, rdzw, rdzu, mold=cc1)
    cc1 = 0. ; cc2 = 0. ; fzm = 0. ; fzp = 0. ; rdzw = 0. ; rdzu = 0.
    call rnd3(u, 0., 20.) ; call rnd3(v, 0., 20.) ; call rnd3(w, 0., 1.)
    call rnd3(uo, 0., 20.) ; call rnd3(vo, 0., 20.) ; call rnd3(wo, 0., 1.)
    call rnd2(mut, 9.e4, 3.e3) ; call rnd2(mub, 8.5e4, 2.e3) ; call rnd2(muo, 0., 2.e3)
    call rnd2(msf, 1., .05) ; msfi = 1./msf
    ru = u*9.e4 ; rv = v*9.e4 ; call rnd3(rom, 0., 2.e3)
    ! scalar >= 0 with many zeros (exercises the pd limiter)
    call random_number(q) ; q = max(0., q - 0.5)*1.e-2
    call random_number(qo) ; qo = max(0., qo - 0.5)*1.e-2
    do k = kms, kme
      cc1(k) = (1.-real(k-1)/real(kde))**1.5 ; cc2(k) = (1.-cc1(k))*9.5e4
      fzm(k) = 0.45 + 0.1*real(mod(k,3))/3. ; fzp(k) = 1. - fzm(k)
      rdzw(k) = -real(kde-1)*(1. + 0.01*k) ; rdzu(k) = -real(kde-1)*(1. + 0.012*k)
    end do
    do ibc = 1, 4
      cf%specified = .false. ; cf%nested = .false. ; cf%periodic_x = .false. ; cf%periodic_y = .false.
      cf%open_xs = .false. ; cf%open_xe = .false. ; cf%open_ys = .false. ; cf%open_ye = .false.
      select case (ibc)
      case (1) ; cf%specified = .true.
      case (2) ; cf%open_xs = .true. ; cf%open_xe = .true. ; cf%open_ys = .true. ; cf%open_ye = .true.
      case (3) ; cf%specified = .true. ; cf%periodic_x = .true.
      case (4) ; cf%periodic_x = .true. ; cf%open_ys = .true. ; cf%open_ye = .true.
      end select
      do its_step = 1, 2
        k = merge(3, -3, its_step == 1)
        call rnd3(tu, 0., 1.) ; call rnd3(tv, 0., 1.) ; call rnd3(tw, 0., 1.) ; call rnd3(tq, 0., 1.e-4)
        call advect_u(u, uo, tu, ru, rv, rom, cc1, cc2, mut, k, cf, msf, msf, msf, msf, msf, msf, &
                      fzm, fzp, 1./3000., 1./3000., rdzw, &
                      ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        call advect_v(v, vo, tv, ru, rv, rom, cc1, cc2, mut, k, cf, msf, msf, msf, msf, msf, msf, &
                      fzm, fzp, 1./3000., 1./3000., rdzw, &
                      ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        call advect_w(w, wo, tw, ru, rv, rom, cc1, cc2, mut, k, cf, msf, msf, msf, msf, msf, msf, &
                      fzm, fzp, 1./3000., 1./3000., rdzu, &
                      ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        call advect_scalar(q, qo, tq, ru, rv, rom, cc1, cc2, mut, k, cf, msf, msf, msf, msf, msf, msf, &
                           fzm, fzp, 1./3000., 1./3000., rdzw, &
                           ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        do itd = 0, 1
          td = (itd == 1)
          call rnd3(tp, 0., 1.e-4) ; call rnd3(ht, 0., 1.) ; call rnd3(zt, 0., 1.)
          call advect_scalar_pd(q, qo, tp, ht, zt, ru, rv, rom, cc1, cc2, mut, mub, muo, k, cf, td, &
                                msf, msf, msf, msf, msf, msf, fzm, fzp, 1./3000., 1./3000., rdzw, 18., &
                                ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
        end do
      end do
    end do
  end do
  ! unsupported order: must silently take the CPU path (no comparisons recorded)
  cf%h_sca_adv_order = 3
  call advect_scalar(q, qo, tq, ru, rv, rom, cc1, cc2, mut, 3, cf, msf, msf, msf, msf, msf, msf, &
                     fzm, fzp, 1./3000., 1./3000., rdzw, &
                     ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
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
