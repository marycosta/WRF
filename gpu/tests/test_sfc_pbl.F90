! Unit test (shadow mode) for the surface-layer / land-surface / PBL ports:
!   sfclayrev (revised MM5 surface layer), slab (5-layer thermal diffusion LSM), ysu (YSU PBL).
! Mixed land/water points, stable and unstable surface layers, a few calm points, snow cover.
program test_sfc_pbl
  use module_gpu_state
  use sf_sfclayrev, only : sf_sfclayrev_init
  use module_sf_sfclayrev
  use module_sf_slab
#ifdef TEST_YSU
  use module_bl_ysu
#endif
  implicit none
  integer, parameter :: ids=1, ide=36, jds=1, jde=30, kds=1, kde=36, nsl=5
  integer, parameter :: ims=ids-4, ime=ide+4, jms=jds-4, jme=jde+4, kms=kds, kme=kde
  integer :: its, ite, jts, jte, kts, kte, ip, iv, k, nfail, errflg
  character(len=128) :: errmsg
  real, dimension(ims:ime,kms:kme,jms:jme) :: u3d, v3d, t3d, qv3d, p3d, dz8w, r3, p8w, pi3d, qc3d, qi3d, th3d
  real, dimension(ims:ime,jms:jme) :: psfc, pblh, mavail, xland, tsk, dx, lakemask, water_depth, var2d, &
       chs, chs2, cqs2, cpm, znt, ust, zol, mol, regime, psim, psih, fm, fh, hfx, qfx, lh, flhc, flqc, &
       qgh, qsfc, rmol, u10, v10, th2, t2, q2, gz1oz0, wspd, br, ustm, ck, cka, cd, cda, r2, &
       tmn, chklowq, gsw, glw, capg, thc, snowc, emiss
  real, dimension(ims:ime,nsl,jms:jme) :: tslb
  real :: zs(nsl), dzs(nsl), zk
  integer :: isftcflx, iz0tlnd, scm_force_flux, shalwater_z0
  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  call sf_sfclayrev_init(errmsg, errflg)
  call random_seed(put=[(9191+k, k=1,64)])
  u3d=0.;v3d=0.;t3d=0.;qv3d=0.;p3d=0.;dz8w=0.;r3=0.;p8w=0.;pi3d=0.;qc3d=0.;qi3d=0.;th3d=0.
  ! atmosphere
  do k = kms, kme
    zk = 50. + 250.*real(k-1)
    p3d(:,k,:) = 1.e5*exp(-zk/8000.)
    p8w(:,k,:) = 1.e5*exp(-(zk-125.)/8000.)
    pi3d(:,k,:) = (p3d(:,k,:)/1.e5)**(287./1004.5)
    th3d(:,k,:) = 298. + 4.e-3*zk
    t3d(:,k,:) = th3d(:,k,:)*pi3d(:,k,:)
    dz8w(:,k,:) = merge(100., 250., k == 1)
  end do
  call random_number(r3) ; u3d = 12.*(2.*r3-1.) ; call random_number(r3) ; v3d = 12.*(2.*r3-1.)
  call random_number(r3) ; qv3d = 0.012*(0.5+0.5*r3)
  do k = 10, kme ; qv3d(:,k,:) = qv3d(:,k,:)*0.2 ; end do
  call random_number(r3) ; qc3d = merge(1.e-4*r3, 0., r3 > 0.8)
  ! surface
  call random_number(r2) ; xland = merge(2., 1., r2 > 0.6)          ! 40 % water
  call random_number(r2) ; tsk = t3d(:,1,:) + 6.*(2.*r2-1.)         ! stable and unstable
  psfc = 1.0e5 ; pblh = 800. ; dx = 3000. ; lakemask = 0. ; water_depth = 40. ; var2d = 0.
  call random_number(r2) ; mavail = 0.2 + 0.6*r2
  call random_number(r2) ; znt = merge(2.e-4, 0.05 + 0.2*r2, xland > 1.5)
  call random_number(r2) ; ust = 0.05 + 0.5*r2
  ust(ims:ims+12, jms:jms+4) = 1.e-4                                ! a few calm points
  call random_number(r2) ; mol = 50.*(2.*r2-1.) ; zol = 0. ; qsfc = 0.
  call random_number(r2) ; hfx = 100.*(2.*r2-1.) ; call random_number(r2) ; qfx = 1.e-4*r2
  regime = 0. ; psim = 0. ; psih = 0. ; fm = 0. ; fh = 0. ; lh = 0. ; flhc = 0. ; flqc = 0. ; qgh = 0.
  rmol = 0. ; u10 = 0. ; v10 = 0. ; th2 = 0. ; t2 = 0. ; q2 = 0. ; gz1oz0 = 0. ; wspd = 0. ; br = 0.
  chs = 0. ; chs2 = 0. ; cqs2 = 0. ; cpm = 0. ; ustm = ust ; ck = 0. ; cka = 0. ; cd = 0. ; cda = 0.
  do ip = 1, 2
    if (ip == 1) then
      its = ids ; ite = ide-1 ; jts = jds ; jte = jde-1
    else
      its = 9 ; ite = 26 ; jts = 7 ; jte = 21
    end if
    kts = kds ; kte = kde-1
    ! sfclayrev: default options, then the ocean-roughness / thermal-roughness variants
    do iv = 0, 3
      isftcflx = merge(iv, 0, iv <= 2) ; iz0tlnd = merge(1, 0, iv == 3)
      shalwater_z0 = merge(1, 0, iv == 3) ; scm_force_flux = 0
      call sfclayrev(u3d, v3d, t3d, qv3d, p3d, dz8w, 1004.5, 9.81, 287./1004.5, 287., 2.5e6, psfc, &
           chs, chs2, cqs2, cpm, znt, ust, pblh, mavail, zol, mol, regime, psim, psih, fm, fh, &
           xland, hfx, qfx, lh, tsk, flhc, flqc, qgh, qsfc, rmol, u10, v10, th2, t2, q2, &
           gz1oz0, wspd, br, 1, dx, 0.6112, 17.67, 29.65, 273.15, 0.608, 0.622, 0.4, 1.e5, lakemask, &
           .false., 0., var2d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
           its,ite, jts,jte, kts,kte, ustm, ck, cka, cd, cda, isftcflx, iz0tlnd, &
           shalwater_z0, water_depth, scm_force_flux, errmsg, errflg)
    end do
    ! slab: 5 layers, then the 1-layer force-restore variant
    zs = [0.005, 0.02, 0.05, 0.11, 0.23] ; dzs = [0.01, 0.02, 0.04, 0.08, 0.16]
    do k = 1, nsl ; tslb(:,k,:) = 290. - 2.*real(k) ; end do
    tmn = 285. ; gsw = 550. ; glw = 350. ; emiss = 0.95
    call random_number(r2) ; thc = 0.03 + 0.04*r2
    call random_number(r2) ; snowc = merge(1., 0., r2 > 0.85)
    chklowq = 0. ; capg = 0.
    do iv = 1, 2
      call slab(t3d, qv3d, p3d, flhc, flqc, psfc, xland, tmn, hfx, qfx, lh, tsk, qsfc, chklowq, &
                gsw, glw, capg, thc, snowc, emiss, mavail, 60., 287./1004.5, 2.5e6, 1., 1, &
                0.6112, 17.67, 29.65, 273.15, 0.622, 0.4, 7.29e-5, 5.67e-8, tslb, zs, dzs, &
                merge(nsl, 1, iv == 1), .true., 1.e5, ids,ide, jds,jde, kds,kde, &
                ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    end do
#ifdef TEST_YSU
    call run_ysu()
#endif
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (nfail > 0) stop 1
#ifdef TEST_YSU
contains
#include "test_ysu_body.inc"
#endif
end program
