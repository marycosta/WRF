! Unit test (shadow mode) for the gravity-wave-drag port (gwd_opt=1): module_bl_gwdo + bl_gwdo_run.
! Rotated grid (random sina/cosa), sub-grid orography from flat to 2.5 km peaks, all 8 wind-rose
! directions, critical levels (wind reversal aloft), flow blocking, deep column so the upper-level
! density cutoff (p <= 7.5 hPa) is exercised; hydrostatic and non-hydrostatic taub.
program test_gwdo
  use module_gpu_state
  use module_bl_gwdo
  implicit none
  integer, parameter :: ids=1, ide=40, jds=1, jde=32, kds=1, kde=41
  integer, parameter :: ims=ids-4, ime=ide+4, jms=jds-4, jme=jde+4, kms=kds, kme=kde
  integer :: its, ite, jts, jte, kts, kte, ip, k, nfail, errflg, inh
  character(len=128) :: errmsg
  real, dimension(ims:ime,kms:kme,jms:jme) :: u3d, v3d, t3d, qv3d, p3d, p8w, pi3d, z, r3, &
       rub, rvb, dtx, dty
  real, dimension(ims:ime,jms:jme) :: var2d, oc12d, oa1, oa2, oa3, oa4, ol1, ol2, ol3, ol4, &
       elvmax, sina, cosa, dx, dusfcg, dvsfcg, r2, ang, spd, hter
  integer, dimension(ims:ime,jms:jme) :: kpbl
  real :: znu(kms:kme), znw(kms:kme), zk, th
  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  call random_seed(put=[(4242+k, k=1,64)])
  call random_number(r2) ; hter = 600.*r2
  call random_number(r2) ; ang = 6.2831853*r2                        ! low-level wind direction
  call random_number(r2) ; spd = 2. + 18.*r2
  call random_number(r3)
  do k = kms, kme
    zk = 1100.*real(k-1)
    p8w(:,k,:) = 1.e5*exp(-(zk + hter)/7000.)
  end do
  do k = kms, kme-1
    zk = 1100.*(real(k)-0.5)
    z(:,k,:) = hter + zk
    p3d(:,k,:) = 1.e5*exp(-(zk + hter)/7000.)
    pi3d(:,k,:) = (p3d(:,k,:)/1.e5)**(287./1004.5)
    th = 0.
    t3d(:,k,:) = (295. + 3.5e-3*zk + 2.*(r3(:,k,:)-0.5))*pi3d(:,k,:)
    ! wind turns and reverses aloft in part of the domain (critical levels)
    u3d(:,k,:) = spd*sin(ang)*(1. - real(k)/merge(14., 60., r2 > 0.7)) + 1.5*(r3(:,k,:)-0.5)
    v3d(:,k,:) = spd*cos(ang)*(1. - real(k)/merge(14., 60., r2 > 0.7)) - 1.5*(r3(:,k,:)-0.5)
    qv3d(:,k,:) = 0.012*exp(-zk/2500.)
  end do
  z(:,kme,:) = z(:,kme-1,:) + 1100. ; p3d(:,kme,:) = p8w(:,kme,:)
  pi3d(:,kme,:) = pi3d(:,kme-1,:) ; t3d(:,kme,:) = t3d(:,kme-1,:)
  u3d(:,kme,:) = u3d(:,kme-1,:) ; v3d(:,kme,:) = v3d(:,kme-1,:) ; qv3d(:,kme,:) = 0.
  ! orography statistics
  call random_number(r2) ; var2d = merge(0., 400.*r2, r2 < 0.1)
  call random_number(r2) ; elvmax = hter + 2500.*r2
  call random_number(r2) ; oc12d = 12.*r2
  call random_number(r2) ; oa1 = 2.*r2-1. ; call random_number(r2) ; oa2 = 2.*r2-1.
  call random_number(r2) ; oa3 = 2.*r2-1. ; call random_number(r2) ; oa4 = 2.*r2-1.
  call random_number(r2) ; ol1 = r2 ; call random_number(r2) ; ol2 = r2
  call random_number(r2) ; ol3 = r2 ; call random_number(r2) ; ol4 = r2
  ol4(ims:ims+6,:) = 0.
  call random_number(r2) ; sina = sin(0.4*(r2-0.5)) ; cosa = cos(0.4*(r2-0.5))
  dx = 12000. ; kpbl = 3 ; znu = 0. ; znw = 0.
  do ip = 1, 2
    if (ip == 1) then
      its = ids ; ite = ide-1 ; jts = jds ; jte = jde-1
    else
      its = 9 ; ite = 26 ; jts = 7 ; jte = 21
    end if
    kts = kds ; kte = kde-1
    do inh = 0, 1
      call random_number(rub) ; rub = 1.e-4*(rub-0.5) ; rvb = -rub
      dtx = 0. ; dty = 0. ; dusfcg = 0. ; dvsfcg = 0.
      call gwdo(u3d, v3d, t3d, qv3d, p3d, p8w, pi3d, z, rub, rvb, dtx, dty, dusfcg, dvsfcg, &
                var2d, oc12d, oa1, oa2, oa3, oa4, ol1, ol2, ol3, ol4, elvmax, sina, cosa, &
                znu, znw, 5000., 1004.5, 9.81, 287., 461.6, 0.608, 3.141592653, &
                60., dx, kpbl, 1, 1.0, inh == 1, &
                ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte, &
                errmsg, errflg)
      print '(a,i2,a,i2,a,es10.3,a,i5)', ' gwdo patch', ip, ' nonhyd', inh, ': max |dusfcg| ', &
           maxval(abs(dusfcg(its:ite,jts:jte))), '  columns with drag ', &
           count(abs(dusfcg(its:ite,jts:jte)) > 0.)
    end do
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (nfail > 0) stop 1
end program test_gwdo
