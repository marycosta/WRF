! Unit test (shadow mode) for the WSM6 port (phys/module_mp_wsm6.F wsm6 -> wsm6_main).
! Synthetic but physically plausible convective column: warm moist boundary layer
! (supersaturated layers), a freezing level near 4 km, ice-supersaturated air aloft with cloud
! ice, snow and graupel, rain falling through the melting layer and evaporating below cloud.
! WSM6 is threshold-sensitive: on the CPU alone a 1-ulp change of theta moves qr/qg by ~1e-1 at
! delt=300 s (3 minor loops, CFL>1 sedimentation) and qs by ~1e-4 even at 12 s (WSM6_SENS=1
! WRF_GPU_MODE=off prints this). Hence run_tests.sbatch runs cases 1,3,4 at the default
! tolerance and the multi-loop case 2 separately with WRF_GPU_TOL=5e-2. Effective radii are
! checked in case 3 only: they jump between re_*_bg and the 2.51/10.01 um minima where q*rho
! crosses 1e-12, i.e. on near-zero cancellation residuals of qc/qi.
! Cases cover 1 and 3 minor loops (delt <= 120 s and 300 s), effective radii on/off,
! snow/graupel accumulators present/absent, and partial tiles.
program test_wsm6
  use module_gpu_state
  use module_mp_wsm6
  use mp_wsm6, only: mp_wsm6_init
  implicit none
  integer, parameter :: ids=1, ide=36, jds=1, jde=30, kds=1, kde=46
  integer, parameter :: ims=ids-4, ime=ide+4, jms=jds-4, jme=jde+4, kms=kds, kme=kde
  integer :: its, ite, jts, jte, kts, kte, ip, k, nfail, errflg, hreq
  real, dimension(ims:ime,kms:kme,jms:jme) :: th, qv, qc, qr, qi, qs, qg, rho, pii, p, dz, r, &
       re_c, re_i, re_s, refl
  real, dimension(ims:ime,jms:jme) :: rain, rainncv, snow, snowncv, graup, graupncv, sr
  real :: zk, tk, pk, es, qsat, dtk
  character(len=256) :: errmsg
  logical :: sens, smooth
  character(len=16) :: cases
  integer :: it
  real, allocatable :: s0(:,:,:,:), s1(:,:,:,:)
  real, parameter :: rd=287., rv=461.6, cp=7.*rd/2., cpv=4.*rv, g=9.81, t0c=273.15
  sens = .false.
  call get_environment_variable('WSM6_SENS', errmsg)
  sens = errmsg(1:1) == '1'
  call get_environment_variable('WSM6_SMOOTH', errmsg) ; smooth = errmsg(1:1) == '1'
  call get_environment_variable('WSM6_CASES', cases) ; if (len_trim(cases) == 0) cases = '1234'
  call wrf_gpu_init(0)
  if (.not. sens .and. wrf_gpu_mode /= GPU_SHADOW) stop 2
  call mp_wsm6_init(1.28, 1000., 100., 4190., cpv, 0, errmsg, errflg)
  th = 0. ; qv = 0. ; qc = 0. ; qr = 0. ; qi = 0. ; qs = 0. ; qg = 0. ; rho = 1. ; pii = 1.
  p = 1.e5 ; dz = 1. ; re_c = 0. ; re_i = 0. ; re_s = 0. ; refl = 0.
  call random_seed(put=[(777+k, k=1,64)])
  call rnd(r)
  do k = kms, kme
    zk = 350.*real(k-1) + 25.                   ! 350 m layers, ~16 km top
    dz(:,k,:) = 350.
    tk = max(300. - 6.5e-3*zk, 210.)            ! temperature (K)
    pk = 1.e5*exp(-zk/7800.)
    p(:,k,:) = pk
    pii(:,k,:) = (pk/1.e5)**(rd/cp)
    th(:,k,:) = tk/pii(ims,k,jms) + 0.6*(r(:,k,:)-0.5)
    rho(:,k,:) = pk/(rd*tk)
    es = 610.78*exp(17.27*(tk-t0c)/(tk-35.86))
    qsat = 0.622*es/(pk-es)
    ! relative humidity 70-110 %: some levels supersaturated w.r.t. water, the cold levels
    ! (below ~ -10 C) are then supersaturated w.r.t. ice
    qv(:,k,:) = qsat*(0.70 + 0.40*r(:,k,:))
  end do
  call rnd(r) ; qc = merge(1.5e-3*r, 0., r > 0.35) ; qc(:,1:2,:) = 0. ; qc(:,35:,:) = 0.
  call rnd(r) ; qr = merge(6.e-3*r, 0., r > 0.30) ; qr(:,30:,:) = 0.
  call rnd(r) ; qi = merge(4.e-4*r, 0., r > 0.40) ; qi(:,1:12,:) = 0.
  call rnd(r) ; qs = merge(2.e-3*r, 0., r > 0.35) ; qs(:,1:9,:) = 0.
  call rnd(r) ; qg = merge(3.e-3*r, 0., r > 0.45) ; qg(:,1:8,:) = 0.
  qc(:,5,:) = -1.e-6                             ! negative values from the dynamics get padded
  if (sens) then
    allocate(s0(ims:ime,kms:kme,jms:jme,7), s1(ims:ime,kms:kme,jms:jme,7))
    s0(:,:,:,1)=th; s0(:,:,:,2)=qv; s0(:,:,:,3)=qc; s0(:,:,:,4)=qr; s0(:,:,:,5)=qi; s0(:,:,:,6)=qs; s0(:,:,:,7)=qg
  end if
  do it = 1, merge(2, 1, sens)
  if (sens) then
    th=s0(:,:,:,1); qv=s0(:,:,:,2); qc=s0(:,:,:,3); qr=s0(:,:,:,4); qi=s0(:,:,:,5); qs=s0(:,:,:,6); qg=s0(:,:,:,7)
    if (it == 2) th = nearest(th, 1.)
  end if
  do ip = 1, 4
    if (sens .and. ip /= 2) cycle
    if (index(cases, achar(48+ip)) == 0) cycle
    select case (ip)
    case (1) ; its = ids ; ite = ide-1 ; jts = jds ; jte = jde-1 ; dtk = 12.  ; hreq = 0
    case (2) ; its = 9   ; ite = 26    ; jts = 7   ; jte = 21    ; dtk = 300. ; hreq = 0
      call get_environment_variable('WSM6_DT', errmsg) ; if (len_trim(errmsg) > 0) read(errmsg,*) dtk
    case (3) ; its = ids ; ite = 12    ; jts = jds ; jte = 10    ; dtk = 60.  ; hreq = 1
    case (4) ; its = 3   ; ite = 30    ; jts = 4   ; jte = 25    ; dtk = 150. ; hreq = 0
    end select
    kts = kds ; kte = kde-1
    rain = 2.0 ; rainncv = 0. ; snow = 1.0 ; snowncv = 0. ; graup = 0.5 ; graupncv = 0. ; sr = 0.
    if (ip /= 3) then
      call wsm6(th=th, q=qv, qc=qc, qr=qr, qi=qi, qs=qs, qg=qg, den=rho, pii=pii, p=p, delz=dz, &
                delt=dtk, g=g, cpd=cp, cpv=cpv, rd=rd, rv=rv, t0c=t0c, ep1=rv/rd-1., ep2=rd/rv, &
                qmin=1.e-15, xls=2.85e6, xlv0=2.5e6, xlf0=3.50e5, den0=1.28, denr=1000., &
                cliq=4190., cice=2106., psat=610.78, rain=rain, rainncv=rainncv, &
                snow=snow, snowncv=snowncv, sr=sr, refl_10cm=refl, diagflag=.false., &
                do_radar_ref=0, graupel=graup, graupelncv=graupncv, &
                has_reqc=hreq, has_reqi=hreq, has_reqs=hreq, &
                re_qc_bg=2.49e-6, re_qi_bg=4.99e-6, re_qs_bg=9.99e-6, &
                re_qc_max=50.e-6, re_qi_max=125.e-6, re_qs_max=999.e-6, &
                re_cloud=re_c, re_ice=re_i, re_snow=re_s, errmsg=errmsg, errflg=errflg, &
                ids=ids,ide=ide, jds=jds,jde=jde, kds=kds,kde=kde, &
                ims=ims,ime=ime, jms=jms,jme=jme, kms=kms,kme=kme, &
                its=its,ite=ite, jts=jts,jte=jte, kts=kts,kte=kte)
    else   ! snow/graupel accumulators absent
      call wsm6(th=th, q=qv, qc=qc, qr=qr, qi=qi, qs=qs, qg=qg, den=rho, pii=pii, p=p, delz=dz, &
                delt=dtk, g=g, cpd=cp, cpv=cpv, rd=rd, rv=rv, t0c=t0c, ep1=rv/rd-1., ep2=rd/rv, &
                qmin=1.e-15, xls=2.85e6, xlv0=2.5e6, xlf0=3.50e5, den0=1.28, denr=1000., &
                cliq=4190., cice=2106., psat=610.78, rain=rain, rainncv=rainncv, &
                sr=sr, refl_10cm=refl, diagflag=.false., do_radar_ref=0, &
                has_reqc=hreq, has_reqi=hreq, has_reqs=hreq, &
                re_qc_bg=2.49e-6, re_qi_bg=4.99e-6, re_qs_bg=9.99e-6, &
                re_qc_max=50.e-6, re_qi_max=125.e-6, re_qs_max=999.e-6, &
                re_cloud=re_c, re_ice=re_i, re_snow=re_s, errmsg=errmsg, errflg=errflg, &
                ids=ids,ide=ide, jds=jds,jde=jde, kds=kds,kde=kde, &
                ims=ims,ime=ime, jms=jms,jme=jme, kms=kms,kme=kme, &
                its=its,ite=ite, jts=jts,jte=jte, kts=kts,kte=kte)
    end if
    write (*,'(A,I2,A,ES11.3,A,ES11.3,A,ES11.3)') 'case', ip, ': max rainncv', maxval(rainncv), &
         '  max qi', maxval(qi), '  max qg', maxval(qg)
  end do
  if (sens) then
    if (it == 1) then
      s1(:,:,:,1)=th; s1(:,:,:,2)=qv; s1(:,:,:,3)=qc; s1(:,:,:,4)=qr; s1(:,:,:,5)=qi; s1(:,:,:,6)=qs; s1(:,:,:,7)=qg
    else
      write(*,'(A,7ES11.3)') 'CPU 1-ulp sensitivity, max rel diff th q qc qr qi qs qg:', &
        maxval(abs(th-s1(:,:,:,1)))/maxval(abs(s1(:,:,:,1))), maxval(abs(qv-s1(:,:,:,2)))/maxval(abs(s1(:,:,:,2))), &
        maxval(abs(qc-s1(:,:,:,3)))/maxval(abs(s1(:,:,:,3))), maxval(abs(qr-s1(:,:,:,4)))/maxval(abs(s1(:,:,:,4))), &
        maxval(abs(qi-s1(:,:,:,5)))/maxval(abs(s1(:,:,:,5))), maxval(abs(qs-s1(:,:,:,6)))/maxval(abs(s1(:,:,:,6))), &
        maxval(abs(qg-s1(:,:,:,7)))/maxval(abs(s1(:,:,:,7)))
    end if
  end if
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (nfail > 0) stop 1
contains
  subroutine rnd(a)
    real, intent(out) :: a(:,:,:)
    integer :: kk
    call random_number(a)
    if (smooth) then   ! smooth fields, horizontally varying only
      do kk = 1, size(a,2)
        a(:,kk,:) = 0.5 + 0.45*sin(0.37*real(kk))*a(:,1,:)
      end do
    end if
  end subroutine
end program
