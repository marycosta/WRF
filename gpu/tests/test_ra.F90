! Unit test (shadow mode) for the radiation ports: Dudhia shortwave (SWRAD).
! Day and night columns (coszen <= 0 on part of the domain), clouds and ice, partial
! eclipse obscuration, with and without the optional species / aerosol arguments.
program test_ra
  use module_gpu_state
  use module_ra_sw
  implicit none
  integer, parameter :: ids=1, ide=36, jds=1, jde=30, kds=1, kde=41
  integer, parameter :: ims=ids-4, ime=ide+4, jms=jds-4, jme=jde+4, kms=kds, kme=kde
  integer :: its, ite, jts, jte, kts, kte, ip, k, nfail, ic
  real, dimension(ims:ime,kms:kme,jms:jme) :: rth, rho, t, qv, qc, qr, qi, qs, qg, p, pii, dz, aer, r
  real, dimension(ims:ime,jms:jme) :: gsw, xlat, xlong, alb, coszen, obscur
  real :: zk
  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  call random_seed(put=[(99+k, k=1,64)])
  do k = kms, kme
    zk = 400.*real(k-1)
    p(:,k,:) = 1.e5*exp(-zk/8000.) ; pii(:,k,:) = (p(ims,k,jms)/1.e5)**(287./1004.)
    t(:,k,:) = max(210., 300. - 6.5e-3*zk) ; rho(:,k,:) = p(:,k,:)/(287.*t(:,k,:)) ; dz(:,k,:) = 400.
  end do
  call random_number(r) ; qv = 0.016*exp(-spread(spread(400.*[(real(k-1),k=kms,kme)],1,ime-ims+1),3,jme-jms+1)/2500.)*(0.8+0.4*r)
  call random_number(r) ; qc = merge(1.e-3*r, 0., r > 0.6)
  call random_number(r) ; qr = merge(5.e-4*r, 0., r > 0.7)
  call random_number(r) ; qi = merge(2.e-4*r, 0., r > 0.6)
  call random_number(r) ; qs = merge(2.e-4*r, 0., r > 0.7) ; qg = 0.5*qs
  call random_number(r) ; aer = 20.*r
  call random_number(alb) ; alb = 0.1 + 0.3*alb
  call random_number(coszen) ; coszen = 1.2*coszen - 0.2      ! some night points
  call random_number(obscur) ; obscur = merge(0.5*obscur, 0., obscur > 0.8)
  xlat = 35. ; xlong = -90.
  do ip = 1, 2
  do ic = 0, 2
    if (ip == 1) then
      its = ids ; ite = ide-1 ; jts = jds ; jte = jde-1
    else
      its = 9 ; ite = 26 ; jts = 7 ; jte = 21
    end if
    kts = kds ; kte = kde-1
    call random_number(rth) ; rth = 1.e-4*(rth-.5) ; gsw = 0.
    select case (ic)
    case (0)   ! all species present
      call swrad(60., rth, gsw, xlat, xlong, alb, rho, t, qv, qc, qr, qi, qs, qg, p, pii, dz, 0., &
                 287., 1004.5, 9.81, 150, 0, 600., 0.3, 1370., &
                 .true., .true., .true., .true., .true., .true., aer, aer, aer, &
                 30., 1, 0.01745, .false., ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                 its,ite, jts,jte, kts,kte, coszen, 150.5, obscur)
    case (1)   ! warm_rain=.false. without ice/snow/graupel: ice from cold cloud water
      call swrad(60., rth, gsw, xlat, xlong, alb, rho, t, qv, qc, qr, p3d=p, pi3d=pii, dz8w=dz, &
                 gmt=0., r=287., cp=1004.5, g=9.81, julday=150, ghg_input=0, xtime=600., declin=0.3, &
                 solcon=1370., f_qv=.true., f_qc=.true., f_qr=.true., radfrq=30., icloud=1, &
                 degrad=0.01745, warm_rain=.false., ids=ids,ide=ide, jds=jds,jde=jde, kds=kds,kde=kde, &
                 ims=ims,ime=ime, jms=jms,jme=jme, kms=kms,kme=kme, its=its,ite=ite, jts=jts,jte=jte, &
                 kts=kts,kte=kte, coszen=coszen, obscur=obscur)
    case (2)   ! icloud = 0, no optional species at all
      call swrad(60., rth, gsw, xlat, xlong, alb, rho, t, p3d=p, pi3d=pii, dz8w=dz, &
                 gmt=0., r=287., cp=1004.5, g=9.81, julday=150, ghg_input=0, xtime=600., declin=0.3, &
                 solcon=1370., radfrq=30., icloud=0, degrad=0.01745, warm_rain=.true., &
                 ids=ids,ide=ide, jds=jds,jde=jde, kds=kds,kde=kde, ims=ims,ime=ime, jms=jms,jme=jme, &
                 kms=kms,kme=kme, its=its,ite=ite, jts=jts,jte=jte, kts=kts,kte=kte, coszen=coszen, obscur=obscur)
    end select
  end do
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (nfail > 0) stop 1
end program
