! Unit test (shadow mode) for the microphysics ports: Kessler.
! A convective column profile: moist boundary layer, rain aloft so sedimentation substeps
! (nfall > 1) and evaporation below cloud are exercised.
program test_mp
  use module_gpu_state
  use module_mp_kessler
  implicit none
  integer, parameter :: ids=1, ide=36, jds=1, jde=30, kds=1, kde=41
  integer, parameter :: ims=ids-4, ime=ide+4, jms=jds-4, jme=jde+4, kms=kds, kme=kde
  integer :: its, ite, jts, jte, kts, kte, ip, k, nfail
  real, dimension(ims:ime,kms:kme,jms:jme) :: t, qv, qc, qr, rho, pii, z, dz8w, r
  real, dimension(ims:ime,jms:jme) :: rainnc, rainncv
  real :: zk, p, dtk
  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  t = 0. ; qv = 0. ; qc = 0. ; qr = 0. ; rho = 0. ; pii = 0. ; z = 0. ; dz8w = 0.
  call random_seed(put=[(4242+k, k=1,64)])
  do k = kms, kme
    zk = 400.*real(k-1)                       ! 400 m levels, 16 km top
    z(:,k,:) = zk ; dz8w(:,k,:) = 400.
    p = 1.e5*exp(-zk/8000.)
    pii(:,k,:) = (p/1.e5)**(287./1004.)
    t(:,k,:) = 300. + 3.e-3*zk                ! potential temperature
    rho(:,k,:) = p/(287.*t(ims,k,jms)*pii(ims,k,jms))
  end do
  call random_number(r)
  do k = kms, kme
    zk = 400.*real(k-1)
    qv(:,k,:) = max(0., 0.016*exp(-zk/2500.)*(0.8 + 0.4*r(:,k,:)))
  end do
  call random_number(r) ; qc = merge(2.e-3*r, 0., r > 0.4) ; qc(:,1:3,:) = 0. ; qc(:,30:,:) = 0.
  call random_number(r) ; qr = merge(8.e-3*r, 0., r > 0.3) ; qr(:,32:,:) = 0.
  do ip = 1, 3
    select case (ip)
    case (1) ; its = ids ; ite = ide-1 ; jts = jds ; jte = jde-1
    case (2) ; its = 9 ; ite = 26 ; jts = 7 ; jte = 21
    case (3) ; its = ids ; ite = 12 ; jts = jds ; jte = 10
    end select
    kts = kds ; kte = kde-1
    rainnc = 1.0 ; rainncv = 0.
    dtk = merge(12., 60., ip /= 2)            ! a large step forces several sedimentation substeps
    call kessler(t, qv, qc, qr, rho, pii, dtk, z, 2.5e6, 1004.5, 0.622, 0.6112, 17.67, 29.65, &
                 273.15, 1000., dz8w, rainnc, rainncv, ids,ide, jds,jde, kds,kde, &
                 ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (nfail > 0) stop 1
end program
