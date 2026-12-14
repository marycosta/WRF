! Unit test (shadow mode) for the Noah LSM port (noah_lsm_tile, phys/module_sf_noahdrv.F ->
! gpu/physics_noah.hip). Synthetic parameter tables (STAS-like soil values) and fields:
! water, sea-ice and land points; many vegetation / soil types incl. urban, LCZ and bare;
! snow-free and snow-covered points (shallow and deep snow, snowfall, melt), frozen soil,
! rain/snow precipitation, dew; two option sets; first time step and later steps
! (outputs fed back). A last set with a glacial point checks the host fallback.
program test_noah
  use module_gpu_state
  use module_sf_noahlsm
  use noah_test_drv
  implicit none
  integer, parameter :: ids=1, ide=33, jds=1, jde=25, kds=1, kde=6, nsl=4
  integer, parameter :: ims=ids-3, ime=ide+3, jms=jds-3, jme=jde+3, kms=kds, kme=kde
  integer, parameter :: isurban=1, isice=24
  integer :: its, ite, jts, jte, kts, kte, ip, iv, istep, k, i, j, v, nfail
  real, dimension(ims:ime,kms:kme,jms:jme) :: dz8w, qv3d, p8w3d, t3d, r3
  real, dimension(ims:ime,jms:jme) :: tsk, hfx, qfx, lh, grdflx, qgh, swdown, glw, smstav, smstot, &
       sfcrunoff, udrunoff, vegfra, albedo, albbck, znt, z0, tmn, xland, xice, emiss, embck, snowc, &
       qsfc, rainbl, snow, canwat, chs, chs2, cqs2, sr, chklowq, lai, qz0, snowh, snoalb, shdmin, &
       shdmax, snotime, acsnom, acsnow, snopcx, potevp, rib, noahres, flx4, fvb, fbur, fgsn, &
       irr, rc2, xlai2, r2, es
  integer, dimension(ims:ime,jms:jme) :: ivgtyp, isltyp
  real, dimension(ims:ime,nsl,jms:jme) :: smois, tslb, sh2o, smcrel, rs3
  real :: dzs(nsl), dt
  logical :: myj, frpcpn, rdlai2d, usemonalb, has_glacial
  integer :: opt_thcnd
  real, parameter :: bb_(12) = [2.79,4.26,4.74,5.33,3.86,5.25,6.77,8.72,8.17,10.73,10.39,11.55]
  real, parameter :: dry_(12) = [0.010,0.028,0.047,0.084,0.061,0.066,0.069,0.120,0.103,0.100,0.126,0.138]
  real, parameter :: f11_(12) = [-0.472,-1.044,-0.569,0.162,0.162,-0.327,-1.491,-1.118,-1.297,-3.209,-1.916,-2.138]
  real, parameter :: max_(12) = [0.339,0.421,0.434,0.476,0.476,0.439,0.404,0.464,0.465,0.406,0.468,0.468]
  real, parameter :: ref_(12) = [0.236,0.383,0.383,0.360,0.383,0.329,0.314,0.387,0.382,0.338,0.404,0.412]
  real, parameter :: psi_(12) = [0.069,0.036,0.141,0.759,0.759,0.355,0.135,0.617,0.263,0.098,0.324,0.468]
  real, parameter :: dk_(12) = [1.07e-6,1.41e-5,5.23e-6,2.81e-6,2.81e-6,3.38e-6,4.45e-6,2.03e-6,2.45e-6,7.22e-6,1.34e-6,9.74e-7]
  real, parameter :: dw_(12) = [0.608e-6,0.514e-5,0.805e-5,0.239e-4,0.239e-4,0.143e-4,0.99e-5,0.237e-4,0.113e-4,0.187e-4,0.964e-5,0.112e-4]
  real, parameter :: wlt_(12) = [0.010,0.028,0.047,0.084,0.061,0.066,0.069,0.120,0.103,0.100,0.126,0.138]
  real, parameter :: qtz_(12) = [0.92,0.82,0.60,0.25,0.10,0.40,0.60,0.10,0.35,0.52,0.10,0.25]

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  call random_seed(put=[(4242+k, k=1,64)])

  ! ---------------- parameter tables (module_sf_noahlsm)
  LUCATS = 27 ; BARE = 19 ; NATURAL = 5 ; SLCATS = 19 ; SLPCATS = 9
  LCZ_1 = 31 ; LCZ_2 = 32 ; LCZ_3 = 33 ; LCZ_4 = 34 ; LCZ_5 = 35 ; LCZ_6 = 36
  LCZ_7 = 37 ; LCZ_8 = 38 ; LCZ_9 = 39 ; LCZ_10 = 40 ; LCZ_11 = 41
  do v = 1, NLUS
    NROTBL(v) = 1 + mod(v, 4)
    RSTBL(v) = 40. + 10.*mod(v, 15) ; RGLTBL(v) = 30. + 5.*mod(v, 10) ; HSTBL(v) = 36.25 + 5.*mod(v, 5)
    SNUPTBL(v) = 0.02 + 0.01*mod(v, 6)
    LAIMINTBL(v) = 0.5 + 0.1*mod(v, 7) ; LAIMAXTBL(v) = LAIMINTBL(v) + 2.
    EMISSMINTBL(v) = 0.88 + 0.005*mod(v, 5) ; EMISSMAXTBL(v) = EMISSMINTBL(v) + 0.05
    ALBEDOMINTBL(v) = 0.1 + 0.01*mod(v, 8) ; ALBEDOMAXTBL(v) = ALBEDOMINTBL(v) + 0.08
    Z0MINTBL(v) = 0.01 + 0.05*mod(v, 6) ; Z0MAXTBL(v) = Z0MINTBL(v) + 0.3
    ZTOPVTBL(v) = 1. + mod(v, 5) ; ZBOTVTBL(v) = 0.1*mod(v, 3)
  end do
  NROTBL(1) = 1 ; NROTBL(19) = 1
  do v = 1, NSLTYPE
    k = mod(v-1, 12) + 1
    BB(v) = bb_(k) ; DRYSMC(v) = dry_(k) ; F11(v) = f11_(k) ; MAXSMC(v) = max_(k)
    REFSMC(v) = ref_(k) ; SATPSI(v) = psi_(k) ; SATDK(v) = dk_(k) ; SATDW(v) = dw_(k)
    WLTSMC(v) = wlt_(k) ; QTZ(v) = qtz_(k)
  end do
  do v = 1, NSLOPE ; SLOPE_DATA(v) = 0.1*real(mod(v, 10)) ; end do
  SBETA_DATA = -2.0 ; FXEXP_DATA = 2.0 ; CSOIL_DATA = 2.00E+6 ; SALP_DATA = 2.6
  REFDK_DATA = 2.0E-6 ; REFKDT_DATA = 3.0 ; FRZK_DATA = 0.15 ; ZBOT_DATA = -8.0 ; CZIL_DATA = 0.1
  LVCOEF_DATA = 0.5 ; TOPT_DATA = 298.0 ; CMCMAX_DATA = 0.5E-3 ; CFACTR_DATA = 0.5 ; RSMAX_DATA = 5000.

  dzs = [0.1, 0.3, 0.6, 1.0] ; dt = 120.

  do iv = 1, 3
    call init_fields(iv)
    myj = (iv == 2) ; frpcpn = (iv == 2) ; rdlai2d = (iv == 2) ; usemonalb = (iv == 2)
    opt_thcnd = merge(2, 1, iv == 2)
    do ip = 1, 2
      if (ip == 1) then
        its = ids ; ite = ide-1 ; jts = jds ; jte = jde-1
      else
        its = 7 ; ite = 22 ; jts = 5 ; jte = 17
      end if
      kts = kds ; kte = kde-1
      do istep = 1, 4
        call noah_gpu_fill_tbl()
        has_glacial = .false.
        do j = jts, jte ; do i = its, ite
          if ((xland(i,j)-1.5) < 0. .and. xice(i,j) < 0.5 .and. ivgtyp(i,j) == isice) has_glacial = .true.
        end do ; end do
        if (iv == 2) then
          call noah_lsm_tile(dz8w, qv3d, p8w3d, t3d, tsk, hfx, qfx, lh, grdflx, qgh, swdown, glw, &
               smstav, smstot, sfcrunoff, udrunoff, ivgtyp, isltyp, isurban, isice, vegfra, &
               albedo, albbck, znt, z0, tmn, xland, xice, emiss, embck, snowc, qsfc, rainbl, &
               nsl, dt, dzs, istep, smois, tslb, snow, canwat, chs, chs2, cqs2, &
               sr, chklowq, lai, qz0, myj, frpcpn, sh2o, snowh, snoalb, shdmin, shdmax, snotime, &
               acsnom, acsnow, snopcx, potevp, smcrel, 0.5, rdlai2d, usemonalb, rib, &
               noahres, opt_thcnd, flx4, fvb, fbur, fgsn, has_glacial, noah_gpu_tbl, &
               ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte, &
               IRR_CHAN=irr, RC2=rc2, XLAI2=xlai2)
        else
          call noah_lsm_tile(dz8w, qv3d, p8w3d, t3d, tsk, hfx, qfx, lh, grdflx, qgh, swdown, glw, &
               smstav, smstot, sfcrunoff, udrunoff, ivgtyp, isltyp, isurban, isice, vegfra, &
               albedo, albbck, znt, z0, tmn, xland, xice, emiss, embck, snowc, qsfc, rainbl, &
               nsl, dt, dzs, istep, smois, tslb, snow, canwat, chs, chs2, cqs2, &
               sr, chklowq, lai, qz0, myj, frpcpn, sh2o, snowh, snoalb, shdmin, shdmax, snotime, &
               acsnom, acsnow, snopcx, potevp, smcrel, 0.5, rdlai2d, usemonalb, rib, &
               noahres, opt_thcnd, flx4, fvb, fbur, fgsn, has_glacial, noah_gpu_tbl, &
               ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte, &
               RC2=rc2, XLAI2=xlai2)
        end if
        if (iv == 3 .and. .not. has_glacial) stop 3
      end do
    end do
    write(*,'(A,I2,A,I6,A,I6)') 'noah set ', iv, ': snow points ', count(snow(ids:ide-1,jds:jde-1) > 0.), &
         '  frozen-soil points ', count(sh2o(ids:ide-1,1,jds:jde-1) < smois(ids:ide-1,1,jds:jde-1) - 1.e-4)
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (nfail > 0) stop 1
contains
  subroutine init_fields(iv)
    integer, intent(in) :: iv
    dz8w=0.;qv3d=0.;p8w3d=0.;t3d=0.;tsk=0.;hfx=0.;qfx=0.;lh=0.;grdflx=0.;qgh=0.;swdown=0.;glw=0.
    smstav=0.;smstot=0.;sfcrunoff=0.;udrunoff=0.;vegfra=0.;albedo=0.;albbck=0.;znt=0.;z0=0.;tmn=0.
    xland=0.;xice=0.;emiss=0.;embck=0.;snowc=0.;qsfc=0.;rainbl=0.;snow=0.;canwat=0.;chs=0.;chs2=0.
    cqs2=0.;sr=0.;chklowq=0.;lai=0.;qz0=0.;snowh=0.;snoalb=0.;shdmin=0.;shdmax=0.;snotime=0.
    acsnom=0.;acsnow=0.;snopcx=0.;potevp=0.;rib=0.;noahres=0.;flx4=0.;fvb=0.;fbur=0.;fgsn=0.
    irr=0.;rc2=0.;xlai2=0.;smois=0.;tslb=0.;sh2o=0.;smcrel=0.;ivgtyp=0;isltyp=0
    ! atmosphere: cold (snow, frozen soil) to warm columns
    call random_number(r2)
    do k = kms, kme
      p8w3d(:,k,:) = 1.0e5*exp(-real(k-1)*60./8000.) - 3000.*r2
      dz8w(:,k,:) = 60.
    end do
    call random_number(r2) ; t3d(:,1,:) = 258. + 45.*r2
    do k = 2, kme ; t3d(:,k,:) = t3d(:,1,:) - 0.4*real(k-1) ; end do
    es = 611.2*exp(17.67*(t3d(:,1,:)-273.15)/(t3d(:,1,:)-29.65))
    qgh = 0.622*es/(p8w3d(:,1,:)-es)
    call random_number(r2) ; qv3d(:,1,:) = qgh*(0.3 + 0.75*r2)          ! some supersaturated -> dew
    do k = 2, kme ; qv3d(:,k,:) = qv3d(:,1,:) ; end do
    call random_number(r2) ; qz0 = qgh*(0.8 + 0.4*r2)
    call random_number(r2) ; tsk = t3d(:,1,:) + 10.*(r2 - 0.5)
    call random_number(r2) ; chs = 0.002 + 0.03*r2
    call random_number(r2) ; cqs2 = 0.001 + 0.01*r2
    call random_number(r2) ; swdown = merge(0., 950.*r2, r2 < 0.2)
    call random_number(r2) ; glw = 180. + 230.*r2
    call random_number(r2) ; rainbl = merge(3.*r2, 0., r2 > 0.55)
    call random_number(r2) ; sr = r2
    call random_number(r2) ; rib = 2.*r2 - 0.6
    ! surface types
    call random_number(r2) ; xland = merge(2., 1., r2 > 0.8)             ! 20 % water
    call random_number(r2) ; xice = merge(0.9, 0., r2 > 0.92)            ! some sea ice (xland=1)
    call random_number(r2) ; ivgtyp = 1 + int(27.*r2)
    where (ivgtyp == isice) ivgtyp = 7
    call random_number(r2) ; where (r2 > 0.97) ivgtyp = 31 + int(11.*r2*r2)   ! a few LCZ points
    where (ivgtyp > 41) ivgtyp = 41
    where (ivgtyp > 27 .and. ivgtyp < 31) ivgtyp = 10
    if (iv == 3) ivgtyp(9, 8) = isice                                   ! glacial -> host fallback
    if (iv == 3) xland(9, 8) = 1.
    if (iv == 3) xice(9, 8) = 0.
    call random_number(r2) ; isltyp = 1 + int(19.*r2)
    call random_number(r2) ; vegfra = merge(0., 100.*r2, r2 < 0.1)
    call random_number(r2) ; shdmin = 20.*r2
    call random_number(r2) ; shdmax = 50. + 50.*r2
    where (mod(ivgtyp, 5) == 0) shdmax = shdmin                         ! SHDMAX == SHDMIN branch
    albbck = 0.18 ; albedo = 0.2 ; z0 = 0.1 ; znt = 0.1 ; emiss = 0.95 ; embck = 0.95
    snoalb = 0.65 ; tmn = 283.
    call random_number(r2) ; lai = merge(0., 5.*r2, r2 < 0.15)
    ! LAI = 0 only where VEGFRA > 0 (lsm then sets LAI = 0.01 with rdlai2d). With VEGFRA = 0 and
    ! LAI = 0 at an urban point SFLX skips CANRES (XLAI = 0) but SHDFAC = 0.05 > 0, and PC is
    ! used undefined (the CPU carries it over from the previous point; the GPU uses 0).
    where (lai <= 0. .and. vegfra <= 0.) lai = 1.
    call random_number(r2) ; canwat = 0.6*r2
    ! snow: none, shallow, deep; some with SNOWH = 0 (SNOWHK = 5*SNEQV fix)
    call random_number(r2)
    snow = merge(0., merge(2.*r2, 300.*r2, r2 < 0.6), r2 < 0.45)
    call random_number(r2) ; snowh = merge(0., snow*0.001/(0.1 + 0.3*r2), r2 < 0.2)
    call random_number(r2) ; snowc = merge(0., 0.3 + 0.7*r2, snow == 0.)
    call random_number(r2) ; snotime = 2.e5*r2
    ! soil: frozen layers where cold
    call random_number(rs3)
    do k = 1, nsl
      smois(:,k,:) = 0.08 + 0.38*rs3(:,k,:)
      tslb(:,k,:) = t3d(:,1,:) + 4.*real(k) - 6. + 3.*rs3(:,k,:)
      sh2o(:,k,:) = merge(smois(:,k,:)*(0.2 + 0.5*rs3(:,k,:)), smois(:,k,:), tslb(:,k,:) < 273.15)
    end do
    call random_number(r2) ; irr = merge(0., 0.5*r2, r2 < 0.7)
  end subroutine init_fields
end program test_noah
